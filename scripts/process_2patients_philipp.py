"""
Processes the DICOM cases in /mnt/Drive4/lucas/philipp_2_cases (Sectra CD exports with a
DICOMDIR-style tree under DICOM/, one pre-operative exam per case) into
<outdir>/<case>/ in the predict_gbm exam layout:

    1) identify the t1, t1c, t2 and flair series (and the scanner ADC map) from the DICOM
       headers                                           -> series_identification.csv
    2) DICOM to NIfTI conversion; the ADC map is rescaled to 1e-6 mm^2/s with its masked
       background set to 0 (see rescale_adc)             -> nifti_conversion/
    3) SRI24 atlas co-registration, skull stripping and normalization (the ADC map is
       co-registered and skull stripped, but not normalized) -> skull_stripped/
    4) tumor segmentation, BraTS pre-treatment branch    -> tumor_segmentation/
    5) tissue segmentation by atlas registration with the tumor core masked out of the
       registration metric                               -> tissue_segmentation/
    6) growth predictions with the unet and gliodil dockers -> growth_models/<id>/
    7) predictions warped back to the grid of the raw t1c -> patient_space/t1c/

Series are grouped by SeriesInstanceUID and identified from SeriesDescription/ProtocolName
(MODALITY_RULES), the ImageType (ADC maps) and, for t1 vs t1c, a contrast marker in the
description or the ContrastBolusAgent tag. The contrast tag alone does not identify t1c: the
t2 of these exams is acquired after contrast administration and carries it as well. Exactly
one series per required modality is expected, anything else raises. Every series and its
assignment is written to <outdir>/<case>/series_identification.csv; -convert_only stops
after the conversion so that the assignment can be checked before the remaining steps run.

Steps whose output already exists are skipped unless -override is given. Must be run in an
environment where the predict_gbm package imports (e.g. the brainles env).
"""

import os
import re
import csv
import sys
import json
import shutil
import tempfile
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import ants
import numpy as np
import nibabel as nib
import pydicom
from loguru import logger
from pydicom.errors import InvalidDicomError

from predict_gbm.preprocessing import (
    dicom_to_nifti,
    norm_ss_coregister,
    run_brats,
    run_tissue_seg,
)
from predict_gbm.preprocessing.tissue_segmentation import generate_registration_mask
from predict_gbm.prediction import predict_tumor_growth
from predict_gbm.utils.constants import (
    BRAIN_MASK_SCHEMA,
    MODALITY_CONVERTED_SCHEMA,
    MODALITY_STRIPPED_SCHEMA,
    OUTPUT_BASE_SCHEMA,
    PREDICTION_OUTPUT_SCHEMA,
    REGISTRATION_MASK_SCHEMA,
    REGISTRATION_TRAFO_SCHEMA,
    TISSUE_PBMAP_SCHEMA,
    TUMORSEG_SCHEMA,
)

DEFAULT_DATA_DIR = "/mnt/Drive4/lucas/philipp_2_cases"
DEFAULT_OUTDIR = "/mnt/Drive4/lucas/philipp_2_cases/processed"
# Subdirectory of a CD export holding the DICOM objects; a directory is a case if it has one.
DICOM_SUBDIR = "DICOM"

REQUIRED_MODALITIES = ("t1", "t1c", "t2", "flair")
# Co-registered and skull stripped without intensity normalization, not passed to the models.
OPTIONAL_QUANTITATIVE_MODALITIES = ("adc",)
ATLAS = "sri24"

# ADC rescaling (see rescale_adc): unit the DICOM display values must have (RescaleType),
# factor from that unit to the stored one, and the sidecar key that records the stored unit.
ADC_MODALITY = "adc"
ADC_DISPLAY_UNIT = "10^-3 mm^2/s"
ADC_DISPLAY_TO_STORED_FACTOR = 1000.0
ADC_STORED_UNIT = "1e-6 mm^2/s"
ADC_SIDECAR_UNIT_KEY = "RescaledADCUnit"

# Growth model docker images by model id; the id names the prediction files. The unet docker
# needs the 240x240x155 grid of the sri24 atlas.
GROWTH_MODEL_DIR = Path("/mnt/Drive4/lucas/growth_models/predict-gbm")
GROWTH_MODEL_PATHS = {
    "unet": GROWTH_MODEL_DIR / "unet1.tar",
    "gliodil": GROWTH_MODEL_DIR / "gliodil.tar",
}

# Raw modality whose grid the predictions are warped back to (patient space).
PATIENT_SPACE_MODALITY = "t1c"
PATIENT_SPACE_SCHEMA = (
    OUTPUT_BASE_SCHEMA / "patient_space" / "{modality}" / "{algo_id}_pred.nii.gz"
)
IDENTIFICATION_TABLE_SCHEMA = OUTPUT_BASE_SCHEMA / "series_identification.csv"
# Absolute tolerance for comparing nifti affines.
AFFINE_ATOL = 1e-3

# ImageType values that mark derived reconstructions rather than acquired images.
DERIVED_IMAGE_TYPES = {
    "SECONDARY",
    "SCREEN SAVE",
    "REFORMATTED",
    "LOCALIZER",
    "MPR",
    "MAX_IP",
    "MIN_IP",
    "PROJECTION IMAGE",
}
# Series descriptions of scout/planning scans and reconstructions.
SKIP_DESCRIPTION_PATTERN = re.compile(
    r"survey|localizer|localiser|scout|screen save|\bmpr\b|\bmip\b|minip|"
    r"reconstruction|smartplan|awplan",
    re.IGNORECASE,
)
# Sequence classification from the series description and protocol name, evaluated in this
# order; the first matching rule wins. Only the modalities in REQUIRED_MODALITIES and
# OPTIONAL_QUANTITATIVE_MODALITIES are used; the other classes keep e.g. a T2* or diffusion
# series from being taken for t2. t1 vs t1c is decided afterwards by the contrast rules.
MODALITY_RULES: List[Tuple[str, re.Pattern]] = [
    ("adc", re.compile(r"adc|apparent diffusion", re.IGNORECASE)),
    ("dti", re.compile(r"dti", re.IGNORECASE)),
    ("dwi", re.compile(r"dwi|diff|\bb ?0\b|\bb ?1000\b|trace", re.IGNORECASE)),
    ("perf", re.compile(r"perf|dsc|dce", re.IGNORECASE)),
    ("angio", re.compile(r"tof|angio|\bmra\b|\bpca\b", re.IGNORECASE)),
    (
        "t2star",
        re.compile(
            r"haemo|hemo|\bham\b|t2\*|t2star|t2_star|\bswi\b|ffe.*t2|t2.*ffe",
            re.IGNORECASE,
        ),
    ),
    ("flair", re.compile(r"flair", re.IGNORECASE)),
    ("t1", re.compile(r"t1|mprage|tfe|spgr|bravo|\btfl\b", re.IGNORECASE)),
    ("t2", re.compile(r"t2|tse|fse|propeller|cube", re.IGNORECASE)),
]
# ImageType values that identify ADC maps regardless of the description.
ADC_IMAGE_TYPES = {"ADC", "EADC"}
# Contrast administration in the series description ("KM" = Kontrastmittel).
CONTRAST_DESCRIPTION_PATTERN = re.compile(
    r"\bkm\b|\+ ?c\b|\bgd\b|gado|contrast|\bce\b|\bpost\b", re.IGNORECASE
)

IDENTIFICATION_COLUMNS = [
    "series_number",
    "series_description",
    "protocol_name",
    "dicom_modality",
    "image_type",
    "scanning_sequence",
    "repetition_time",
    "echo_time",
    "inversion_time",
    "contrast_agent",
    "n_files",
    "dicom_dir",
    "assigned_modality",
    "note",
]


@dataclass
class Series:
    """One DICOM series of a case, with the header fields used for the identification."""

    uid: str
    number: str
    description: str
    protocol: str
    dicom_modality: str
    image_type: Tuple[str, ...]
    scanning_sequence: str
    repetition_time: str
    echo_time: str
    inversion_time: str
    contrast_agent: str
    files: List[Path] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"series {self.number} '{self.description}' ({len(self.files)} files)"


def header_value(ds: pydicom.Dataset, tag: str) -> str:
    """Returns a header field as stripped string ('' if absent), multi-values joined by '\\'."""
    value = ds.get(tag, "")
    if value is None:
        return ""
    if isinstance(value, pydicom.multival.MultiValue):
        return "\\".join(str(v).strip() for v in value)
    return str(value).strip()


def index_series(case_dir: Path) -> List[Series]:
    """Reads the header of every DICOM object of a case and groups them by SeriesInstanceUID."""
    dicom_root = case_dir / DICOM_SUBDIR
    series_by_uid: Dict[str, Series] = {}
    n_ignored = 0
    for f in sorted(p for p in dicom_root.rglob("*") if p.is_file()):
        try:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
        except InvalidDicomError:
            n_ignored += 1
            continue
        uid = header_value(ds, "SeriesInstanceUID")
        if not uid:
            n_ignored += 1
            continue
        if uid not in series_by_uid:
            series_by_uid[uid] = Series(
                uid=uid,
                number=header_value(ds, "SeriesNumber"),
                description=header_value(ds, "SeriesDescription"),
                protocol=header_value(ds, "ProtocolName"),
                dicom_modality=header_value(ds, "Modality"),
                image_type=tuple(str(v).strip() for v in ds.get("ImageType", [])),
                scanning_sequence=header_value(ds, "ScanningSequence"),
                repetition_time=header_value(ds, "RepetitionTime"),
                echo_time=header_value(ds, "EchoTime"),
                inversion_time=header_value(ds, "InversionTime"),
                contrast_agent=header_value(ds, "ContrastBolusAgent"),
            )
        series_by_uid[uid].files.append(f)
    if n_ignored:
        logger.info(f"{case_dir.name}: {n_ignored} non-DICOM file(s) ignored.")

    def sort_key(s: Series) -> Tuple[int, str]:
        return (int(s.number) if s.number.isdigit() else -1, s.uid)

    return sorted(series_by_uid.values(), key=sort_key)


def classify_series(series: Series) -> Tuple[Optional[str], str]:
    """
    Maps a series to one of REQUIRED_MODALITIES / OPTIONAL_QUANTITATIVE_MODALITIES. Returns
    (modality, note), where modality is None for series that are not used and note states
    the rule that decided.
    """
    if series.dicom_modality != "MR":
        return None, f"non-MR object (Modality {series.dicom_modality})"

    text = f"{series.description} {series.protocol}"
    adc_image_types = ADC_IMAGE_TYPES.intersection(series.image_type)
    if adc_image_types:
        return "adc", f"ImageType {'/'.join(sorted(adc_image_types))}"

    derived = DERIVED_IMAGE_TYPES.intersection(series.image_type)
    if derived:
        return None, f"derived reconstruction (ImageType {'/'.join(sorted(derived))})"
    match = SKIP_DESCRIPTION_PATTERN.search(text)
    if match:
        return None, f"scout/planning/reconstruction series ('{match.group(0)}')"

    for candidate, pattern in MODALITY_RULES:
        match = pattern.search(text)
        if match is None:
            continue
        note = f"'{match.group(0)}' in description"
        if candidate == "t1":
            contrast_match = CONTRAST_DESCRIPTION_PATTERN.search(text)
            if contrast_match:
                return "t1c", f"{note}, contrast marker '{contrast_match.group(0)}'"
            if series.contrast_agent:
                return "t1c", f"{note}, ContrastBolusAgent '{series.contrast_agent}'"
            return "t1", f"{note}, no contrast marker or agent"
        if candidate in REQUIRED_MODALITIES + OPTIONAL_QUANTITATIVE_MODALITIES:
            return candidate, note
        return None, f"other sequence ({candidate}: {note})"
    return None, "unrecognised sequence"


def write_identification_table(
    case_dir: Path, all_series: List[Series], outfile: Path
) -> None:
    """Writes every series of a case with its header fields and assignment to outfile (csv)."""
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=IDENTIFICATION_COLUMNS)
        writer.writeheader()
        for series in all_series:
            modality, note = classify_series(series)
            dicom_dirs = sorted({str(p.parent.relative_to(case_dir)) for p in series.files})
            writer.writerow(
                {
                    "series_number": series.number,
                    "series_description": series.description,
                    "protocol_name": series.protocol,
                    "dicom_modality": series.dicom_modality,
                    "image_type": "\\".join(series.image_type),
                    "scanning_sequence": series.scanning_sequence,
                    "repetition_time": series.repetition_time,
                    "echo_time": series.echo_time,
                    "inversion_time": series.inversion_time,
                    "contrast_agent": series.contrast_agent,
                    "n_files": len(series.files),
                    "dicom_dir": "|".join(dicom_dirs),
                    "assigned_modality": modality or "",
                    "note": note,
                }
            )
    logger.info(f"{case_dir.name}: series identification written to {outfile}.")


def identify_modalities(case_dir: Path, outdir: Path) -> Dict[str, Series]:
    """
    Identifies the series of each modality of a case and writes the identification table.
    Raises unless there is exactly one series per required modality and at most one per
    optional modality.
    """
    all_series = index_series(case_dir)
    logger.info(f"{case_dir.name}: {len(all_series)} series found.")
    write_identification_table(
        case_dir, all_series, IDENTIFICATION_TABLE_SCHEMA.format(base_dir=outdir)
    )

    candidates: Dict[str, List[Series]] = {}
    for series in all_series:
        modality, note = classify_series(series)
        if modality is None:
            logger.info(f"{case_dir.name}: {series.label} not used: {note}.")
            continue
        logger.info(f"{case_dir.name}: {series.label} -> {modality} ({note}).")
        candidates.setdefault(modality, []).append(series)

    problems = []
    for modality in REQUIRED_MODALITIES + OPTIONAL_QUANTITATIVE_MODALITIES:
        found = candidates.get(modality, [])
        if len(found) > 1 or (not found and modality in REQUIRED_MODALITIES):
            problems.append(f"{modality}: {[s.label for s in found]}")
    if problems:
        raise ValueError(
            f"{case_dir.name}: expected exactly one series per required modality and at most "
            f"one per optional modality, found {'; '.join(problems)}."
        )
    return {modality: found[0] for modality, found in candidates.items()}


def rescale_adc(case_name: str, series: Series, adc_file: Path) -> None:
    """
    Rewrites the converted Philips ADC map in place in ADC_STORED_UNIT and sets the voxels
    with stored pixel value 0 to 0.

    dcm2niix keeps the stored pixel values PV of Philips images on disk and puts the
    "precise" float scaling FP = (PV * RS + RI) / (RS * SS) (RescaleSlope RS,
    RescaleIntercept RI, Philips ScaleSlope SS) into the nifti header, which is not in
    physical units and differs between exams. The physical ADC is the display value
    PV * RS + RI in the unit given by the DICOM RescaleType, which must be ADC_DISPLAY_UNIT.
    It is computed from the on-disk PV with RS and RI of the DICOM headers (which must be the
    same for all slices) and cross-checked against FP * RS * SS with the values of the
    dcm2niix sidecar, which guards the assumption that the on-disk values are the PV.

    PV = 0 is the negative intercept RI, not an ADC of 0. Where the scanner masks the
    background (gc_041175) it stores it as PV = 0, which becomes 0 here. Where it does not
    (rma_18071960) the background is already stored at the PV closest to an ADC of 0 and
    PV = 0 only marks the few noise voxels clipped at the lowest storable ADC.

    The sidecar records the stored unit under ADC_SIDECAR_UNIT_KEY afterwards; a map whose
    sidecar already has that key is left untouched.
    """
    sidecar_file = adc_file.with_name(adc_file.name[: -len(".nii.gz")] + ".json")
    with sidecar_file.open("r", encoding="utf-8") as f:
        sidecar = json.load(f)
    if ADC_SIDECAR_UNIT_KEY in sidecar:
        logger.info(f"{case_name}: {adc_file.name} already in {sidecar[ADC_SIDECAR_UNIT_KEY]}.")
        return

    scalings = set()
    for dicom_file in series.files:
        ds = pydicom.dcmread(dicom_file, stop_before_pixels=True)
        scalings.add(
            tuple(header_value(ds, tag) for tag in ("RescaleSlope", "RescaleIntercept", "RescaleType"))
        )
    if len(scalings) != 1:
        raise ValueError(
            f"{case_name}: (RescaleSlope, RescaleIntercept, RescaleType) of {series.label} "
            f"varies between slices: {sorted(scalings)}."
        )
    rescale_slope, rescale_intercept, rescale_type = scalings.pop()
    if rescale_type != ADC_DISPLAY_UNIT:
        raise ValueError(
            f"{case_name}: RescaleType of {series.label} is '{rescale_type}', expected "
            f"'{ADC_DISPLAY_UNIT}'."
        )
    rescale_slope, rescale_intercept = float(rescale_slope), float(rescale_intercept)

    img = nib.load(str(adc_file))
    stored = np.asarray(img.dataobj.get_unscaled())
    if not np.issubdtype(stored.dtype, np.integer):
        raise ValueError(
            f"{case_name}: {adc_file} holds {stored.dtype} data, expected the stored integer "
            "pixel values."
        )
    display = stored.astype(np.float64) * rescale_slope + rescale_intercept

    sidecar_keys = ("PhilipsRescaleSlope", "PhilipsScaleSlope")
    if sidecar.get("UsePhilipsFloatNotDisplayScaling") != 1 or any(
        key not in sidecar for key in sidecar_keys
    ):
        raise ValueError(
            f"{case_name}: {sidecar_file} has no Philips precise scaling values {sidecar_keys}."
        )
    display_from_precise = (
        np.asanyarray(img.dataobj).astype(np.float64)
        * sidecar["PhilipsRescaleSlope"]
        * sidecar["PhilipsScaleSlope"]
    )
    max_deviation = float(np.abs(display - display_from_precise).max())
    if max_deviation > abs(rescale_slope) / 2:
        raise ValueError(
            f"{case_name}: ADC from the stored values of {adc_file} deviates by up to "
            f"{max_deviation:.3g} {ADC_DISPLAY_UNIT} from the precise-scaled values (more "
            "than half a stored step), the on-disk values are not the DICOM pixel values."
        )

    adc = (display * ADC_DISPLAY_TO_STORED_FACTOR).astype(np.float32)
    zero_stored = stored == 0
    adc[zero_stored] = 0

    header = img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(None, None)
    tmp_file = adc_file.with_name(adc_file.name + ".tmp.nii.gz")
    nib.save(nib.Nifti1Image(adc, img.affine, header), str(tmp_file))
    os.replace(tmp_file, adc_file)

    sidecar[ADC_SIDECAR_UNIT_KEY] = ADC_STORED_UNIT
    tmp_sidecar_file = sidecar_file.with_name(sidecar_file.name + ".tmp")
    with tmp_sidecar_file.open("w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent="\t")
    os.replace(tmp_sidecar_file, sidecar_file)
    logger.info(
        f"{case_name}: rewrote {adc_file.name} in {ADC_STORED_UNIT} (range "
        f"{float(adc.min()):.1f} to {float(adc.max()):.1f}), {int(zero_stored.sum())} voxels "
        f"({zero_stored.mean():.2%}) with stored value 0 set to 0."
    )


def convert(
    case_name: str, series_by_modality: Dict[str, Series], outdir: Path, override: bool
) -> None:
    """
    Converts the series of every modality to <outdir>/nifti_conversion/<modality>.nii.gz and
    rescales the ADC map (rescale_adc). The DICOM files of a series are staged into a
    temporary directory since dicom_to_nifti expects one series per directory.
    """
    for modality, series in series_by_modality.items():
        outfile = MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality=modality)
        if outfile.exists() and not override:
            logger.info(f"{case_name}: {outfile.name} exists, skipping conversion.")
        else:
            # dcm2niix does not overwrite existing files but writes a suffixed copy
            # (<modality>a.nii.gz), so the previous output is removed first.
            for stale_file in outfile.parent.glob(f"{modality}.*"):
                stale_file.unlink()
            logger.info(f"{case_name}: converting {series.label} to {outfile}.")
            with tempfile.TemporaryDirectory(prefix="process_2patients_philipp_") as tmp:
                for i, f in enumerate(series.files):
                    shutil.copy2(f, Path(tmp) / f"{i:06d}.dcm")
                dicom_to_nifti(input_dir=Path(tmp), outfile=outfile)
        if modality == ADC_MODALITY:
            rescale_adc(case_name, series, outfile)


def preprocess(case_name: str, modalities: List[str], outdir: Path, override: bool) -> None:
    """SRI24 co-registration, skull stripping and normalization of the converted modalities."""
    outfiles = [
        MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality=modality)
        for modality in modalities
    ] + [BRAIN_MASK_SCHEMA.format(base_dir=outdir)]
    if all(f.exists() for f in outfiles) and not override:
        logger.info(f"{case_name}: co-registration already done, skipping.")
        return
    additional_quantitative_modalities = {
        modality: MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality=modality)
        for modality in OPTIONAL_QUANTITATIVE_MODALITIES
        if modality in modalities
    }
    norm_ss_coregister(
        t1_file=MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality="t1"),
        t1c_file=MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality="t1c"),
        t2_file=MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality="t2"),
        flair_file=MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality="flair"),
        outdir=outdir,
        skull_strip=True,
        additional_quantitative_modalities=additional_quantitative_modalities or None,
        atlas=ATLAS,
    )


def segment_tumor(case_name: str, outdir: Path, cuda_device: str, override: bool) -> None:
    """BraTS tumor segmentation (pre-treatment branch) on the skull stripped modalities."""
    if TUMORSEG_SCHEMA.format(base_dir=outdir).exists() and not override:
        logger.info(f"{case_name}: tumor segmentation already done, skipping.")
        return
    run_brats(
        t1_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="t1"),
        t1c_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="t1c"),
        t2_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="t2"),
        flair_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="flair"),
        outdir=outdir,
        cuda_device=cuda_device,
        is_preop=True,
    )


def segment_tissue(case_name: str, outdir: Path, override: bool) -> None:
    """
    Tissue (gm/wm/csf) probability maps from the atlas registered to the skull stripped t1c,
    with the tumor core masked out of the registration metric.
    """
    outfiles = [
        TISSUE_PBMAP_SCHEMA.format(base_dir=outdir, tissue=tissue)
        for tissue in ("gm", "wm", "csf")
    ]
    if all(f.exists() for f in outfiles) and not override:
        logger.info(f"{case_name}: tissue segmentation already done, skipping.")
        return
    registration_mask_file = REGISTRATION_MASK_SCHEMA.format(base_dir=outdir)
    generate_registration_mask(
        tumor_seg_file=TUMORSEG_SCHEMA.format(base_dir=outdir),
        outfile=registration_mask_file,
    )
    run_tissue_seg(
        t1_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="t1c"),
        outdir=outdir,
        registration_mask_file=registration_mask_file,
        atlas=ATLAS,
    )


def fix_prediction_affine(outdir: Path, model_id: str) -> None:
    """
    Rewrites a growth model prediction whose affine differs from the skull stripped t1c (the
    atlas frame of all outputs) with that affine, keeping the voxel data. Some model dockers
    (e.g. gliodil) write their prediction with an identity affine although the voxel grid is
    the one of their inputs. Raises if the shapes differ.
    """
    pred_file = PREDICTION_OUTPUT_SCHEMA.format(base_dir=outdir, algo_id=model_id)
    ref_img = nib.load(str(MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="t1c")))
    pred_img = nib.load(str(pred_file))
    if pred_img.shape != ref_img.shape:
        raise ValueError(
            f"{pred_file}: shape {pred_img.shape} differs from the skull stripped t1c "
            f"{ref_img.shape}, cannot fix the affine."
        )
    if np.allclose(pred_img.affine, ref_img.affine, atol=AFFINE_ATOL):
        return
    data = np.asanyarray(pred_img.dataobj).astype(np.float32)
    tmp_file = pred_file.with_name(pred_file.name + ".tmp.nii.gz")
    nib.save(nib.Nifti1Image(data, ref_img.affine), str(tmp_file))
    os.replace(tmp_file, pred_file)
    logger.info(
        f"{pred_file}: replaced the affine (translation {pred_img.affine[:3, 3]}) with the "
        f"one of the skull stripped t1c ({ref_img.affine[:3, 3]})."
    )


def predict_growth(
    case_name: str,
    outdir: Path,
    growth_model_paths: Dict[str, Path],
    cuda_device: str,
    override: bool,
) -> List[str]:
    """
    Predicts with every growth model (growth_models/<id>/<id>_pred.nii.gz). A failing model
    is logged and skipped so that the remaining models still run. Returns the ids of the
    failed models.
    """
    model_inputs = {
        "tumorseg_file": TUMORSEG_SCHEMA.format(base_dir=outdir),
        "gm_file": TISSUE_PBMAP_SCHEMA.format(base_dir=outdir, tissue="gm"),
        "wm_file": TISSUE_PBMAP_SCHEMA.format(base_dir=outdir, tissue="wm"),
        "csf_file": TISSUE_PBMAP_SCHEMA.format(base_dir=outdir, tissue="csf"),
        "t1c_file": MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="t1c"),
        "flair_file": MODALITY_STRIPPED_SCHEMA.format(base_dir=outdir, modality="flair"),
        "brain_mask_file": BRAIN_MASK_SCHEMA.format(base_dir=outdir),
    }
    # TumorGrowthModel exits the process on a missing input instead of raising, which would
    # abort the whole run, so the inputs are checked before the first model is started.
    missing = [str(f) for f in model_inputs.values() if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{case_name}: missing prediction inputs {missing}.")

    failed = []
    for model_id, growth_model_path in growth_model_paths.items():
        pred_file = PREDICTION_OUTPUT_SCHEMA.format(base_dir=outdir, algo_id=model_id)
        try:
            if pred_file.exists() and not override:
                logger.info(f"{case_name}: {model_id} prediction exists, skipping model run.")
            else:
                logger.info(f"{case_name}: starting growth prediction with {model_id}.")
                predict_tumor_growth(
                    model_id=model_id,
                    outdir=outdir,
                    cuda_device=cuda_device,
                    growth_model_path=growth_model_path,
                    **model_inputs,
                )
            fix_prediction_affine(outdir, model_id)
        except Exception:
            logger.exception(f"{case_name}: prediction with {model_id} failed, skipping model.")
            failed.append(model_id)
    return failed


def transform_predictions_to_patient_space(
    case_name: str, outdir: Path, model_ids: List[str], override: bool
) -> None:
    """
    Warps the growth model predictions from the atlas frame back to the grid of the raw
    PATIENT_SPACE_MODALITY nifti (patient_space/<modality>/<id>_pred.nii.gz) by inverting the
    affine transforms that norm_ss_coregister saved in skull_stripped/<modality>/ (for the
    center modality t1c only the atlas registration 2_M_atlas__t1c.mat). ANTs applies the
    transform list front to back to the points of the fixed (raw) image, so the sorted
    matrices, all inverted, map a raw voxel to its position in the atlas frame. The
    predictions are interpolated linearly, voxels outside the atlas grid are set to 0, and
    the output has the shape and affine of the raw nifti (verified). Predictions that do not
    exist (failed models) are logged and skipped.
    """
    modality = PATIENT_SPACE_MODALITY
    raw_file = MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality=modality)
    transform_dir = REGISTRATION_TRAFO_SCHEMA.format(base_dir=outdir) / modality
    transform_files = [str(f) for f in sorted(transform_dir.glob("*.mat"))]
    if not transform_files:
        raise FileNotFoundError(
            f"{case_name}: no registration transform of {modality} found in {transform_dir}."
        )

    raw_img_ants = None
    for model_id in model_ids:
        pred_file = PREDICTION_OUTPUT_SCHEMA.format(base_dir=outdir, algo_id=model_id)
        outfile = PATIENT_SPACE_SCHEMA.format(
            base_dir=outdir, modality=modality, algo_id=model_id
        )
        if not pred_file.exists():
            logger.warning(f"{case_name}: {pred_file} does not exist, skipping.")
            continue
        if outfile.exists() and not override:
            logger.info(f"{case_name}: {outfile.name} in {modality} space exists, skipping.")
            continue
        if raw_img_ants is None:
            raw_img_ants = ants.image_read(str(raw_file))
        logger.info(
            f"{case_name}: warping {pred_file.name} to the raw {modality} grid with the "
            f"inverse of {[Path(f).name for f in transform_files]}."
        )
        transformed = ants.apply_transforms(
            fixed=raw_img_ants,
            moving=ants.image_read(str(pred_file)),
            transformlist=transform_files,
            whichtoinvert=[True] * len(transform_files),
            interpolator="linear",
            defaultvalue=0,
        )
        outfile.parent.mkdir(parents=True, exist_ok=True)
        ants.image_write(transformed.clone("float"), str(outfile))

        raw_img = nib.load(str(raw_file))
        out_img = nib.load(str(outfile))
        if out_img.shape != raw_img.shape or not np.allclose(
            out_img.affine, raw_img.affine, atol=AFFINE_ATOL
        ):
            raise ValueError(
                f"{outfile}: shape {out_img.shape} / affine translation "
                f"{out_img.affine[:3, 3]} differ from {raw_file} "
                f"({raw_img.shape} / {raw_img.affine[:3, 3]})."
            )
        logger.info(f"{case_name}: saved {model_id} prediction in {modality} space to {outfile}.")


def process_case(
    case_dir: Path,
    outdir: Path,
    growth_model_paths: Dict[str, Path],
    cuda_device: str,
    convert_only: bool,
    override: bool,
) -> List[str]:
    """Runs all steps for one case. Returns the ids of the growth models that failed."""
    case_name = case_dir.name
    logger.info(f"Processing {case_dir}, output in {outdir}.")

    # 1) modality identification, 2) nifti conversion
    series_by_modality = identify_modalities(case_dir, outdir)
    convert(case_name, series_by_modality, outdir, override)
    if convert_only:
        logger.info(f"{case_name}: -convert_only given, stopping after the conversion.")
        return []

    # 3) atlas co-registration, skull stripping, normalization
    preprocess(case_name, list(series_by_modality), outdir, override)
    # 4) tumor segmentation
    segment_tumor(case_name, outdir, cuda_device, override)
    # 5) tissue segmentation
    segment_tissue(case_name, outdir, override)
    # 6) growth model predictions
    failed_models = predict_growth(case_name, outdir, growth_model_paths, cuda_device, override)
    # 7) predictions back to patient space
    transform_predictions_to_patient_space(
        case_name, outdir, list(growth_model_paths), override
    )
    return failed_models


if __name__ == "__main__":
    # Examples:
    # python scripts/process_2patients_philipp.py -convert_only
    # nohup python -u scripts/process_2patients_philipp.py -cuda_device 6 > tmp_process_2patients_philipp.out 2>&1 &
    parser = argparse.ArgumentParser()
    parser.add_argument("-cuda_device", type=str, default="6", help="GPU id to run on.")
    parser.add_argument(
        "-data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help=f"Directory with one CD export (containing {DICOM_SUBDIR}/) per case.",
    )
    parser.add_argument(
        "-outdir",
        type=str,
        default=DEFAULT_OUTDIR,
        help="Directory to save the processed output to, one subfolder per case.",
    )
    parser.add_argument(
        "-cases",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of case directory names to process. Defaults to all.",
    )
    parser.add_argument(
        "-convert_only",
        action="store_true",
        help=(
            "Stop after the modality identification and nifti conversion, so that the "
            "assignment can be checked before the remaining steps are run."
        ),
    )
    parser.add_argument(
        "-override",
        action="store_true",
        help="Rerun every step even if its output already exists, overwriting previous results.",
    )
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    data_dir = Path(args.data_dir)
    base_outdir = Path(args.outdir)
    case_dirs = sorted(
        p for p in data_dir.iterdir() if p.is_dir() and (p / DICOM_SUBDIR).is_dir()
    )
    if args.cases is not None:
        missing_cases = set(args.cases) - {p.name for p in case_dirs}
        if missing_cases:
            raise FileNotFoundError(f"Cases not found in {data_dir}: {sorted(missing_cases)}.")
        case_dirs = [p for p in case_dirs if p.name in args.cases]
    if not args.convert_only:
        missing_models = [str(p) for p in GROWTH_MODEL_PATHS.values() if not p.is_file()]
        if missing_models:
            raise FileNotFoundError(f"Growth model docker images not found: {missing_models}.")
    logger.info(f"Processing {len(case_dirs)} case(s) from {data_dir}: {[p.name for p in case_dirs]}.")

    # A failing case is logged and skipped so that the remaining cases still run.
    failures: Dict[str, str] = {}
    for case_dir in case_dirs:
        try:
            failed_models = process_case(
                case_dir=case_dir,
                outdir=base_outdir / case_dir.name,
                growth_model_paths=GROWTH_MODEL_PATHS,
                cuda_device=args.cuda_device,
                convert_only=args.convert_only,
                override=args.override,
            )
            if failed_models:
                failures[case_dir.name] = f"growth models failed: {failed_models}"
        except Exception as e:
            logger.exception(f"{case_dir.name}: processing failed.")
            failures[case_dir.name] = f"{type(e).__name__}: {e}"

    if failures:
        logger.error(f"Finished with failures: {failures}.")
        sys.exit(1)
    logger.info(f"Finished processing {[p.name for p in case_dirs]}, output in {base_outdir}.")
