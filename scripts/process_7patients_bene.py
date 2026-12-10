"""
Processes the seven cases in /mnt/Drive4/lucas/bene_7 (one zip archive per case holding the
already converted niftis sub-<case>_{t1,t1c,t2,flair,adc}.nii.gz of one pre-operative exam,
no DICOMs and no dcm2niix sidecars) into <outdir>/<case>/ in the predict_gbm exam layout:

    0) extract <data_dir>/<case>.zip into <data_dir>/<case>/ (skipped if the directory exists)
    1) import the niftis; the ADC map is zero-referenced or rescaled (see import_adc)
                                                         -> nifti_conversion/
    2) SRI24 atlas co-registration, skull stripping and normalization (the ADC map is
       co-registered and skull stripped, but not normalized) -> skull_stripped/
    3) tumor segmentation, BraTS pre-treatment branch    -> tumor_segmentation/
    4) tissue segmentation by atlas registration with the tumor core masked out of the
       registration metric                               -> tissue_segmentation/
    5) growth predictions with the unet and gliodil dockers -> growth_models/<id>/
    6) predictions warped back to the grid of the raw t1c -> patient_space/t1c/

Steps 2 to 6 are the ones of process_2patients_philipp.py. The ADC maps of the Philips cases
cannot be brought to physical units from the niftis alone, they are stored zero-referenced in
arbitrary units unless a dcm2niix sidecar is placed next to the source nifti (import_adc);
the unit of every imported ADC map is recorded in nifti_conversion/adc.json. -import_only
stops after the import so that it can be checked before the remaining steps run.

Steps whose output already exists are skipped unless -override is given. Must be run in an
environment where the predict_gbm package imports (e.g. the brainles env).
"""

import os
import sys
import json
import shutil
import zipfile
import argparse
from pathlib import Path
from typing import Dict, List

import ants
import numpy as np
import nibabel as nib
from loguru import logger

from predict_gbm.preprocessing import (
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

DEFAULT_DATA_DIR = "/mnt/Drive4/lucas/bene_7"
DEFAULT_OUTDIR = "/mnt/Drive4/lucas/bene_7/processed"
# Name of the nifti of a modality, in the archive <case>.zip and in the directory <case>/.
INPUT_FILE_NAME = "sub-{case}_{modality}.nii.gz"

REQUIRED_MODALITIES = ("t1", "t1c", "t2", "flair")
# Co-registered and skull stripped without intensity normalization, not passed to the models.
OPTIONAL_QUANTITATIVE_MODALITIES = ("adc",)
ATLAS = "sri24"

# ADC import (see import_adc). The sidecar next to the imported map records the unit under
# ADC_SIDECAR_UNIT_KEY and how it was obtained under ADC_SIDECAR_METHOD_KEY.
ADC_MODALITY = "adc"
ADC_SIDECAR_UNIT_KEY = "RescaledADCUnit"
ADC_SIDECAR_METHOD_KEY = "ADCImportMethod"
ADC_PHYSICAL_UNIT = "1e-6 mm^2/s"
ADC_ARBITRARY_UNIT = "arbitrary (stored value - zero point, RescaleSlope unknown)"
# Unit of the Philips display values PV * RescaleSlope + RescaleIntercept and the factor from
# it to ADC_PHYSICAL_UNIT. The dcm2niix sidecar does not hold the DICOM RescaleType, so this
# unit (the one of the Philips cases of process_2patients_philipp.py) is assumed.
ADC_PHILIPS_DISPLAY_UNIT = "10^-3 mm^2/s"
ADC_PHILIPS_DISPLAY_TO_PHYSICAL_FACTOR = 1000.0
# Sidecar keys of dcm2niix needed for the exact rescaling of a Philips map.
ADC_PHILIPS_SIDECAR_KEYS = (
    "PhilipsRescaleSlope",
    "PhilipsRescaleIntercept",
    "PhilipsScaleSlope",
)
# Relative tolerance for comparing the header scaling of a nifti with the (rounded) values of
# its dcm2niix sidecar.
ADC_SIDECAR_RTOL = 1e-3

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
# Absolute tolerance for comparing nifti affines.
AFFINE_ATOL = 1e-3


def input_file(case_dir: Path, modality: str) -> Path:
    """Returns the path of the source nifti of a modality in a case directory."""
    return case_dir / INPUT_FILE_NAME.format(case=case_dir.name, modality=modality)


def sidecar_of(nifti_file: Path) -> Path:
    """Returns the path of the json sidecar belonging to a .nii.gz file."""
    return nifti_file.with_name(nifti_file.name[: -len(".nii.gz")] + ".json")


def extract_archives(data_dir: Path) -> None:
    """
    Extracts every case archive <data_dir>/<case>.zip into <data_dir>/<case>/. Only the
    members named like INPUT_FILE_NAME are extracted, other members are logged and ignored;
    archives without such a member (e.g. the bundle bene_7.zip of the case archives) and
    archives whose directory already exists are skipped.
    """
    known_modalities = REQUIRED_MODALITIES + OPTIONAL_QUANTITATIVE_MODALITIES
    for archive in sorted(data_dir.glob("*.zip")):
        case = archive.stem
        case_dir = data_dir / case
        expected = {
            INPUT_FILE_NAME.format(case=case, modality=modality)
            for modality in known_modalities
        }
        with zipfile.ZipFile(archive) as zf:
            members = [name for name in zf.namelist() if not name.endswith("/")]
            wanted = [name for name in members if name in expected]
            if not wanted:
                logger.info(f"{archive.name}: no {INPUT_FILE_NAME} member, not a case archive.")
                continue
            if case_dir.is_dir():
                logger.info(f"{archive.name}: {case_dir} exists, skipping extraction.")
                continue
            ignored = sorted(set(members) - set(wanted))
            if ignored:
                logger.warning(f"{archive.name}: ignoring unexpected members {ignored}.")
            # Extracted into a temporary directory first so that an interrupted extraction
            # does not leave an incomplete case directory behind.
            tmp_dir = data_dir / f".{case}.extracting"
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            tmp_dir.mkdir()
            for name in wanted:
                zf.extract(name, tmp_dir)
            os.replace(tmp_dir, case_dir)
        logger.info(f"{archive.name}: extracted {sorted(wanted)} to {case_dir}.")


def find_modalities(case_dir: Path) -> List[str]:
    """
    Returns the modalities whose source nifti exists in a case directory. Raises if a
    required modality is missing or a nifti is not a 3D volume.
    """
    missing = [m for m in REQUIRED_MODALITIES if not input_file(case_dir, m).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{case_dir.name}: missing {[input_file(case_dir, m).name for m in missing]}."
        )
    modalities = list(REQUIRED_MODALITIES) + [
        m for m in OPTIONAL_QUANTITATIVE_MODALITIES if input_file(case_dir, m).is_file()
    ]
    for modality in modalities:
        img = nib.load(str(input_file(case_dir, modality)))
        if len(img.shape) != 3:
            raise ValueError(
                f"{case_dir.name}: {input_file(case_dir, modality).name} has shape "
                f"{img.shape}, expected a 3D volume."
            )
        zooms = tuple(round(float(z), 3) for z in img.header.get_zooms())
        logger.info(
            f"{case_dir.name}: {modality} shape {img.shape}, spacing {zooms}, "
            f"orientation {''.join(nib.aff2axcodes(img.affine))}."
        )
    return modalities


def adc_import_method(src_file: Path) -> str:
    """
    Returns how import_adc brings an ADC map to its stored unit: "philips_sidecar" if a
    dcm2niix sidecar with the Philips scaling values lies next to it, "as_delivered" if the
    nifti header holds no scaling, "zero_referenced" otherwise.
    """
    sidecar_file = sidecar_of(src_file)
    if sidecar_file.is_file():
        with sidecar_file.open("r", encoding="utf-8") as f:
            sidecar = json.load(f)
        if all(key in sidecar for key in ADC_PHILIPS_SIDECAR_KEYS):
            return "philips_sidecar"
    dataobj = nib.load(str(src_file)).dataobj
    if dataobj.slope == 1 and dataobj.inter == 0:
        return "as_delivered"
    return "zero_referenced"


def import_adc(case_name: str, src_file: Path, outfile: Path) -> None:
    """
    Writes the ADC map src_file to outfile as float32 without header scaling, together with
    a json sidecar that records the unit (ADC_SIDECAR_UNIT_KEY) and the import method.

    The Philips maps were converted with dcm2niix, which keeps the stored pixel values PV on
    disk and puts the "precise" float scaling FP = (PV * RS + RI) / (RS * SS) (RescaleSlope
    RS, RescaleIntercept RI, Philips ScaleSlope SS) into the nifti header. FP is not in
    physical units and its factor differs between exams. The physical ADC is the display
    value PV * RS + RI = RS * (PV - PV0) with the zero point PV0 = -RI / RS. The header
    (slope 1 / SS, intercept RI / (RS * SS)) gives PV0 = -intercept / slope, but not RS.
    Depending on what is available the map is imported as (adc_import_method):

    zero_referenced (header scaling, no sidecar): PV - PV0, which is proportional to the ADC
        with the unknown factor RS, i.e. in arbitrary units that differ between exams
        (ADC_ARBITRARY_UNIT). The voxels within one stored step of PV0 are set to 0: the
        scanners that do not mask the background store it at the PV next to an ADC of 0.

    philips_sidecar (dcm2niix sidecar sub-<case>_adc.json with ADC_PHILIPS_SIDECAR_KEYS next
        to src_file): the display value PV * RS + RI with RS and RI of the sidecar, taken to
        be in ADC_PHILIPS_DISPLAY_UNIT and stored in ADC_PHYSICAL_UNIT. The sidecar values
        are rounded to six digits, which costs up to about 0.1e-6 mm^2/s compared to the
        DICOM tags. The sidecar must reproduce the header scaling of src_file.

    as_delivered (no header scaling, e.g. the Siemens case SD): the values are kept. They
        are taken to be in ADC_PHYSICAL_UNIT, the unit Siemens stores its integer ADC maps
        in; this is not verifiable from the nifti and noted in the sidecar.

    In all cases the voxels with PV = 0 are set to 0. Where the scanner masks the background
    it stores it as PV = 0; where it does not, PV = 0 only marks the few noise voxels clipped
    at the lowest storable ADC (same convention as process_2patients_philipp.py).
    """
    method = adc_import_method(src_file)
    img = nib.load(str(src_file))
    stored = np.asarray(img.dataobj.get_unscaled())
    slope, inter = float(img.dataobj.slope), float(img.dataobj.inter)
    if not np.issubdtype(stored.dtype, np.integer):
        raise ValueError(
            f"{case_name}: {src_file} holds {stored.dtype} data, expected the stored integer "
            "pixel values."
        )
    zero_stored = stored == 0
    record = {
        ADC_SIDECAR_METHOD_KEY: method,
        "ADCSourceFile": str(src_file),
        "ADCSourceScaleSlope": slope,
        "ADCSourceScaleIntercept": inter,
    }

    if method == "zero_referenced":
        zero_point = -inter / slope
        if not stored.min() - 1 < zero_point < stored.max():
            raise ValueError(
                f"{case_name}: zero point {zero_point:.4g} of {src_file} is outside the "
                f"stored range {stored.min()} to {stored.max()}."
            )
        adc = (stored.astype(np.float64) - zero_point).astype(np.float32)
        at_zero_point = np.abs(stored - zero_point) < 1
        adc[at_zero_point] = 0
        record[ADC_SIDECAR_UNIT_KEY] = ADC_ARBITRARY_UNIT
        record["ADCZeroPointStoredValue"] = zero_point
        detail = (
            f"zero point at stored value {zero_point:.4g}, {at_zero_point.mean():.2%} of the "
            "voxels within one step of it set to 0"
        )
    elif method == "philips_sidecar":
        with sidecar_of(src_file).open("r", encoding="utf-8") as f:
            sidecar = json.load(f)
        rescale_slope, rescale_intercept, scale_slope = (
            float(sidecar[key]) for key in ADC_PHILIPS_SIDECAR_KEYS
        )
        expected_slope = 1 / scale_slope
        expected_inter = rescale_intercept / (rescale_slope * scale_slope)
        if not np.isclose(slope, expected_slope, rtol=ADC_SIDECAR_RTOL) or not np.isclose(
            inter, expected_inter, rtol=ADC_SIDECAR_RTOL, atol=ADC_SIDECAR_RTOL * abs(slope)
        ):
            raise ValueError(
                f"{case_name}: header scaling of {src_file} (slope {slope:.6g}, intercept "
                f"{inter:.6g}) does not match its sidecar (slope {expected_slope:.6g}, "
                f"intercept {expected_inter:.6g}), the sidecar belongs to another image or "
                "the on-disk values are not the DICOM pixel values."
            )
        display = stored.astype(np.float64) * rescale_slope + rescale_intercept
        adc = (display * ADC_PHILIPS_DISPLAY_TO_PHYSICAL_FACTOR).astype(np.float32)
        record[ADC_SIDECAR_UNIT_KEY] = ADC_PHYSICAL_UNIT
        record["ADCUnitNote"] = (
            f"PV * PhilipsRescaleSlope + PhilipsRescaleIntercept of the dcm2niix sidecar, "
            f"assumed to be in {ADC_PHILIPS_DISPLAY_UNIT}"
        )
        detail = f"RescaleSlope {rescale_slope:.6g}, RescaleIntercept {rescale_intercept:.6g}"
    else:
        adc = stored.astype(np.float32)
        record[ADC_SIDECAR_UNIT_KEY] = ADC_PHYSICAL_UNIT
        record["ADCUnitNote"] = (
            "values as delivered (no header scaling), unit assumed, not verified from DICOM"
        )
        detail = "values as delivered"
    adc[zero_stored] = 0

    outfile.parent.mkdir(parents=True, exist_ok=True)
    header = img.header.copy()
    header.set_data_dtype(np.float32)
    header.set_slope_inter(None, None)
    tmp_file = outfile.with_name(outfile.name + ".tmp.nii.gz")
    nib.save(nib.Nifti1Image(adc, img.affine, header), str(tmp_file))
    os.replace(tmp_file, outfile)
    out_sidecar_file = sidecar_of(outfile)
    tmp_sidecar_file = out_sidecar_file.with_name(out_sidecar_file.name + ".tmp")
    with tmp_sidecar_file.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent="\t")
    os.replace(tmp_sidecar_file, out_sidecar_file)
    logger.info(
        f"{case_name}: imported {src_file.name} as {outfile.name} in "
        f"'{record[ADC_SIDECAR_UNIT_KEY]}' ({method}: {detail}; range {float(adc.min()):.1f} "
        f"to {float(adc.max()):.1f}; {int(zero_stored.sum())} voxels ({zero_stored.mean():.2%}) "
        "with stored value 0 set to 0)."
    )


def import_niftis(case_dir: Path, modalities: List[str], outdir: Path, override: bool) -> None:
    """
    Copies the source nifti of every modality to <outdir>/nifti_conversion/<modality>.nii.gz;
    the ADC map is imported with import_adc instead. An ADC map that was imported with
    another method than the one available now (a sidecar was added later) is not redone,
    since the outputs derived from it would no longer match; this is logged as a warning.
    """
    case_name = case_dir.name
    for modality in modalities:
        src_file = input_file(case_dir, modality)
        outfile = MODALITY_CONVERTED_SCHEMA.format(base_dir=outdir, modality=modality)
        is_adc = modality == ADC_MODALITY
        done = outfile.exists() and (not is_adc or sidecar_of(outfile).exists())
        if done and not override:
            logger.info(f"{case_name}: {outfile.name} exists, skipping import.")
            if is_adc:
                with sidecar_of(outfile).open("r", encoding="utf-8") as f:
                    imported_method = json.load(f).get(ADC_SIDECAR_METHOD_KEY)
                method = adc_import_method(src_file)
                if imported_method != method:
                    logger.warning(
                        f"{case_name}: {outfile} was imported with method "
                        f"'{imported_method}', but '{method}' is available now. Rerun the "
                        "case with -override to use it."
                    )
            continue
        if is_adc:
            import_adc(case_name, src_file, outfile)
        else:
            outfile.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, outfile)
            logger.info(f"{case_name}: copied {src_file.name} to {outfile}.")


def preprocess(case_name: str, modalities: List[str], outdir: Path, override: bool) -> None:
    """SRI24 co-registration, skull stripping and normalization of the imported modalities."""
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
    import_only: bool,
    override: bool,
) -> List[str]:
    """Runs all steps for one case. Returns the ids of the growth models that failed."""
    case_name = case_dir.name
    logger.info(f"Processing {case_dir}, output in {outdir}.")

    # 1) nifti import
    modalities = find_modalities(case_dir)
    import_niftis(case_dir, modalities, outdir, override)
    if import_only:
        logger.info(f"{case_name}: -import_only given, stopping after the import.")
        return []

    # 2) atlas co-registration, skull stripping, normalization
    preprocess(case_name, modalities, outdir, override)
    # 3) tumor segmentation
    segment_tumor(case_name, outdir, cuda_device, override)
    # 4) tissue segmentation
    segment_tissue(case_name, outdir, override)
    # 5) growth model predictions
    failed_models = predict_growth(case_name, outdir, growth_model_paths, cuda_device, override)
    # 6) predictions back to patient space
    transform_predictions_to_patient_space(
        case_name, outdir, list(growth_model_paths), override
    )
    return failed_models


if __name__ == "__main__":
    # Examples:
    # python scripts/process_7patients_bene.py -import_only
    # nohup python -u scripts/process_7patients_bene.py -cuda_device 6 > tmp_process_7patients_bene.out 2>&1 &
    # python scripts/process_7patients_bene.py -cuda_device 0 -cases EK GA -models unet
    parser = argparse.ArgumentParser()
    parser.add_argument("-cuda_device", type=str, default="6", help="GPU id to run on.")
    parser.add_argument(
        "-data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Directory with one archive <case>.zip (or extracted directory <case>/) per case.",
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
        "-models",
        type=str,
        nargs="*",
        default=None,
        choices=sorted(GROWTH_MODEL_PATHS),
        help="Optional subset of the growth models to run. Defaults to all.",
    )
    parser.add_argument(
        "-import_only",
        action="store_true",
        help="Stop after the nifti import, so that it can be checked before the remaining steps are run.",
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
    growth_model_paths = {
        model_id: path
        for model_id, path in GROWTH_MODEL_PATHS.items()
        if args.models is None or model_id in args.models
    }

    # 0) archive extraction; a directory is a case if it holds the t1c of that name.
    extract_archives(data_dir)
    case_dirs = sorted(
        p for p in data_dir.iterdir() if p.is_dir() and input_file(p, "t1c").is_file()
    )
    if args.cases is not None:
        missing_cases = set(args.cases) - {p.name for p in case_dirs}
        if missing_cases:
            raise FileNotFoundError(f"Cases not found in {data_dir}: {sorted(missing_cases)}.")
        case_dirs = [p for p in case_dirs if p.name in args.cases]
    if not args.import_only:
        missing_models = [str(p) for p in growth_model_paths.values() if not p.is_file()]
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
                growth_model_paths=growth_model_paths,
                cuda_device=args.cuda_device,
                import_only=args.import_only,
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
