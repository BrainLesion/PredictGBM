"""
Recomputes the longitudinal registration (post-operative exams to the pre-operative exam) of
the SAILOR patients in -data_dir (default: the six patients of SAILOR_6_final) in stages,
through a reference exam. It works on the existing outputs of process_sailor.py (skull
stripped modalities, tissue probability maps, tumor segmentations) and never writes
session_labels.tsv, which is only read to find the exams:

    pre-op exam     label "preop"                                    (ses-01)
    post-op exam    label "postop", right after surgery              (ses-02)
    reference exam  the first exam after the post-op exam            (ses-03)
    other exams     label "follow-up"                                (ses-04, ...)

Stage 0  Deletes the results of the old registration to the pre-op exam of every post-op,
         reference and follow-up exam: longitudinal/longitudinal_trafo.{nii.gz,mat},
         recurrence_preop.nii.gz and *_warped_longitudinal.nii.gz, and the register_recurrence
         entry of predict_gbm_config.json. Results of this script are not deleted.
Stage 1  Affine registration (ANTs "Affine" on t1c, no masks) of the post-op exam and of
         every follow-up exam to the reference exam.
         -> <exam>/ses_03_space/affine_trafo.mat, <name>_affine.nii.gz
Stage 2  Deformable registration of the affinely registered exam to the reference exam, once
         per algorithm of -algorithms:
         dirac  as the dirac branch of register_recurrence (ANTs affine on t1c, then the
                four-modality DIRAC), on the affinely registered t1, t1c, t2 and flair.
         syn    the ants.registration call of the syn branch of register_recurrence
                (antsRegistrationSyN[s,2] on t1c) with a MeanSquares term on the cavity masks
                (label 4) of both exams and with masks that exclude, in each exam, the
                enhancing tumor (label 3) dilated by ENHANCING_DILATION_VOXELS voxels but keep
                the cavity. The cavity term is dropped if either cavity is empty or if the
                cavity of the exam has less than MIN_CAVITY_FRACTION of the reference cavity.
         -> <exam>/ses_03_space/trafo_{dirac,syn}.nii.gz (exam -> reference, the affine of
            stage 1 included), <name>_{dirac,syn}.nii.gz
Stage 3  Registration of the reference exam to the pre-op exam, once per algorithm (dirac as
         above; syn without the cavity term and with masks that exclude the labels
         PREOP_EXCLUDED_LABELS of each exam), and transformation of every exam to pre-op space
         through the reference exam with the transforms of the same algorithm.
         -> <exam>/longitudinal/longitudinal_trafo_{dirac,syn}.nii.gz (exam -> pre-op, one
            dense field), recurrence_preop_{dirac,syn}.nii.gz,
            <name>_warped_longitudinal_{dirac,syn}.nii.gz
Stage 4  Affine registration (as stage 1: ANTs "Affine" on t1c, no masks) of the reference
         exam to the pre-op exam, and transformation of every exam to pre-op space with it,
         once per variant of -variants. The variant names the exam-to-reference transform
         that the affine continues (for the reference exam itself the variants are equal):
         dirac_affine  dirac of stage 2, then the affine
         syn_affine    syn of stage 2, then the affine
         affine        affine of stage 1, then the affine
         -> <reference exam>/longitudinal/longitudinal_trafo_affine.mat (reference -> pre-op),
            <exam>/longitudinal/longitudinal_trafo_<variant>.nii.gz (exam -> pre-op, one
            dense field), recurrence_preop_<variant>.nii.gz,
            <name>_warped_longitudinal_<variant>.nii.gz

<name> is t1, t1c, t2, flair, gm_pbmap, wm_pbmap, csf_pbmap, tumor_seg (in ses_03_space; in
pre-op space the segmentation is recurrence_preop_*) and dose where the exam has a dose map.
Every output is resampled once from the exam's atlas-space file with the composed transform
(images linearly, the segmentation with nearest neighbour interpolation); only the
registrations of stage 2 run on the resampled images of stage 1. "ses_03_space" is derived
from the name of the reference exam.

Before the stages the label conversions of SEGMENTATION_RELABELS are applied to
tumor_segmentation/tumor_seg.nii.gz (the replaced file is kept once as
tumor_seg_before_relabel.nii.gz, the derived masks are rewritten).

Steps whose outputs exist are skipped unless -override is given; after recomputing a stage,
rerun the later stages with -override. DIRAC runs on the GPU in the main process, the SyN
registrations and the transformations of stage 4 on the CPU in -workers processes with
-threads threads each.
"""

import os
import csv
import sys
import json
import shutil
import argparse
import tempfile
import multiprocessing
import ants
import nibabel as nib
import numpy as np
from pathlib import Path
from functools import partial
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed
from loguru import logger
from scipy.ndimage import binary_dilation
from predict_gbm.preprocessing.dirac import run_dirac_registration
from predict_gbm.preprocessing.norm_ss_coregistration import (
    ANTS_REGISTRATION_TRANSFORMS,
    DIRAC_PRE_TRANSFORM_TYPE,
    check_affine_plausibility,
    read_ants_affine_pre_to_post_mm,
)
from predict_gbm.preprocessing.tumor_segmentation import split_segmentation
from predict_gbm.utils.constants import (
    CONFIG_SCHEMA,
    CONFIG_STEP_REGISTER_RECURRENCE,
    LONGITUDINAL_AFFINE_SCHEMA,
    LONGITUDINAL_DIR,
    LONGITUDINAL_DISP_SCHEMA,
    MODALITY_STRIPPED_SCHEMA,
    OUTPUT_BASE_SCHEMA,
    RECURRENCE_LABELS,
    RECURRENCE_SCHEMA,
    TISSUE_PBMAP_SCHEMA,
    TUMOR_SEGMENTATION_FOLDER,
    TUMORSEG_SCHEMA,
)
from predict_gbm.utils.utils import update_config

DEFAULT_DATA_DIR = "/mnt/Drive4/lucas/SAILOR/SAILOR_6_final"
# Only read, to find the pre-op, post-op and follow-up exams.
SESSION_LABELS_FILENAME = "session_labels.tsv"
LABEL_PREOP = "preop"
LABEL_POSTOP = "postop"
LABEL_FOLLOWUP = "follow-up"

STAGES = (0, 1, 2, 3, 4)
ALGORITHMS = ("dirac", "syn")
# Stage 4: pre-op variants that end with the affine of the reference exam to pre-op, name ->
# the exam-to-reference transform before it ("affine": stage 1, "dirac" / "syn": stage 2).
AFFINE_PREOP_VARIANTS = {"dirac_affine": "dirac", "syn_affine": "syn", "affine": "affine"}
# Modalities of both exams that drive the four-modality DIRAC registration.
DIRAC_MODALITIES = ("t1", "t1c", "t2", "flair")
LONGITUDINAL_TISSUES = ("gm", "wm", "csf")
DOSE_MODALITY = "dose"
SEG_NAME = "tumor_seg"

AFFINE_TRANSFORM_TYPE = "Affine"
SYN_TRANSFORM_TYPE = ANTS_REGISTRATION_TRANSFORMS["syn"]
# Stage 2 SyN: label term on the cavity masks, (metric, weight, sampling) of multivariate_extras.
CAVITY_METRIC = ("MeanSquares", 1.0, 0)
CAVITY_LABEL = RECURRENCE_LABELS["cavity"]
ENHANCING_LABEL = RECURRENCE_LABELS["enhancing"]
ENHANCING_DILATION_VOXELS = 2
MIN_CAVITY_FRACTION = 0.3
# Stage 3 SyN: labels of each exam's tumor segmentation excluded from the metric.
PREOP_EXCLUDED_LABELS = (
    RECURRENCE_LABELS["necrotic"],
    RECURRENCE_LABELS["enhancing"],
    RECURRENCE_LABELS["cavity"],
)

# Label conversions {old: new} of tumor_seg.nii.gz per exam ("<patient>/<exam>"), applied
# before the stages. sub-24/ses-15: the cavity is labelled necrosis.
SEGMENTATION_RELABELS: Dict[str, Dict[int, int]] = {"sub-24/ses-15": {1: 4}}
RELABEL_BACKUP_SCHEMA = (
    OUTPUT_BASE_SCHEMA / TUMOR_SEGMENTATION_FOLDER / "tumor_seg_before_relabel.nii.gz"
)

# Outputs in the space of the reference exam, <exam>/<space_dir>/ (space_dir: "ses_03_space").
SPACE_AFFINE_SCHEMA = OUTPUT_BASE_SCHEMA / "{space_dir}" / "affine_trafo.mat"
SPACE_TRAFO_SCHEMA = OUTPUT_BASE_SCHEMA / "{space_dir}" / "trafo_{algorithm}.nii.gz"
SPACE_IMAGE_SCHEMA = OUTPUT_BASE_SCHEMA / "{space_dir}" / "{name}_{suffix}.nii.gz"
AFFINE_SUFFIX = "affine"
# Outputs in pre-op space, next to the names of process_sailor.py with the algorithm as suffix.
PREOP_TRAFO_SCHEMA = (
    OUTPUT_BASE_SCHEMA / LONGITUDINAL_DIR / "longitudinal_trafo_{algorithm}.nii.gz"
)
PREOP_IMAGE_SCHEMA = (
    OUTPUT_BASE_SCHEMA / LONGITUDINAL_DIR / "{name}_warped_longitudinal_{algorithm}.nii.gz"
)
PREOP_SEG_SCHEMA = OUTPUT_BASE_SCHEMA / LONGITUDINAL_DIR / "recurrence_preop_{algorithm}.nii.gz"
# Stage 4: ANTs affine of the reference exam to pre-op, in the reference exam only.
PREOP_AFFINE_SCHEMA = OUTPUT_BASE_SCHEMA / LONGITUDINAL_DIR / "longitudinal_trafo_affine.mat"
OLD_WARPED_PATTERN = "*_warped_longitudinal.nii.gz"

CONFIG_STEP_RELABEL = "process_sailor_corrected_relabel"
CONFIG_STEP_AFFINE = "process_sailor_corrected_reference_affine"
CONFIG_STEP_REFERENCE = "process_sailor_corrected_reference_{algorithm}"
CONFIG_STEP_PREOP = "process_sailor_corrected_preop_{algorithm}"


@dataclass
class Patient:
    """The exams of one patient, as directories."""

    patient_id: str
    preop_dir: Path
    reference_dir: Path
    # Post-op exam and follow-up exams other than the reference, i.e. the exams of stage 1 and 2.
    moving_dirs: List[Path]

    @property
    def space_dir(self) -> str:
        return f"{self.reference_dir.name.replace('-', '_')}_space"


@dataclass
class Job:
    """A registration (function, in a worker process for syn) and what follows it in the main
    process (finish, called with the dict the registration returns). function is None if the
    transform exists already and only the outputs are missing."""

    label: str
    algorithm: str
    function: Optional[Callable[..., dict]]
    finish: Callable[[dict], None]
    kwargs: Dict[str, object] = field(default_factory=dict)


def load_patient(patient_dir: Path, labels: Dict[str, str]) -> Optional[Patient]:
    """
    Resolves the exams of a patient from its processed exam directories and the session labels
    ({exam: label}). Returns None (with a warning) if the patient has no pre-op, post-op or
    reference exam.
    """
    exams = sorted(
        d.name
        for d in patient_dir.iterdir()
        if MODALITY_STRIPPED_SCHEMA.format(base_dir=d, modality="t1c").exists()
    )
    preop = [e for e in exams if labels.get(e) == LABEL_PREOP]
    postop = [e for e in exams if labels.get(e) == LABEL_POSTOP]
    if not preop or not postop:
        logger.warning(f"{patient_dir.name}: no processed pre-op or post-op exam, skipping patient.")
        return None
    followups = [e for e in exams if labels.get(e) == LABEL_FOLLOWUP and e > postop[0]]
    if not followups:
        logger.warning(f"{patient_dir.name}: no exam after the post-op exam, skipping patient.")
        return None
    reference = followups[0]
    return Patient(
        patient_id=patient_dir.name,
        preop_dir=patient_dir / preop[0],
        reference_dir=patient_dir / reference,
        moving_dirs=[patient_dir / e for e in [postop[0]] + followups[1:]],
    )


def read_session_labels(session_labels_file: Path) -> Dict[str, Dict[str, str]]:
    """{patient: {exam: label}} of the session labels table."""
    labels: Dict[str, Dict[str, str]] = {}
    with open(session_labels_file, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            labels.setdefault(row["subject"], {})[row["session"]] = row["label"]
    return labels


def exam_id(exam_dir: Path) -> str:
    return f"{exam_dir.parent.name}/{exam_dir.name}"


def source_images(exam_dir: Path) -> Dict[str, Path]:
    """Atlas-space images of an exam that are co-transformed, name -> file: t1, t1c, t2, flair,
    the tissue probability maps and the dose map if the exam has one."""
    sources = {
        modality: MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality=modality)
        for modality in DIRAC_MODALITIES
    }
    for tissue in LONGITUDINAL_TISSUES:
        sources[f"{tissue}_pbmap"] = TISSUE_PBMAP_SCHEMA.format(base_dir=exam_dir, tissue=tissue)
    dose_file = MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality=DOSE_MODALITY)
    if dose_file.exists():
        sources[DOSE_MODALITY] = dose_file
    return sources


def space_outputs(exam_dir: Path, space_dir: str, suffix: str) -> Dict[str, Path]:
    """Files of an exam in the space of the reference exam, name -> file (tumor_seg included)."""
    return {
        name: SPACE_IMAGE_SCHEMA.format(
            base_dir=exam_dir, space_dir=space_dir, name=name, suffix=suffix
        )
        for name in list(source_images(exam_dir)) + [SEG_NAME]
    }


def preop_outputs(exam_dir: Path, algorithm: str) -> Dict[str, Path]:
    """Files of an exam in pre-op space, name -> file (tumor_seg: recurrence_preop_*)."""
    outputs = {
        name: PREOP_IMAGE_SCHEMA.format(base_dir=exam_dir, name=name, algorithm=algorithm)
        for name in source_images(exam_dir)
    }
    outputs[SEG_NAME] = PREOP_SEG_SCHEMA.format(base_dir=exam_dir, algorithm=algorithm)
    return outputs


def move_into_place(src_file: Path, out_file: Path) -> None:
    """Moves a finished file to out_file via a partial name next to it, so that a file under
    its final name is always complete."""
    out_file.parent.mkdir(parents=True, exist_ok=True)
    partial_file = out_file.with_name(out_file.name + ".partial")
    shutil.move(str(src_file), str(partial_file))
    partial_file.replace(out_file)


def warp_exam(
    exam_dir: Path, fixed_file: Path, transforms: List[Path], outputs: Dict[str, Path]
) -> None:
    """
    Resamples the atlas-space images and the tumor segmentation of an exam onto the grid of
    fixed_file with the given transforms (in the order of ants.apply_transforms) and writes
    them to outputs (name -> file). Images linearly, the segmentation with nearest neighbour
    interpolation, as register_recurrence.
    """
    fixed = ants.image_read(str(fixed_file))
    transformlist = [str(t) for t in transforms]
    # Explicit: for [affine, field] ants.apply_transforms would invert the affine by default.
    whichtoinvert = [False] * len(transformlist)
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        for name, source_file in source_images(exam_dir).items():
            warped = ants.apply_transforms(
                fixed=fixed,
                moving=ants.image_read(str(source_file)),
                transformlist=transformlist,
                whichtoinvert=whichtoinvert,
                interpolator="linear",
                defaultvalue=0,
            )
            tmp_file = Path(tmpdir) / outputs[name].name
            ants.image_write(warped, str(tmp_file))
            move_into_place(tmp_file, outputs[name])
        warped = ants.apply_transforms(
            fixed=fixed.clone("unsigned int"),
            moving=ants.image_read(str(TUMORSEG_SCHEMA.format(base_dir=exam_dir))),
            transformlist=transformlist,
            whichtoinvert=whichtoinvert,
            interpolator="nearestNeighbor",
        )
        tmp_file = Path(tmpdir) / outputs[SEG_NAME].name
        ants.image_write(warped, str(tmp_file))
        move_into_place(tmp_file, outputs[SEG_NAME])


def compose_transforms(
    fixed_file: Path, moving_file: Path, transforms: List[Path], out_file: Path
) -> None:
    """Composes transforms (in the order of ants.apply_transforms) into one dense displacement
    field on the grid of fixed_file, as register_recurrence stores the syn transform."""
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        composed_file = ants.apply_transforms(
            fixed=ants.image_read(str(fixed_file)),
            moving=ants.image_read(str(moving_file)),
            transformlist=[str(t) for t in transforms],
            # Explicit: for [affine, field] ants.apply_transforms would invert the affine.
            whichtoinvert=[False] * len(transforms),
            compose=f"{tmpdir}/composed_",
        )
        move_into_place(Path(composed_file), out_file)


def label_mask(seg_file: Path, labels: List[int]) -> np.ndarray:
    """Boolean mask of the given labels of a segmentation, in the array layout of ants."""
    seg = np.rint(ants.image_read(str(seg_file)).numpy()).astype(np.int32)
    return np.isin(seg, labels)


def dirac_field(
    fixed_files: Dict[str, Path], moving_files: Dict[str, Path], field_file: Path
) -> None:
    """
    Registers the moving exam to the fixed exam as the dirac branch of register_recurrence:
    ANTs affine on t1c without masks, then the four-modality DIRAC started from it. Writes the
    dense displacement field that resamples the moving exam onto the fixed grid.
    """
    fixed_t1c = ants.image_read(str(fixed_files["t1c"]))
    moving_t1c = ants.image_read(str(moving_files["t1c"]))
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        reg = ants.registration(
            fixed=fixed_t1c,
            moving=moving_t1c,
            type_of_transform=DIRAC_PRE_TRANSFORM_TYPE,
            outprefix=f"{tmpdir}/affine_",
        )
        affine_fixed_to_moving_mm, centre = read_ants_affine_pre_to_post_mm(
            reg["fwdtransforms"][0]
        )
    check_affine_plausibility(affine_fixed_to_moving_mm, centre)
    disp_fixed_to_moving_mm = run_dirac_registration(
        pre_files=fixed_files,
        post_files=moving_files,
        affine_pre_to_post_mm=affine_fixed_to_moving_mm,
    )
    disp_img = ants.from_numpy(
        disp_fixed_to_moving_mm,
        origin=fixed_t1c.origin,
        spacing=fixed_t1c.spacing,
        direction=fixed_t1c.direction,
        has_components=True,
    )
    ants.image_write(disp_img, str(field_file))


def modality_files(exam_dir: Path) -> Dict[str, Path]:
    return {
        modality: MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality=modality)
        for modality in DIRAC_MODALITIES
    }


def register_reference_dirac(exam_dir: Path, reference_dir: Path, space_dir: str) -> dict:
    """
    Stage 2, dirac: registers the affinely registered exam to the reference exam and stores
    the exam-to-reference transform (DIRAC field composed with the affine of stage 1).
    """
    moving_files = {
        modality: SPACE_IMAGE_SCHEMA.format(
            base_dir=exam_dir, space_dir=space_dir, name=modality, suffix=AFFINE_SUFFIX
        )
        for modality in DIRAC_MODALITIES
    }
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        field_file = Path(tmpdir) / "dirac_field.nii.gz"
        dirac_field(modality_files(reference_dir), moving_files, field_file)
        compose_transforms(
            fixed_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=reference_dir, modality="t1c"),
            moving_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality="t1c"),
            transforms=[
                field_file,
                SPACE_AFFINE_SCHEMA.format(base_dir=exam_dir, space_dir=space_dir),
            ],
            out_file=SPACE_TRAFO_SCHEMA.format(
                base_dir=exam_dir, space_dir=space_dir, algorithm="dirac"
            ),
        )
    return {
        "registration_algorithm": "dirac",
        "dirac_model": "four_modalities",
        "dirac_affine_preregistration": DIRAC_PRE_TRANSFORM_TYPE,
    }


def register_reference_syn(exam_dir: Path, reference_dir: Path, space_dir: str) -> dict:
    """
    Stage 2, syn: registers the affinely registered exam to the reference exam with the
    cavity label term and the enhancing-tumor exclusion masks (see the module docstring) and
    stores the exam-to-reference transform (SyN transforms composed with the affine of stage 1).
    """
    reference_t1c_file = MODALITY_STRIPPED_SCHEMA.format(base_dir=reference_dir, modality="t1c")
    fixed = ants.image_read(str(reference_t1c_file))
    moving = ants.image_read(
        str(
            SPACE_IMAGE_SCHEMA.format(
                base_dir=exam_dir, space_dir=space_dir, name="t1c", suffix=AFFINE_SUFFIX
            )
        )
    )
    seg_files = {
        "fixed": TUMORSEG_SCHEMA.format(base_dir=reference_dir),
        "moving": SPACE_IMAGE_SCHEMA.format(
            base_dir=exam_dir, space_dir=space_dir, name=SEG_NAME, suffix=AFFINE_SUFFIX
        ),
    }
    cavities, masks = {}, {}
    for role, seg_file in seg_files.items():
        cavity = label_mask(seg_file, [CAVITY_LABEL])
        enhancing = binary_dilation(
            label_mask(seg_file, [ENHANCING_LABEL]), iterations=ENHANCING_DILATION_VOXELS
        )
        cavities[role] = fixed.new_image_like(cavity.astype(np.float32))
        masks[role] = fixed.new_image_like((~enhancing | cavity).astype(np.float32))

    # The volume criterion compares the cavities as segmented, i.e. before the affine.
    reference_voxels = int(label_mask(seg_files["fixed"], [CAVITY_LABEL]).sum())
    exam_voxels = int(
        label_mask(TUMORSEG_SCHEMA.format(base_dir=exam_dir), [CAVITY_LABEL]).sum()
    )
    cavity_term = (
        reference_voxels > 0
        and exam_voxels > 0
        and float(cavities["moving"].sum()) > 0
        and exam_voxels >= MIN_CAVITY_FRACTION * reference_voxels
    )
    reg_kwargs = {}
    if cavity_term:
        metric, weight, sampling = CAVITY_METRIC
        reg_kwargs["multivariate_extras"] = [
            (metric, cavities["fixed"], cavities["moving"], weight, sampling)
        ]
    else:
        logger.warning(
            f"{exam_id(exam_dir)}: cavity of {exam_voxels} voxels vs {reference_voxels} in the "
            f"reference exam (minimum fraction {MIN_CAVITY_FRACTION}), SyN without the cavity term."
        )

    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        reg = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform=SYN_TRANSFORM_TYPE,
            outprefix=f"{tmpdir}/ants_",
            mask=masks["fixed"],
            moving_mask=masks["moving"],
            **reg_kwargs,
        )
        compose_transforms(
            fixed_file=reference_t1c_file,
            moving_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality="t1c"),
            transforms=[Path(t) for t in reg["fwdtransforms"]]
            + [SPACE_AFFINE_SCHEMA.format(base_dir=exam_dir, space_dir=space_dir)],
            out_file=SPACE_TRAFO_SCHEMA.format(
                base_dir=exam_dir, space_dir=space_dir, algorithm="syn"
            ),
        )
    return {
        "registration_algorithm": "syn",
        "type_of_transform": SYN_TRANSFORM_TYPE,
        "cavity_term": list(CAVITY_METRIC) if cavity_term else None,
        "cavity_voxels": exam_voxels,
        "reference_cavity_voxels": reference_voxels,
        "masks": f"label {ENHANCING_LABEL} dilated by {ENHANCING_DILATION_VOXELS} voxels "
        f"excluded, label {CAVITY_LABEL} kept (both exams)",
    }


def register_preop_dirac(reference_dir: Path, preop_dir: Path) -> dict:
    """Stage 3, dirac: registers the reference exam to the pre-op exam and stores the field."""
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        field_file = Path(tmpdir) / "dirac_field.nii.gz"
        dirac_field(modality_files(preop_dir), modality_files(reference_dir), field_file)
        move_into_place(
            field_file, PREOP_TRAFO_SCHEMA.format(base_dir=reference_dir, algorithm="dirac")
        )
    return {
        "registration_algorithm": "dirac",
        "dirac_model": "four_modalities",
        "dirac_affine_preregistration": DIRAC_PRE_TRANSFORM_TYPE,
    }


def register_preop_syn(reference_dir: Path, preop_dir: Path) -> dict:
    """
    Stage 3, syn: registers the reference exam to the pre-op exam with masks that exclude
    PREOP_EXCLUDED_LABELS of each exam's tumor segmentation, and stores the composed field.
    """
    preop_t1c_file = MODALITY_STRIPPED_SCHEMA.format(base_dir=preop_dir, modality="t1c")
    reference_t1c_file = MODALITY_STRIPPED_SCHEMA.format(base_dir=reference_dir, modality="t1c")
    fixed = ants.image_read(str(preop_t1c_file))
    moving = ants.image_read(str(reference_t1c_file))
    masks = {
        role: image.new_image_like(
            (~label_mask(TUMORSEG_SCHEMA.format(base_dir=exam_dir), list(PREOP_EXCLUDED_LABELS)))
            .astype(np.float32)
        )
        for role, image, exam_dir in (("fixed", fixed, preop_dir), ("moving", moving, reference_dir))
    }
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        reg = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform=SYN_TRANSFORM_TYPE,
            outprefix=f"{tmpdir}/ants_",
            mask=masks["fixed"],
            moving_mask=masks["moving"],
        )
        compose_transforms(
            fixed_file=preop_t1c_file,
            moving_file=reference_t1c_file,
            transforms=[Path(t) for t in reg["fwdtransforms"]],
            out_file=PREOP_TRAFO_SCHEMA.format(base_dir=reference_dir, algorithm="syn"),
        )
    return {
        "registration_algorithm": "syn",
        "type_of_transform": SYN_TRANSFORM_TYPE,
        "masks": f"labels {list(PREOP_EXCLUDED_LABELS)} excluded (both exams)",
    }


REFERENCE_REGISTRATIONS = {"dirac": register_reference_dirac, "syn": register_reference_syn}
PREOP_REGISTRATIONS = {"dirac": register_preop_dirac, "syn": register_preop_syn}


def register_affine(exam_dir: Path, reference_dir: Path, space_dir: str) -> None:
    """Stage 1: affine registration of an exam to the reference exam on t1c, without masks,
    and transformation of the exam's images and segmentation with it."""
    reference_t1c_file = MODALITY_STRIPPED_SCHEMA.format(base_dir=reference_dir, modality="t1c")
    affine_file = SPACE_AFFINE_SCHEMA.format(base_dir=exam_dir, space_dir=space_dir)
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        reg = ants.registration(
            fixed=ants.image_read(str(reference_t1c_file)),
            moving=ants.image_read(
                str(MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality="t1c"))
            ),
            type_of_transform=AFFINE_TRANSFORM_TYPE,
            outprefix=f"{tmpdir}/affine_",
        )
        check_affine_plausibility(*read_ants_affine_pre_to_post_mm(reg["fwdtransforms"][0]))
        move_into_place(Path(reg["fwdtransforms"][0]), affine_file)
    warp_exam(
        exam_dir=exam_dir,
        fixed_file=reference_t1c_file,
        transforms=[affine_file],
        outputs=space_outputs(exam_dir, space_dir, AFFINE_SUFFIX),
    )
    update_config(
        exam_dir,
        CONFIG_STEP_AFFINE,
        {
            "reference_exam": reference_dir.name,
            "type_of_transform": AFFINE_TRANSFORM_TYPE,
            "registered_on": "t1c",
        },
    )


def finish_reference(
    info: dict, exam_dir: Path, reference_dir: Path, space_dir: str, algorithm: str
) -> None:
    """Stage 2 after the registration: transforms the exam to the reference exam."""
    warp_exam(
        exam_dir=exam_dir,
        fixed_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=reference_dir, modality="t1c"),
        transforms=[
            SPACE_TRAFO_SCHEMA.format(base_dir=exam_dir, space_dir=space_dir, algorithm=algorithm)
        ],
        outputs=space_outputs(exam_dir, space_dir, algorithm),
    )
    if info:
        update_config(
            exam_dir,
            CONFIG_STEP_REFERENCE.format(algorithm=algorithm),
            {"reference_exam": reference_dir.name, **info},
        )


def finish_preop(
    info: dict, exam_dir: Path, preop_dir: Path, algorithm: str, via: Optional[str] = None
) -> None:
    """Stage 3 after the registration or composition: transforms the exam to pre-op space with
    its stored exam-to-pre-op field."""
    warp_exam(
        exam_dir=exam_dir,
        fixed_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=preop_dir, modality="t1c"),
        transforms=[PREOP_TRAFO_SCHEMA.format(base_dir=exam_dir, algorithm=algorithm)],
        outputs=preop_outputs(exam_dir, algorithm),
    )
    if info:
        update_config(
            exam_dir,
            CONFIG_STEP_PREOP.format(algorithm=algorithm),
            {"preop_exam": preop_dir.name, **({"via_reference_exam": via} if via else {}), **info},
        )


def compose_to_preop(
    exam_dir: Path, reference_dir: Path, preop_dir: Path, space_dir: str, algorithm: str
) -> None:
    """Stage 3 for an exam other than the reference: composes its exam-to-reference transform
    with the reference-to-pre-op field of the same algorithm into its exam-to-pre-op field."""
    compose_transforms(
        fixed_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=preop_dir, modality="t1c"),
        moving_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality="t1c"),
        transforms=[
            PREOP_TRAFO_SCHEMA.format(base_dir=reference_dir, algorithm=algorithm),
            SPACE_TRAFO_SCHEMA.format(base_dir=exam_dir, space_dir=space_dir, algorithm=algorithm),
        ],
        out_file=PREOP_TRAFO_SCHEMA.format(base_dir=exam_dir, algorithm=algorithm),
    )


def register_preop_affine(reference_dir: Path, preop_dir: Path) -> None:
    """Stage 4: affine registration of the reference exam to the pre-op exam on t1c, without
    masks (the call of stage 1). Stores the ANTs affine in the reference exam."""
    with tempfile.TemporaryDirectory(prefix="process_sailor_corrected_") as tmpdir:
        reg = ants.registration(
            fixed=ants.image_read(
                str(MODALITY_STRIPPED_SCHEMA.format(base_dir=preop_dir, modality="t1c"))
            ),
            moving=ants.image_read(
                str(MODALITY_STRIPPED_SCHEMA.format(base_dir=reference_dir, modality="t1c"))
            ),
            type_of_transform=AFFINE_TRANSFORM_TYPE,
            outprefix=f"{tmpdir}/affine_",
        )
        check_affine_plausibility(*read_ants_affine_pre_to_post_mm(reg["fwdtransforms"][0]))
        move_into_place(
            Path(reg["fwdtransforms"][0]), PREOP_AFFINE_SCHEMA.format(base_dir=reference_dir)
        )


def reference_transform_file(exam_dir: Path, space_dir: str, reference_transform: str) -> Path:
    """Exam-to-reference transform of an exam: the affine of stage 1 ("affine") or the
    transform of an algorithm of stage 2."""
    if reference_transform == "affine":
        return SPACE_AFFINE_SCHEMA.format(base_dir=exam_dir, space_dir=space_dir)
    return SPACE_TRAFO_SCHEMA.format(
        base_dir=exam_dir, space_dir=space_dir, algorithm=reference_transform
    )


def affine_preop_exam(
    exam_dir: Path,
    reference_dir: Path,
    preop_dir: Path,
    space_dir: str,
    variants: List[str],
    override: bool,
) -> List[str]:
    """
    Stage 4 for one exam (in a worker process): per variant, composes the exam-to-reference
    transform of the variant with the affine of the reference exam to pre-op into the
    exam-to-pre-op field (the affine alone for the reference exam) and transforms the exam
    with it. Returns the labels of the failed variants.
    """
    failed: List[str] = []
    is_reference = exam_dir == reference_dir
    for variant in variants:
        label = f"{exam_id(exam_dir)} {variant} to {preop_dir.name}"
        reference_transform = AFFINE_PREOP_VARIANTS[variant]
        try:
            trafo_file = PREOP_TRAFO_SCHEMA.format(base_dir=exam_dir, algorithm=variant)
            if override or not trafo_file.exists():
                transforms = [PREOP_AFFINE_SCHEMA.format(base_dir=reference_dir)]
                if not is_reference:
                    transforms.append(
                        reference_transform_file(exam_dir, space_dir, reference_transform)
                    )
                missing = [str(t) for t in transforms if not t.exists()]
                if missing:
                    raise FileNotFoundError(f"missing {', '.join(missing)}")
                compose_transforms(
                    fixed_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=preop_dir, modality="t1c"),
                    moving_file=MODALITY_STRIPPED_SCHEMA.format(base_dir=exam_dir, modality="t1c"),
                    transforms=transforms,
                    out_file=trafo_file,
                )
            info = {
                "preop_transform": AFFINE_TRANSFORM_TYPE,
                "preop_transform_registered_on": "t1c",
            }
            if not is_reference:
                info = {"reference_transform": reference_transform, **info, "composed": True}
            finish_preop(
                info=info,
                exam_dir=exam_dir,
                preop_dir=preop_dir,
                algorithm=variant,
                via=None if is_reference else reference_dir.name,
            )
            logger.info(f"{label}: done.")
        except Exception:
            logger.exception(f"{label}: failed.")
            failed.append(label)
    return failed


def old_registration_files(exam_dir: Path) -> List[Path]:
    """Results of the old registration to pre-op in <exam>/longitudinal (process_sailor.py)."""
    longitudinal_dir = RECURRENCE_SCHEMA.format(base_dir=exam_dir).parent
    files = [
        LONGITUDINAL_DISP_SCHEMA.format(base_dir=exam_dir),
        LONGITUDINAL_AFFINE_SCHEMA.format(base_dir=exam_dir),
        RECURRENCE_SCHEMA.format(base_dir=exam_dir),
    ]
    files += sorted(longitudinal_dir.glob(OLD_WARPED_PATTERN))
    return [f for f in files if f.exists()]


def delete_old_registration(exam_dir: Path, dry_run: bool) -> None:
    """Stage 0: deletes the results of the old registration to pre-op of an exam and its
    register_recurrence config entry."""
    files = old_registration_files(exam_dir)
    config_file = CONFIG_SCHEMA.format(base_dir=exam_dir)
    config = json.loads(config_file.read_text()) if config_file.exists() else {}
    has_entry = CONFIG_STEP_REGISTER_RECURRENCE in config
    if not files and not has_entry:
        logger.info(f"{exam_id(exam_dir)}: no old registration results.")
        return
    logger.info(
        f"{exam_id(exam_dir)}: {'would delete' if dry_run else 'deleting'} "
        f"{', '.join(f.name for f in files) or 'no files'}"
        f"{' and the register_recurrence config entry' if has_entry else ''}."
    )
    if dry_run:
        return
    for file in files:
        file.unlink()
    if has_entry:
        del config[CONFIG_STEP_REGISTER_RECURRENCE]
        tmp_file = config_file.with_name(config_file.name + ".tmp")
        tmp_file.write_text(json.dumps(config, indent=2))
        tmp_file.replace(config_file)
    longitudinal_dir = RECURRENCE_SCHEMA.format(base_dir=exam_dir).parent
    if longitudinal_dir.is_dir():
        remaining = sorted(f.name for f in longitudinal_dir.iterdir())
        if remaining:
            logger.info(f"{exam_id(exam_dir)}: kept in {LONGITUDINAL_DIR}/: {', '.join(remaining)}.")
        else:
            longitudinal_dir.rmdir()


def relabel_segmentation(exam_dir: Path, relabel: Dict[int, int], dry_run: bool) -> None:
    """Applies the label conversions {old: new} to the tumor segmentation of an exam (same
    header), keeps the replaced file once and rewrites the masks derived from it. Does
    nothing if the segmentation holds none of the labels to convert."""
    seg_file = TUMORSEG_SCHEMA.format(base_dir=exam_dir)
    seg = nib.load(str(seg_file))
    labels = np.asanyarray(seg.dataobj)
    counts = {old: int((labels == old).sum()) for old in relabel}
    if not any(counts.values()):
        logger.info(f"{exam_id(exam_dir)}: no label to convert ({relabel}), segmentation unchanged.")
        return
    logger.info(
        f"{exam_id(exam_dir)}: {'would convert' if dry_run else 'converting'} "
        + ", ".join(f"{counts[old]} voxels of label {old} to label {new}" for old, new in relabel.items())
        + f" in {seg_file.name}."
    )
    if dry_run:
        return
    relabelled = labels.copy()
    for old, new in relabel.items():
        relabelled[labels == old] = new
    backup_file = RELABEL_BACKUP_SCHEMA.format(base_dir=exam_dir)
    if not backup_file.exists():
        shutil.copyfile(seg_file, backup_file)
    tmp_file = seg_file.with_name("tmp_" + seg_file.name)
    nib.save(nib.Nifti1Image(relabelled, seg.affine, seg.header), str(tmp_file))
    tmp_file.replace(seg_file)
    split_segmentation(tumor_seg_file=seg_file, outdir=exam_dir)
    update_config(
        exam_dir,
        CONFIG_STEP_RELABEL,
        {
            "relabelled": {str(old): new for old, new in relabel.items()},
            "converted_voxels": {str(old): n for old, n in counts.items()},
            "backup": backup_file.name,
        },
    )


def run_jobs(jobs: List[Job], workers: int) -> List[str]:
    """
    Runs the jobs: the syn registrations in a pool of worker processes, meanwhile the dirac
    registrations one after the other in the main process (GPU). finish of a job runs in the
    main process once its registration succeeded. Returns the labels of the failed jobs.
    """
    failed: List[str] = []

    def finish(job: Job, info: dict) -> None:
        try:
            job.finish(info)
            logger.info(f"{job.label}: done.")
        except Exception:
            logger.exception(f"{job.label}: transforming the exam failed.")
            failed.append(job.label)

    pooled = [j for j in jobs if j.function is not None and j.algorithm == "syn"]
    pool = (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )
        if pooled
        else None
    )
    pooled_ids = {id(j) for j in pooled}
    try:
        futures = {pool.submit(j.function, **j.kwargs): j for j in pooled}
        for job in jobs:
            if id(job) in pooled_ids:
                continue
            if job.function is None:
                finish(job, {})
                continue
            logger.info(f"{job.label}: registering.")
            try:
                info = job.function(**job.kwargs)
            except Exception:
                logger.exception(f"{job.label}: registration failed.")
                failed.append(job.label)
                continue
            finish(job, info)
        for future in as_completed(futures):
            job = futures[future]
            try:
                info = future.result()
            except Exception:
                logger.exception(f"{job.label}: registration failed.")
                failed.append(job.label)
                continue
            finish(job, info)
    finally:
        if pool is not None:
            pool.shutdown()
    return failed


def all_exist(files) -> bool:
    return all(Path(f).exists() for f in files)


if __name__ == "__main__":
    # All stages for the six patients (stage 0 deletes the old registration results):
    # nohup python -u scripts/process_sailor_corrected.py -cuda_device 0 > tmp_process_sailor_corrected.out 2>&1 &
    # What the run would do, without writing anything:
    # python scripts/process_sailor_corrected.py -dry_run
    # Single stages, patients, exams or algorithms:
    # python -u scripts/process_sailor_corrected.py -stages 1 2 -patients sub-23 -sessions ses-04 -algorithms syn
    # Only the affine pre-op variants (CPU only), on top of the results of stages 1 and 2:
    # nohup python -u scripts/process_sailor_corrected.py -stages 4 > tmp_process_sailor_corrected_stage4.out 2>&1 &
    parser = argparse.ArgumentParser()
    parser.add_argument("-cuda_device", type=str, default="0", help="GPU id to run DIRAC on.")
    parser.add_argument(
        "-data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Directory with the processed patients (<patient>/<exam>/...), processed in place.",
    )
    parser.add_argument(
        "-session_labels_tsv",
        type=str,
        default=None,
        help=f"Session labels table, only read. Default: <data_dir>/{SESSION_LABELS_FILENAME}.",
    )
    parser.add_argument(
        "-stages",
        type=int,
        nargs="+",
        default=list(STAGES),
        choices=STAGES,
        help="Stages to run (0: delete the old results, 1: affine to the reference exam, "
        "2: dirac / syn to the reference exam, 3: reference exam to pre-op, 4: reference exam "
        "to pre-op affinely). Default: all.",
    )
    parser.add_argument(
        "-algorithms",
        type=str,
        nargs="+",
        default=list(ALGORITHMS),
        choices=ALGORITHMS,
        help="Algorithms of stage 2 and 3. Default: both.",
    )
    parser.add_argument(
        "-variants",
        type=str,
        nargs="+",
        default=list(AFFINE_PREOP_VARIANTS),
        choices=list(AFFINE_PREOP_VARIANTS),
        help="Variants of stage 4, named <transform to the reference exam>_affine (affine: "
        "affine to the reference exam, then affine to pre-op). Default: all.",
    )
    parser.add_argument(
        "-patients",
        type=str,
        nargs="+",
        default=None,
        help="Patient ids to process (e.g. sub-23). All patients of -data_dir if omitted.",
    )
    parser.add_argument(
        "-sessions",
        type=str,
        nargs="+",
        default=None,
        help="Exams (e.g. ses-04) to restrict the stages to. The registration of the reference "
        "exam to pre-op is computed whenever an exam needs it. All exams if omitted.",
    )
    parser.add_argument(
        "-workers",
        type=int,
        default=3,
        help="SyN registrations (stage 2, 3) or exams (stage 4) processed in parallel (CPU).",
    )
    parser.add_argument("-threads", type=int, default=8, help="ANTs threads per process.")
    parser.add_argument(
        "-override",
        action="store_true",
        help="Recompute the selected stages even if their outputs exist.",
    )
    parser.add_argument(
        "-dry_run",
        action="store_true",
        help="Only log what would be deleted, converted and computed.",
    )
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device
    # Read by ITK on first use in this process and in the (spawned) worker processes.
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)

    data_dir = Path(args.data_dir).resolve()
    session_labels_file = (
        Path(args.session_labels_tsv)
        if args.session_labels_tsv is not None
        else data_dir / SESSION_LABELS_FILENAME
    )
    session_labels = read_session_labels(session_labels_file)
    stages = sorted(set(args.stages))
    algorithms = [a for a in ALGORITHMS if a in args.algorithms]
    variants = [v for v in AFFINE_PREOP_VARIANTS if v in args.variants]

    patient_ids = sorted(
        d.name for d in data_dir.iterdir() if d.is_dir() and d.name in session_labels
    )
    if args.patients is not None:
        missing = [p for p in args.patients if p not in patient_ids]
        if missing:
            sys.exit(f"Not in {data_dir} or not in {session_labels_file}: {', '.join(missing)}")
        patient_ids = [p for p in patient_ids if p in args.patients]
    patients = [
        patient
        for patient in (load_patient(data_dir / p, session_labels[p]) for p in patient_ids)
        if patient is not None
    ]

    def selected(exam_dir: Path) -> bool:
        return args.sessions is None or exam_dir.name in args.sessions

    for patient in patients:
        logger.info(
            f"{patient.patient_id}: pre-op {patient.preop_dir.name}, reference "
            f"{patient.reference_dir.name} ({patient.space_dir}), exams registered to it: "
            f"{', '.join(d.name for d in patient.moving_dirs)}."
        )
    logger.info(
        f"Stages {stages}, algorithms {algorithms}, variants {variants}, {args.workers} workers "
        f"with {args.threads} threads each{', dry run' if args.dry_run else ''}."
    )

    failed: List[str] = []

    # Label conversions of the tumor segmentations.
    for patient in patients:
        for exam_dir in [patient.preop_dir, patient.reference_dir] + patient.moving_dirs:
            relabel = SEGMENTATION_RELABELS.get(exam_id(exam_dir))
            if relabel is not None:
                relabel_segmentation(exam_dir, relabel, args.dry_run)

    if 0 in stages:
        logger.info("Stage 0: deleting the old registration results.")
        for patient in patients:
            for exam_dir in [patient.reference_dir] + patient.moving_dirs:
                if selected(exam_dir):
                    delete_old_registration(exam_dir, args.dry_run)

    if 1 in stages:
        logger.info("Stage 1: affine registration to the reference exam.")
        for patient in patients:
            for exam_dir in patient.moving_dirs:
                if not selected(exam_dir):
                    continue
                outputs = [
                    SPACE_AFFINE_SCHEMA.format(base_dir=exam_dir, space_dir=patient.space_dir)
                ] + list(space_outputs(exam_dir, patient.space_dir, AFFINE_SUFFIX).values())
                if all_exist(outputs) and not args.override:
                    logger.info(f"{exam_id(exam_dir)}: affine registration already done, skipping.")
                    continue
                logger.info(
                    f"{exam_id(exam_dir)}: affine registration to {patient.reference_dir.name}"
                    f"{' (dry run)' if args.dry_run else ''}."
                )
                if args.dry_run:
                    continue
                try:
                    register_affine(exam_dir, patient.reference_dir, patient.space_dir)
                except Exception:
                    logger.exception(f"{exam_id(exam_dir)}: affine registration failed.")
                    failed.append(f"{exam_id(exam_dir)} affine")

    if 2 in stages:
        logger.info("Stage 2: deformable registration to the reference exam.")
        jobs: List[Job] = []
        for patient in patients:
            for exam_dir in patient.moving_dirs:
                if not selected(exam_dir):
                    continue
                affine_outputs = [
                    SPACE_AFFINE_SCHEMA.format(base_dir=exam_dir, space_dir=patient.space_dir)
                ] + list(space_outputs(exam_dir, patient.space_dir, AFFINE_SUFFIX).values())
                if not all_exist(affine_outputs) and not (args.dry_run and 1 in stages):
                    logger.error(f"{exam_id(exam_dir)}: no stage 1 results, skipping stage 2.")
                    failed.append(f"{exam_id(exam_dir)} stage 2")
                    continue
                for algorithm in algorithms:
                    trafo_file = SPACE_TRAFO_SCHEMA.format(
                        base_dir=exam_dir, space_dir=patient.space_dir, algorithm=algorithm
                    )
                    outputs = space_outputs(exam_dir, patient.space_dir, algorithm).values()
                    registered = trafo_file.exists() and not args.override
                    if registered and all_exist(outputs):
                        logger.info(f"{exam_id(exam_dir)} {algorithm}: already done, skipping.")
                        continue
                    kwargs = {
                        "exam_dir": exam_dir,
                        "reference_dir": patient.reference_dir,
                        "space_dir": patient.space_dir,
                    }
                    jobs.append(
                        Job(
                            label=f"{exam_id(exam_dir)} {algorithm} to {patient.reference_dir.name}",
                            algorithm=algorithm,
                            function=None if registered else REFERENCE_REGISTRATIONS[algorithm],
                            finish=partial(finish_reference, algorithm=algorithm, **kwargs),
                            kwargs=kwargs,
                        )
                    )
        logger.info(f"Stage 2: {len(jobs)} registrations{' (dry run)' if args.dry_run else ''}.")
        if args.dry_run:
            for job in jobs:
                logger.info(f"{job.label}: would be computed.")
        else:
            failed += run_jobs(jobs, args.workers)

    if 3 in stages:
        logger.info("Stage 3: registration of the reference exam to pre-op.")
        jobs = []
        for patient in patients:
            for algorithm in algorithms:
                trafo_file = PREOP_TRAFO_SCHEMA.format(
                    base_dir=patient.reference_dir, algorithm=algorithm
                )
                outputs = preop_outputs(patient.reference_dir, algorithm).values()
                # Recomputed with -override unless -sessions excludes the reference exam.
                registered = trafo_file.exists() and not (
                    args.override and selected(patient.reference_dir)
                )
                if registered and (all_exist(outputs) or not selected(patient.reference_dir)):
                    logger.info(
                        f"{exam_id(patient.reference_dir)} {algorithm}: already done, skipping."
                    )
                    continue
                kwargs = {"reference_dir": patient.reference_dir, "preop_dir": patient.preop_dir}
                jobs.append(
                    Job(
                        label=f"{exam_id(patient.reference_dir)} {algorithm} to "
                        f"{patient.preop_dir.name}",
                        algorithm=algorithm,
                        function=None if registered else PREOP_REGISTRATIONS[algorithm],
                        finish=partial(
                            finish_preop,
                            exam_dir=patient.reference_dir,
                            preop_dir=patient.preop_dir,
                            algorithm=algorithm,
                        ),
                        kwargs=kwargs,
                    )
                )
        logger.info(f"Stage 3: {len(jobs)} registrations{' (dry run)' if args.dry_run else ''}.")
        if args.dry_run:
            for job in jobs:
                logger.info(f"{job.label}: would be computed.")
        else:
            failed += run_jobs(jobs, args.workers)

        logger.info("Stage 3: transforming the other exams to pre-op through the reference exam.")
        for patient in patients:
            for exam_dir in patient.moving_dirs:
                if not selected(exam_dir):
                    continue
                for algorithm in algorithms:
                    label = f"{exam_id(exam_dir)} {algorithm} to {patient.preop_dir.name}"
                    trafo_file = PREOP_TRAFO_SCHEMA.format(base_dir=exam_dir, algorithm=algorithm)
                    outputs = preop_outputs(exam_dir, algorithm).values()
                    composed = trafo_file.exists() and not args.override
                    if composed and all_exist(outputs):
                        logger.info(f"{label}: already done, skipping.")
                        continue
                    if args.dry_run:
                        logger.info(f"{label}: would be computed.")
                        continue
                    transforms = [
                        PREOP_TRAFO_SCHEMA.format(
                            base_dir=patient.reference_dir, algorithm=algorithm
                        ),
                        SPACE_TRAFO_SCHEMA.format(
                            base_dir=exam_dir, space_dir=patient.space_dir, algorithm=algorithm
                        ),
                    ]
                    if not all_exist(transforms):
                        logger.error(
                            f"{label}: missing {', '.join(str(t) for t in transforms if not t.exists())}, "
                            "skipping."
                        )
                        failed.append(label)
                        continue
                    try:
                        if not composed:
                            compose_to_preop(
                                exam_dir=exam_dir,
                                reference_dir=patient.reference_dir,
                                preop_dir=patient.preop_dir,
                                space_dir=patient.space_dir,
                                algorithm=algorithm,
                            )
                        finish_preop(
                            info={"registration_algorithm": algorithm, "composed": True},
                            exam_dir=exam_dir,
                            preop_dir=patient.preop_dir,
                            algorithm=algorithm,
                            via=patient.reference_dir.name,
                        )
                        logger.info(f"{label}: done.")
                    except Exception:
                        logger.exception(f"{label}: failed.")
                        failed.append(label)

    if 4 in stages:
        logger.info("Stage 4: affine registration of the reference exam to pre-op.")
        for patient in patients:
            label = f"{exam_id(patient.reference_dir)} affine to {patient.preop_dir.name}"
            affine_file = PREOP_AFFINE_SCHEMA.format(base_dir=patient.reference_dir)
            # Recomputed with -override unless -sessions excludes the reference exam.
            if affine_file.exists() and not (args.override and selected(patient.reference_dir)):
                logger.info(f"{label}: already done, skipping.")
                continue
            logger.info(f"{label}: {'would be computed' if args.dry_run else 'registering'}.")
            if args.dry_run:
                continue
            try:
                register_preop_affine(patient.reference_dir, patient.preop_dir)
            except Exception:
                logger.exception(f"{label}: registration failed.")
                failed.append(label)

        logger.info("Stage 4: transforming the exams to pre-op with the affine.")
        tasks: Dict[str, dict] = {}
        for patient in patients:
            for exam_dir in [patient.reference_dir] + patient.moving_dirs:
                if not selected(exam_dir):
                    continue
                todo = []
                for variant in variants:
                    trafo_file = PREOP_TRAFO_SCHEMA.format(base_dir=exam_dir, algorithm=variant)
                    outputs = preop_outputs(exam_dir, variant).values()
                    if trafo_file.exists() and all_exist(outputs) and not args.override:
                        logger.info(f"{exam_id(exam_dir)} {variant}: already done, skipping.")
                        continue
                    todo.append(variant)
                if todo:
                    tasks[f"{exam_id(exam_dir)} {', '.join(todo)} to {patient.preop_dir.name}"] = {
                        "exam_dir": exam_dir,
                        "reference_dir": patient.reference_dir,
                        "preop_dir": patient.preop_dir,
                        "space_dir": patient.space_dir,
                        "variants": todo,
                        "override": args.override,
                    }
        logger.info(
            f"Stage 4: {sum(len(t['variants']) for t in tasks.values())} transformations of "
            f"{len(tasks)} exams{' (dry run)' if args.dry_run else ''}."
        )
        if args.dry_run:
            for label in tasks:
                logger.info(f"{label}: would be computed.")
        elif tasks:
            with ProcessPoolExecutor(
                max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
            ) as pool:
                futures = {
                    pool.submit(affine_preop_exam, **kwargs): label
                    for label, kwargs in tasks.items()
                }
                for future in as_completed(futures):
                    try:
                        failed += future.result()
                    except Exception:
                        logger.exception(f"{futures[future]}: failed.")
                        failed.append(futures[future])

    if failed:
        logger.error(f"Finished with {len(failed)} failures: {', '.join(failed)}")
        sys.exit(1)
    logger.info("Finished.")
