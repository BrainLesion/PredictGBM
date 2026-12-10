"""
Brings the resectability map (atlas space: MNI152 T1 template resampled onto the SRI24 grid)
onto every pre-operative exam of the residual glioma dataset (<data_dir>/<patient>/preop/,
skull-stripped images in SRI24 space) and saves it to

    <data_dir>/<patient>/preop/resectability_map_affine.nii.gz
    <data_dir>/<patient>/preop/resectability_map_syn.nii.gz

Per exam the atlas T1 (ATLAS_FILE) is registered to the exam in two ANTs calls:

1. antsRegistrationSyN[a] (rigid, then affine), without a mask. The map resampled with this
   affine is resectability_map_affine.nii.gz.
2. antsRegistrationSyN[so,2] (SyN only), initialised with the affine of step 1 and with the
   inverse of preop/tumor.nii.gz as registration mask, so that the tumor is ignored by the
   registration metric (as in residual_prediction_tissueseg.py). The map resampled with the
   affine and the warp is resectability_map_syn.nii.gz.

The map is resampled with linear interpolation and is 0 outside the atlas field of view. It is
not masked with the brain mask of the exam.

The registration target of an exam is the same as in residual_prediction_tissueseg.py: its
first available image in INPUT_MODALITY_PRIORITY (t1c, else t1, else flair, else t2).

Each exam is processed in <tmp_dir>/<patient>/ and only the two maps are moved into preop/,
the transforms are deleted. Exams whose two maps exist are skipped unless -override is given;
an exam whose SyN step failed keeps its affine map and is processed again by a rerun. The
registration runs on the CPU, -workers exams in parallel with -threads threads each. Must be
run in an environment where the predict_gbm package imports (e.g. the brainles env).
"""

import os
import sys
import time
import shutil
import argparse
import multiprocessing
from pathlib import Path
from typing import Dict, List
from concurrent.futures import ProcessPoolExecutor, as_completed

import ants
import numpy as np
import nibabel as nib
from loguru import logger

from predict_gbm.preprocessing.tissue_segmentation import generate_registration_mask
from predict_gbm.utils.constants import REGISTRATION_MASK_SCHEMA

# Same exams, registration targets and tumor mask handling as the tissue segmentation script.
from residual_prediction_tissueseg import (
    DEFAULT_DATA_DIR,
    EXAM_FOLDER,
    INPUT_MODALITY_PRIORITY,
    TUMOR_FILE_NAME,
    prepare_tumor_mask,
    select_input_modality,
)

RESECTABILITY_DIR = Path("/mnt/Drive4/lucas/residual_tumor_prediction/resectability_map")
# Moving image of the registration and the map that is resampled, both on the same grid.
ATLAS_FILE = RESECTABILITY_DIR / "mni152_t1_in_sri24.nii.gz"
MAP_FILE = RESECTABILITY_DIR / "resectability_score_filled_sri24.nii.gz"

OUTPUT_FILE_NAME = "resectability_map_{stage}.nii.gz"
STAGES = ("affine", "syn")
AFFINE_TRANSFORM = "antsRegistrationSyN[a]"
SYN_TRANSFORM = "antsRegistrationSyN[so,2]"
INTERPOLATOR = "linear"

STATUS_DONE = "done"
STATUS_FAILED = "failed"


def output_files(exam_dir: Path) -> List[Path]:
    return [exam_dir / OUTPUT_FILE_NAME.format(stage=stage) for stage in STAGES]


def check_atlas_grid() -> None:
    """Raises if the atlas T1 and the resectability map are not on the same voxel grid."""
    atlas_nifti = nib.load(str(ATLAS_FILE))
    map_nifti = nib.load(str(MAP_FILE))
    same_grid = atlas_nifti.shape == map_nifti.shape and np.allclose(
        atlas_nifti.affine, map_nifti.affine, atol=1e-3
    )
    if not same_grid:
        raise ValueError(f"{MAP_FILE} is not on the grid of {ATLAS_FILE}.")


def save_warped_map(
    fixed: ants.ANTsImage,
    resectability_map: ants.ANTsImage,
    transforms: List[str],
    work_dir: Path,
    target_file: Path,
) -> None:
    """
    Resamples the resectability map onto the exam with the given transforms and moves it to
    target_file via a partial name in the exam folder, so that a map that exists under its
    final name is always complete.
    """
    warped_map = ants.apply_transforms(
        fixed=fixed,
        moving=resectability_map,
        transformlist=transforms,
        interpolator=INTERPOLATOR,
    )
    work_file = work_dir / target_file.name
    ants.image_write(warped_map, str(work_file))
    partial_file = target_file.with_name(target_file.name + ".partial")
    shutil.move(str(work_file), str(partial_file))
    partial_file.replace(target_file)


def process_exam(exam_dir: Path, modality: str, tmp_dir: Path) -> Dict[str, str]:
    """
    Registers the atlas to one exam and moves the two resampled resectability maps into the
    exam folder. Never raises, the outcome is returned as a dict.
    """
    patient_id = exam_dir.parent.name
    result = {
        "patient_id": patient_id,
        "input_modality": modality,
        "status": STATUS_FAILED,
        "runtime_s": "",
        "error": "",
    }
    work_dir = tmp_dir / patient_id
    affine_file, syn_file = output_files(exam_dir)
    start_time = time.time()
    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)

        input_file = exam_dir / f"{modality}.nii.gz"
        fixed = ants.image_read(str(input_file))
        atlas = ants.image_read(str(ATLAS_FILE))
        resectability_map = ants.image_read(str(MAP_FILE))

        # 1. Rigid + affine, without a mask.
        affine_reg = ants.registration(
            fixed=fixed,
            moving=atlas,
            type_of_transform=AFFINE_TRANSFORM,
            outprefix=str(work_dir / "affine_"),
        )
        affine_transforms = affine_reg["fwdtransforms"]
        if len(affine_transforms) != 1 or not affine_transforms[0].endswith(".mat"):
            raise RuntimeError(f"Unexpected affine transforms: {affine_transforms}")
        save_warped_map(
            fixed=fixed,
            resectability_map=resectability_map,
            transforms=affine_transforms,
            work_dir=work_dir,
            target_file=affine_file,
        )

        # 2. SyN only, starting from the affine, with the tumor masked out of the metric.
        # tumor.nii.gz is binary, so the registration mask is its inverse.
        tumor_file = prepare_tumor_mask(
            tumor_file=exam_dir / TUMOR_FILE_NAME, input_file=input_file, work_dir=work_dir
        )
        registration_mask_file = REGISTRATION_MASK_SCHEMA.format(base_dir=work_dir)
        generate_registration_mask(
            tumor_seg_file=tumor_file, outfile=registration_mask_file
        )
        syn_reg = ants.registration(
            fixed=fixed,
            moving=atlas,
            type_of_transform=SYN_TRANSFORM,
            initial_transform=affine_transforms[0],
            mask=ants.image_read(str(registration_mask_file)),
            outprefix=str(work_dir / "syn_"),
        )
        # ANTs writes the initial affine next to the warp: [warp, affine], applied affine first.
        syn_transforms = syn_reg["fwdtransforms"]
        if (
            len(syn_transforms) != 2
            or not syn_transforms[0].endswith("Warp.nii.gz")
            or not syn_transforms[1].endswith(".mat")
        ):
            raise RuntimeError(f"Unexpected SyN transforms: {syn_transforms}")
        save_warped_map(
            fixed=fixed,
            resectability_map=resectability_map,
            transforms=syn_transforms,
            work_dir=work_dir,
            target_file=syn_file,
        )

        result["status"] = STATUS_DONE
    except Exception as e:
        logger.exception(f"Resectability map registration failed for {patient_id}.")
        result["error"] = " ".join(f"{type(e).__name__}: {e}".split())
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    result["runtime_s"] = f"{time.time() - start_time:.0f}"
    return result


if __name__ == "__main__":
    # Example:
    # nohup python -u scripts/process_resectability_map.py > tmp_process_resectability_map.out 2>&1 &
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Dataset directory with one folder per patient.",
    )
    parser.add_argument(
        "-patients",
        type=str,
        nargs="+",
        default=None,
        help="Patient folders to process. Default: all patients with a preop folder.",
    )
    parser.add_argument(
        "-tmp_dir",
        type=str,
        default=None,
        help="Working directory for intermediate files, one subfolder per exam that is "
        "deleted when the exam is finished. Default: <data_dir>/../<dataset name>_resectability_tmp.",
    )
    parser.add_argument("-workers", type=int, default=8, help="Exams processed in parallel.")
    parser.add_argument(
        "-threads", type=int, default=8, help="ANTs threads per exam."
    )
    parser.add_argument(
        "-override",
        action="store_true",
        help="Recompute exams whose two resectability maps exist.",
    )
    args = parser.parse_args()

    # Read by ITK in the worker processes, which are spawned (not forked) below so that
    # they import ants with this value in place.
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)

    check_atlas_grid()

    data_dir = Path(args.data_dir).resolve()
    tmp_dir = (
        Path(args.tmp_dir).resolve()
        if args.tmp_dir is not None
        else data_dir.parent / f"{data_dir.name}_resectability_tmp"
    )

    if args.patients is not None:
        patient_ids = args.patients
        missing = [p for p in patient_ids if not (data_dir / p / EXAM_FOLDER).is_dir()]
        if missing:
            sys.exit(f"No {EXAM_FOLDER} folder in {data_dir} for: {', '.join(missing)}")
    else:
        patient_ids = sorted(
            p.name for p in data_dir.iterdir() if (p / EXAM_FOLDER).is_dir()
        )

    # Decide per exam: skip (done), cannot be processed (no input), or process.
    jobs: Dict[str, str] = {}
    n_existing = 0
    failed: List[str] = []
    for patient_id in patient_ids:
        exam_dir = data_dir / patient_id / EXAM_FOLDER
        if not args.override and all(f.exists() for f in output_files(exam_dir)):
            n_existing += 1
            continue
        modality = select_input_modality(exam_dir)
        problem = None
        if modality is None:
            problem = f"none of {', '.join(INPUT_MODALITY_PRIORITY)} in {exam_dir}"
        elif not (exam_dir / TUMOR_FILE_NAME).exists():
            problem = f"no {TUMOR_FILE_NAME} in {exam_dir}"
        if problem is not None:
            logger.error(f"{patient_id}: {problem}, not processed.")
            failed.append(patient_id)
            continue
        jobs[patient_id] = modality

    modality_counts = {
        modality: sum(m == modality for m in jobs.values())
        for modality in INPUT_MODALITY_PRIORITY
    }
    logger.info(
        f"{len(patient_ids)} exams in {data_dir}: {n_existing} already done, "
        f"{len(jobs)} to process (input modality: {modality_counts}), "
        f"{len(failed)} cannot be processed."
    )
    logger.info(
        f"{args.workers} workers with {args.threads} threads each, working directory {tmp_dir}."
    )

    n_done, n_finished = 0, 0
    if jobs:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = {
                pool.submit(
                    process_exam,
                    exam_dir=data_dir / patient_id / EXAM_FOLDER,
                    modality=modality,
                    tmp_dir=tmp_dir,
                ): patient_id
                for patient_id, modality in jobs.items()
            }
            for future in as_completed(futures):
                patient_id = futures[future]
                try:
                    result = future.result()
                except Exception as e:  # the worker process died
                    result = {
                        "input_modality": jobs[patient_id],
                        "status": STATUS_FAILED,
                        "runtime_s": "",
                        "error": " ".join(f"{type(e).__name__}: {e}".split()),
                    }

                n_finished += 1
                if result["status"] == STATUS_DONE:
                    n_done += 1
                else:
                    failed.append(patient_id)
                logger.info(
                    f"[{n_finished}/{len(jobs)}] {patient_id} "
                    f"({result['input_modality']}): {result['status']} "
                    f"{result['runtime_s']} s {result['error']}"
                )

        # Only removed if empty, i.e. no exam folder was left behind.
        try:
            tmp_dir.rmdir()
        except OSError:
            logger.warning(f"Working directory {tmp_dir} is not empty, not removed.")

    logger.info(
        f"Finished: {n_done} processed, {n_existing} skipped (already done), "
        f"{len(failed)} failed."
    )
    if failed:
        logger.error(f"Failed: {', '.join(sorted(failed))}")
        sys.exit(1)
