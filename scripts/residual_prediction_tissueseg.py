"""
Generates the tissue segmentation of every pre-operative exam of the residual glioma dataset
(<data_dir>/<patient>/preop/, skull-stripped images in SRI24 space) and saves the tissue
probability maps to

    <data_dir>/<patient>/preop/{wm,gm,csf}_pbmap.nii.gz

The tissue segmentation is the one of stepwise_processing.py (run_tissue_seg, atlas
registration: the SRI24 T1 template is registered to the exam and the atlas tissue probability
maps are warped onto the exam), with the inverse of preop/tumor.nii.gz as registration mask,
so that the tumor is ignored by the registration metric.

The registration input of an exam is its first available image in INPUT_MODALITY_PRIORITY:
the t1c where there is one, else the native t1, else the flair, else the t2. The settings of
the registration are the same for every input modality.

Each exam is processed in <tmp_dir>/<patient>/ and only the three probability maps are moved
into preop/, the transforms and the predict_gbm config are deleted. One row per processed
exam (input modality, status, runtime, error) is kept in <data_dir>/tissueseg_manifest.csv.

Exams whose three probability maps exist are skipped unless -override is given. The
registration runs on the CPU, -workers exams in parallel with -threads threads each. Must be
run in an environment where the predict_gbm package imports (e.g. the brainles env).
"""

import os
import csv
import sys
import time
import shutil
import argparse
import multiprocessing
from pathlib import Path
from typing import Dict, List, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import nibabel as nib
from loguru import logger
from nibabel.processing import resample_from_to

from predict_gbm.preprocessing import run_tissue_seg
from predict_gbm.preprocessing.tissue_segmentation import generate_registration_mask
from predict_gbm.utils.constants import REGISTRATION_MASK_SCHEMA, TISSUE_PBMAP_SCHEMA

DEFAULT_DATA_DIR = (
    "/mnt/Drive4/lucas/residual_tumor_prediction/residual_glioma_dataset_nowarp_v1.0"
)
EXAM_FOLDER = "preop"
TUMOR_FILE_NAME = "tumor.nii.gz"
PBMAP_FILE_NAME = "{tissue}_pbmap.nii.gz"
TISSUES = ("wm", "gm", "csf")
# The first of these that exists in the exam folder is the registration input.
INPUT_MODALITY_PRIORITY = ("t1c", "t1", "flair", "t2")
ATLAS = "sri24"

MANIFEST_FILE_NAME = "tissueseg_manifest.csv"
MANIFEST_COLUMNS = ("patient_id", "input_modality", "atlas", "status", "runtime_s", "error")
STATUS_DONE = "done"
STATUS_FAILED = "failed"


def select_input_modality(exam_dir: Path) -> Optional[str]:
    """Returns the registration input modality of an exam, None if it has no usable image."""
    for modality in INPUT_MODALITY_PRIORITY:
        if (exam_dir / f"{modality}.nii.gz").exists():
            return modality
    return None


def pbmap_files(exam_dir: Path) -> List[Path]:
    return [exam_dir / PBMAP_FILE_NAME.format(tissue=tissue) for tissue in TISSUES]


def prepare_tumor_mask(tumor_file: Path, input_file: Path, work_dir: Path) -> Path:
    """
    Returns a tumor mask on the voxel grid of the registration input: the tumor file itself
    if it already is on that grid, else a nearest-neighbour resampled copy in work_dir.
    """
    tumor_nifti = nib.load(str(tumor_file))
    input_nifti = nib.load(str(input_file))
    same_grid = tumor_nifti.shape == input_nifti.shape and np.allclose(
        tumor_nifti.affine, input_nifti.affine, atol=1e-3
    )
    if same_grid:
        return tumor_file

    logger.warning(
        f"{tumor_file} is not on the grid of {input_file.name}, resampling it onto that grid."
    )
    resampled_nifti = resample_from_to(tumor_nifti, input_nifti, order=0)
    resampled_file = work_dir / TUMOR_FILE_NAME
    nib.save(resampled_nifti, str(resampled_file))
    return resampled_file


def process_exam(exam_dir: Path, modality: str, tmp_dir: Path) -> Dict[str, str]:
    """
    Runs the tissue segmentation of one exam and moves the probability maps into the exam
    folder. Never raises, the outcome is returned as a manifest row.
    """
    patient_id = exam_dir.parent.name
    row = {
        "patient_id": patient_id,
        "input_modality": modality,
        "atlas": ATLAS,
        "status": STATUS_FAILED,
        "runtime_s": "",
        "error": "",
    }
    work_dir = tmp_dir / patient_id
    start_time = time.time()
    try:
        if work_dir.exists():
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)

        input_file = exam_dir / f"{modality}.nii.gz"
        tumor_file = prepare_tumor_mask(
            tumor_file=exam_dir / TUMOR_FILE_NAME, input_file=input_file, work_dir=work_dir
        )

        # tumor.nii.gz is binary, so the registration mask is its inverse.
        registration_mask_file = REGISTRATION_MASK_SCHEMA.format(base_dir=work_dir)
        generate_registration_mask(
            tumor_seg_file=tumor_file, outfile=registration_mask_file
        )

        run_tissue_seg(
            t1_file=input_file,
            outdir=work_dir,
            registration_mask_file=registration_mask_file,
            atlas=ATLAS,
        )

        # Move via a partial name in the exam folder, so that a probability map that exists
        # under its final name is always complete.
        for tissue, target_file in zip(TISSUES, pbmap_files(exam_dir)):
            source_file = TISSUE_PBMAP_SCHEMA.format(base_dir=work_dir, tissue=tissue)
            partial_file = target_file.with_name(target_file.name + ".partial")
            shutil.move(str(source_file), str(partial_file))
            partial_file.replace(target_file)

        row["status"] = STATUS_DONE
    except Exception as e:
        logger.exception(f"Tissue segmentation failed for {patient_id}.")
        row["error"] = " ".join(f"{type(e).__name__}: {e}".split())
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    row["runtime_s"] = f"{time.time() - start_time:.0f}"
    return row


def read_manifest(manifest_file: Path) -> Dict[str, Dict[str, str]]:
    if not manifest_file.exists():
        return {}
    with open(manifest_file, newline="") as f:
        return {row["patient_id"]: row for row in csv.DictReader(f)}


def write_manifest(manifest_file: Path, rows: Dict[str, Dict[str, str]]) -> None:
    tmp_file = manifest_file.with_name(manifest_file.name + ".tmp")
    with open(tmp_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for patient_id in sorted(rows):
            writer.writerow({column: rows[patient_id].get(column, "") for column in MANIFEST_COLUMNS})
    tmp_file.replace(manifest_file)


if __name__ == "__main__":
    # Example:
    # nohup python -u scripts/residual_prediction_tissueseg.py > tmp_residual_prediction_tissueseg.out 2>&1 &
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
        "deleted when the exam is finished. Default: <data_dir>/../<dataset name>_tissueseg_tmp.",
    )
    parser.add_argument("-workers", type=int, default=8, help="Exams processed in parallel.")
    parser.add_argument(
        "-threads", type=int, default=8, help="ANTs threads per exam."
    )
    parser.add_argument(
        "-override",
        action="store_true",
        help="Recompute exams whose probability maps exist.",
    )
    args = parser.parse_args()

    # Read by ITK in the worker processes, which are spawned (not forked) below so that
    # they import ants with this value in place.
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(args.threads)

    data_dir = Path(args.data_dir).resolve()
    tmp_dir = (
        Path(args.tmp_dir).resolve()
        if args.tmp_dir is not None
        else data_dir.parent / f"{data_dir.name}_tissueseg_tmp"
    )
    manifest_file = data_dir / MANIFEST_FILE_NAME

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
    manifest_rows = read_manifest(manifest_file)
    jobs: Dict[str, str] = {}
    n_existing = 0
    for patient_id in patient_ids:
        exam_dir = data_dir / patient_id / EXAM_FOLDER
        if not args.override and all(f.exists() for f in pbmap_files(exam_dir)):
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
            manifest_rows[patient_id] = {
                "patient_id": patient_id,
                "input_modality": modality or "",
                "atlas": ATLAS,
                "status": STATUS_FAILED,
                "error": problem,
            }
            continue
        jobs[patient_id] = modality

    modality_counts = {
        modality: sum(m == modality for m in jobs.values())
        for modality in INPUT_MODALITY_PRIORITY
    }
    logger.info(
        f"{len(patient_ids)} exams in {data_dir}: {n_existing} already done, "
        f"{len(jobs)} to process (input modality: {modality_counts}), "
        f"{len(patient_ids) - n_existing - len(jobs)} cannot be processed."
    )
    logger.info(
        f"{args.workers} workers with {args.threads} threads each, working directory {tmp_dir}."
    )

    n_done, failed = 0, []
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
                    row = future.result()
                except Exception as e:  # the worker process died
                    row = {
                        "patient_id": patient_id,
                        "input_modality": jobs[patient_id],
                        "atlas": ATLAS,
                        "status": STATUS_FAILED,
                        "error": " ".join(f"{type(e).__name__}: {e}".split()),
                    }
                manifest_rows[patient_id] = row
                write_manifest(manifest_file, manifest_rows)

                if row["status"] == STATUS_DONE:
                    n_done += 1
                else:
                    failed.append(patient_id)
                logger.info(
                    f"[{n_done + len(failed)}/{len(jobs)}] {patient_id} "
                    f"({row['input_modality']}): {row['status']} "
                    f"{row.get('runtime_s', '')} s {row['error']}"
                )

        # Only removed if empty, i.e. no exam folder was left behind.
        try:
            tmp_dir.rmdir()
        except OSError:
            logger.warning(f"Working directory {tmp_dir} is not empty, not removed.")
    write_manifest(manifest_file, manifest_rows)

    logger.info(
        f"Finished: {n_done} processed, {n_existing} skipped (already done), "
        f"{len(failed)} failed. Manifest: {manifest_file}"
    )
    if failed:
        logger.error(f"Failed: {', '.join(sorted(failed))}")
        sys.exit(1)
