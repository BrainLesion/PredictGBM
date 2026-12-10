"""
Recurrence coverage of the CMA-ES fitted Fisher-KPP tumor cell maps on the predict-gbm
cohort (the fits of pde_solver_development/scripts/predict_gbm_cmaes_fit.py).

Per patient, evaluate_tumor_model builds the standard plan (pre-op tumor core, labels 1 and
3, dilated by -ctv_margin mm inside the brain mask) and the model plan (the same number of
voxels, the highest cell densities inside the brain mask) and returns how much of the
recurrence each plan covers. This is the evaluation of scripts/evaluate_predict_gbm.py with
the prediction read from the CMA-ES output instead of being computed.

Input
    <data_root>/<patient>/          tumor_seg.nii.gz, recurrence_preop.nii.gz,
                                    t1c_bet_mask.nii.gz (the brain mask)
    <cmaes_dir>/predictions/<patient>/fkpp_<n>seed_pred.nii.gz
                                    the cell density at the pre-op scan
    <cmaes_dir>/predictions/<patient>/fkpp_<n>seed_parameters.json
                                    read for "fitted" and the fit's core Dice only

The files of a patient share one voxel grid, but their header affines disagree
(t1c_bet_mask has an identity affine for most patients); they are matched by array index,
as evaluate_tumor_model does.

Output (all inside <cmaes_dir>/predictions)
    <patient>/fkpp_<n>seed_plan.nii.gz               the model plan, on the prediction's
                                                     affine (not written with -no_plans)
    fkpp_<n>seed_recurrence_coverage.csv             one row per patient
    fkpp_<n>seed_recurrence_coverage_summary.json    the means below

Recurrence definitions (labels of recurrence_preop: 1 necrotic, 2 edema, 3 enhancing,
4 resection cavity)
    enhancing   label 3            evaluate_tumor_model's recurrence_coverage_*
    core        labels 1 and 3     computed here from the two plans
    all         labels 1, 2 and 3  evaluate_tumor_model's recurrence_coverage_*_all

Conventions inherited from the package
    - A patient without recurrence voxels of a definition has coverage 1 for both plans
      (recurrence_coverage). The CSV lists the voxel counts.
    - A patient without a pre-op tumor core has an empty standard plan, hence an empty
      model plan, and coverage 0 for both; the CMA-ES run did not fit these patients
      (fitted = False). They are part of the "all patients" mean, as in the earlier cohort
      evaluations, and left out of the "fitted" group.
    - The Dice of the model plan and the standard plan (column dice_model_standard) is
      undefined for these patients (both plans empty) and left empty.
    - If fewer voxels of the brain have a positive cell density than the plan needs,
      topk_plan drops the densities and fills the plan by the distance to the positive
      region instead (column distance_fallback). The CMA-ES maps are zero below 1e-10, so
      this happens for patients whose modelled tumor is smaller than the standard plan.

The summary gives, per group (all patients, fitted patients, each centre), the mean and
the standard error of both plans, the two-sided Wilcoxon signed-rank p-value of the
paired difference, and the Dice of the model plan and the standard plan (the two plans
have the same volume, so this Dice is the shared fraction of either plan).

    python scripts/evaluate_predict_gbm_cmaes.py
    python scripts/evaluate_predict_gbm_cmaes.py -patients Patient-001,RHUH-0005 -no_plans

Must be run in an environment where the predict_gbm package imports (e.g. the brainles env).
"""

import re
import csv
import json
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import nibabel as nib
from loguru import logger
from scipy import stats
from scipy.ndimage import binary_fill_holes

from predict_gbm.evaluation import evaluate_tumor_model
from predict_gbm.evaluation.metrics import recurrence_coverage
from predict_gbm.utils.utils import load_mri_data, load_segmentation

DATA_ROOT = Path("/mnt/Drive2/lucas/predict_gbm")
CMAES_DIR = Path("/mnt/Drive4/lucas/predict_gbm_cmaes_fit")
PREDICTIONS_DIR = "predictions"

TUMORSEG_FILE = "tumor_seg.nii.gz"
RECURRENCE_FILE = "recurrence_preop.nii.gz"
BRAIN_MASK_FILE = "t1c_bet_mask.nii.gz"

CORE_LABELS = (1, 3)
# name -> recurrence labels; the metric columns are coverage_<plan>_<name>
RECURRENCE_DEFINITIONS = {"enhancing": (3,), "core": (1, 3), "all": (1, 2, 3)}
PLANS = ("standard", "model")


def patient_files(data_root: Path, cmaes_dir: Path, patient: str, n_seeds: int) -> Dict[str, Path]:
    """The input and output files of one patient."""
    patient_dir = data_root / patient
    prediction_dir = cmaes_dir / PREDICTIONS_DIR / patient
    return {
        "tumorseg": patient_dir / TUMORSEG_FILE,
        "recurrence": patient_dir / RECURRENCE_FILE,
        "brain_mask": patient_dir / BRAIN_MASK_FILE,
        "pred": prediction_dir / f"fkpp_{n_seeds}seed_pred.nii.gz",
        "parameters": prediction_dir / f"fkpp_{n_seeds}seed_parameters.json",
        "plan": prediction_dir / f"fkpp_{n_seeds}seed_plan.nii.gz",
    }


def centre_of(patient: str) -> str:
    """Patient-001 -> Patient, RHUH-0001 -> RHUH, tum_gbm_001 -> tum_gbm."""
    return re.sub(r"[-_]?\d+$", "", patient)


def plan_dice(plan_a: np.ndarray, plan_b: np.ndarray) -> Optional[float]:
    """Dice of two binary plans, 2 |A and B| / (|A| + |B|); None if both are empty."""
    a, b = plan_a > 0, plan_b > 0
    total = int(a.sum()) + int(b.sum())
    if total == 0:
        return None
    return float(2.0 * np.count_nonzero(a & b) / total)


def evaluate_patient(
    patient: str,
    data_root: Path,
    cmaes_dir: Path,
    n_seeds: int,
    ctv_margin: int,
    save_plan: bool,
) -> Dict[str, Any]:
    """
    Evaluates one patient and writes the model plan.

    Returns:
        Dict[str, Any]: the patient's row of the CSV.
    """
    files = patient_files(data_root, cmaes_dir, patient, n_seeds)

    results, standard_plan_nii, model_plan_nii = evaluate_tumor_model(
        tumorseg_file=files["tumorseg"],
        recurrence_file=files["recurrence"],
        pred_file=files["pred"],
        brain_mask_file=files["brain_mask"],
        ctv_margin=ctv_margin,
    )
    plans = {
        "standard": np.asarray(standard_plan_nii.dataobj).astype(np.uint8),
        "model": np.asarray(model_plan_nii.dataobj).astype(np.uint8),
    }

    with open(files["parameters"], "r", encoding="utf-8") as f:
        parameters = json.load(f)
    scores = parameters.get("scores") or {}

    tumorseg = load_segmentation(files["tumorseg"])
    recurrence = load_segmentation(files["recurrence"])
    pred_nii = nib.load(str(files["pred"]))
    pred = pred_nii.get_fdata()
    if pred.shape != plans["model"].shape:
        raise ValueError(f"{patient}: prediction {pred.shape} and plan {plans['model'].shape} differ in shape.")

    # the brain mask as evaluate_tumor_model uses it
    brain_mask = binary_fill_holes(load_segmentation(files["brain_mask"]).astype(bool))
    plan_voxels = int(plans["standard"].sum())
    positive_voxels = int(np.count_nonzero((pred > 0) & brain_mask))

    row: Dict[str, Any] = {
        "patient": patient,
        "centre": centre_of(patient),
        "fitted": bool(parameters.get("fitted", False)),
        "fit_dice_core": scores.get("dice_core_star"),
        "preop_core_voxels": int(np.isin(tumorseg, CORE_LABELS).sum()),
        "plan_voxels": plan_voxels,
        "model_plan_voxels": int(plans["model"].sum()),
        "pred_positive_voxels_in_brain": positive_voxels,
        "distance_fallback": bool(0 < plan_voxels and positive_voxels < plan_voxels),
        "dice_model_standard": plan_dice(plans["model"], plans["standard"]),
    }
    for name, labels in RECURRENCE_DEFINITIONS.items():
        row[f"recurrence_voxels_{name}"] = int(np.isin(recurrence, labels).sum())

    coverages = {
        ("standard", "enhancing"): results["recurrence_coverage_standard"],
        ("model", "enhancing"): results["recurrence_coverage_model"],
        ("standard", "all"): results["recurrence_coverage_standard_all"],
        ("model", "all"): results["recurrence_coverage_model_all"],
    }
    recurrence_core = np.isin(recurrence, RECURRENCE_DEFINITIONS["core"]).astype(np.uint8)
    for plan in PLANS:
        coverages[(plan, "core")] = recurrence_coverage(recurrence_core, plans[plan])
    for name in RECURRENCE_DEFINITIONS:
        for plan in PLANS:
            row[f"coverage_{plan}_{name}"] = float(coverages[(plan, name)])

    if save_plan:
        plan_nii = nib.Nifti1Image(plans["model"], affine=pred_nii.affine)
        plan_nii.set_qform(pred_nii.affine, code=int(pred_nii.header["qform_code"]))
        plan_nii.set_sform(pred_nii.affine, code=int(pred_nii.header["sform_code"]))
        nib.save(plan_nii, str(files["plan"]))

    logger.info(
        f"{patient}: enhancing recurrence coverage standard {row['coverage_standard_enhancing']:.3f}, "
        f"model {row['coverage_model_enhancing']:.3f}"
    )
    return row


def _evaluate_patient_safe(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """evaluate_patient for the worker pool: an exception becomes an "error" row."""
    try:
        return evaluate_patient(**kwargs)
    except Exception as exc:  # one broken patient must not stop the cohort
        logger.error(f"{kwargs['patient']}: {type(exc).__name__}: {exc}")
        return {"patient": kwargs["patient"], "error": f"{type(exc).__name__}: {exc}"}


def summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Mean, standard error and the paired Wilcoxon test of both plans, per recurrence definition."""
    summary: Dict[str, Any] = {"n_patients": len(rows)}
    dice = np.array([r["dice_model_standard"] for r in rows if r["dice_model_standard"] is not None], dtype=float)
    summary["dice_model_standard"] = {
        "n": int(dice.size),
        "mean": float(np.mean(dice)) if dice.size else None,
        "sem": float(np.std(dice, ddof=1) / np.sqrt(dice.size)) if dice.size > 1 else None,
        "median": float(np.median(dice)) if dice.size else None,
        "min": float(np.min(dice)) if dice.size else None,
        "max": float(np.max(dice)) if dice.size else None,
    }
    for name in RECURRENCE_DEFINITIONS:
        standard = np.array([r[f"coverage_standard_{name}"] for r in rows], dtype=float)
        model = np.array([r[f"coverage_model_{name}"] for r in rows], dtype=float)
        n = len(rows)
        entry: Dict[str, Any] = {
            "n_without_recurrence": int(sum(r[f"recurrence_voxels_{name}"] == 0 for r in rows)),
            "n_model_better": int(np.sum(model > standard)),
            "n_standard_better": int(np.sum(model < standard)),
            "n_equal": int(np.sum(model == standard)),
            "wilcoxon_p_two_sided": None,
        }
        for plan, values in (("standard", standard), ("model", model)):
            entry[f"mean_{plan}"] = float(np.mean(values)) if n else None
            entry[f"sem_{plan}"] = float(np.std(values, ddof=1) / np.sqrt(n)) if n > 1 else None
        if n and np.any(model != standard):
            entry["wilcoxon_p_two_sided"] = float(stats.wilcoxon(model, standard, alternative="two-sided")[1])
        summary[name] = entry
    return summary


def print_summary(groups: Dict[str, Dict[str, Any]]) -> None:
    def percent(mean: Optional[float], sem: Optional[float]) -> str:
        if mean is None:
            return "n/a"
        return f"{100 * mean:6.2f} +- {100 * sem:5.2f}" if sem is not None else f"{100 * mean:6.2f}"

    for name, labels in RECURRENCE_DEFINITIONS.items():
        print(f"\nRecurrence coverage in %, mean +- standard error; recurrence = {name} (labels {labels})")
        print(f"{'group':<18}{'n':>5}{'standard plan':>18}{'model plan':>18}{'model>std':>11}{'model<std':>11}{'p (Wilcoxon)':>14}")
        for group, summary in groups.items():
            entry = summary[name]
            p = entry["wilcoxon_p_two_sided"]
            print(
                f"{group:<18}{summary['n_patients']:>5}"
                f"{percent(entry['mean_standard'], entry['sem_standard']):>18}"
                f"{percent(entry['mean_model'], entry['sem_model']):>18}"
                f"{entry['n_model_better']:>11}{entry['n_standard_better']:>11}"
                f"{(f'{p:.3g}' if p is not None else 'n/a'):>14}"
            )

    print("\nDice of the model plan and the standard plan (patients with non-empty plans)")
    print(f"{'group':<18}{'n':>5}{'mean +- se':>18}{'median':>9}{'min':>8}{'max':>8}")
    for group, summary in groups.items():
        entry = summary["dice_model_standard"]
        if not entry["n"]:
            print(f"{group:<18}{0:>5}{'n/a':>18}")
            continue
        spread = f"{entry['mean']:.3f} +- {entry['sem']:.3f}" if entry["sem"] is not None else f"{entry['mean']:.3f}"
        print(f"{group:<18}{entry['n']:>5}{spread:>18}{entry['median']:>9.3f}{entry['min']:>8.3f}{entry['max']:>8.3f}")


if __name__ == "__main__":
    # Example:
    # nohup python -u scripts/evaluate_predict_gbm_cmaes.py > tmp_evaluate_predict_gbm_cmaes.out 2>&1 &
    parser = argparse.ArgumentParser(description="Recurrence coverage of the CMA-ES fitted cell maps on predict-gbm.")
    parser.add_argument("-data_root", type=Path, default=DATA_ROOT, help=f"The patient directories (default {DATA_ROOT}).")
    parser.add_argument("-cmaes_dir", type=Path, default=CMAES_DIR, help=f"Output directory of predict_gbm_cmaes_fit.py (default {CMAES_DIR}).")
    parser.add_argument("-n_seeds", type=int, default=2, help="Seed count of the fits to evaluate (default 2).")
    parser.add_argument("-ctv_margin", type=int, default=15, help="Margin of the standard plan in mm (default 15).")
    parser.add_argument("-patients", type=str, default="", help="Comma-separated patients (default: every patient directory).")
    parser.add_argument("-workers", type=int, default=8, help="Patients evaluated at a time (default 8).")
    parser.add_argument("-no_plans", action="store_true", help="Do not write the model plans.")
    args = parser.parse_args()

    if args.patients:
        patients = [p.strip() for p in args.patients.split(",") if p.strip()]
    else:
        patients = sorted(p.name for p in args.data_root.iterdir() if (p / TUMORSEG_FILE).is_file())

    # Patients with a missing file are reported and left out
    jobs, missing = [], {}
    for patient in patients:
        files = patient_files(args.data_root, args.cmaes_dir, patient, args.n_seeds)
        absent = [str(path) for key, path in files.items() if key != "plan" and not path.is_file()]
        if absent:
            missing[patient] = absent
            continue
        jobs.append(
            dict(
                patient=patient,
                data_root=args.data_root,
                cmaes_dir=args.cmaes_dir,
                n_seeds=args.n_seeds,
                ctv_margin=args.ctv_margin,
                save_plan=not args.no_plans,
            )
        )
    for patient, absent in missing.items():
        logger.warning(f"{patient}: skipped, missing {absent}")
    logger.info(f"Evaluating {len(jobs)} of {len(patients)} patients with {args.workers} workers.")

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_evaluate_patient_safe, jobs))
    else:
        rows = [_evaluate_patient_safe(job) for job in jobs]
    failed = {r["patient"]: r["error"] for r in rows if "error" in r}
    rows = [r for r in rows if "error" not in r]

    out_dir = args.cmaes_dir / PREDICTIONS_DIR
    stem = f"fkpp_{args.n_seeds}seed_recurrence_coverage"
    # a subset run must not overwrite the cohort's table
    if args.patients:
        stem += "_subset"

    groups: Dict[str, Dict[str, Any]] = {}
    if rows:
        csv_file = out_dir / f"{stem}.csv"
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        groups["all patients"] = summarize_group(rows)
        groups["fitted"] = summarize_group([r for r in rows if r["fitted"]])
        for centre in sorted({r["centre"] for r in rows}):
            groups[centre] = summarize_group([r for r in rows if r["centre"] == centre])

        summary_file = out_dir / f"{stem}_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "data_root": str(args.data_root),
                    "cmaes_dir": str(args.cmaes_dir),
                    "n_seeds": args.n_seeds,
                    "ctv_margin": args.ctv_margin,
                    "recurrence_definitions": {k: list(v) for k, v in RECURRENCE_DEFINITIONS.items()},
                    "n_not_fitted": int(sum(not r["fitted"] for r in rows)),
                    "n_distance_fallback": int(sum(r["distance_fallback"] for r in rows)),
                    "skipped_missing_files": missing,
                    "failed": failed,
                    "groups": groups,
                },
                f,
                indent=2,
            )

        print_summary(groups)
        print(
            f"\n{sum(not r['fitted'] for r in rows)} patient(s) without a fit (no pre-op tumor core, empty plans), "
            f"{sum(r['distance_fallback'] for r in rows)} patient(s) with the distance fallback of the model plan."
        )
        print(f"Per patient: {csv_file}\nSummary:     {summary_file}")

    if missing:
        print(f"{len(missing)} patient(s) skipped for missing files: {sorted(missing)}")
    if failed:
        print(f"{len(failed)} patient(s) failed: {failed}")
    raise SystemExit(1 if (missing or failed or not rows) else 0)
