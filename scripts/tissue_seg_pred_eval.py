"""
Stepwise tumor growth prediction and evaluation starting from preprocessed NIfTI files:

    1) tissue segmentation (gm/wm/csf probability maps) by atlas registration, with the
       tumor masked out of the registration metric
    2) tumor growth prediction with the U-Net and GliODIL
    3) evaluation of the predictions against the recurrence; the metrics are printed and
       saved to <outdir>/growth_models/<model_id>_metrics.json

Requirements on the input files:

    - The tumor segmentations have to follow the new BraTS convention, i.e.
      1 = necrotic, 2 = edema, 3 = enhancing, 4 = resection cavity.
      The preoperative segmentation is expected to hold labels 1 to 3 only. The cavity
      will not be used for evaluation.
    - No co-registration, skull stripping or longitudinal registration is performed. All
      images have to be skull stripped and share the atlas grid of the predict_gbm
      preprocessing (SRI24, 240x240x155 voxels at 1 mm, normalized to [0,1]), and the
      recurrence segmentation has to be in the space of the preoperative exam already.
"""

import os
import json
import argparse
import nibabel as nib
from pathlib import Path
from predict_gbm.preprocessing import run_tissue_seg
from predict_gbm.preprocessing.tissue_segmentation import generate_registration_mask
from predict_gbm.prediction import predict_tumor_growth
from predict_gbm.evaluation import evaluate_tumor_model

if __name__ == "__main__":
    # Example:
    # nohup python -u scripts/tissue_seg_pred_eval.py -cuda_device 0 > tmp_test_nifti_prediction.out 2>&1 &
    parser = argparse.ArgumentParser()
    parser.add_argument("-cuda_device", type=str, default="0", help="GPU id to run on.")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_device

    outdir = Path("stepwise_nifti")
    outdir.mkdir(parents=True, exist_ok=True)

    # Input files, see the module docstring for the requirements
    patient_dir = Path("/path/to/patient")
    t1c_file = patient_dir / "t1c_skullstripped.nii.gz"
    flair_file = patient_dir / "flair_skullstripped.nii.gz"
    tumorseg_file = patient_dir / "tumor_seg.nii.gz"
    recurrence_file = patient_dir / "recurrence_preop.nii.gz"
    # Optional: set to None if unavailable. The U-Net then applies no brain masking and
    # the evaluation derives the mask from the t1c.
    brain_mask_file = patient_dir / "brain_mask.nii.gz"

    # Growth model docker images by model id; the id names the output files
    growth_model_dir = Path("/mnt/Drive4/lucas/growth_models/predict-gbm")
    growth_model_paths = {
        "unet1": growth_model_dir / "unet1.tar",
        "gliodil": growth_model_dir / "gliodil.tar",
    }

    # 1. TISSUE SEGMENTATION
    # Mask excluding the tumor core (all labels but edema) from the registration metric
    registration_mask_file = outdir / "tissue_segmentation/registration_mask.nii.gz"
    generate_registration_mask(
        tumor_seg_file=tumorseg_file,
        outfile=registration_mask_file,
    )

    run_tissue_seg(
        t1_file=t1c_file,
        outdir=outdir,
        registration_mask_file=registration_mask_file,
    )

    # 2. PREDICTION
    for model_id, growth_model_path in growth_model_paths.items():
        predict_tumor_growth(
            tumorseg_file=tumorseg_file,
            gm_file=outdir / "tissue_segmentation/gm_pbmap.nii.gz",
            wm_file=outdir / "tissue_segmentation/wm_pbmap.nii.gz",
            csf_file=outdir / "tissue_segmentation/csf_pbmap.nii.gz",
            t1c_file=t1c_file,
            flair_file=flair_file,
            brain_mask_file=brain_mask_file,
            model_id=model_id,
            outdir=outdir,
            cuda_device=args.cuda_device,
            growth_model_path=growth_model_path,
        )

    # 3. EVALUATION
    for model_id in growth_model_paths:
        pred_file = outdir / f"growth_models/{model_id}/{model_id}_pred.nii.gz"
        results, standard_plan, model_plan = evaluate_tumor_model(
            t1c_file=t1c_file,
            tumorseg_file=tumorseg_file,
            recurrence_file=recurrence_file,
            pred_file=pred_file,
            brain_mask_file=brain_mask_file,
            ctv_margin=15,
        )
        nib.save(
            model_plan, f"{outdir}/growth_models/{model_id}/{model_id}_plan.nii.gz"
        )
        metrics_file = outdir / f"growth_models/{model_id}_metrics.json"
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(model_id, results)
