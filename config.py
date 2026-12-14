"""Central configuration for the evaluation and figure scripts.

All paths are resolved relative to the project root, which you can point at
your own copy of the data/models with the ``DWI_PROJECT_ROOT`` environment
variable. The defaults match the directory layout used in the study.

The ``TASKS`` table is the single source of truth for the mapping between the
seven input configurations, their nnDetection task folders, and the
F2-optimal operating thresholds that were used for all threshold-dependent
metrics (sensitivity, precision, F1, lesion counts).
"""
import os

# Root of the experiment tree. Override with: export DWI_PROJECT_ROOT=/your/path
PROJECT_ROOT = os.environ.get(
    "DWI_PROJECT_ROOT"
)

# Where the trained nnDetection models / consolidated predictions live.
MODELS_ROOT = os.path.join(PROJECT_ROOT, "nndet_models", "FL_detection_wb_DWI")
# Where the ground-truth label maps of the test set live (one NIfTI per case).
LABELS_ROOT = os.path.join(PROJECT_ROOT, "nnDet", "nnDet", "DWI_Datasets_no_bug")

# nnDetection model identifier (RetinaUNet, 3D, planner/trainer variant).
MODEL_ID = "RetinaUNet2SMV002_D3V002_3d"

# The two independent test cohorts.
SUBSETS = ("HD8_intern", "extern")

# config label -> (nnDetection task folder, F2-optimal operating threshold)
TASKS = {
    "B50":          ("Task953_DWI_B_low_cropped_masked",                         0.041),
    "B800":         ("Task954_DWI_B_high_cropped_masked",                        0.076),
    "ADC":          ("Task955_ADC_cropped_masked",                              0.047),
    "B50+B800":     ("Task957_DWI_B_low_and_DWI_B_high_cropped_masked",         0.116),
    "B50+ADC":      ("Task951_DWI_B_low_ADC_cropped_masked",                    0.049),
    "B800+ADC":     ("Task952_DWI_B_high_and_ADC_cropped_masked",              0.007),
    "B50+B800+ADC": ("Task959_DWI_B_low_and_DWI_B_high_and_ADC_cropped_masked", 0.013),
}

# Canonical display/iteration order used throughout the paper.
ORDER = ["B50", "B800", "ADC", "B50+B800", "B50+ADC", "B800+ADC", "B50+B800+ADC"]


def labels_dir(task, all_lesions=False):
    """Directory with the test-set reference label maps for a given task folder.

    ``all_lesions=False`` -> the marrow-masked VOI labels (``labelsTs``), the
    in-scope ground truth behind Table 2 / ``test_results_None``.
    ``all_lesions=True``  -> the cropped-but-unmasked "all lesions" labels
    (``labelsTs_all_lesions``), which keep lesions outside the marrow VOI so the
    evaluation can measure what the model actually detects (the same predictions
    scored against the fuller ground truth). Generate them with
    ``preprocessing/crop_mask.py --label-masking unmasked`` on the test cases.
    """
    sub = "labelsTs_all_lesions" if all_lesions else "labelsTs"
    return os.path.join(LABELS_ROOT, task, "raw_splitted", sub)


def predictions_dir(task):
    """Directory with the consolidated per-case box predictions (_boxes.pkl)."""
    return os.path.join(MODELS_ROOT, task, MODEL_ID, "consolidated", "test_predictions")


def val_analysis_dir(task):
    """Directory with the cross-validation (held-out fold) analysis for a task.

    Contains ``count_csv/counts_<thr>.csv`` (patient_id, gt_count, pred_count)
    and ``per_patient_metrics/tp_fp_fn_per_patient_<thr>.csv`` (patient_id, tp,
    fp, fn) swept over confidence thresholds -- the input to the F2-optimal
    threshold selection (see ``evaluation/thresholds.py``).
    """
    return os.path.join(MODELS_ROOT, task, MODEL_ID, "consolidated", "val_analysis")


def nndet_results_iqr_json(task, cohort, all_lesions=False):
    """Path to nnDetection's bootstrapped detection metrics (mAP + 95% CI).

    nnDetection writes per-run metrics with its own 1,000-iteration,
    patient-level bootstrap (``results_boxes_iqr_boot.json``), which is the
    authoritative source for the mAP reported in Table 2.

    ``cohort="all"`` uses the whole-test-set evaluation (``test_results_None``),
    falling back to ``test_results_all_lesions`` for the one configuration
    (B800+ADC) that was only evaluated under the all-lesion matching.
    ``cohort in SUBSETS`` uses the per-cohort all-lesion evaluation. Returns
    ``None`` when no evaluation exists for that configuration/cohort.
    """
    base = os.path.join(MODELS_ROOT, task, MODEL_ID, "consolidated")
    if all_lesions:
        # scored against the unmasked "all lesions" GT
        candidates = (("test_results_all_lesions",) if cohort == "all"
                      else (os.path.join("test_results_all_lesions", cohort),))
    elif cohort == "all":
        candidates = ("test_results_None", "test_results_all_lesions")
    else:
        candidates = (os.path.join("test_results_all_lesions", cohort),)
    for sub in candidates:
        path = os.path.join(base, sub, "results_boxes_iqr_boot.json")
        if os.path.exists(path):
            return path
    return None


def count_csv_glob(task, subset):
    """Glob for the per-cohort case list (count CSV written by nnDetection analysis)."""
    return os.path.join(
        MODELS_ROOT, task, MODEL_ID, "consolidated",
        f"test_analysis_{subset}", "count_csv", "*.csv",
    )
