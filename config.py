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
    "DWI_PROJECT_ROOT",
    "/home/j115e/mnt/E132-Projekte/Projects/2022_MultipleMyeloma/experiments/"
    "DWI_Detection_segmentation_feasibility",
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


def labels_dir(task):
    """Directory with the test-set reference masks for a given task folder."""
    return os.path.join(LABELS_ROOT, task, "raw_splitted", "labelsTs")


def predictions_dir(task):
    """Directory with the consolidated per-case box predictions (_boxes.pkl)."""
    return os.path.join(MODELS_ROOT, task, MODEL_ID, "consolidated", "test_predictions")


def count_csv_glob(task, subset):
    """Glob for the per-cohort case list (count CSV written by nnDetection analysis)."""
    return os.path.join(
        MODELS_ROOT, task, MODEL_ID, "consolidated",
        f"test_analysis_{subset}", "count_csv", "*.csv",
    )
