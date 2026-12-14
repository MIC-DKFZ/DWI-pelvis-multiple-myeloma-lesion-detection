"""Lesion-size-stratified detection sensitivity (Supplementary Table S4).

Reference lesions are split by their largest physical extent into small
(<= 15 mm) and large (> 15 mm) groups, and sensitivity is reported for each
group with a patient-level bootstrap 95% CI. This reproduces the analysis
added for the two leading configurations.

Run from the repository root:

    python -m evaluation.size_stratified
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from evaluation.detection_core import gt_boxes, load_pred_boxes, iou3d  # noqa: E402

SIZE_CUT_MM = 15.0
N_BOOT = 1000
RNG = np.random.default_rng(42)

# The size analysis was requested for the two best configurations.
CONFIGS = ["B50+B800", "B50+B800+ADC"]


def per_patient_records(name, all_lesions=True):
    """For each patient, an array of (lesion_size_mm, detected) rows.

    All test cases of the task are used (both cohorts pooled), matching the
    reference masks on disk.
    """
    task, thr = cfg.TASKS[name]
    labels = cfg.labels_dir(task, all_lesions)
    preds = cfg.predictions_dir(task)
    import glob
    cases = sorted(os.path.basename(f)[:-7]
                   for f in glob.glob(os.path.join(labels, "*.nii.gz")))
    patients = []
    for case in cases:
        boxes, sizes = gt_boxes(os.path.join(labels, f"{case}.nii.gz"),
                                pad=0, with_size=True)
        if len(boxes) == 0:
            continue
        pb = load_pred_boxes(os.path.join(preds, f"{case}_boxes.pkl"), thr)
        rows = [(sizes[i],
                 bool((iou3d(boxes[i], pb) >= 0.1).any()) if len(pb) else False)
                for i in range(len(boxes))]
        patients.append(np.array(rows, float))
    return patients


def recall_in_band(patients, lo, hi):
    s = np.concatenate(patients)
    m = (s[:, 0] > lo) & (s[:, 0] <= hi)
    n = m.sum()
    return s[m, 1].sum() / n if n else np.nan


def bootstrap_ci(patients, lo, hi):
    boot = []
    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(patients), len(patients))
        boot.append(recall_in_band([patients[i] for i in idx], lo, hi))
    boot = np.array([b for b in boot if not np.isnan(b)])
    return np.percentile(boot, [2.5, 97.5])


def main(all_lesions=True):
    gt = "all-lesions (unmasked) GT" if all_lesions else "VOI (masked) GT"
    print(f"# ground truth: {gt}")
    bands = [("<= 15 mm", -1, SIZE_CUT_MM), ("> 15 mm", SIZE_CUT_MM, 1e9),
             ("all", -1, 1e9)]
    for name in CONFIGS:
        patients = per_patient_records(name, all_lesions)
        pooled = np.concatenate(patients)
        print(name)
        for label, lo, hi in bands:
            n = ((pooled[:, 0] > lo) & (pooled[:, 0] <= hi)).sum()
            sens = recall_in_band(patients, lo, hi)
            lo_ci, hi_ci = bootstrap_ci(patients, lo, hi)
            print(f"  {label:9s} N={n:3d}  sensitivity={sens:.2f} "
                  f"[{lo_ci:.2f}, {hi_ci:.2f}]")
        print()


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-lesions", dest="all_lesions", action="store_true", default=True,
                   help="score against the unmasked 'all lesions' GT "
                        "(labelsTs_all_lesions); this is the default")
    p.add_argument("--masked", dest="all_lesions", action="store_false",
                   help="score against the masked VOI GT (labelsTs) instead")
    main(all_lesions=p.parse_args().all_lesions)
