"""Sensitivity / precision / F1 at IoU 0.1, 0.25 and 0.5 (Supplementary Table S6).

Shows how the detection metrics of the two leading configurations change as the
IoU matching threshold is tightened. Reference boxes are padded by one voxel
(as in the main analysis); predictions are filtered at the F2-optimal operating
threshold. Patient-level bootstrap 95% CIs (1000 resamples).

Run from the repository root:

    python -m evaluation.iou_sensitivity
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from evaluation.detection_core import (  # noqa: E402
    gt_boxes, load_pred_boxes, case_ids, iou3d,
)

IOUS = [0.1, 0.25, 0.5]
N_BOOT = 1000
RNG = np.random.default_rng(42)
CONFIGS = ["B50+B800", "B50+B800+ADC"]


def all_cases(task):
    """Union of case ids across both cohorts."""
    ids = set()
    for subset in cfg.SUBSETS:
        ids |= set(case_ids(cfg.count_csv_glob(task, subset)))
    return sorted(ids)


def per_patient_counts(name, iou_thr, all_lesions=True):
    """Per patient (tp_gt, fn, tp_pred, fp) at a given IoU threshold."""
    task, thr = cfg.TASKS[name]
    labels = cfg.labels_dir(task, all_lesions)
    preds = cfg.predictions_dir(task)
    out = []
    for case in all_cases(task):
        gt = gt_boxes(os.path.join(labels, f"{case}.nii.gz"))
        pb = load_pred_boxes(os.path.join(preds, f"{case}_boxes.pkl"), thr)
        tp_gt = sum(1 for g in gt if len(pb) and (iou3d(g, pb) >= iou_thr).any())
        tp_pred = sum(1 for p in pb if len(gt) and (iou3d(p, gt) >= iou_thr).any())
        out.append((tp_gt, len(gt) - tp_gt, tp_pred, len(pb) - tp_pred))
    return out


def metrics(sample):
    tp_gt, fn, tp_pred, fp = np.array(sample).sum(0)
    sens = tp_gt / (tp_gt + fn) if (tp_gt + fn) else np.nan
    prec = tp_pred / (tp_pred + fp) if (tp_pred + fp) else np.nan
    f1 = 2 * sens * prec / (sens + prec) if (sens and prec) else np.nan
    return sens, prec, f1


def main(all_lesions=True):
    gt = "all-lesions (unmasked) GT" if all_lesions else "VOI (masked) GT"
    print(f"# ground truth: {gt}")
    for name in CONFIGS:
        print(name)
        for iou_thr in IOUS:
            counts = per_patient_counts(name, iou_thr, all_lesions)
            point = metrics(counts)
            boot = np.array([metrics([counts[i] for i in
                                      RNG.integers(0, len(counts), len(counts))])
                             for _ in range(N_BOOT)])
            labels = ["sens", "prec", "F1"]
            parts = [f"{labels[j]} {point[j]:.2f} "
                     f"[{np.nanpercentile(boot[:, j], 2.5):.2f}, "
                     f"{np.nanpercentile(boot[:, j], 97.5):.2f}]"
                     for j in range(3)]
            print(f"  IoU {iou_thr:<4}  " + "  ".join(parts))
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
