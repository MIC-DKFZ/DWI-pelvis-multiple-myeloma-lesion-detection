"""FROC analysis (Supplementary Figure S2).

The FROC score summarises detection performance independently of a single
operating threshold. Sensitivity is evaluated at seven false-positive-per-image
(FPPI) operating points and the FROC score is their mean:

    FPPI operating points = 1/8, 1/4, 1/2, 1, 2, 4, 8  (0.125 ... 8 per image)

These are the defaults of nnDetection's ``FROCEvaluator`` (see
``nndet/eval/det/froc.py``: ``fpi_thresholds``), which produced the published
curves. This script recomputes the same curve from the consolidated per-case
box predictions so the analysis is self-contained. A prediction is a true
positive when it overlaps a reference lesion at 3-D IoU >= 0.1.

Run from the repository root:

    python -m evaluation.froc
"""
import os
import sys
import pickle

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from evaluation.detection_core import gt_boxes, case_ids, iou3d  # noqa: E402

FPPI_POINTS = np.array([1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8])
IOU_THR = 0.1


def all_cases(task):
    ids = set()
    for subset in cfg.SUBSETS:
        ids |= set(case_ids(cfg.count_csv_glob(task, subset)))
    return sorted(ids)


def collect(name, all_lesions=True):
    """Return (scored_predictions, n_total_gt, n_images).

    ``scored_predictions`` is a list of (score, gt_key or None): the reference
    lesion a prediction hits (by best IoU), or None if it hits none. All
    predicted boxes are included here (no operating-threshold filter), because
    the FROC sweeps the threshold itself.
    """
    task, _ = cfg.TASKS[name]
    labels = cfg.labels_dir(task, all_lesions)
    preds = cfg.predictions_dir(task)
    scored, n_gt, n_img = [], 0, 0
    for case in all_cases(task):
        gt = gt_boxes(os.path.join(labels, f"{case}.nii.gz"))
        n_gt += len(gt)
        n_img += 1
        pf = os.path.join(preds, f"{case}_boxes.pkl")
        if not os.path.exists(pf):
            continue
        with open(pf, "rb") as fh:
            raw = pickle.load(fh)
        boxes = raw["pred_boxes"][:, [4, 1, 5, 3, 0, 2]]  # -> [x1,y1,x2,y2,z1,z2]
        scores = raw["pred_scores"]
        for b, s in zip(boxes, scores):
            if len(gt):
                ious = iou3d(b, gt)
                j = int(ious.argmax())
                key = (case, j) if ious[j] >= IOU_THR else None
            else:
                key = None
            scored.append((float(s), key))
    return scored, n_gt, n_img


def froc_curve(name, all_lesions=True):
    scored, n_gt, n_img = collect(name, all_lesions)
    scored.sort(key=lambda t: t[0], reverse=True)
    detected, fp = set(), 0
    fps_axis, sens_axis = [], []
    for _, key in scored:
        if key is None:
            fp += 1
        else:
            detected.add(key)
        fps_axis.append(fp / n_img)
        sens_axis.append(len(detected) / n_gt if n_gt else np.nan)
    sens_at_points = np.interp(FPPI_POINTS, fps_axis, sens_axis)
    return sens_at_points, float(np.mean(sens_at_points))


def full_curve(name, all_lesions=True):
    """Full FROC curve for plotting.

    Returns ``(fppi_axis, sensitivity_axis, sens_at_points, froc_score)``: the
    monotone step curve over all confidence levels, plus sensitivity sampled at
    the seven FPPI operating points and their mean (the FROC score).
    """
    scored, n_gt, n_img = collect(name, all_lesions)
    scored.sort(key=lambda t: t[0], reverse=True)
    detected, fp = set(), 0
    fps_axis, sens_axis = [0.0], [0.0]
    for _, key in scored:
        if key is None:
            fp += 1
        else:
            detected.add(key)
        fps_axis.append(fp / n_img)
        sens_axis.append(len(detected) / n_gt if n_gt else np.nan)
    fps_axis = np.asarray(fps_axis); sens_axis = np.asarray(sens_axis)
    sens_at_points = np.interp(FPPI_POINTS, fps_axis[1:], sens_axis[1:])
    return fps_axis, sens_axis, sens_at_points, float(np.mean(sens_at_points))


def main(all_lesions=True):
    gt = "all-lesions (unmasked) GT" if all_lesions else "VOI (masked) GT"
    print(f"# ground truth: {gt}")
    print("FPPI operating points:", ", ".join(f"{p:g}" for p in FPPI_POINTS))
    print(f"{'config':14s}  FROC   sensitivity at each FPPI point")
    for name in cfg.ORDER:
        sens, score = froc_curve(name, all_lesions)
        pts = " ".join(f"{s:.2f}" for s in sens)
        print(f"{name:14s}  {score:.2f}   {pts}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-lesions", dest="all_lesions", action="store_true", default=True,
                   help="score against the unmasked 'all lesions' GT "
                        "(labelsTs_all_lesions); this is the default")
    p.add_argument("--masked", dest="all_lesions", action="store_false",
                   help="score against the masked VOI GT (labelsTs) instead")
    main(all_lesions=p.parse_args().all_lesions)
