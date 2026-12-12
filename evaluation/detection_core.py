"""Core detection-evaluation primitives shared by the analysis scripts.

The three things worth knowing before reading the rest of the code:

1.  **Box coordinate order.** nnDetection stores ``pred_boxes`` as
    ``[z1, y1, z2, y2, x1, x2]``. Every script here first reorders them to
    ``[x1, y1, x2, y2, z1, z2]`` with the index list ``[4, 1, 5, 3, 0, 2]`` so
    that boxes derived from predictions and from the reference masks share one
    convention. Getting this wrong silently collapses the recall to ~0.

2.  **Matching rule.** A reference lesion counts as detected when any kept
    prediction overlaps it with 3-D IoU >= 0.1. Reference boxes are padded by
    one voxel on each side before the IoU is computed; this reproduces the
    matching used for the published sensitivity/precision/F1 numbers.

3.  **Operating threshold.** Predictions are filtered to ``score >= threshold``
    using the F2-optimal per-model threshold in ``config.TASKS``.
"""
import os
import glob
import csv
import pickle

import numpy as np
import SimpleITK as sitk

# Reorder nnDetection [z1,y1,z2,y2,x1,x2] -> [x1,y1,x2,y2,z1,z2]
_BOX_REORDER = [4, 1, 5, 3, 0, 2]


def iou3d(a, B):
    """IoU of one box ``a`` [6] against an array of boxes ``B`` [N, 6].

    Boxes are in ``[x1, y1, x2, y2, z1, z2]`` order. Returns an array [N].
    """
    ix1 = np.maximum(a[0], B[:, 0]); iy1 = np.maximum(a[1], B[:, 1]); iz1 = np.maximum(a[4], B[:, 4])
    ix2 = np.minimum(a[2], B[:, 2]); iy2 = np.minimum(a[3], B[:, 3]); iz2 = np.minimum(a[5], B[:, 5])
    inter = (np.clip(ix2 - ix1, 0, None)
             * np.clip(iy2 - iy1, 0, None)
             * np.clip(iz2 - iz1, 0, None))
    va = (a[2] - a[0]) * (a[3] - a[1]) * (a[5] - a[4])
    vb = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) * (B[:, 5] - B[:, 4])
    return inter / (va + vb - inter + 1e-9)


def gt_boxes(mask_path, pad=1, with_size=False):
    """Axis-aligned bounding boxes of each labelled lesion in a mask.

    Each connected integer label is treated as one lesion instance. Boxes are
    returned in ``[x1, y1, x2, y2, z1, z2]`` (voxel) order, padded by ``pad``
    voxels per side. With ``with_size=True`` also returns the largest physical
    extent (mm) of each lesion, for the size-stratified analysis.
    """
    m = sitk.ReadImage(mask_path)
    sx, sy, sz = m.GetSpacing()
    a = sitk.GetArrayFromImage(m)  # numpy axis order is [z, y, x]
    boxes, sizes = [], []
    for inst in np.unique(a):
        if inst == 0:
            continue
        zz, yy, xx = np.where(a == inst)
        boxes.append([xx.min() - pad, yy.min() - pad, xx.max() + 1 + pad,
                      yy.max() + 1 + pad, zz.min() - pad, zz.max() + 1 + pad])
        if with_size:
            sizes.append(max((xx.max() - xx.min() + 1) * sx,
                             (yy.max() - yy.min() + 1) * sy,
                             (zz.max() - zz.min() + 1) * sz))
    boxes = np.array(boxes, float) if boxes else np.zeros((0, 6))
    if with_size:
        return boxes, np.array(sizes, float)
    return boxes


def load_pred_boxes(pred_file, threshold):
    """Load and threshold the predicted boxes for one case.

    Returns an [N, 6] array in ``[x1, y1, x2, y2, z1, z2]`` order containing
    only predictions with confidence >= ``threshold``. Missing files -> empty.
    """
    if not os.path.exists(pred_file):
        return np.zeros((0, 6))
    with open(pred_file, "rb") as fh:
        pred = pickle.load(fh)
    boxes = pred["pred_boxes"][:, _BOX_REORDER]
    scores = pred["pred_scores"]
    return boxes[scores >= threshold]


def case_ids(count_csv_glob):
    """Case identifiers for one cohort, read from the nnDetection count CSV."""
    path = glob.glob(count_csv_glob)[0]
    with open(path) as fh:
        return [row["patient_id"] for row in csv.DictReader(fh)]


def lesion_detected(gt_box, pred_boxes, iou_thr=0.1):
    """True if any prediction overlaps ``gt_box`` at IoU >= ``iou_thr``."""
    return bool(len(pred_boxes)) and bool((iou3d(gt_box, pred_boxes) >= iou_thr).any())
