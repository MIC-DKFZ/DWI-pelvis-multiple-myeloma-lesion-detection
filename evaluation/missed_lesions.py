"""Lesion-level sensitivity and the fraction of patients with >=1 missed lesion.

For every input configuration this reports, per cohort (internal / external):
  * lesion-level sensitivity (detected reference lesions / all reference lesions)
  * the percentage of patients who have at least one missed lesion, with a
    patient-level bootstrap 95% CI (1000 resamples).

The "patients with >=1 missed lesion" row is what was added to Supplementary
Tables S2/S3 (reviewer request). Run from the repository root:

    python -m evaluation.missed_lesions
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from evaluation.detection_core import (  # noqa: E402
    gt_boxes, load_pred_boxes, case_ids, lesion_detected,
)

N_BOOT = 1000
RNG = np.random.default_rng(42)


def per_patient_flags(name, subset, all_lesions=True):
    """Per patient: (n_missed_lesions, had_any_missed) for one config/cohort."""
    task, thr = cfg.TASKS[name]
    labels = cfg.labels_dir(task, all_lesions)
    preds = cfg.predictions_dir(task)
    flags = []
    for case in case_ids(cfg.count_csv_glob(task, subset)):
        gt = gt_boxes(os.path.join(labels, f"{case}.nii.gz"))
        if len(gt) == 0:
            continue  # only count patients who actually have reference lesions
        pb = load_pred_boxes(os.path.join(preds, f"{case}_boxes.pkl"), thr)
        detected = sum(lesion_detected(g, pb) for g in gt)
        flags.append((len(gt), detected))
    return np.array(flags)


def main(all_lesions=True):
    gt = "all-lesions (unmasked) GT" if all_lesions else "VOI (masked) GT"
    print(f"# ground truth: {gt}")
    header = f"{'config':14s}  {'cohort':9s}  {'sensitivity':11s}  pts with >=1 missed [95% CI]"
    print(header)
    print("-" * len(header))
    for name in cfg.ORDER:
        for subset in cfg.SUBSETS:
            f = per_patient_flags(name, subset, all_lesions)
            n_les = f[:, 0].sum()
            sens = f[:, 1].sum() / n_les if n_les else float("nan")
            missed = (f[:, 1] < f[:, 0]).astype(float)   # 1 if patient has any missed lesion
            pct = 100 * missed.mean()
            boot = [100 * missed[RNG.integers(0, len(missed), len(missed))].mean()
                    for _ in range(N_BOOT)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(f"{name:14s}  {subset:9s}  {sens:11.2f}  {pct:4.0f}% [{lo:.0f}, {hi:.0f}]")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--all-lesions", dest="all_lesions", action="store_true", default=True,
                   help="score against the unmasked 'all lesions' GT "
                        "(labelsTs_all_lesions); this is the default")
    p.add_argument("--masked", dest="all_lesions", action="store_false",
                   help="score against the masked VOI GT (labelsTs) instead")
    main(all_lesions=p.parse_args().all_lesions)
