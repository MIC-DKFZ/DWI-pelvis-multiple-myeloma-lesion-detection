"""F2-optimal operating-threshold selection.

The per-configuration operating thresholds in ``config.TASKS`` were not chosen
by hand: for every input configuration the confidence threshold was selected on
the cross-validation (held-out fold) predictions as the value that maximises the
**F2-score**, which weights sensitivity above precision and therefore favours
not missing lesions. This script reproduces that selection and prints, for each
configuration, the chosen threshold next to the value stored in ``config.TASKS``.

Method (identical across configurations):

1.  For each candidate confidence threshold, pool TP/FP/FN over all validation
    patients and compute
    ``F2 = 5 * precision * sensitivity / (4 * precision + sensitivity)``.
2.  Pick the threshold with the highest F2.

Inputs are the per-threshold CSVs nnDetection's analysis writes under each
model's ``val_analysis`` directory (see ``config.val_analysis_dir``): no
re-inference is required. Running this reproduces the stored thresholds exactly
for every configuration whose ``val_analysis`` is available in the model tree.

Run from the repository root:

    python -m evaluation.thresholds
"""
import os
import sys
import csv
import glob

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402


def _f2_per_threshold(analysis_dir):
    """Pooled F2 at every swept confidence threshold.

    Pools TP/FP/FN over all validation patients at each threshold. Returns a
    list of ``(threshold, f2, sensitivity, precision)`` and the patient count.
    """
    rows, n_patients = [], None
    pattern = os.path.join(analysis_dir, "per_patient_metrics",
                           "tp_fp_fn_per_patient_*.csv")
    for f in sorted(glob.glob(pattern)):
        thr = float(os.path.basename(f)[len("tp_fp_fn_per_patient_"):-len(".csv")])
        tp = fp = fn = 0
        n = 0
        with open(f) as fh:
            for r in csv.DictReader(fh):
                tp += int(r["tp"]); fp += int(r["fp"]); fn += int(r["fn"])
                n += 1
        n_patients = n
        sens = tp / (tp + fn) if (tp + fn) else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        den = 4 * prec + sens
        f2 = (5 * prec * sens / den) if (den and den == den) else float("nan")
        rows.append((thr, f2, sens, prec))
    return rows, n_patients


def optimal_threshold(task):
    """F2-optimal confidence threshold for one task folder.

    Returns ``((threshold, f2, sens, prec), n_patients)`` or ``None`` if the
    ``val_analysis`` directory for this task is not present in the model tree.
    """
    analysis = cfg.val_analysis_dir(task)
    if not glob.glob(os.path.join(analysis, "per_patient_metrics",
                                  "tp_fp_fn_per_patient_*.csv")):
        return None
    rows, n_patients = _f2_per_threshold(analysis)
    best = max(rows, key=lambda r: (r[1] if r[1] == r[1] else -1.0))
    return best, n_patients


def main():
    print(f"{'config':14s} {'chosen':>8s} {'stored':>8s}  {'F2':>6s} "
          f"{'sens':>6s} {'prec':>6s}  n")
    for name in cfg.ORDER:
        task, stored = cfg.TASKS[name]
        res = optimal_threshold(task)
        if res is None:
            print(f"{name:14s} {'   --':>8s} {stored:8.3f}  "
                  f"{'(val_analysis not in model tree)':>38s}")
            continue
        (thr, f2, sens, prec), n = res
        flag = "" if abs(thr - stored) < 1e-6 else "  <-- differs"
        print(f"{name:14s} {thr:8.3f} {stored:8.3f}  {f2:6.3f} "
              f"{sens:6.3f} {prec:6.3f}  {n}{flag}")


if __name__ == "__main__":
    main()
