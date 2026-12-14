"""Patient-level bootstrap of detection / lesion-count metrics.

This is the engine behind the confidence intervals and the pairwise
significance testing in the paper. For each input configuration it computes,
on every bootstrap resample of the test patients, four metrics:

* ``f1``       -- lesion-level F1 at the configuration's operating threshold.
                  Matching is greedy 1:1: predictions are taken in descending
                  confidence, each matches the best still-unclaimed lesion at
                  IoU >= 0.1, so only the single highest-confidence box on a
                  lesion is a TP and any further boxes on it are FPs.
* ``ccc``      -- concordance correlation of per-patient predicted vs. true
                  lesion counts
* ``spearman`` -- Spearman correlation of the same counts
* ``ap``       -- average precision at IoU 0.1 (same greedy 1:1 matching; the
                  input to the pairwise comparison heatmap)

The manuscript's ``mAP`` (AP averaged over IoU 0.10-0.50) is NOT recomputed
here: it is read straight from nnDetection's own bootstrapped metrics
(``results_boxes_iqr_boot.json``) and written into the summary CSV as the
``map`` metric, so the figures show nnDetection's authoritative value and CI.

Resampling is at the patient (cluster) level -- patients are drawn with
replacement and all of a patient's lesions move together -- so within-patient
correlation is preserved in every interval. 1,000 resamples, fixed seed.

Two CSVs are written next to the models (``config.MODELS_ROOT``):

* ``bootstrap_summary_<cohort>.csv`` -- per-model mean and 95% CI for each
  metric; the input to the bar charts (``figures/figure3_metric_bars.py`` and
  ``figures/figureS1_internal_external_bars.py``).
* ``bootstrap_comparison_<cohort>.csv`` -- for every pair of configurations and
  every metric, the mean paired difference, its 95% CI, the two-sided empirical
  bootstrap p-value and its Benjamini-Hochberg-adjusted value within each metric
  (21 comparisons per metric); the input to ``figures/figure4_pairwise_heatmaps.py``.

Matching and box conventions are those of ``evaluation/detection_core.py``
(reference boxes from the label masks, padded one voxel per side; IoU >= 0.1).

Run from the repository root:

    python -m evaluation.bootstrap                 # cohort "all"
    python -m evaluation.bootstrap HD8_intern extern
"""
import os
import sys
import csv
import json
import pickle
from itertools import combinations

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from evaluation.detection_core import gt_boxes, iou3d  # noqa: E402

# Where the CSVs are written. Defaults to the current working directory so a
# re-run never overwrites the published tables shipped under config.MODELS_ROOT;
# override with: export DWI_RESULTS_DIR=/your/output/dir
OUT_DIR = os.environ.get("DWI_RESULTS_DIR", os.getcwd())

ITERATIONS = 1000
IQR = 0.95
SEED = 42
IOU_THR = 0.1                                # IoU for greedy lesion matching (F1 and AP)
METRICS = ["f1", "ap", "ccc", "spearman"]    # bootstrapped here; mAP comes from nnDetection
NNDET_MAP_KEY = "mAP_IoU_0.10_0.50_0.05"     # key in nnDetection's results JSON
_BOX_REORDER = [4, 1, 5, 3, 0, 2]  # nnDetection [z1,y1,z2,y2,x1,x2] -> [x1,y1,x2,y2,z1,z2]


def ccc(x, y):
    """Lin's concordance correlation coefficient."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(), y.var()
    cov = np.mean((x - mx) * (y - my))
    den = vx + vy + (mx - my) ** 2
    return (2 * cov / den) if den > 0 else np.nan


def spearman(x, y):
    """Spearman rho without a SciPy dependency (average ranks)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) < 2:
        return np.nan

    def rank(v):
        order = v.argsort()
        r = np.empty(len(v), float)
        r[order] = np.arange(len(v))
        # average tied ranks
        _, inv, counts = np.unique(v, return_inverse=True, return_counts=True)
        csum = np.cumsum(counts)
        start = csum - counts
        avg = (start + csum - 1) / 2.0
        return avg[inv]
    rx, ry = rank(x), rank(y)
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _cohort_cases(task, cohort):
    subsets = cfg.SUBSETS if cohort == "all" else (cohort,)
    ids = []
    for s in subsets:
        path = __import__("glob").glob(cfg.count_csv_glob(task, s))[0]
        with open(path) as fh:
            ids += [r["patient_id"] for r in csv.DictReader(fh)]
    return ids


def _load_model(name, cohort, all_lesions=True):
    """Per-case (gt_boxes, pred_boxes, pred_scores) for one configuration."""
    task, _ = cfg.TASKS[name]
    labels = cfg.labels_dir(task, all_lesions)
    preds = cfg.predictions_dir(task)
    cache = {}
    for case in _cohort_cases(task, cohort):
        gt = gt_boxes(os.path.join(labels, f"{case}.nii.gz"))
        pf = os.path.join(preds, f"{case}_boxes.pkl")
        if os.path.exists(pf):
            with open(pf, "rb") as fh:
                raw = pickle.load(fh)
            boxes = raw["pred_boxes"][:, _BOX_REORDER]
            scores = np.asarray(raw["pred_scores"], float)
        else:
            boxes = np.zeros((0, 6)); scores = np.zeros((0,))
        cache[case] = (gt, boxes, scores)
    return cache


def _nndet_map(task, cohort, all_lesions=True):
    """nnDetection's authoritative mAP (point + 95% bootstrap CI) for a config.

    Reads ``mAP_IoU_0.10_0.50_0.05`` from nnDetection's own bootstrapped metrics
    and returns ``(mean, ci_low, ci_high)``, or ``None`` when the evaluation is
    absent for that cohort.
    """
    path = cfg.nndet_results_iqr_json(task, cohort, all_lesions)
    if path is None:
        return None
    with open(path) as fh:
        v = json.load(fh).get(NNDET_MAP_KEY)
    if not isinstance(v, dict):
        return None
    return v["mean"], v["iqr_low"], v["iqr_high"]


def _case_stats(cache, thr):
    """Per-case quantities that do not change across bootstrap resamples.

    Matching is greedy 1:1. Predictions are ordered by descending confidence and
    each claims the best not-yet-claimed reference lesion at IoU >= ``IOU_THR``;
    ``ap_flags[i]`` marks whether the i-th prediction (in that order) is such a
    true positive. So on a lesion with several overlapping boxes only the single
    highest-confidence box is a TP and the rest are FPs. F1 counts at the
    operating threshold reuse those flags restricted to the kept (top-scoring)
    boxes; count-correlation inputs are the raw lesion counts -- reference
    lesions vs. retained predictions.

    Precomputing these once turns each of the 1,000 resamples into cheap array
    arithmetic instead of repeated IoU evaluation.
    """
    stats = {}
    for case, (gt, boxes, scores) in cache.items():
        if len(boxes) == 0 or len(gt) == 0:
            order = np.argsort(-scores)
            ap_scores = scores[order]
            ap_flags = np.zeros(len(ap_scores), bool)
        else:
            order = np.argsort(-scores)
            ap_scores = scores[order]
            ap_flags = np.zeros(len(order), bool)
            matched = set()
            for pos, i in enumerate(order):
                ious = iou3d(boxes[i], gt); j = int(ious.argmax())
                if ious[j] >= IOU_THR and j not in matched:
                    ap_flags[pos] = True; matched.add(j)
        # F1 at the operating threshold: kept boxes are the top-scoring prefix of
        # the descending-score order, so their greedy TP flags are ap_flags[:keep_n].
        keep_n = int((ap_scores >= thr).sum())
        tp = int(ap_flags[:keep_n].sum())
        fp = keep_n - tp
        fn = len(gt) - tp
        stats[case] = (tp, fp, fn, len(gt), keep_n, ap_scores, ap_flags)
    return stats


_REC_THRESHOLDS = np.linspace(0, 1, 101)


def _ap_from_sorted(tp_sorted, total_gt):
    """101-point interpolated AP from TP flags already in descending-score order.

    Uses the standard precision-envelope formulation (reverse cumulative max of
    precision, then one ``searchsorted`` over the monotonic recall) so a full AP
    costs O(n log n) instead of 101 masked reductions -- identical values, much
    faster when the same curve is evaluated at nine IoU thresholds.
    """
    if total_gt == 0 or len(tp_sorted) == 0:
        return np.nan
    cum_tp = np.cumsum(tp_sorted); cum_fp = np.cumsum(~tp_sorted)
    prec = cum_tp / (cum_tp + cum_fp); rec = cum_tp / total_gt    # rec is non-decreasing
    prec_env = np.maximum.accumulate(prec[::-1])[::-1]            # max precision at recall >= r
    idx = np.searchsorted(rec, _REC_THRESHOLDS, side="left")
    vals = np.where(idx < len(prec_env), prec_env[np.clip(idx, 0, len(prec_env) - 1)], 0.0)
    return float(vals.mean())


def run(cohort="all", iterations=ITERATIONS, seed=SEED, all_lesions=True):
    models = [m for m in cfg.ORDER if m in cfg.TASKS]
    caches = {name: _load_model(name, cohort, all_lesions) for name in models}
    common = sorted(set.intersection(*[set(c) for c in caches.values()]))
    print(f"[{cohort}] {len(models)} configs, {len(common)} common patients, "
          f"{iterations} resamples")

    # Precompute per-model arrays aligned to the common patient order.
    S = {}
    for name in models:
        st = _case_stats(caches[name], cfg.TASKS[name][1])
        S[name] = {
            "tp": np.array([st[c][0] for c in common], float),
            "fp": np.array([st[c][1] for c in common], float),
            "fn": np.array([st[c][2] for c in common], float),
            "gtc": np.array([st[c][3] for c in common], float),    # reference lesion count
            "predc": np.array([st[c][4] for c in common], float),  # retained prediction count
            "ngt": np.array([st[c][3] for c in common], float),    # AP denominator
            "ap_scores": [st[c][5] for c in common],
            "ap_flags": [st[c][6] for c in common]}

    rng = np.random.default_rng(seed)
    n = len(common)
    dist = {m: {k: [] for k in METRICS} for m in models}
    for _ in range(iterations):
        idx = rng.integers(0, n, n)  # one resample, shared across models (paired)
        for name in models:
            s = S[name]
            tp = s["tp"][idx].sum(); fp = s["fp"][idx].sum(); fn = s["fn"][idx].sum()
            den = 2 * tp + fp + fn
            gtc = s["gtc"][idx]; predc = s["predc"][idx]
            total_gt = s["ngt"][idx].sum()
            scores = np.concatenate([s["ap_scores"][i] for i in idx])
            flags = np.concatenate([s["ap_flags"][i] for i in idx])
            flags = flags[np.argsort(-scores)]
            dist[name]["f1"].append((2 * tp / den) if den else np.nan)
            dist[name]["ap"].append(_ap_from_sorted(flags, total_gt))   # AP @ IoU 0.1
            dist[name]["ccc"].append(ccc(gtc, predc))
            dist[name]["spearman"].append(spearman(gtc, predc))

    q_lo, q_hi = 0.5 - IQR / 2, 0.5 + IQR / 2

    sfx = "" if all_lesions else "_masked"
    summary = os.path.join(OUT_DIR, f"bootstrap_summary_{cohort}{sfx}.csv")
    with open(summary, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "metric", "mean", "ci_low", "ci_high"])
        for name in models:
            for k in METRICS:
                a = np.asarray(dist[name][k], float); a = a[~np.isnan(a)]
                w.writerow([name, k, f"{a.mean():.6f}",
                            f"{np.quantile(a, q_lo):.6f}", f"{np.quantile(a, q_hi):.6f}"])
            # mAP is nnDetection's own value + CI, not bootstrapped here
            m = _nndet_map(cfg.TASKS[name][0], cohort, all_lesions)
            if m is not None:
                w.writerow([name, "map", f"{m[0]:.6f}", f"{m[1]:.6f}", f"{m[2]:.6f}"])
            else:
                print(f"  (no nnDetection mAP for {name} / {cohort})")
    print(f"  wrote {summary}")

    try:
        from statsmodels.stats.multitest import multipletests
        bh = lambda p: multipletests(p, method="fdr_bh", alpha=0.05)[:2]
    except ImportError:
        bh = None

    rows = []
    for a, b in combinations(models, 2):
        for k in METRICS:
            d = np.asarray(dist[a][k], float) - np.asarray(dist[b][k], float)
            d = d[~np.isnan(d)]
            if len(d) == 0:
                lo = hi = p = np.nan
            else:
                lo, hi = np.quantile(d, q_lo), np.quantile(d, q_hi)
                p = min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))
            rows.append({"model_A": a, "model_B": b, "metric": k,
                         "mean_diff": float(np.mean(d)) if len(d) else np.nan,
                         "ci_low": float(lo), "ci_high": float(hi), "p_raw": float(p)})
    for k in METRICS:
        idx = [i for i, r in enumerate(rows) if r["metric"] == k]
        praw = [rows[i]["p_raw"] for i in idx]
        if bh is not None:
            reject, padj = bh(praw)
        else:
            reject, padj = [False] * len(idx), praw
        for i, pj, rj in zip(idx, padj, reject):
            rows[i]["p_adj"] = float(pj); rows[i]["significant"] = bool(rj)

    comparison = os.path.join(OUT_DIR, f"bootstrap_comparison_{cohort}{sfx}.csv")
    with open(comparison, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model_A", "model_B", "metric", "mean_diff",
                                           "ci_low", "ci_high", "p_raw", "p_adj", "significant"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"  wrote {comparison}")


def main(cohorts=None, all_lesions=True):
    for c in (cohorts or ["all"]):
        run(c, all_lesions=all_lesions)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="patient-level bootstrap of detection metrics")
    p.add_argument("cohorts", nargs="*", default=["all"],
                   help="cohorts to run: all, HD8_intern, extern (default: all)")
    p.add_argument("--all-lesions", dest="all_lesions", action="store_true", default=True,
                   help="score against the unmasked 'all lesions' GT (default); "
                        "writes unsuffixed bootstrap_*_<cohort>.csv")
    p.add_argument("--masked", dest="all_lesions", action="store_false",
                   help="score against the masked VOI GT; writes *_masked.csv")
    a = p.parse_args()
    main(cohorts=a.cohorts or ["all"], all_lesions=a.all_lesions)
