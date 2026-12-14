"""Figure 3: detection and lesion-count performance per input configuration.

Grouped bar chart of the four reported metrics -- mAP, F1-score, CCC and
Spearman correlation -- for the seven DWI input configurations on the overall
test set, with 95% bootstrap confidence intervals as error bars.

Input is the per-model bootstrap summary written by ``evaluation.bootstrap``:

    python -m evaluation.bootstrap all        # writes bootstrap_summary_all.csv
    python figures/figure3_metric_bars.py [bootstrap_summary_all.csv] [out.png]

The ``mAP`` bar is the mean average precision over IoU 0.10-0.50 (the
manuscript's mAP definition), recomputed by ``evaluation.bootstrap``.
"""
import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    cfg.MODELS_ROOT, "bootstrap_summary_all.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else "Figure3_metric_bars.png"

# (key in CSV, axis label); order left-to-right within each configuration group
METRICS = [("map", "mAP"), ("f1", "F1-score"), ("ccc", "CCC"), ("spearman", "Spearman")]
LABELS = [r"$B_{50}$", r"$B_{800}$", "ADC", r"$B_{50}+B_{800}$",
          r"$B_{50}+\mathrm{ADC}$", r"$B_{800}+\mathrm{ADC}$",
          r"$B_{50}+B_{800}+\mathrm{ADC}$"]
COLORS = ["#4C72B0", "#55A868", "#C44E52", "#8172B3"]


def load(path):
    """{model: {metric: (mean, lo, hi)}} from a bootstrap summary CSV."""
    data = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            data.setdefault(r["model"], {})[r["metric"]] = (
                float(r["mean"]), float(r["ci_low"]), float(r["ci_high"]))
    return data


def main():
    data = load(CSV)
    models = [m for m in cfg.ORDER if m in data]
    x = np.arange(len(models))
    w = 0.2

    fig, ax = plt.subplots(figsize=(13, 6))
    for k, (mk, ml) in enumerate(METRICS):
        means = np.array([data[m][mk][0] for m in models])
        lo = np.array([data[m][mk][1] for m in models])
        hi = np.array([data[m][mk][2] for m in models])
        off = (k - (len(METRICS) - 1) / 2) * w
        ax.bar(x + off, means, w, color=COLORS[k], label=ml, zorder=3)
        ax.errorbar(x + off, means, yerr=[means - lo, hi - means], fmt="none",
                    ecolor="0.25", elinewidth=1.1, capsize=2.5, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(LABELS, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.yaxis.grid(True, color="0.88", zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{os.path.splitext(OUT)[0]}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {os.path.splitext(OUT)[0]}.png / .pdf")


if __name__ == "__main__":
    main()
