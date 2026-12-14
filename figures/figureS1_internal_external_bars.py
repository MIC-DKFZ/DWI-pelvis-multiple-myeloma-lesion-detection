"""Supplementary Figure S1: performance in the internal vs. external test set.

For each of the four reported metrics (mAP, F1-score, CCC, Spearman) a panel
shows, per input configuration, the point estimate with 95% bootstrap CI in the
internal and the external test cohort side by side.

Inputs are the per-cohort bootstrap summaries from ``evaluation.bootstrap``:

    python -m evaluation.bootstrap HD8_intern extern
    python figures/figureS1_internal_external_bars.py \
        [bootstrap_summary_HD8_intern.csv] [bootstrap_summary_extern.csv] [out.png]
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

INT_CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    cfg.MODELS_ROOT, "bootstrap_summary_HD8_intern.csv")
EXT_CSV = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    cfg.MODELS_ROOT, "bootstrap_summary_extern.csv")
OUT = sys.argv[3] if len(sys.argv) > 3 else "FigureS1_internal_external_bars.png"

METRICS = [("map", "mAP"), ("f1", "F1-score"), ("ccc", "CCC"), ("spearman", "Spearman")]
LABELS = [r"$B_{50}$", r"$B_{800}$", "ADC", r"$B_{50}+B_{800}$",
          r"$B_{50}+\mathrm{ADC}$", r"$B_{800}+\mathrm{ADC}$",
          r"$B_{50}+B_{800}+\mathrm{ADC}$"]
C_INT, C_EXT = "#0060AD", "#E1812C"


def load(path):
    data = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            data.setdefault(r["model"], {})[r["metric"]] = (
                float(r["mean"]), float(r["ci_low"]), float(r["ci_high"]))
    return data


def main():
    internal, external = load(INT_CSV), load(EXT_CSV)
    models = [m for m in cfg.ORDER if m in internal and m in external]
    x = np.arange(len(models))
    w = 0.38

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, (mk, ml) in zip(axes.ravel(), METRICS):
        for off, data, color, lab in [(-w / 2, internal, C_INT, "Internal"),
                                      (+w / 2, external, C_EXT, "External")]:
            means = np.array([data[m][mk][0] for m in models])
            lo = np.array([data[m][mk][1] for m in models])
            hi = np.array([data[m][mk][2] for m in models])
            ax.bar(x + off, means, w, color=color, label=lab, zorder=3)
            ax.errorbar(x + off, means, yerr=[means - lo, hi - means], fmt="none",
                        ecolor="0.25", elinewidth=1.0, capsize=2, zorder=4)
        ax.set_title(ml, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.yaxis.grid(True, color="0.88", zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{os.path.splitext(OUT)[0]}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {os.path.splitext(OUT)[0]}.png / .pdf")


if __name__ == "__main__":
    main()
