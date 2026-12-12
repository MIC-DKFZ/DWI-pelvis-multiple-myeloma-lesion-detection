"""Figure 4: pairwise comparison heatmaps across the seven input configurations.

For each of four metrics (F1-score, mAP, CCC, Spearman) an upper-triangular
7x7 heatmap shows the mean paired difference (row - column) between
configurations; a star marks comparisons that remain significant after
FDR correction (adjusted p < 0.05) and an open circle marks the rest.

Input is the pairwise bootstrap table ``bootstrap_comparison_all.csv`` with
columns: model_A, model_B, metric, mean_diff, ci_low, ci_high, p_raw, p_adj,
significant. Rows involving the T1 reference are ignored (DWI configs only).

    python figures/figure4_pairwise_heatmaps.py [in.csv] [out.png]
"""
import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402

CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    cfg.MODELS_ROOT, "bootstrap_comparison_all.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else "Figure4_pairwise_heatmaps.png"

ORDER = cfg.ORDER
LABELS = [r"$B_{50}$", r"$B_{800}$", "ADC", r"$B_{50}+B_{800}$",
          r"$B_{50}+\mathrm{ADC}$", r"$B_{800}+\mathrm{ADC}$",
          r"$B_{50}+B_{800}+\mathrm{ADC}$"]
METRICS = [("f1", "F1-Score"), ("ap", "mAP"), ("ccc", "CCC"),
           ("spearman", "Spearman")]
VMAX = 0.4

rows = list(csv.DictReader(open(CSV)))
idx = {(r["metric"], r["model_A"], r["model_B"]):
       (float(r["mean_diff"]), r["significant"] == "True") for r in rows}


def lookup(metric, a, b):
    """Return (value, significant) for (a - b), orienting the stored pair."""
    if (metric, a, b) in idx:
        d, s = idx[(metric, a, b)]
        return d, s
    if (metric, b, a) in idx:
        d, s = idx[(metric, b, a)]
        return -d, s
    return None, None


def main():
    n = len(ORDER)
    norm = TwoSlopeNorm(vmin=-VMAX, vcenter=0, vmax=VMAX)
    cmap = plt.cm.RdBu_r
    cmap.set_bad("white")
    fs_title, fs_tick, fs_mark, fs_cbar, fs_leg = 36, 25, 36, 26, 27

    fig, axes = plt.subplots(2, 2, figsize=(20, 21))
    axes = axes.ravel()
    im = None
    for ax, (mk, ml) in zip(axes, METRICS):
        M = np.full((n, n), np.nan)
        sig = np.zeros((n, n), bool)
        has = np.zeros((n, n), bool)
        for i in range(n):
            for j in range(n):
                if j > i:  # upper triangle: value = row_i - col_j
                    d, s = lookup(mk, ORDER[i], ORDER[j])
                    if d is not None:
                        M[i, j], sig[i, j], has[i, j] = d, s, True
        im = ax.imshow(M, cmap=cmap, norm=norm, aspect="equal")
        for i in range(n):  # grey diagonal
            ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, facecolor="0.82",
                                       edgecolor="white", lw=2, zorder=3))
        ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="minor", length=0)
        for i in range(n):
            for j in range(n):
                if has[i, j]:
                    dark = abs(M[i, j]) > 0.22
                    if sig[i, j]:
                        ax.text(j, i, "*", ha="center", va="center", fontsize=fs_mark,
                                fontweight="bold", color="white" if dark else "black",
                                zorder=4)
                    else:
                        ax.scatter(j, i, s=170, facecolors="none",
                                   edgecolors="white" if dark else "black",
                                   linewidths=2.2, zorder=4)
        ax.set_title(ml, fontsize=fs_title, fontweight="bold", pad=55)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.xaxis.set_ticks_position("top")
        ax.xaxis.set_label_position("top")
        ax.set_xticklabels(LABELS, rotation=45, ha="left", fontsize=fs_tick)
        ax.set_yticklabels(LABELS, fontsize=fs_tick)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)

    plt.subplots_adjust(left=0.08, right=0.80, top=0.93, bottom=0.08,
                        wspace=0.42, hspace=0.9)
    cax = fig.add_axes([0.9, 0.37, 0.015, 0.28])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Mean difference (row − column)", fontsize=fs_cbar)
    cbar.ax.tick_params(labelsize=fs_tick)
    fig.text(0.907, 0.665, "row higher", fontsize=fs_leg - 4, color="#b2182b",
             ha="center", va="bottom")
    fig.text(0.907, 0.355, "column higher", fontsize=fs_leg - 4, color="#2166ac",
             ha="center", va="top")
    fig.text(0.12, 0.035, "*", fontsize=fs_mark, fontweight="bold",
             ha="center", va="center")
    fig.text(0.14, 0.035, r"significant (FDR-corrected, $p_{adj}$ < 0.05)",
             fontsize=fs_leg, ha="left", va="center")
    axl = fig.add_axes([0.70, 0.025, 0.015, 0.02])
    axl.axis("off")
    axl.scatter(0.5, 0.5, s=200, facecolors="none", edgecolors="black", linewidths=2.2)
    fig.text(0.72, 0.035, "not significant", fontsize=fs_leg, ha="left", va="center")

    fig.savefig(OUT, dpi=200, bbox_inches="tight")
    fig.savefig(os.path.splitext(OUT)[0] + ".pdf", bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
