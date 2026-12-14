"""Supplementary Figure S2: FROC curves for the seven DWI input configurations.

Each curve is sensitivity as a function of the number of false positives per
image, computed on the overall test set from the consolidated box predictions
(see ``evaluation/froc.py``). Markers show sensitivity at the seven FPPI
operating points whose mean is the FROC score reported in the legend.

    python figures/figureS2_froc_curves.py [out.png]

No precomputed input is needed -- the curves are recomputed from the predictions
and reference masks that ``config.py`` points at.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as cfg  # noqa: E402
from evaluation import froc  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else "FigureS2_froc_curves.png"

LABELS = {"B50": r"$B_{50}$", "B800": r"$B_{800}$", "ADC": "ADC",
          "B50+B800": r"$B_{50}+B_{800}$", "B50+ADC": r"$B_{50}+\mathrm{ADC}$",
          "B800+ADC": r"$B_{800}+\mathrm{ADC}$",
          "B50+B800+ADC": r"$B_{50}+B_{800}+\mathrm{ADC}$"}
COLORS = plt.cm.tab10(np.linspace(0, 1, 10))


def main():
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, name in enumerate(cfg.ORDER):
        fppi, sens, pts, score = froc.full_curve(name)
        ax.step(fppi, sens, where="post", color=COLORS[i], lw=1.8,
                label=f"{LABELS[name]}  (FROC {score:.2f})")
        ax.plot(froc.FPPI_POINTS, pts, "o", color=COLORS[i], ms=4, zorder=5)

    ax.set_xscale("log", base=2)
    ax.set_xticks(froc.FPPI_POINTS)
    ax.set_xticklabels([f"{p:g}" for p in froc.FPPI_POINTS])
    ax.set_xlabel("False positives per image")
    ax.set_ylabel("Sensitivity")
    ax.set_ylim(0, 1.0)
    ax.grid(True, color="0.9", which="both")
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{os.path.splitext(OUT)[0]}.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {os.path.splitext(OUT)[0]}.png / .pdf")


if __name__ == "__main__":
    main()
