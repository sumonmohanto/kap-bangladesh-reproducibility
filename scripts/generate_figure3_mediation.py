#!/usr/bin/env python3
"""Generate Figure 3, the mediation association diagram, at 600 dpi.

Displayed coefficient estimates are the estimates reported in Table 11. The
mediation_reanalysis.py script reproduces the numerical estimates separately.
"""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figure3_mediation.png"


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    node_y, node_h, node_w = 3.25, 1.1, 2.45
    nodes = [(0.55, "Knowledge\ncomposite score"),
             (4.38, "Attitude\ncomposite score"),
             (8.20, "Reported practice\ncomposite score")]
    for x, label in nodes:
        ax.add_patch(FancyBboxPatch((x, node_y), node_w, node_h,
                     boxstyle="round,pad=0.03,rounding_size=0.08", linewidth=1.15,
                     edgecolor="#2D4A5B", facecolor="#F5F7F8"))
        ax.text(x + node_w / 2, node_y + node_h / 2, label, ha="center", va="center",
                fontsize=11, color="#172B36", linespacing=1.3)
    arrow_y = 3.80
    ax.add_patch(FancyArrowPatch((3.08, arrow_y), (4.30, arrow_y), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.25, color="#315D75"))
    ax.text(3.69, 4.62, "a = 0.550", ha="center", va="center", fontsize=10.5, color="#1D3B4B")
    ax.add_patch(FancyArrowPatch((6.91, arrow_y), (8.12, arrow_y), arrowstyle="-|>",
                                 mutation_scale=13, linewidth=1.25, color="#315D75"))
    ax.text(7.52, 4.62, "b = 0.091", ha="center", va="center", fontsize=10.5, color="#1D3B4B")
    path = MplPath([(2.55, 3.20), (2.95, 1.65), (7.85, 1.65), (8.20, 3.20)],
                   [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.2, color="#8A4F3E"))
    ax.text(5.37, 2.05, "Direct association c′ = 0.503", ha="center", va="center",
            fontsize=10.2, color="#733E31",
            bbox=dict(facecolor="white", edgecolor="none", pad=2.5))
    ax.text(5.6, 0.70,
            "Indirect association (a × b) = 0.050; 95% cluster-bootstrap CI: 0.011–0.090; p = 0.022",
            ha="center", va="center", fontsize=9.5, color="#243741")
    ax.text(5.6, 0.34, "Total association (c) = 0.553; proportion mediated = 9.04%",
            ha="center", va="center", fontsize=9.5, color="#243741")
    fig.subplots_adjust(left=0.025, right=0.975, top=0.97, bottom=0.05)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compress_level": 0}, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    if OUT.stat().st_size <= 1_000_000:
        raise RuntimeError(f"Figure PNG is not larger than 1 MB: {OUT.stat().st_size}")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes; 600 dpi)")


if __name__ == "__main__":
    main()
