#!/usr/bin/env python3
"""Generate the manuscript's journal-ready Figure 2 at 600 dpi from released data."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "deidentified_survey.csv"
OUT = ROOT / "results" / "figure2_kap_score_distributions.png"


def main():
    df = pd.read_csv(DATA)
    knowledge_cols = [next(c for c in df.columns if c.startswith(f"A_S{i}_Knowledge_")) for i in range(1, 14)]
    attitude_cols = [c for c in df.columns if c.startswith("B_S") and "_Att_" in c]
    practice_cols = [c for c in df.columns if c.startswith("C_S") and "_Prac_" in c]
    if len(df) != 550 or len(knowledge_cols) != 13 or len(attitude_cols) != 10 or len(practice_cols) != 12:
        raise ValueError("Unexpected data dimensions or item counts")
    df["knowledge_score"] = df[knowledge_cols].apply(pd.to_numeric, errors="raise").eq(1).sum(axis=1)
    df["attitude_score"] = df[attitude_cols].apply(pd.to_numeric, errors="raise").sum(axis=1)
    df["practice_score"] = df[practice_cols].apply(pd.to_numeric, errors="raise").sum(axis=1)
    specs = [
        ("knowledge_score", "Knowledge", (0, 13), np.arange(0, 14), "#4477AA"),
        ("attitude_score", "Attitude", (10, 50), np.arange(10, 51), "#228833"),
        ("practice_score", "Practice", (0, 48), np.arange(0, 49), "#CC6677"),
    ]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.titlesize": 10, "axes.labelsize": 9})
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), constrained_layout=True)
    for i, (ax, (column, label, score_range, positions, color)) in enumerate(zip(axes, specs)):
        scores = df[column].astype(int)
        counts = scores.value_counts().reindex(positions, fill_value=0)
        ax.bar(positions, counts.values, width=0.82, color=color, alpha=0.9,
               edgecolor="white", linewidth=0.4)
        ax.axvline(scores.mean(), color="#222222", linestyle="--", linewidth=1.1, label="Mean")
        ax.set_title(f"{label}\nMean = {scores.mean():.2f}; SD = {scores.std(ddof=1):.2f}", pad=7)
        ax.set_xlim(score_range[0] - 0.6, score_range[1] + 0.6)
        ax.set_xlabel("Composite score")
        ax.grid(axis="y", color="#D9DEE5", linewidth=0.55, alpha=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if i == 0:
            ax.set_ylabel("Respondents (n)")
            ax.set_xticks([0, 2, 4, 6, 8, 10, 12, 13])
            ax.legend(frameon=False, loc="upper right")
        elif i == 1:
            ax.set_xticks([10, 20, 30, 40, 50])
        else:
            ax.set_xticks([0, 10, 20, 30, 40, 48])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compress_level": 0}, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    if OUT.stat().st_size <= 1_000_000:
        raise RuntimeError(f"Figure PNG is not larger than 1 MB: {OUT.stat().st_size}")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes; 600 dpi)")


if __name__ == "__main__":
    main()
