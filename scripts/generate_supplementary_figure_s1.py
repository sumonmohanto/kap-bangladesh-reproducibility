#!/usr/bin/env python3
"""Generate Supplementary Figure S1 regression-diagnostic panels at 600 dpi."""
from pathlib import Path
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from score_and_regression import prepare_data

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "supplementary_figure_s1_diagnostics.png"
COVARS = (
    "C(age_grp, Treatment(reference='20-39')) + "
    "C(gender_grp, Treatment(reference='Female')) + "
    "C(family_grp, Treatment(reference='3-4')) + "
    "C(education_grp, Treatment(reference='Higher secondary')) + "
    "C(farm_size_grp, Treatment(reference='1-2')) + "
    "C(experience_grp, Treatment(reference='10orless')) + "
    "C(occupation_grp, Treatment(reference='Agriculture')) + "
    "C(income_grp, Treatment(reference='Low')) + "
    "C(training_grp, Treatment(reference='No'))"
)


def main():
    df, *_ = prepare_data()
    outcomes = [("knowledge_score", "Knowledge"),
                ("attitude_score", "Attitude"),
                ("practice_score", "Practice")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5,
                         "axes.titlesize": 9.5, "axes.labelsize": 8.5})
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    for j, (outcome, title) in enumerate(outcomes):
        fit = smf.ols(f"{outcome} ~ {COVARS}", data=df).fit()
        fitted, residuals = fit.fittedvalues, fit.resid
        ax = axes[0, j]
        ax.scatter(fitted, residuals, s=11, alpha=.4, color="#4477AA", edgecolors="none")
        ax.axhline(0, color="#333333", linewidth=.9, linestyle="--")
        ax.set_title(f"{title}: residuals vs fitted")
        ax.set_xlabel("Fitted score")
        ax.set_ylabel("OLS residual")
        ax.grid(color="#E2E5E9", linewidth=.45, alpha=.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax = axes[1, j]
        sm.qqplot(residuals, line="45", ax=ax, marker="o", markersize=2.2,
                  alpha=.5, color="#CC6677")
        ax.set_title(f"{title}: normal Q–Q plot")
        ax.set_xlabel("Theoretical quantiles")
        ax.set_ylabel("Ordered residuals")
        ax.grid(color="#E2E5E9", linewidth=.45, alpha=.75)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=600, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compress_level": 0}, metadata={"Software": "Matplotlib"})
    plt.close(fig)
    if OUT.stat().st_size <= 1_000_000:
        raise RuntimeError(f"Figure PNG is not larger than 1 MB: {OUT.stat().st_size}")
    print(f"Wrote {OUT} ({OUT.stat().st_size:,} bytes; 600 dpi)")


if __name__ == "__main__":
    main()
