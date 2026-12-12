"""Publication-style static figures generated during `make pipeline`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.stats import POPULATION_DISPLAY, POPULATION_ORDER

COLOR_YES = "#0F766E"   # deep teal (responders)
COLOR_NO = "#B84A39"    # muted rust (non-responders)
COLOR_REF = "#64748B"   # slate gray (healthy reference)
COLOR_INK = "#1E293B"
COLOR_GRID = "#E2E8F0"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.labelcolor": COLOR_INK,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def _format_p(p: float) -> str:
    if p < 0.001:
        return f"p = {p:.1e}"
    return f"p = {p:.3f}"


def save_part3_boxplot(
    enriched_df: pd.DataFrame,
    stats_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save Part 3 responder vs non-responder boxplot across all 5 immune populations."""
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 4.3), dpi=200)
    rng = np.random.default_rng(42)

    stats_lookup = stats_df.set_index("population").to_dict(orient="index")

    for ax, pop in zip(axes, POPULATION_ORDER):
        sub = enriched_df[enriched_df["population"] == pop]
        yes_vals = sub[sub["response"] == "yes"]["percentage"].to_numpy()
        no_vals = sub[sub["response"] == "no"]["percentage"].to_numpy()

        bp = ax.boxplot(
            [no_vals, yes_vals],
            positions=[0, 1],
            widths=0.46,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 1.6},
            whiskerprops={"color": "#475569", "linewidth": 1.0},
            capprops={"color": "#475569", "linewidth": 1.0},
        )
        bp["boxes"][0].set(facecolor="#F6DDD9", edgecolor=COLOR_NO, linewidth=1.2)
        bp["boxes"][1].set(facecolor="#D2ECE9", edgecolor=COLOR_YES, linewidth=1.2)

        # Light subsampled strip points to show dispersion without overplotting 1,968 dots
        for pos, vals, color in ((0, no_vals, COLOR_NO), (1, yes_vals, COLOR_YES)):
            idx = rng.choice(len(vals), size=min(180, len(vals)), replace=False)
            jitter = rng.uniform(-0.14, 0.14, size=len(idx))
            ax.scatter(
                pos + jitter,
                vals[idx],
                s=8,
                alpha=0.22,
                color=color,
                edgecolors="none",
                zorder=2,
            )

        row = stats_lookup[pop]
        y_max = max(np.percentile(yes_vals, 99), np.percentile(no_vals, 99))
        y_min = min(np.percentile(yes_vals, 1), np.percentile(no_vals, 1))
        span = y_max - y_min
        ax.set_ylim(y_min - 0.08 * span, y_max + 0.24 * span)

        bracket_y = y_max + 0.05 * span
        ax.plot([0, 0, 1, 1], [bracket_y, bracket_y + 0.025 * span, bracket_y + 0.025 * span, bracket_y], color="#475569", lw=0.9)
        sig_flag = " *" if row["q_welch"] < 0.05 else ""
        ax.text(
            0.5,
            bracket_y + 0.04 * span,
            f"MWU {_format_p(row['p_mwu'])}\nWelch {_format_p(row['p_welch'])}{sig_flag}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=COLOR_INK if sig_flag else "#475569",
            fontweight="bold" if sig_flag else "normal",
        )

        ax.set_title(POPULATION_DISPLAY[pop], fontsize=10, fontweight="bold", pad=8)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Non-resp.", "Resp."], fontsize=8.8)
        ax.yaxis.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Relative frequency (% of total cells)")
    fig.suptitle(
        "Melanoma PBMC (Miraclib): Immune Cell Relative Frequencies by Treatment Response",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        "Pooled across days 0, 7, and 14 (n = 993 responder, n = 975 non-responder samples; 656 subjects). * BH-FDR q < 0.05 (Welch).",
        ha="center",
        fontsize=8.2,
        color="#475569",
    )
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_longitudinal_trajectories(
    wide_mel: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot mean +/- 95% CI relative frequency trajectories at days 0, 7, and 14."""
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.6), dpi=200, sharex=True)
    tps = [0, 7, 14]

    for ax, pop in zip(axes, POPULATION_ORDER):
        col = f"{pop}_pct"
        for resp, color, label in (("no", COLOR_NO, "Non-responders"), ("yes", COLOR_YES, "Responders")):
            sub = wide_mel[wide_mel["response"] == resp]
            means, ci95 = [], []
            for tp in tps:
                vals = sub[sub["time_from_treatment_start"] == tp][col].to_numpy()
                means.append(vals.mean())
                ci95.append(1.96 * vals.std(ddof=1) / np.sqrt(len(vals)))
            ax.errorbar(
                tps,
                means,
                yerr=ci95,
                fmt="-o",
                color=color,
                linewidth=1.8,
                markersize=5,
                capsize=3.5,
                label=label,
            )
        ax.set_title(POPULATION_DISPLAY[pop], fontsize=9.8, fontweight="bold")
        ax.set_xticks(tps)
        ax.set_xticklabels(["Day 0", "Day 7", "Day 14"], fontsize=8.5)
        ax.yaxis.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Mean relative frequency (%) +/- 95% CI")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, bbox_to_anchor=(0.98, 0.99))
    fig.suptitle(
        "Longitudinal Immune Composition Trajectories (Melanoma PBMC, Miraclib)",
        fontsize=11,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.90))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_cellularity_and_dispersion_plot(
    wide_all: pd.DataFrame,
    out_path: Path,
) -> None:
    """Two-panel baseline figure contrasting total cellularity and Aitchison dispersion."""
    t0 = wide_all[
        (wide_all["condition"] == "melanoma")
        & (wide_all["sample_type"] == "PBMC")
        & (wide_all["treatment"] == "miraclib")
        & (wide_all["time_from_treatment_start"] == 0)
    ]
    healthy = wide_all[
        (wide_all["condition"] == "healthy") & (wide_all["sample_type"] == "PBMC")
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=200)

    for ax, col, title, ylabel in (
        (ax1, "total_count", "A. Baseline Total Immune Cellularity (Day 0)", "Total cell count"),
        (
            ax2,
            "aitchison_dist",
            "B. Baseline Compositional Dispersion (Day 0)",
            "Aitchison distance from healthy PBMC centroid",
        ),
    ):
        groups = [
            healthy[col].to_numpy(),
            t0[t0["response"] == "no"][col].to_numpy(),
            t0[t0["response"] == "yes"][col].to_numpy(),
        ]
        bp = ax.boxplot(
            groups,
            positions=[0, 1, 2],
            widths=0.48,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#0F172A", "linewidth": 1.6},
        )
        fills = [("#E2E8F0", COLOR_REF), ("#F6DDD9", COLOR_NO), ("#D2ECE9", COLOR_YES)]
        for box, (fc, ec) in zip(bp["boxes"], fills):
            box.set(facecolor=fc, edgecolor=ec, linewidth=1.2)

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Healthy\nPBMC", "Non-resp.\n(Day 0)", "Responders\n(Day 0)"])
        from scipy import stats as _scipy_stats

        u_stat, p_mwu = _scipy_stats.mannwhitneyu(groups[2], groups[1], alternative="two-sided")
        auc = u_stat / (len(groups[2]) * len(groups[1]))
        ax.set_title(
            f"{title}\n(Resp. vs. Non-resp.: MWU {_format_p(float(p_mwu))}, AUC = {auc:.3f})",
            fontsize=9.5,
            fontweight="bold",
            pad=8,
        )
        ax.set_ylabel(ylabel)
        ax.yaxis.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Baseline Signals Masked by Univariate Relative Percentages (Melanoma PBMC, Miraclib)",
        fontsize=11,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_roc_comparison_plot(
    modeling_results: dict[str, Any],
    out_path: Path,
) -> None:
    """Save 5-fold subject-level CV ROC curves across progressive feature sets."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    palette = ["#94A3B8", "#D97706", "#2563EB", "#0F766E"]

    roc_curves = modeling_results["roc_curves"]
    for (label, curve), color in zip(roc_curves.items(), palette):
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            color=color,
            linewidth=2.0,
            label=f"{label} (AUC = {curve['auc']:.3f})",
        )

    ax.plot([0, 1], [0, 1], linestyle="--", color="#CBD5E1", linewidth=1.1, label="Chance (AUC = 0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(
        "Subject-Level 5-Fold CV ROC Curves (Melanoma PBMC, Miraclib)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax.grid(True, color=COLOR_GRID, linestyle="--", linewidth=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
