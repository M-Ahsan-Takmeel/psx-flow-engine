"""Publication-quality heatmaps for the PSX flow/regime results.

Designed for headless Chromebook Linux: the Agg backend is selected before
pyplot is imported.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D

BACKGROUND = "#0F172A"
PANEL_BACKGROUND = "#111C33"
TEXT = "#F8FAFC"
MUTED = "#CBD5E1"
ACCENT = "#38BDF8"
DIVIDERS = "#0F172A"

DIVERGING = LinearSegmentedColormap.from_list(
    "psx_diverging",
    ["#991B1B", "#DC2626", "#334155", "#059669", "#10B981"],
)

DEFAULT_OUTPUT = "output/psx_fipi_lipi_heatmap.png"


def _stars(pvalue: float) -> str:
    if pvalue is None or not np.isfinite(pvalue):
        return ""
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return ""


def _symmetric_norm(values: np.ndarray) -> TwoSlopeNorm:
    finite = values[np.isfinite(values)]
    vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    return TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)


def _style_axis(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(PANEL_BACKGROUND)
    ax.set_title(
        title,
        loc="left",
        color=TEXT,
        fontsize=14.5,
        fontweight="bold",
        pad=16,
        linespacing=1.15,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="both", colors=MUTED, length=0, pad=6)
    ax.set_xticklabels(
        ax.get_xticklabels(),
        rotation=32,
        ha="right",
        rotation_mode="anchor",
        color=MUTED,
        fontsize=9.5,
    )
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, color=MUTED, fontsize=10)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _style_colorbar(ax: plt.Axes, label: str) -> None:
    colorbar = ax.collections[0].colorbar
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(colors=MUTED, length=0, labelsize=9)
    colorbar.set_label(label, color=MUTED, fontsize=10, labelpad=10)


def plot_linkedin_heatmap(
    ic_matrix: pd.DataFrame,
    pval_matrix: pd.DataFrame,
    exit_liquidity_matrix: pd.DataFrame,
    output_path: str | Path = DEFAULT_OUTPUT,
) -> Path:
    """Render the two-panel IC / distribution-regime heatmap.

    IC significance stars use ``ic_matrix.attrs["pvalues"]`` when available
    (the Spearman p-values from :mod:`src.models`), otherwise the supplied
    ``pval_matrix``.
    """
    if ic_matrix.empty or exit_liquidity_matrix.empty:
        raise ValueError("Both IC and exit-liquidity matrices must be non-empty.")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    ic_pvalues = ic_matrix.attrs.get("pvalues")
    if not isinstance(ic_pvalues, pd.DataFrame):
        ic_pvalues = pval_matrix
    ic_pvalues = ic_pvalues.reindex(index=ic_matrix.index, columns=ic_matrix.columns)

    # Keep both panels on the same display-cohort rows for a clean comparison.
    exit_rows = [cohort for cohort in ic_matrix.index if cohort in exit_liquidity_matrix.index]
    exit_view = exit_liquidity_matrix.reindex(
        index=exit_rows, columns=ic_matrix.columns
    )

    ic_values = ic_matrix.to_numpy(dtype="float64")
    pvalues = ic_pvalues.to_numpy(dtype="float64")
    ic_labels = np.empty(ic_values.shape, dtype=object)
    for row in range(ic_values.shape[0]):
        for col in range(ic_values.shape[1]):
            value = ic_values[row, col]
            if not np.isfinite(value):
                ic_labels[row, col] = "—"
            else:
                ic_labels[row, col] = f"{value:.2f}{_stars(pvalues[row, col])}"

    exit_values = exit_view.to_numpy(dtype="float64")
    exit_labels = np.empty(exit_values.shape, dtype=object)
    for row in range(exit_values.shape[0]):
        for col in range(exit_values.shape[1]):
            value = exit_values[row, col]
            exit_labels[row, col] = "—" if not np.isfinite(value) else f"{value:+.4f}"

    fig = plt.figure(figsize=(16, 9), facecolor=BACKGROUND)
    grid = fig.add_gridspec(
        1,
        2,
        left=0.135,
        right=0.935,
        top=0.775,
        bottom=0.245,
        wspace=0.62,
    )
    left_ax = fig.add_subplot(grid[0, 0])
    right_ax = fig.add_subplot(grid[0, 1])

    sns.heatmap(
        ic_matrix,
        ax=left_ax,
        cmap=DIVERGING,
        norm=_symmetric_norm(ic_values),
        annot=ic_labels,
        fmt="",
        annot_kws={"fontsize":10.5, "color": TEXT, "fontweight": "bold"},
        linewidths=1.4,
        linecolor=DIVIDERS,
        cbar_kws={"fraction": 0.046, "pad": 0.035, "aspect": 28},
    )
    _style_axis(left_ax, "Who Leads Breakouts?\n(5D Forward Return IC)")
    _style_colorbar(left_ax, "Spearman IC")

    sns.heatmap(
        exit_view,
        ax=right_ax,
        cmap=DIVERGING,
        norm=_symmetric_norm(exit_values),
        annot=exit_labels,
        fmt="",
        annot_kws={"fontsize":9.2, "color": TEXT, "fontweight": "bold"},
        linewidths=1.4,
        linecolor=DIVIDERS,
        cbar_kws={"fraction": 0.046, "pad": 0.035, "aspect": 28},
    )
    _style_axis(
        right_ax,
        "Who Provides Exit Liquidity?\n(Distribution Regime Net Flow)",
    )
    _style_colorbar(right_ax, "Mean flow shock")

    fig.text(
        0.075,
        0.965,
        "PSX Institutional Flow & Sector Rotation Matrix",
        color=TEXT,
        fontsize=26,
        fontweight="bold",
        ha="left",
        va="top",
    )
    fig.text(
        0.075,
        0.925,
        "NCCPL Equity Segment | t+1 Execution Lag | Momentum & CSF Rollover Controlled",
        color=MUTED,
        fontsize=11.5,
        ha="left",
        va="top",
    )
    fig.add_artist(
        Line2D(
            [0.075, 0.925],
            [0.895, 0.895],
            transform=fig.transFigure,
            color=ACCENT,
            linewidth=2.2,
            alpha=0.9,
        )
    )
    fig.text(
        0.075,
        0.022,
        "Stars: * p<0.05   ** p<0.01   |   Green = net buying / positive lead"
        "   ·   Red = net selling / negative lead",
        color=MUTED,
        fontsize=9.5,
        ha="left",
        va="center",
    )
    fig.text(
        0.925,
        0.022,
        "HMM State 2 = Distribution / Exhaustion",
        color=MUTED,
        fontsize=9.5,
        ha="right",
        va="center",
    )

    fig.savefig(
        output,
        dpi=300,
        facecolor=BACKGROUND,
    )
    plt.close(fig)
    return output
