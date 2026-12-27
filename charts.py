"""Matplotlib charts for the dashboard."""

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

import parity

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e8eb"


def _new_axes(title, x_label, y_label, size, decimals=0):
    figure = Figure(figsize=size, dpi=150, layout="constrained")
    axes = figure.add_subplot()
    axes.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    axes.set_xlabel(x_label, fontsize=9, color=MUTED)
    axes.set_ylabel(y_label, fontsize=9, color=MUTED)
    axes.tick_params(colors=MUTED, labelsize=8, length=0)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(GRID)
    axes.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes.yaxis.set_major_formatter(
        FuncFormatter(lambda y, _: f"{'-' if y < 0 else ''}${abs(y):,.{decimals}f}")
    )
    return figure, axes


def _legend(axes, columns):
    axes.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=columns,
        frameon=False, fontsize=8, labelcolor=INK,
    )


def plot_deviations(scan: pd.DataFrame, spot: float) -> Figure:
    figure, axes = _new_axes(
        "Parity deviation by strike", "Strike", "Observed minus theoretical C - P", (10, 4.2),
        decimals=2,
    )
    axes.fill_between(
        scan["strike"], scan["lower_limit"], scan["upper_limit"],
        color=BLUE, alpha=0.10, linewidth=0, label="No-arbitrage band (spread + fees)",
    )
    axes.axhline(0, color=MUTED, linewidth=1)
    axes.axvline(spot, color=MUTED, linewidth=1.2, linestyle=(0, (6, 4)))
    axes.annotate(
        f"Spot {spot:,.2f}", (spot, 1), xycoords=("data", "axes fraction"),
        xytext=(5, -10), textcoords="offset points", fontsize=8, color=MUTED,
    )

    positive = scan["status"] == parity.POSITIVE
    flagged = scan["status"] == parity.EARLY_EXERCISE
    groups = [
        (~positive & ~flagged, BLUE, "o", "Not profitable"),
        (flagged, ORANGE, "s", "Early-exercise risk"),
        (positive, GREEN, "D", "Positive after costs"),
    ]
    for mask, color, marker, label in groups:
        if mask.any():
            axes.scatter(
                scan.loc[mask, "strike"], scan.loc[mask, "deviation"], label=label,
                color=color, marker=marker, s=38, edgecolor="white", linewidth=0.8, zorder=3,
            )
    _legend(axes, columns=4)
    return figure


def plot_theory_vs_market(scan: pd.DataFrame) -> Figure:
    figure, axes = _new_axes("Theoretical vs observed C - P", "Strike", "Call minus put", (10, 4.2))
    axes.plot(
        scan["strike"], scan["theoretical"], color=ORANGE, linewidth=2,
        label="Theoretical: S e^(-qT) - K e^(-rT)",
    )
    axes.scatter(
        scan["strike"], scan["observed"], color=BLUE, s=30, edgecolor="white",
        linewidth=0.8, zorder=3, label="Observed (mid prices)",
    )
    _legend(axes, columns=2)
    return figure
