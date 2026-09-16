"""Shared color palette and matplotlib defaults for research figures."""

from __future__ import annotations

COLORS = {
    "background": "#F7F9FC",
    "panel": "#FFFFFF",
    "navy": "#16324F",
    "teal": "#168AAD",
    "positive": "#2A9D8F",
    "blue": "#4C78A8",
    "orange": "#F4A261",
    "negative": "#E76F51",
    "gray": "#6B7280",
    "grid": "#D9E2EC",
    "text": "#1F2937",
}


def apply_theme() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "figure.facecolor": COLORS["background"],
            "axes.facecolor": COLORS["panel"],
            "axes.edgecolor": COLORS["grid"],
            "axes.labelcolor": COLORS["text"],
            "text.color": COLORS["text"],
            "xtick.color": COLORS["text"],
            "ytick.color": COLORS["text"],
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": COLORS["grid"],
            "grid.alpha": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.facecolor": COLORS["background"],
            "svg.hashsalt": "equitylob",
        }
    )
