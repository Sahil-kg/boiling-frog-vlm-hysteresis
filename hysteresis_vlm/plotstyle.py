"""Matplotlib style shared by the report figures (serif text, light grid, no top/right spines)."""
import matplotlib as mpl

BLUE, GREEN, ORANGE, GREY = "#2b7bdc", "#16b39a", "#f2702d", "#666666"


def apply():
    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.edgecolor": "#888888",
        "axes.labelcolor": "#555555", "xtick.color": "#555555", "ytick.color": "#555555",
        "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2.2, "lines.markersize": 6,
    })
