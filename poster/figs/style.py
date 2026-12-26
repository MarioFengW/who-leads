"""One look for every poster figure. Sizes are physical: figures are drawn at the size they are
printed (mm), so a font size here is the printed font size in points."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent / "out"
for f in Path("/usr/share/fonts/truetype/lato").glob("Lato-*.ttf"):
    font_manager.fontManager.addfont(str(f))

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GOOD, CRIT = "#0aac23", "#dc3c3d"
GREEN, VIOLET = "#008a17", "#6a4ce2"  # outcome pair, validated (CVD, contrast) on white
NEUTRAL = "#8a8f98"  # the control, and outcomes that are not the point
BLUES = ["#eaf3fd", "#cfe3fa", "#a6ccf5", "#74aeee", "#4a93e6", "#257de0", "#1a5fb4", "#12448a"]

LABEL, SMALL, BIG = 26, 24, 34  # pt on paper; nothing in a figure is smaller than 24

plt.rcParams.update({
    "font.family": "Lato",
    "font.size": LABEL,
    "svg.fonttype": "path",  # outlines: no font needed at the print shop
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": INK2,
    "axes.linewidth": 1.2,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": SMALL,
    "ytick.labelsize": SMALL,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.grid": False,
    "savefig.transparent": True,
})


def fig_mm(w: float, h: float):
    return plt.figure(figsize=(w / 25.4, h / 25.4))


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=72)  # small preview only
    plt.close(fig)
