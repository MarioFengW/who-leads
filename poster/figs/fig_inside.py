"""The pictures of "Looking inside the arena", from arena_front.json (arena_front.py). All are looks made after the
results were opened (exploratory), one for each place of a trip:

    lead.svg    at the first obstacle: where A and B each prefer another side, the side the pair takes (who leads)
    front.svg   on the way: A with B by who starts in front
    stop.svg    at the goal: B and its control D with the held-out robots, the arrivals that come to rest

Without arena_front.json the figures are drawn empty. build.py calls draw() itself.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import style
from fig_arena import NAVY, TASKS, canvas, tag
from fig_questions import axis
from style import BLUE, GOOD, INK2, LABEL, ORANGE, SMALL, save

H = 88
DARK = "#b3460c"  # orange text on white
TOP, BOTTOM = 30, 66  # the 100% and the 0% line, mm from the top; two lines of text fit above
ROW1, ROW2 = 5, 15  # the two text lines above the chart
TAGS, TICKS = BOTTOM + 6, BOTTOM + 15.5  # the letters under the bars, the number of obstacles
EMPTY = "#e9edf3"
HELD = "Lucas held-out robot"


def bar(ax, x, w, y, v, color, fill=True, label=None, size=LABEL):
    ax.add_patch(Rectangle((x - w / 2, y(v)), w, y(0) - y(v), fc=color if fill else "white", ec=color, lw=3 if not fill else 0, zorder=2))
    if label is not None:
        ax.text(x, y(v) - 1.4, label, ha="center", va="bottom", fontsize=size, fontweight="bold")


def empty(ax, x0, x1, y):
    ax.add_patch(Rectangle((x0, y(100)), x1 - x0, y(0) - y(100), fc=EMPTY, ec="none"))


def key(ax, x, y, items):
    """A row of colour patches with their names. items: (colour, text, mm to the next item)."""
    for color, text, width in items:
        ax.add_patch(Rectangle((x, y - 3.2), 7, 6.4, fc=color, ec="none"))
        ax.text(x + 9.5, y, text, ha="left", va="center_baseline", fontsize=SMALL)
        x += width


def shares(d, task, cells, what):
    e = d["ends"][task]
    return 100 * sum(e[c].get(what, 0) for c in cells) / sum(e[c]["trips"] for c in cells)


def lead(d, w=290):
    """Who leads: where A and B each prefer another side of the first obstacle, the two ways round it as wide as the share of
    trips that take them (arena_front.py, look "ways"), the share as a number, and the same by who starts in front."""
    fig, ax = canvas(w, H)
    y0, x0, x1, total = 46, 22, 150, 24
    ax.plot([14, 14], [y0 - 11, y0 + 11], color="#333333", lw=5, zorder=5, solid_capstyle="butt")
    for dy, color, letter, ly in ((-11, BLUE, "B", 30), (11, ORANGE, "A", 63)):
        ax.add_patch(FancyBboxPatch((10, y0 + dy - 4), 8, 8, boxstyle="round,pad=0,rounding_size=1.5", fc=color, ec="white", lw=1.5, zorder=6))
        ax.text(5, ly, letter, ha="center", va="center_baseline", fontsize=LABEL, fontweight="bold", color=BLUE if letter == "B" else DARK)
    ax.add_patch(Circle(((x0 + x1) / 2, y0 + 1), 12, fc="#8a8f98", ec="none", zorder=4))
    ax.add_patch(Circle((x1 + 12, y0 + 2), 6, fc="none", ec=GOOD, lw=5))
    ax.add_patch(Circle((x1 + 12, y0 + 2), 2, fc=GOOD, ec="none"))
    ax.text((x0 + x1) / 2, 7, "the side B prefers", ha="center", va="center_baseline", fontsize=LABEL, fontweight="bold", color=BLUE)
    ax.text((x0 + x1) / 2, 83, "the side A prefers", ha="center", va="center_baseline", fontsize=LABEL, fontweight="bold", color=DARK)
    if not d:
        ax.add_patch(Rectangle((x0, y0 - 22), x1 - x0, 44, fc=EMPTY, ec="none", zorder=1))
        return save(fig, "lead")
    ways = d["ways"]["A with B"]
    b_side = {place: 100 * (1 - v["on_first"] / v["passed"]) for place, v in ways.items()}  # A is the first of the pair
    tb, ta = total * b_side["all"] / 100, total * (100 - b_side["all"]) / 100
    x = [x0 + i * (x1 - x0) / 80 for i in range(81)]
    for centre, off, thick, color in ((y0 + total / 2 - ta - tb / 2, -19, tb, BLUE), (y0 + total / 2 - ta / 2, 17, ta, ORANGE)):
        c = [centre + off * math.sin(math.pi * i / 80) for i in range(81)]
        ax.fill_between(x, [v - thick / 2 for v in c], [v + thick / 2 for v in c], color=color, lw=0, zorder=2)
    hx = 182
    ax.text(hx, 22, f"{b_side['all']:.0f}%", va="center_baseline", fontsize=92, fontweight="bold", color=BLUE)
    ax.text(hx, 44, "go B's side", va="center_baseline", fontsize=34, fontweight="bold")
    ax.text(hx, 57, f"with A in front: {b_side['first in front']:.0f}%", va="center_baseline", fontsize=LABEL)
    ax.text(hx, 67.5, f"with B in front: {b_side['second in front']:.0f}%", va="center_baseline", fontsize=LABEL)
    ax.text(hx, 80, f"bar torn loose: {100 * ways['all']['torn_loose'] / ways['all']['sides_differ']:.0f}%", va="center_baseline", fontsize=LABEL, color=INK2)
    save(fig, "lead")


def front(d, w=150):
    """A with B: success by who starts at the front end of the bar."""
    fig, ax = canvas(w, H)
    x0, x1 = 18, w - 2
    y = axis(ax, x0, x1, TOP, BOTTOM, numbers=True)
    ax.text(x0, ROW1, "A with B, success %", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    key(ax, x0, ROW2, [(ORANGE, "A in front", 54), (BLUE, "B in front", 0)])
    gw = (x1 - x0) / 3
    for t, (task, title) in enumerate(TASKS):
        c = x0 + (t + 0.5) * gw
        ax.text(c, BOTTOM + 8, title.split()[0], ha="center", va="center_baseline", fontsize=SMALL)
        if not d:
            empty(ax, c - 0.4 * gw, c + 0.4 * gw, y)
            continue
        for i, (cell, color) in enumerate((("A in front of B", ORANGE), ("B in front of A", BLUE))):
            v = d["pairs"][task][cell]["rate"]
            bar(ax, c + (i - 0.5) * 0.42 * gw, 0.36 * gw, y, v, color, label=f"{v:.0f}")
    ax.text((x0 + x1) / 2, TICKS + 1.5, "obstacles", ha="center", va="center_baseline", fontsize=SMALL, color=INK2)
    save(fig, "front")


def stop(d, w=150):
    """B and its control D with the held-out robots: of the trips that arrive within 1 m of the goal, the share that succeeds."""
    fig, ax = canvas(w, H)
    x0, x1 = 18, w - 2
    y = axis(ax, x0, x1, TOP, BOTTOM, numbers=True)
    ax.text(x0, ROW1, "B, D with held-out robots:", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    ax.text(x0, ROW2, "arrivals that come to rest, %", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    gw = (x1 - x0) / 3
    for t, (task, title) in enumerate(TASKS):
        c = x0 + (t + 0.5) * gw
        ax.text(c, TICKS, title.split()[0], ha="center", va="center_baseline", fontsize=SMALL)
        if not d:
            empty(ax, c - 0.4 * gw, c + 0.4 * gw, y)
            continue
        for i, s in enumerate("BD"):
            v = d["settle"][task][f"{s} with {HELD}"]["settled_of_arrived"]
            xx = c + (i - 0.5) * 0.42 * gw
            bar(ax, xx, 0.34 * gw, y, v, BLUE, fill=s == "B", label=f"{v:.0f}")
            tag(ax, xx, TAGS, s, 7)
    save(fig, "stop")


def draw(folder: Path, out: Path | None = None) -> dict | None:
    style.OUT = out or style.OUT
    path = folder / "arena_front.json"
    d = json.loads(path.read_text()) if path.exists() else None
    if d and not {"ends", "ways"} <= set(d):
        raise SystemExit("fig_inside: arena_front.json is from an older arena_front.py (no 'ends' or 'ways'); run it again")
    lead(d), front(d), stop(d)
    return d
