"""The pictures of "Looking inside the arena", from arena_front.json (arena_front.py). All are looks made after the
results were opened (exploratory), one for each place of a trip:

    lead.svg    at the first obstacle: where A and B each prefer another side, the side the pair takes (bars)
    front.svg   on the way: A with B by who starts in front
    stop.svg    at the goal: B and its control D with the held-out robots, the arrivals that come to rest

Without arena_front.json the figures are drawn empty. build.py calls draw() itself.
"""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib.patches import Rectangle

import style
from fig_arena import NAVY, TASKS, canvas, tag
from fig_questions import axis
from style import BLUE, INK2, LABEL, ORANGE, SMALL, save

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


def lead(d, w=160):
    """Who leads: where A and B each prefer another side of the first obstacle, the side the pair takes, for all such
    trips and by who starts in front (arena_front.py, look "ways"). One bar per row: B's side from the left."""
    fig, ax = canvas(w, H)
    x0 = 3
    ax.text(x0, ROW1, "A and B prefer different sides:", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    ax.text(x0, ROW2, "the side taken, % of trips", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    bx0, bx1, bh, step = x0 + 46, w - 13, 10, 13
    rows = (("all trips", "all"), ("A in front", "first in front"), ("B in front", "second in front"))
    for i, (name, place) in enumerate(rows):
        yy = TOP - 2 + i * step
        ax.text(x0, yy + bh / 2, name, ha="left", va="center_baseline", fontsize=SMALL)
        if not d:
            ax.add_patch(Rectangle((bx0, yy), bx1 - bx0, bh, fc=EMPTY, ec="none"))
            continue
        v = d["ways"]["A with B"][place]
        a_side = 100 * v["on_first"] / v["passed"]  # A is the first of the pair
        cut = bx0 + (bx1 - bx0) * (100 - a_side) / 100
        ax.add_patch(Rectangle((bx0, yy), cut - bx0, bh, fc=BLUE, ec="none"))
        ax.add_patch(Rectangle((cut, yy), bx1 - cut, bh, fc=ORANGE, ec="none"))
        ax.text(bx0 + 2.5, yy + bh / 2, f"{100 - a_side:.0f}", ha="left", va="center_baseline", fontsize=LABEL, fontweight="bold", color="white")
        ax.text(bx1 + 2, yy + bh / 2, f"{a_side:.0f}", ha="left", va="center_baseline", fontsize=LABEL, fontweight="bold", color=DARK)
    mid, bottom = (bx0 + bx1) / 2, TOP - 2 + 2 * step + bh
    ax.plot([mid, mid], [TOP - 4, bottom + 2], color="#191919", lw=1.5, ls=(0, (3, 2)), zorder=5)
    ax.text(mid, bottom + 7, "even", ha="center", va="center_baseline", fontsize=SMALL, color=INK2)
    key(ax, x0, TICKS + 1.5, [(BLUE, "B's side", 52), (ORANGE, "A's side", 0)])
    save(fig, "lead")


def front(d, w=160):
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


def stop(d, w=160):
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
