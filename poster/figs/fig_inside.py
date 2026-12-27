"""The three pictures of "Looking inside the arena", from arena_front.json (arena_front.py). All three are looks made
after the results were opened (exploratory). A trip has three places where it can go wrong, one picture each:

    meet.svg    at the start: the bar torn loose (C at the rear, A with B), and whose side A and B take where they differ
    front.svg   on the way: A with B by who starts in front, and how often the robot in front itself hits
    stop.svg    at the goal: B and its control D with the held-out robots: trips that arrive, and arrivals that come to rest

Without arena_front.json the figures are drawn empty. build.py calls draw() itself.
"""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib.patches import Rectangle

import style
from fig_arena import NAVY, TASKS, canvas, tag
from fig_questions import axis
from style import BLUE, CRIT, INK, INK2, LABEL, ORANGE, SMALL, save

W, H = 250, 88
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


def meet(d):
    """Left: the bar torn loose, with C at the rear and for A with B. Right: where A and B each prefer another side of an
    obstacle, the side the pair takes, for all such trips and by who starts in front (arena_front.py, look "ways")."""
    fig, ax = canvas(W, H)
    lx0, lx1, rx0 = 18, 116, 140
    y = axis(ax, lx0, lx1, TOP, BOTTOM, numbers=True)
    ax.text(lx0, ROW1, "bar torn loose, % of trips", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    key(ax, lx0, ROW2, [(CRIT, "C at the rear", 66), (NAVY, "A with B", 0)])
    gw = (lx1 - lx0) / 3
    for t, (task, title) in enumerate(TASKS):
        c = lx0 + (t + 0.5) * gw
        ax.text(c, BOTTOM + 8, title.split()[0], ha="center", va="center_baseline", fontsize=SMALL)
        if not d:
            empty(ax, c - 0.4 * gw, c + 0.4 * gw, y)
            continue
        for i, (color, cells) in enumerate(((CRIT, [f"{x} in front of C" for x in "ABD"]), (NAVY, ["A in front of B", "B in front of A"]))):
            v = shares(d, task, cells, "detach")
            bar(ax, c + (i - 0.5) * 0.44 * gw, 0.38 * gw, y, v, color, label=f"{v:.0f}")
    ax.text((lx0 + lx1) / 2, TICKS + 1.5, "obstacles", ha="center", va="center_baseline", fontsize=SMALL, color=INK2)

    # whose side: one bar per row, B's side from the left, A's side at the right end
    ax.text(rx0, ROW1, "A and B prefer different", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    ax.text(rx0, ROW2, "sides: the side taken, %", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    bx0, bx1, bh = rx0 + 44, W - 13, 9.5
    rows = (("all trips", "all"), ("A in front", "first in front"), ("B in front", "second in front"))
    for i, (name, place) in enumerate(rows):
        yy = TOP + 1 + i * 12.5
        ax.text(rx0, yy + bh / 2, name, ha="left", va="center_baseline", fontsize=SMALL)
        if not d:
            ax.add_patch(Rectangle((bx0, yy), bx1 - bx0, bh, fc=EMPTY, ec="none"))
            continue
        w = d["ways"]["A with B"][place]
        a_side = 100 * w["on_first"] / w["passed"]
        cut = bx0 + (bx1 - bx0) * (100 - a_side) / 100
        ax.add_patch(Rectangle((bx0, yy), cut - bx0, bh, fc=BLUE, ec="none"))
        ax.add_patch(Rectangle((cut, yy), bx1 - cut, bh, fc=ORANGE, ec="none"))
        ax.text(bx0 + 2.5, yy + bh / 2, f"{100 - a_side:.0f}", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold", color="white")
        ax.text(bx1 + 2, yy + bh / 2, f"{a_side:.0f}", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold", color="#b3460c")
    mid, bottom = (bx0 + bx1) / 2, TOP + 1 + 2 * 12.5 + bh
    ax.plot([mid, mid], [TOP - 1, bottom + 2], color=INK, lw=1.5, ls=(0, (3, 2)), zorder=5)
    ax.text(mid, bottom + 7, "even", ha="center", va="center_baseline", fontsize=SMALL, color=INK2)
    key(ax, rx0, TICKS + 1.5, [(BLUE, "B's side", 52), (ORANGE, "A's side", 0)])
    save(fig, "meet")


def front(d):
    fig, ax = canvas(W, H)
    # left: success of A with B by who starts in front; right: how often the robot in front itself hits
    lx0, lx1, rx0, rx1 = 18, 112, 136, W - 1
    y = axis(ax, lx0, lx1, TOP, BOTTOM, numbers=True)
    axis(ax, rx0, rx1, TOP, BOTTOM, numbers=False)
    ax.text(lx0, ROW1, "A with B, success %", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    key(ax, lx0, ROW2, [(ORANGE, "A in front", 54), (BLUE, "B in front", 0)])
    ax.text(rx0, ROW1, "the robot in front hits", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    ax.text(rx0, ROW2, "an obstacle itself, %", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    lg, rg = (lx1 - lx0) / 3, (rx1 - rx0) / 3
    for t, (task, title) in enumerate(TASKS):
        lc, rc = lx0 + (t + 0.5) * lg, rx0 + (t + 0.5) * rg
        ax.text(lc, BOTTOM + 8, title.split()[0], ha="center", va="center_baseline", fontsize=SMALL)
        ax.text(rc, TICKS, title.split()[0], ha="center", va="center_baseline", fontsize=SMALL)
        if not d:
            empty(ax, lc - 0.4 * lg, lc + 0.4 * lg, y), empty(ax, rc - 0.4 * rg, rc + 0.4 * rg, y)
            continue
        p = d["pairs"][task]
        for i, (cell, color) in enumerate((("A in front of B", ORANGE), ("B in front of A", BLUE))):
            v = p[cell]["rate"]
            bar(ax, lc + (i - 0.5) * 0.42 * lg, 0.36 * lg, y, v, color, label=f"{v:.0f}")
        for i, s in enumerate("ABD"):
            v = d["hits"][task][f"{s} at the front"]["rate"]
            x = rc + (i - 1) * 0.31 * rg
            bar(ax, x, 0.24 * rg, y, v, ORANGE if s == "A" else BLUE, fill=s != "D", label=f"{v:.0f}", size=SMALL)
            tag(ax, x, TAGS, s, 7)
    ax.text((lx0 + lx1) / 2, TICKS + 1.5, "obstacles", ha="center", va="center_baseline", fontsize=SMALL, color=INK2)
    save(fig, "front")


def stop(d):
    fig, ax = canvas(W, H)
    x0, x1 = 18, 144
    y = axis(ax, x0, x1, TOP, BOTTOM, numbers=True)
    ax.text(x0, ROW1, "B and D with held-out robots,", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    ax.text(x0, ROW2, "% of trips; 1, 4, 8 obstacles", ha="left", va="center_baseline", fontsize=SMALL, fontweight="bold")
    gw = (x1 - x0) / 3
    for t, (task, title) in enumerate(TASKS):
        c = x0 + (t + 0.5) * gw
        ax.text(c, TICKS, title.split()[0], ha="center", va="center_baseline", fontsize=SMALL)
        if not d:
            empty(ax, c - 0.4 * gw, c + 0.4 * gw, y)
            continue
        for i, s in enumerate("BD"):
            r = d["settle"][task][f"{s} with {HELD}"]
            x, w = c + (i - 0.5) * 0.46 * gw, 0.36 * gw
            bar(ax, x, w, y, r["arrived_rate"], BLUE, fill=False, label=f"{r['settled_of_arrived']:.0f}%", size=SMALL)
            done = 100 * r["success"] / r["trips"]
            ax.add_patch(Rectangle((x - w / 2, y(done)), w, y(0) - y(done), fc=BLUE, ec="none", alpha=1 if s == "B" else 0.45, zorder=3))
            tag(ax, x, TAGS, s, 7)
    # how to read one bar
    kx, kw = 160, 13
    ax.add_patch(Rectangle((kx, TOP + 4), kw, BOTTOM - TOP - 4, fc="white", ec=BLUE, lw=3))
    ax.add_patch(Rectangle((kx, TOP + 18), kw, BOTTOM - TOP - 18, fc=BLUE, ec="none"))
    ax.text(kx + kw / 2, TOP + 2.6, "%", ha="center", va="bottom", fontsize=SMALL, fontweight="bold")
    for yy, text in ((TOP - 10, "of those that\narrive, succeed"), (TOP + 11, "arrive: within\n1 m of the goal"), (BOTTOM - 9, "succeed: at rest\nat the goal")):
        ax.text(kx + kw + 4, yy, text, ha="left", va="center", fontsize=SMALL, linespacing=1.0)
    ax.plot([kx + kw - 1, kx + kw + 3], [TOP - 3, TOP - 8], color=INK2, lw=1.2)
    save(fig, "stop")


def draw(folder: Path, out: Path | None = None) -> dict | None:
    style.OUT = out or style.OUT
    path = folder / "arena_front.json"
    d = json.loads(path.read_text()) if path.exists() else None
    if d and not {"ends", "ways"} <= set(d):
        raise SystemExit("fig_inside: arena_front.json is from an older arena_front.py (no 'ends' or 'ways'); run it again")
    meet(d), front(d), stop(d)
    return d
