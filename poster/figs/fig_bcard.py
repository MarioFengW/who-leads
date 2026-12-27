"""Lucas's two figures.

    b_path.svg     B's training path: the start robot and the three versions, each with its 16 practice rooms
    b_parts.svg    what each part adds: never-met partners, one dot per training run (pairs.csv, as the tables)

The recipe numbers (rooms, seconds) come from build.py's NUMBERS_FIXED, which names their source; no number is
written here. build.py calls draw() itself.
"""

from __future__ import annotations

import math
import statistics

from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from agg import load, per_seed
from fig_arena import NAVY, TASKS, canvas, tag
from style import AQUA, BLUE, BLUES, INK, INK2, LABEL, NEUTRAL, SMALL, VIOLET, save

MIRROR, TEAL = BLUES[7], "#00826a"  # the mirror image; the earlier robots and the guess


def rounded(ax, x, y, w, h, fc, ec="none", r=1.0, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, **kw))


def mark(ax, x, y, part):
    """The design figure's sign for one part of the recipe, centred on (x, y), about 9 mm wide."""
    if part == "partners":  # the partners that are not its own copy
        for i, color in enumerate((MIRROR, AQUA, VIOLET)):
            rounded(ax, x - 6.3 + i * 4.4, y - 1.9, 3.8, 3.8, color, r=0.8)
    elif part == "guess":
        rounded(ax, x - 4, y - 4, 8, 8, "white", AQUA, r=1.5, lw=2.5, ls=(0, (3, 2)))
        ax.text(x, y, "?", ha="center", va="center_baseline", fontsize=SMALL, fontweight="bold", color=TEAL)
    elif part == "memory":
        k = [i / 24 for i in range(25)]
        ax.plot([x - 6 + 12 * t for t in k], [y + 2.6 * math.sin(t * 2.6 * math.pi + 0.4) for t in k], color=BLUE, lw=4, solid_capstyle="round")


GRID = dict(left=108, plot=41, number=21)  # shared by both figures: the label column, a bar track, the room for its number


def path(n, w=376, h=109):
    """B's training path: the three versions and the control, each with its 16 practice rooms and what it gave.
    On the grid of parts() below it: the labels in its label column, the rooms over its first two task columns,
    the two results in its third, every number ending where a number ends there."""
    fig, ax = canvas(w, h)
    rend = fig.canvas.get_renderer()

    def text(x, y, s, right=None, **kw):
        kw = {"va": "center_baseline", "fontsize": SMALL, **kw}
        t = ax.text(x, y, s, **kw)
        box = ax.transData.inverted().transform(t.get_window_extent(rend))
        assert right is None or box[1][0] <= right + 0.01, (s, box[1][0], right)
        return box[1][0]

    left, cw = GRID["left"], (w - GRID["left"]) / 3
    x3 = left + 2 * cw  # where the third task column starts below
    xr, wr, bh = left, x3 - 14 - left, 12  # the rooms bar
    track, gap = 24, 17  # a result's track and the room for its number; two results fill the third column
    cols = (x3, w - gap - track)
    assert cols[0] + track + gap <= cols[1] - 4
    full = 60  # % at the end of a track
    OWN, ROBOTS, SCRIPT = BLUE, TEAL, NEUTRAL
    y_head, y_rule, y_foot = 6, 13, 103.5
    rows = [26, 46.5, 67, 87.5]

    text(2, y_head, f"{n['b_lanes']} practice rooms", fontsize=LABEL, color=INK2, right=left - 2)
    x = xr
    for name, color in (("its own copy", OWN), ("earlier robots", ROBOTS), ("scripts", SCRIPT)):
        rounded(ax, x, y_head - 3.2, 6.4, 6.4, color, r=1.2)
        x = text(x + 8.5, y_head, name, right=xr + wr) + 6
    for x, name in zip(cols, ("own copy", "never met")):
        text(x, y_head, name, fontsize=LABEL, fontweight="bold", right=w)
    ax.plot([0, w], [y_rule, y_rule], color=INK, lw=2)

    def version(y, name, date, lanes, control=False):
        rounded(ax, 2, y - bh / 2, 22, bh, "white" if control else (BLUE if name == "B" else NAVY), BLUE if control else "none", r=2, lw=3)
        text(13, y, name, ha="center", fontsize=28, fontweight="bold", color=INK if control else "white")
        text(29, y, date, right=left - 2, fontsize=LABEL, color=INK2)
        assert sum(lanes) == int(n["b_lanes"]), lanes
        unit, x = wr / sum(lanes), xr
        for i, (k, fc) in enumerate(zip(lanes, (OWN, ROBOTS, SCRIPT))):
            if k:
                last = sum(lanes[i + 1:]) == 0
                ax.add_patch(Rectangle((x, y - bh / 2), k * unit - (0 if last else 1), bh, fc=fc, ec="none"))
                text(x + k * unit / 2, y, f"{k}×", ha="center", fontsize=28, fontweight="bold", color="white")
            x += k * unit

    def result(y, col, value=None, control=False, strong=False):
        """One bar on a track of fixed length, its number right-aligned at a fixed place."""
        x = cols[col]
        ax.add_patch(Rectangle((x, y - bh / 2), track, bh, fc="#eef0f3", ec="none", zorder=0))
        if value is None:
            text(x + track + gap, y, "–", ha="right", fontsize=28, color=INK2)
            return
        assert float(value) <= full, value
        length, e = float(value) / full * track, 0.45 if control else 0  # the outline stays inside the track
        ax.add_patch(Rectangle((x + e, y - bh / 2 + e), max(length - 2 * e, 0.6), bh - 2 * e, fc="white" if control else (BLUE if col else BLUES[3]),
                               ec=BLUE if control else "none", lw=2.5, zorder=1))
        text(x + track + gap, y, value, ha="right", fontsize=28, fontweight="bold" if strong else "normal")

    lanes = lambda p: [int(n[f"{p}_{k}"]) for k in ("own", "robots", "script")]  # noqa: E731
    version(rows[0], "v1", n["p1_date"], lanes("p1"))  # one obstacle only: its own-copy score is not on the sheet
    result(rows[0], 0)
    result(rows[0], 1, n["p1_str"])
    version(rows[1], "v2", n["p2_date"], lanes("p2"))  # "v1" in build.py's tokens is this version
    result(rows[1], 0, n["v1_T4_own"])
    result(rows[1], 1, n["v1_T4_str"])
    version(rows[2], "B", n["p3_date"], lanes("b_lanes"))
    result(rows[2], 0, n["ours_T4_own"], strong=True)
    result(rows[2], 1, n["ours_T4_str"], strong=True)
    version(rows[3], "D", "control", [int(n["b_lanes"]), 0, 0], control=True)
    result(rows[3], 0, n["ctl_T4_own"], control=True)
    result(rows[3], 1, n["ctl_T4_str"], control=True)
    text(w, y_foot, "success %, 4 obstacles (v1: 1 obstacle)", ha="right", color=INK2)
    save(fig, "b_path")


def parts(n, w=376, h=73):
    rows = load()
    # arm in pairs.csv, label, the mark of that part in the design figure
    rungs = [("PL_B", "D  itself only", ""), ("plain", "+ varied partners", "partners"), ("nomem", "+ partner guess", "guess"),
             ("keep", f"+ {n['b_memory_s']} s memory = B", "memory")]
    v = {(a, t): list(per_seed(rows, a, t, "partners").values()) for a, _, _ in rungs for t, _ in TASKS}
    assert {len(x) for x in v.values()} == {4}, "four runs each"
    fig, ax = canvas(w, h)
    left, plot = GRID["left"], GRID["plot"]
    cw, rh, top, full = (w - left) / 3, 14.4, 13, 60  # full: % at the right end of a bar track
    assert max(map(max, v.values())) <= full
    ax.plot([0, w], [top, top], color=INK, lw=2)
    for i, (arm, label, part) in enumerate(rungs):
        y = top + i * rh
        if arm == "keep":
            ax.add_patch(Rectangle((0, y), w, rh, fc=BLUES[0], ec="none", zorder=0))
        ax.text(2, y + rh / 2, label, va="center_baseline", fontsize=28, fontweight="bold")
        mark(ax, left - 13, y + rh / 2, part)
        for j, (task, _) in enumerate(TASKS):
            x, m, sd = left + j * cw, statistics.mean(v[arm, task]), statistics.stdev(v[arm, task])
            rank = sorted((statistics.mean(v[a, task]) for a, _, _ in rungs), reverse=True).index(m)
            mid = y + rh / 2
            ax.add_patch(Rectangle((x, mid - 4), m / full * plot, 8, fc="white" if arm == "PL_B" else BLUES[4 if arm == "keep" else 2],
                                   ec=BLUE if arm == "PL_B" else "none", lw=2.5, zorder=1))
            ax.plot([x, x], [mid - 6, mid + 6], color=INK2, lw=1.5, zorder=2)
            for k, one in enumerate(sorted(v[arm, task])):
                ax.add_patch(Circle((x + one / full * plot, mid + (-2.4, 0.8, -0.8, 2.4)[k]), 1.3, fc=NAVY, ec="white", lw=1, zorder=4))
            mean = ax.text(x + plot + 21, mid, f"{m:.1f}", ha="right", va="center_baseline", fontsize=28, fontweight="bold" if rank == 0 else "normal")
            if rank == 1:
                start = ax.transData.inverted().transform(mean.get_window_extent(fig.canvas.get_renderer()))[0][0]
                ax.plot([start, x + plot + 21], [mid + 5] * 2, color=INK, lw=2)
            ax.text(x + plot + 22.5, mid, f"±{sd:.1f}", va="center_baseline", fontsize=SMALL, color=INK2)
    ax.text(2, 6, "never-met partners, % ↑", va="center_baseline", fontsize=LABEL, color=INK2)
    for j, (_, title) in enumerate(TASKS):
        ax.text(left + j * cw, 6, title, va="center_baseline", fontsize=LABEL, fontweight="bold")
    save(fig, "b_parts")


def draw(n: dict[str, str], out=None) -> None:
    import style
    style.OUT = out or style.OUT
    path(n)
    parts(n)
