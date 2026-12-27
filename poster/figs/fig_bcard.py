"""Lucas's two figures.

    b_design.svg   who B practises with (rooms as wide as their share), what it remembers, its own test as bars
    b_parts.svg    what each part adds: never-met partners, one dot per training run (pairs.csv, as the tables)

The recipe numbers (rooms, seconds) come from build.py's NUMBERS_FIXED, which names their source; no number is
written here. build.py calls draw() itself.
"""

from __future__ import annotations

import math
import statistics

from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

from agg import load, per_seed
from fig_arena import NAVY, TASKS, canvas, tag
from style import AQUA, BLUE, BLUES, GOOD, INK, INK2, LABEL, NEUTRAL, SMALL, VIOLET, save

BAR = "#333333"
EARLIER = (NAVY, "#7d93b8")  # the two earlier robots
LINE = 10.2  # mm from line to line at 26 pt
COPY, MIRROR, TEAL = BLUES[3], BLUES[7], "#00826a"  # its own copy, its mirror image, the guess


def rounded(ax, x, y, w, h, fc, ec="none", r=1.0, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, **kw))


def arrow(ax, x0, y0, x1, y1, color=INK2, ls="-"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(
        arrowstyle="-|>,head_width=.4,head_length=.55", lw=4, color=color, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=20))


def pair(ax, x, y, dx, dy, s, partner):
    """Two robots and their bar, around (x, y): the learner is blue. partner: a colour, or None for the script."""
    ax.plot([x - dx, x + dx], [y + dy, y - dy], color=BAR, lw=s * 0.8, solid_capstyle="butt", zorder=2)
    for side, color in ((-1, BLUE), (1, partner)):
        rounded(ax, x + side * dx - s / 2, y - side * dy - s / 2, s, s, color or "white", color or INK2, r=s / 5,
                lw=0 if color else 2.5, zorder=3)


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


def lines(ax, x, y, texts):
    for i, t in enumerate(texts):
        ax.text(x, y + i * LINE, t, va="center_baseline", fontsize=LABEL)


def half(ax, px, py, s, colors, zorder=4):
    """A robot that is one of two: drawn half and half."""
    ax.add_patch(Polygon([(px, py), (px + s, py), (px, py + s)], fc=colors[0], ec="none", zorder=zorder))
    ax.add_patch(Polygon([(px + s, py), (px + s, py + s), (px, py + s)], fc=colors[1], ec="none", zorder=zorder))


def scene(ax, x, y, w, h, bg, partner, ways=()):
    """One room from above: the pair on the left (the learner is blue, below), an obstacle, the goal on the right.
    ways: (side, colour) of the way round the obstacle that a partner of this kind wants; side -1 = above.
    Without ways the room shows the pair alone: this partner starts nothing."""
    rounded(ax, x, y, w, h, bg, r=2.5)
    mid, s = y + h / 2, 8.5
    sx, ox, gx = (x + 11, x + w / 2 + 1, x + w - 9) if ways else (x + w / 2, 0, 0)
    for side, color in ways:
        path = MPath([(sx + 6, mid + side * 3), (ox, mid + side * (h * 0.7)), (gx - 6, mid + side * 3)], [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3])
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>,head_width=.34,head_length=.5", mutation_scale=20, lw=4.5, color=color,
                                     capstyle="round", zorder=2))
    if ways:
        ax.add_patch(Circle((gx, mid), 4.2, fc="white", ec=GOOD, lw=4, zorder=3))
        ax.add_patch(Circle((gx, mid), 1.3, fc=GOOD, ec="none", zorder=4))
        ax.add_patch(Circle((ox, mid), 6.5, fc="#b9bec7", ec="none", zorder=1))
    ax.plot([sx, sx], [mid - 11, mid + 11], color=BAR, lw=6, solid_capstyle="butt", zorder=3)
    rounded(ax, sx - s / 2, mid + 11 - s / 2, s, s, BLUE, r=1.6, zorder=4)  # the learner
    px, py = sx - s / 2, mid - 11 - s / 2
    if partner is None:  # the script: an empty outline
        rounded(ax, px, py, s, s, "white", NEUTRAL, r=1.6, lw=3.5, zorder=4)
    else:
        half(ax, px, py, s, partner)


def big(ax, x, y, number, name, color=INK):
    t = ax.text(x, y, number, va="center_baseline", fontsize=38, fontweight="bold", color=NAVY)
    end = ax.transData.inverted().transform(t.get_window_extent(ax.figure.canvas.get_renderer()))[1][0]
    ax.text(end + 2.5, y, name, va="center_baseline", fontsize=LABEL, fontweight="bold", color=color)
    return end + 2.5


def design(n, w=376, h=137):
    """Who B practises with (the rooms, as wide as their share, like A's bar), what it remembers, and its own test."""
    fig, ax = canvas(w, h)
    lanes = [int(n[f"b_lanes_{k}"]) for k in ("own", "robots", "script")]
    total, seconds, ahead = int(n["b_lanes"]), int(n["b_memory_s"]), int(n["b_guess_s"])
    assert sum(lanes) == total
    left_w, gap, top, th = 240, 5, 13, 50
    unit = (left_w - 2 * gap) / total
    xs = [0, lanes[0] * unit + gap, (lanes[0] + lanes[1]) * unit + 2 * gap]

    ax.text(0, 5.5, f"Practises in {total} rooms at once, with", va="center_baseline", fontsize=28, fontweight="bold")
    scene(ax, xs[0], top, lanes[0] * unit, th, BLUES[0], (COPY, MIRROR), ways=((-1, COPY), (1, MIRROR)))
    scene(ax, xs[1], top, lanes[1] * unit, th, "#e1f5ef", (AQUA, VIOLET), ways=((-1, AQUA), (1, VIOLET)))
    scene(ax, xs[2], top, lanes[2] * unit, th, "#eef0f3", None)
    y1, y2 = top + th + 9, top + th + 19
    big(ax, xs[0], y1, f"{lanes[0]}×", "its own copy", BLUE)
    t = ax.text(xs[0], y2, "half the trips as its ", va="center_baseline", fontsize=SMALL)
    end = ax.transData.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[1][0]
    ax.text(end + 1.5, y2, "mirror image", va="center_baseline", fontsize=SMALL, fontweight="bold", color=MIRROR)
    big(ax, xs[1], y1, f"{lanes[1]}×", "earlier")
    ax.text(xs[1], y2, "robots (two)", va="center_baseline", fontsize=LABEL, fontweight="bold")
    big(ax, xs[2], y1, f"{lanes[2]}×", "script")
    ax.text(xs[2], y2, "(follower)", va="center_baseline", fontsize=LABEL, fontweight="bold")

    # what the robot keeps of the past and what it is trained to guess, on one time line (not to scale)
    x0, x1, bh = 258, w - 1, th - 13
    now = x1 - 34
    ax.text(x0, 5.5, f"Remembers the last {seconds} s", va="center_baseline", fontsize=28, fontweight="bold")
    rounded(ax, x0, top, now - x0 - 1, bh, BLUES[0], r=2.5)
    rounded(ax, now + 1, top, x1 - now - 1, bh, "white", AQUA, r=2.5, lw=3, ls=(0, (3, 2)))
    m = 60
    k = [x0 + 3 + i * (now - x0 - 7) / m for i in range(m + 1)]
    for amp, freq, phase, yy, color, lw, name in ((5.5, 2.6, 0.4, top + 11.5, BLUE, 4.5, "motion"), (4.5, 3.7, 2.0, top + bh - 10.5, COPY, 4.5, "wrist force")):
        ax.plot(k, [yy + amp * math.sin(freq * i / m * math.pi + phase) * (0.5 + 0.5 * math.sin(i / m * 2.4)) for i in range(m + 1)],  # a drawing, not data
                color=color, lw=lw, solid_capstyle="round")
    ax.text((now + 1 + x1) / 2, top + bh / 2, "?", ha="center", va="center_baseline", fontsize=40, fontweight="bold", color=TEAL)
    ay = top + bh + 4.5
    ax.plot([x0, x1], [ay] * 2, color=INK2, lw=2)
    for xt, label, ha in ((x0, f"−{seconds} s", "left"), (now, "now", "center"), (x1, f"+{ahead} s", "right")):
        ax.plot([xt, xt], [ay - 2, ay + 2], color=INK2, lw=2)
        ax.text(xt, ay + 7, label, ha=ha, va="center_baseline", fontsize=SMALL, color=INK2)
    ax.text(x0, y1 + 3, "its motion, the bar's, wrist force", va="center_baseline", fontsize=SMALL)
    ax.text(x0, y2 + 2, "? guess partner's move (training)", va="center_baseline", fontsize=SMALL, color=TEAL)

    # its own test: the table as bars, B above its control D
    ty = y2 + 14
    ax.plot([0, w], [ty - 7] * 2, color="#d4d9e0", lw=1.5)
    cols = [("T1", "own", "own copy"), ("T1", "str", "never met"), ("T4", "str", "never met"), ("T8", "str", "never met")]
    left, cw, track = 96, (w - 96) / 4, 38
    ax.text(0, ty + 4.5, "own test, success % ↑", va="center_baseline", fontsize=SMALL, color=INK2)
    for j, (task, kind, title) in enumerate(cols):
        x = left + j * cw
        ax.text(x, ty, title, va="center_baseline", fontsize=SMALL, fontweight="bold")
        ax.text(x, ty + 9, f"{task[1:]} obstacle" + ("s" if task != "T1" else ""), va="center_baseline", fontsize=SMALL, color=INK2)
        both = {who: float(n[f"{who}_{task}_{kind}_1"]) for who in ("ours", "ctl")}
        for i, who in enumerate(("ours", "ctl")):
            yy = ty + 20.5 + i * 12
            ax.add_patch(Rectangle((x, yy - 4), both[who] / 100 * track, 8, fc=BLUE if who == "ours" else "white", ec=BLUE, lw=2.5))
            ax.plot([x, x], [yy - 5.5, yy + 5.5], color=INK2, lw=1.5)
            end = x + max(both[who] / 100 * track, 1.5) + 3
            t = ax.text(end, yy, n[f"{who}_{task}_{kind}"], va="center_baseline", fontsize=28, fontweight="bold" if both[who] == max(both.values()) else "normal")
            stop = ax.transData.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[1][0]
            ax.text(stop + 1.5, yy, f"±{n[f'{who}_{task}_{kind}_sd0']}", va="center_baseline", fontsize=SMALL, color=INK2)
    for i, (letter, name) in enumerate((("B", "many partners"), ("D", "control: itself"))):
        yy = ty + 20.5 + i * 12
        tag(ax, 5.5, yy, letter, 10)
        ax.text(14, yy, name, va="center_baseline", fontsize=LABEL)
    save(fig, "b_design")


def parts(n, w=391, h=89):
    rows = load()
    # arm in pairs.csv, label, the mark of that part in the design figure; the last one is B with one part
    # taken away, not a rung
    rungs = [("PL_B", "D  itself only", ""), ("plain", "+ varied partners", "partners"), ("nomem", "+ guess", "guess"),
             ("keep", "+ memory = B", "memory"), ("nopool", "B, no earlier robots", "")]
    v = {(a, t): list(per_seed(rows, a, t, "partners").values()) for a, _, _ in rungs for t, _ in TASKS}
    assert {len(x) for x in v.values()} == {4}, "four runs each"
    fig, ax = canvas(w, h)
    left, cw, rh, top, plot, full = 108, 95, 14.4, 13, 46, 60  # full: % at the right end of a bar track
    assert max(map(max, v.values())) <= full
    ax.plot([0, w], [top, top], color=INK, lw=2)
    for i, (arm, label, part) in enumerate(rungs):
        y = top + i * rh + (3 if arm == "nopool" else 0)
        if arm == "keep":
            ax.add_patch(Rectangle((0, y), w, rh, fc=BLUES[0], ec="none", zorder=0))
        if arm == "nopool":
            ax.plot([0, w], [y - 1.5] * 2, color=INK2, lw=1.5, ls=(0, (4, 3)))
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
    design(n)
    parts(n)
