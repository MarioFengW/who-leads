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


def path(n, w=376, h=117):
    """B's training path: the start robot, the three versions with their 16 practice rooms, what each gave."""
    fig, ax = canvas(w, h)
    rend = fig.canvas.get_renderer()

    def text(x, y, s, right=None, **kw):
        kw = {"va": "center_baseline", "fontsize": SMALL, **kw}
        t = ax.text(x, y, s, **kw)
        box = ax.transData.inverted().transform(t.get_window_extent(rend))
        assert right is None or box[1][0] <= right, (s, box[1][0], right)
        return box[1][0]

    rail, xr, wr = 4, 60, 170  # the rail; the rooms bar
    xl, xb, per, full = 238, 280, 0.8, 60  # results: label, bar start, mm per %, % at the end of the track
    OWN, ROBOTS, SCRIPT = BLUE, TEAL, NEUTRAL
    y_head, y_s1, y_v1, y_s2, y_v2, y_why, y_v3, y_end = 6, 16, 27, 48, 59, 80, 91, 112
    step = 10

    # header: the key of the rooms, and what the bars on the right are
    x = text(0, y_head, "16 practice rooms:", fontsize=LABEL, fontweight="bold") + 4
    for name, color in (("its own copy", OWN), ("earlier robots", ROBOTS), ("scripts", SCRIPT)):
        rounded(ax, x, y_head - 3.2, 6.4, 6.4, color, r=1.2)
        x = text(x + 8.5, y_head, name, right=xl - 4) + 5
    text(xl, y_head, "Success %", fontsize=LABEL, fontweight="bold")
    text(w, y_head, "4 obstacles", ha="right", color=INK2)

    # the rail: the robot trained with its own copy only (two legs), and the versions that branch off it
    ax.plot([rail, rail], [y_s1, y_v3], color=INK2, lw=4, solid_capstyle="round", zorder=1)
    for y, s in ((y_s1, f"From scratch: {n['p_start1']} M steps with its own copy, at most 1 obstacle"),
                 (y_s2, f"+ {n['p_start2']} M steps with its own copy, now 1, 4 and 8 obstacles. Control D: {n['b_steps']} M more of the same.")):
        ax.add_patch(Circle((rail, y), 2.4, fc=INK2, ec="none", zorder=3))
        text(10, y, s, right=w, color=INK2)

    def version(y, name, date, lanes, note, color):
        ax.plot([rail, 12], [y, y], color=INK2, lw=4, zorder=1)
        rounded(ax, 11, y - 5, 19, 10, color, r=2)
        text(20.5, y, name, ha="center", fontsize=LABEL, fontweight="bold", color="white")
        text(33, y, f"+{n['b_steps']} M", right=xr - 1, color=INK2)
        text(11, y + step, date, color=INK2)
        assert sum(lanes) == int(n["b_lanes"]), lanes
        unit, x = wr / sum(lanes), xr
        for k, fc in zip(lanes, (OWN, ROBOTS, SCRIPT)):
            rounded(ax, x + 0.5, y - 5, k * unit - 1, 10, fc, r=1.5)
            text(x + k * unit / 2, y, f"{k}×", ha="center", fontsize=LABEL, fontweight="bold", color="white")
            x += k * unit
        text(xr, y + step, note, right=xl - 3)

    def result(y, label, value, ref, ref_name, color):
        text(xl, y, label)
        ax.add_patch(Rectangle((xb, y - 4), float(value) * per, 8, fc=color, ec="none", zorder=1))
        ax.plot([xb, xb], [y - 5.5, y + 5.5], color=INK2, lw=1.5, zorder=2)
        ax.plot([xb + float(ref) * per] * 2, [y - 5.5, y + 5.5], color=INK, lw=3.5, zorder=3)
        text(xb + full * per + 15, y, value, ha="right", fontsize=28, fontweight="bold")
        text(xb + full * per + 18, y, f"{ref_name} {ref}", right=w, color=INK2)

    lanes = lambda p: [int(n[f"{p}_{k}"]) for k in ("own", "robots", "script")]  # noqa: E731
    # version 1: one obstacle only
    version(y_v1, "v1", n["p1_date"], lanes("p1"), f"{n['p1_pool']} earlier robots, {n['p1_kinds']} kinds of script", NAVY)
    text(xl, y_v1, "1 obstacle only", fontweight="bold")
    result(y_v1 + step, "never met", n["p1_str"], n["p1_start"], "start", BLUE)
    # version 2: all three tasks, most rooms with partners ("v1" in build.py's tokens is this version)
    version(y_v2, "v2", n["p2_date"], lanes("p2"), f"{n['p2_pool']} earlier robots, 1 script (a follower)", NAVY)
    result(y_v2, "own copy", n["v1_T4_own"], n["ctl_T4_own"], "D", BLUES[2])
    result(y_v2 + step, "never met", n["v1_T4_str"], n["ctl_T4_str"], "D", BLUE)
    assert float(n["v1_T4_own"]) < float(n["ctl_T4_own"]) < float(n["ours_T4_own"])  # what the next line says
    text(10, y_why, "Own-copy success fell: too many partner rooms, and no cost on pulling against each other.",
         right=w, fontweight="bold")
    # the final version
    version(y_v3, "B", n["p3_date"], lanes("b_lanes"), "same partners, fewer rooms; that cost back", BLUE)
    result(y_v3, "own copy", n["ours_T4_own"], n["ctl_T4_own"], "D", BLUES[2])
    result(y_v3 + step, "never met", n["ours_T4_str"], n["ctl_T4_str"], "D", BLUE)
    text(0, y_end, "Tried on B, no clear gain: a third robot, a route-planning script, random obstacle counts, unequal sight",
         right=w, color=INK2)
    save(fig, "b_path")


def parts(n, w=376, h=73):
    rows = load()
    # arm in pairs.csv, label, the mark of that part in the design figure
    rungs = [("PL_B", "D  itself only", ""), ("plain", "+ varied partners", "partners"), ("nomem", "+ partner guess", "guess"),
             ("keep", f"+ {n['b_memory_s']} s memory = B", "memory")]
    v = {(a, t): list(per_seed(rows, a, t, "partners").values()) for a, _, _ in rungs for t, _ in TASKS}
    assert {len(x) for x in v.values()} == {4}, "four runs each"
    fig, ax = canvas(w, h)
    left, cw, rh, top, plot, full = 108, (w - 108) / 3, 14.4, 13, 41, 60  # full: % at the right end of a bar track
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
