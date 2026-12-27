"""Lucas's two figures.

    b_design.svg   how B was made, in three steps, with its control D below: same start, only its own copy
    b_parts.svg    what each part adds: never-met partners, one dot per training run (pairs.csv, as the tables)

The recipe numbers (rooms, seconds) come from build.py's NUMBERS_FIXED, which names their source; no number is
written here. build.py calls draw() itself.
"""

from __future__ import annotations

import statistics

from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

from agg import load, per_seed
from fig_arena import NAVY, TASKS, canvas, tag
from style import BLUE, BLUES, INK, INK2, LABEL, SMALL, save

BAR = "#333333"
EARLIER = (NAVY, "#7d93b8")  # the two earlier robots
LINE = 10.2  # mm from line to line at 26 pt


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


def step(ax, x, number, title):
    ax.add_patch(Circle((x + 5.5, 6), 5.5, fc=BLUE, ec="none"))
    ax.text(x + 5.5, 6, number, ha="center", va="center_baseline", fontsize=LABEL, fontweight="bold", color="white")
    ax.text(x + 14, 6, title, va="center_baseline", fontsize=30, fontweight="bold")


def lines(ax, x, y, texts):
    for i, t in enumerate(texts):
        ax.text(x, y + i * LINE, t, va="center_baseline", fontsize=LABEL)


def design(n, w=376, h=104):
    fig, ax = canvas(w, h)
    x2, x3, top, t = 93, 279, 17, 15  # left edge of steps 2 and 3, top of the pictures, side of a room
    own, robots, script = (int(n[f"b_lanes_{k}"]) for k in ("own", "robots", "script"))
    assert own + robots + script == int(n["b_lanes"]) and not (own % 2 or robots % 2 or script % 2)

    # 1: the starting robot
    step(ax, 0, "1", "Start")
    pair(ax, 31, 32, 21, 0, 11, BLUE)
    lines(ax, 0, 51.5, ("a robot that has", "practised only with", "its own copy"))
    arrow(ax, 66, 32, x2 - 5, 32, BLUE)

    # 2: the rooms, two rows; one group per kind of partner
    step(ax, x2, "2", f"Keep training in {n['b_lanes']} rooms at once")
    x, gap = x2, 14
    groups = ((own, BLUES[1], (BLUE,), ("its own copy,", "half the trips mirrored")),
              (robots, BLUES[1], EARLIER, ("two earlier", "robots")),
              (script, "#eef0f3", (None,), ("a scripted", "follower")))
    for count, fc, partners, label in groups:
        for i in range(count):
            col, row = i // 2, i % 2
            rx, ry = x + col * (t + 1.2), top + row * (t + 1.2)
            rounded(ax, rx, ry, t, t, fc)
            pair(ax, rx + t / 2, ry + t / 2, 3.9, 2.2 if (col + row) % 2 else -2.2, 4.6, partners[(col + row) % len(partners)])
        ax.text(x, 53.5, str(count), va="center_baseline", fontsize=36, fontweight="bold", color=NAVY)
        ax.text(x + 8.2 * len(str(count)) + 1.5, 53.5, "rooms", va="center_baseline", fontsize=LABEL, fontweight="bold")
        lines(ax, x, 53.5 + LINE, label)
        x += count // 2 * (t + 1.2) + gap

    # 3: what the robot itself got
    step(ax, x3, "3", "Memory + guess")
    seconds = int(n["b_memory_s"])
    c = 9
    for i in range(seconds):  # the past on the left, now on the right
        rounded(ax, x3 + i * (c + 1), top + 2, c, c, BLUES[1 + i * 4 // (seconds - 1)])
    ax.text(x3 + seconds * (c + 1) + 2, top + 6.5, f"last {seconds} s", va="center_baseline", fontsize=LABEL, fontweight="bold")
    for i, words in enumerate(("of its motion, the bar's", "motion, its wrist force")):
        ax.text(x3, top + 17 + i * 9.2, words, va="center_baseline", fontsize=SMALL)
    arrow(ax, x3 + 16, top + 33, x3 + 16, top + 40.5)
    rounded(ax, x3, top + 41, 32, 13, BLUE, r=2)
    ax.text(x3 + 16, top + 47.5, "policy", ha="center", va="center_baseline", fontsize=LABEL, fontweight="bold", color="white")
    arrow(ax, x3 + 33, top + 47.5, x3 + 47, top + 47.5)
    ax.text(x3 + 50, top + 47.5, "its move", va="center_baseline", fontsize=LABEL, fontweight="bold")
    arrow(ax, x3 + 16, top + 55, x3 + 16, top + 62.5)
    rounded(ax, x3 + 1, top + 63.5, 95, 22.5, "white", BLUE, r=2, lw=2.5, ls=(0, (4, 2.5)))
    ax.text(x3 + 6, top + 70, "guess partner's move", va="center_baseline", fontsize=LABEL, fontweight="bold")
    ax.text(x3 + 6, top + 70 + 9.7, f"next {n['b_guess_s']} s; training only", va="center_baseline", fontsize=SMALL)

    # the control: the same start and length, every room with its own copy
    y = 93
    ax.plot([0, x3 - 14], [82.5, 82.5], color="#d4d9e0", lw=1.5)
    tag(ax, 5.5, y, "D", 10)
    ax.text(14, y, "the control", va="center_baseline", fontsize=LABEL, fontweight="bold")
    arrow(ax, 66, y, x2 - 5, y, INK2)
    s = 6.6
    for i in range(int(n["b_lanes"])):
        col, row = i // 2, i % 2
        rx, ry = x2 + col * (s + 1), y - s - 0.5 + row * (s + 1)
        rounded(ax, rx, ry, s, s, BLUES[1], r=0.6)
        pair(ax, rx + s / 2, ry + s / 2, 1.7, 0, 2.2, BLUE)
    lines(ax, x2 + 8 * (s + 1) + 5, y - LINE / 2, ("same start, as many steps,", "only its own copy"))
    save(fig, "b_design")


def parts(n, w=391, h=89):
    rows = load()
    # arm in pairs.csv, label, step of the design figure it belongs to; the last one is B with one part
    # taken away, not a rung
    rungs = [("PL_B", "D  itself only", ""), ("plain", "+ varied partners", "2"), ("nomem", "+ guess", "3"),
             ("keep", "+ memory = B", "3"), ("nopool", "B, no earlier robots", "")]
    v = {(a, t): list(per_seed(rows, a, t, "partners").values()) for a, _, _ in rungs for t, _ in TASKS}
    assert {len(x) for x in v.values()} == {4}, "four runs each"
    fig, ax = canvas(w, h)
    left, cw, rh, top, plot, full = 108, 95, 14.4, 13, 46, 60  # full: % at the right end of a bar track
    assert max(map(max, v.values())) <= full
    ax.plot([0, w], [top, top], color=INK, lw=2)
    for i, (arm, label, number) in enumerate(rungs):
        y = top + i * rh + (3 if arm == "nopool" else 0)
        if arm == "keep":
            ax.add_patch(Rectangle((0, y), w, rh, fc=BLUES[0], ec="none", zorder=0))
        if arm == "nopool":
            ax.plot([0, w], [y - 1.5] * 2, color=INK2, lw=1.5, ls=(0, (4, 3)))
        ax.text(2, y + rh / 2, label, va="center_baseline", fontsize=28, fontweight="bold")
        if number:
            ax.add_patch(Circle((left - 11, y + rh / 2), 4.6, fc=BLUE, ec="none"))
            ax.text(left - 11, y + rh / 2, number, ha="center", va="center_baseline", fontsize=SMALL, fontweight="bold", color="white")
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
