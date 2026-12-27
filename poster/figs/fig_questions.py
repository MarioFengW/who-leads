"""The three question panels of the arena section and its texts, from arena_stats.json (arena_stats.py).

    stranger.svg   the two designs meet: every pair of runs as a dot, the mean, the 95% interval
    teamwork.svg   how trips of A with B ended: on the scenes both finish with their own copy, and on all
    way.svg        whose way was taken with the insisting script, on scenes with a choice

Without arena_stats.json the same figures are drawn empty. build.py calls draw() itself.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

import style
from fig_arena import NAVY, ROWS, TASKS, canvas, tag
from style import BLUE, CRIT, GOOD, INK, INK2, LABEL, ORANGE, SMALL, YELLOW, save

GROUP = {short: g for g, short, _ in ROWS}
INSISTS = "R_insists"
EMPTY = "#e9edf3"
W, H = 250, 87
# how a trip ended (the env's names): colour, ink on it, label
ENDS = {"success": ("#bfe3c5", INK, "goal reached"), "detach": (CRIT, "white", "bar torn loose"), "timeout": (YELLOW, INK, "time out"),
        "collision": ("#5c6470", "white", "collision"), "drop": ("#191919", "white", "bar dropped")}


def axis(ax, x0, x1, top, bottom, numbers):
    """Percent axis; returns percent -> mm."""
    def y(v):
        return bottom - (bottom - top) * v / 100
    for v in (0, 50, 100):
        ax.plot([x0, x1], [y(v)] * 2, color=INK2 if v == 0 else "#d4d9e0", lw=1.5 if v == 0 else 1, zorder=0)
        if numbers:
            ax.text(x0 - 2, y(v), f"{v}", ha="right", va="center_baseline", fontsize=SMALL, color=INK2)
    return y


def dots(ax, x, y, values, color, width):
    """One dot per value, spread sideways in a fixed order (by value), so that ties stay visible."""
    v = np.sort(values)
    side = (np.arange(len(v)) * 0.618 % 1 - 0.5) * width if len(v) > 4 else (np.arange(len(v)) - (len(v) - 1) / 2) * width / 4
    for a, b in zip(side, v, strict=True):
        ax.add_patch(Circle((x + a, y(b)), 1.35, fc=color, ec="white", lw=1, zorder=4))


def stranger(d):
    fig, ax = canvas(W, H)
    left, gap, top, bottom = 18, 7, 24, 75.5
    cw = (W - left - 2 * gap) / 9
    for t, (task, title) in enumerate(TASKS):
        x0 = left + t * (3 * cw + gap)
        y = axis(ax, x0, x0 + 3 * cw, top, bottom, numbers=t == 0)
        ax.text(x0 + 1.5 * cw, 1, title, va="top", ha="center", fontsize=LABEL, fontweight="bold")
        for i, (p, q, color) in enumerate((("A", "A", ORANGE), ("A", "B", NAVY), ("B", "B", BLUE))):
            x = x0 + (i + 0.5) * cw
            tag(ax, x - 4.6, bottom + 5.8, p, 8)
            tag(ax, x + 4.6, bottom + 5.8, q, 8)
            got = d and d["pairs"][task].get(f"{GROUP[p]} | {GROUP[q]}")
            if not got:
                ax.add_patch(Rectangle((x - 0.36 * cw, y(100)), 0.72 * cw, bottom - y(100), fc=EMPTY, ec="none"))
                continue
            if got["ci95"]:
                lo, hi = got["ci95"]
                ax.add_patch(Rectangle((x - 0.38 * cw, y(hi)), 0.76 * cw, y(lo) - y(hi), fc=color, ec="none", alpha=0.2, zorder=1))
            ax.plot([x - 0.38 * cw, x + 0.38 * cw], [y(got["mean"])] * 2, color=color, lw=5, solid_capstyle="butt", zorder=3)
            dots(ax, x, y, list(got["run_pairs"].values()), color, 0.6 * cw)
            ax.text(x, top - 8, f"{got['mean']:.0f}", ha="center", va="center_baseline", fontsize=32, fontweight="bold")
    save(fig, "stranger")


def icon(ax, x, y, what):
    """The pictures of "Nobody is told who leads", small. x, y = middle of the bar."""
    def robot(dx, color):
        ax.add_patch(FancyBboxPatch((x + dx - 3, y - 2.3), 6, 4.6, boxstyle="round,pad=0,rounding_size=.8", fc=color, ec="none", zorder=3))
    def arrow(dx, y0, y1, color):
        ax.annotate("", (x + dx, y1), (x + dx, y0), arrowprops=dict(arrowstyle="-|>,head_width=.3,head_length=.35", lw=3.5, color=color, shrinkA=0, shrinkB=0))
    robot(-13, BLUE), robot(13, ORANGE)
    if what == "detach":
        ax.plot([x - 10, x - 2.5], [y, y], color="#333", lw=4), ax.plot([x + 2.5, x + 10], [y, y], color="#333", lw=4)
        ax.plot([x - 2.5, x - 0.8], [y, y - 2.2], color=CRIT, lw=4), ax.plot([x + 2.5, x + 0.8], [y, y + 2.2], color=CRIT, lw=4)
        arrow(-13, y - 2.5, y - 8.5, BLUE), arrow(13, y + 2.5, y + 7.6, ORANGE)
    else:
        ax.plot([x - 10, x + 10], [y, y], color="#333", lw=4)
    if what == "success":
        ax.add_patch(Circle((x, y - 6.5), 2.6, fc="none", ec=GOOD, lw=4))
        arrow(-13, y - 2.5, y - 6, BLUE), arrow(13, y - 2.5, y - 8.5, ORANGE)
    if what == "collision":
        ax.add_patch(Circle((x, y - 4.2), 3.8, fc="#c9cdd4", ec=INK2, lw=1.5))


def stack(ax, x, y, w, h, ended, numbers):
    n = sum(ended.values())
    for k, (color, ink, _) in ENDS.items():
        s = w * ended.get(k, 0) / n
        if s <= 0:
            continue
        ax.add_patch(Rectangle((x, y), max(s - 0.5, 0.2), h, fc=color, ec="none"))
        if numbers and s > 11:
            ax.text(x + s / 2, y + h / 2, f"{100 * ended[k] / n:.0f}", ha="center", va="center_baseline", fontsize=LABEL, color=ink, fontweight="bold")
        x += s


def teamwork(d):
    fig, ax = canvas(W, H)
    pair = f"{GROUP['A']} | {GROUP['B']}"
    seen = {k for t, _ in TASKS for k in (d["pairs"][t][pair]["ended"] if d else ())}
    if seen - set(ENDS):
        raise SystemExit(f"fig_questions: unknown outcome {seen - set(ENDS)}")
    shown = [k for k in ENDS if k != "drop" or k in seen]
    cw = W / len(shown)
    for i, k in enumerate(shown):
        x = (i + 0.5) * cw
        if k != "drop":
            icon(ax, x, 10.3, k)
        ax.add_patch(Rectangle((x - 27, 19.2), 5.5, 5.5, fc=ENDS[k][0], ec="none"))
        ax.text(x - 19.5, 22, ENDS[k][2], va="center_baseline", fontsize=SMALL)
    left, right = 58, 27
    w = W - left - right
    ax.text(W, 27, "fail", ha="right", va="center_baseline", fontsize=SMALL, color=INK2)
    for i, (task, title) in enumerate(TASKS):
        y = 32 + i * 18.6
        ax.text(0, y + 2.6, title, va="center_baseline", fontsize=LABEL, fontweight="bold")
        got = d and d["pairs"][task][pair]
        if not got:
            ax.add_patch(Rectangle((left, y), w, 9, fc=EMPTY, ec="none"))
            ax.add_patch(Rectangle((left, y + 9.8), w, 3.6, fc=EMPTY, ec="none"))
            continue
        tw = got["teamwork"]
        ax.text(0, y + 10.8, f"{tw['trips']:,} of {tw['of_trips']:,}", va="center_baseline", fontsize=SMALL, color=INK2)
        if tw["trips"]:
            stack(ax, left, y, w, 9, tw["ended"], True)
            ax.text(W, y + 4.6, f"{tw['fail']:.0f}%", ha="right", va="center_baseline", fontsize=34, fontweight="bold")
        stack(ax, left, y + 9.8, w, 3.6, got["ended"], False)
    save(fig, "teamwork")


def way(d):
    fig, ax = canvas(W, H)
    left, gap, top, bottom = 18, 9, 24, 66
    cw = (W - left - 2 * gap) / 12
    for t, (task, title) in enumerate(TASKS):
        x0 = left + t * (4 * cw + gap)
        got = (d or {}).get("whose_way", {}).get(task, {}).get(INSISTS, {})
        y = axis(ax, x0, x0 + 4 * cw, top, bottom, numbers=t == 0)
        ax.text(x0 + 2 * cw, 1, title, va="top", ha="center", fontsize=LABEL, fontweight="bold")
        for i, s in enumerate("ABCD"):
            x, color, g = x0 + (i + 0.5) * cw, ORANGE if s in "AC" else BLUE, got.get(GROUP[s])
            tag(ax, x, bottom + 5.8, s, 8)
            if not g:
                ax.add_patch(Rectangle((x - 0.33 * cw, y(100)), 0.66 * cw, bottom - y(100), fc=EMPTY, ec="none"))
                continue
            v = g["followed"]["mean"]
            ax.add_patch(Rectangle((x - 0.33 * cw, y(v)), 0.66 * cw, bottom - y(v), fc=color if s in "AB" else "white", ec=color, lw=3,
                                   alpha=0.55 if s in "AB" else 1, zorder=1))
            dots(ax, x - 0.12 * cw, y, list(g["followed"]["runs"].values()), INK, 0.4 * cw)
            ax.add_patch(Circle((x + 0.26 * cw, y(g["success"]["mean"])), 2.3, fc="none", ec="white", lw=7, zorder=5))
            ax.add_patch(Circle((x + 0.26 * cw, y(g["success"]["mean"])), 2.3, fc="none", ec=GOOD, lw=4, zorder=6))
            ax.text(x, top - 8, f"{v:.0f}", ha="center", va="center_baseline", fontsize=30, fontweight="bold")
        if got:
            some = next(iter(got.values()))
            ax.text(x0 + 2 * cw, bottom + 15.5, f"{some['scenes']} of {d['source']['scenes_per_task']} scenes", ha="center", va="center_baseline", fontsize=SMALL, color=INK2)
    save(fig, "way")


LEARNED = ("ln_ab", "ln_ab_first", "ln_ab_last", "ln_ab_low", "ln_team_lo", "ln_team_hi", "ln_worst", "ln_worst_under", "ln_way_A", "ln_way_B", "ln_way_D",
           "ln_panel_A", "ln_panel_B", "ln_panel_C", "ln_panel_D", "ln_way_A_lo", "ln_way_A_hi", "ln_way_B_lo", "ln_way_B_hi", "ln_way_D_lo", "ln_way_D_hi", "ln_ad", "ln_team_AA",
           "ln_aa", "ln_bb", "d_ac", "d_bd")


def signed(d) -> str:
    mid, lo, hi = (f"{round(v):+d}".replace("-", "−") for v in (d["diff"], *d["ci95"]))
    return f"{mid}&nbsp;[{lo},&nbsp;{hi}]"


def texts(d) -> dict[str, str]:
    """The numbers inside the section's captions."""
    if not d:
        return {"ar_diff": "(pending).", "ar_trips": "(pending).", "ar_met": "", "ar_met_short": ""} | {k: "(pending)" for k in LEARNED}
    if d["panel"].get("Lucas script") != ["L_firm"] or len(d["panel"]) != 2 or "Lucas held-out robot" not in d["panel"]:
        raise SystemExit(f"fig_questions: the caption names another common panel than {d['panel']}")
    c = d["compare"]["all"]
    # each design against its own control first (fixed before the run); A against B was added after the results were opened
    late = lambda x: (x[0], x.split(" - ")[1][0]) == ("A", "B")
    diff = "; ".join(f"{x[0]}&nbsp;−&nbsp;{x.split(' - ')[1][0]}&nbsp;{signed(v['panel'])}" + (" (added after the results)" if late(x) else "")
                     for x, v in sorted(c.items(), key=lambda kv: (late(kv[0]), kv[0])))
    n = [{s: w.get(GROUP[s], {}).get("n_choice", 0) for s in "ABCD"} for w in (d["whose_way"][t].get(INSISTS, {}) for t, _ in TASKS)] if "whose_way" in d else []
    trips = "/".join(str(k["A"]) for k in n) + " trips (C: " + "/".join(str(k["C"]) for k in n) + ")." if n else "no side counts."
    first = d.get("whose_way", {}).get("T1", {}).get(INSISTS, {})
    met = [s for s in "ABCD" if first.get(GROUP[s], {}).get("why_not") == "met in training"]
    return {"ar_diff": diff + ".", "ar_trips": trips, "ar_met": " and ".join(met) + " practised with this script." if met else "",
            "ar_met_short": " (" + " and ".join(met) + " trained with it)" if met else ""} | learned(d)


def learned(d) -> dict[str, str]:
    """The numbers of the takeaway band and of "What we learned" (same rounding as the figures)."""
    A, B, D = GROUP["A"], GROUP["B"], GROUP["D"]
    tasks = [t for t, _ in TASKS]
    r = lambda v: str(round(v))
    per_task = lambda f: "&nbsp;/&nbsp;".join(r(f(t)) for t in tasks)
    pair = lambda t, x, y: d["pairs"][t][f"{x} | {y}"]
    panel = lambda g: d["scores"]["all"][g]["panel"]
    way = lambda g: per_task(lambda t: d["whose_way"][t][INSISTS][g]["followed"]["mean"])
    team = [pair(t, A, B)["teamwork"]["fail"] for t in tasks]
    n = {"ln_ab": per_task(lambda t: pair(t, A, B)["mean"]), "ln_ab_first": r(pair(tasks[0], A, B)["mean"]),
         "ln_ab_last": r(pair(tasks[-1], A, B)["mean"]), "ln_ab_low": per_task(lambda t: pair(t, A, B)["pair_low"]),
         "ln_team_lo": r(min(team)), "ln_team_hi": r(max(team)),
         "ln_worst": r(max(v["worst"]["mean"] for v in d["scores"]["all"].values())),
         # the next multiple of 5 above every design's worst family, so "under N%" holds before rounding too
         "ln_worst_under": str(5 * (math.floor(max(v["worst"]["mean"] for v in d["scores"]["all"].values()) / 5) + 1)),
         "ln_way_A": way(A), "ln_way_B": way(B), "ln_way_D": way(D)}
    n["ln_ad"] = per_task(lambda t: pair(t, A, D)["mean"])  # A with B's control, beside A with B
    n["ln_team_AA"] = per_task(lambda t: pair(t, A, A)["teamwork"]["fail"])
    n["ln_aa"], n["ln_bb"] = (per_task(lambda t: pair(t, g, g)["mean"]) for g in (A, B))  # other runs of the same design
    # each design over its own control, same never-met partners (the common panel), in points
    for tag, name in (("d_ac", f"{A} - {GROUP['C']}"), ("d_bd", f"{B} - {D}")):
        n[tag] = r(d["compare"]["all"][name]["panel"]["diff"])
    for s, g in (("A", A), ("B", B), ("D", D)):
        went = [d["whose_way"][t][INSISTS][g]["followed"]["mean"] for t in tasks]
        n[f"ln_way_{s}_lo"], n[f"ln_way_{s}_hi"] = r(min(went)), r(max(went))
    for s in "ABCD":
        runs = panel(GROUP[s])["runs"]
        n[f"ln_panel_{s}"] = r(panel(GROUP[s])["mean"]) if len(runs) > 2 else "&nbsp;/&nbsp;".join(r(v) for v in sorted(runs.values()))
    return n


def draw(folder: Path, out: Path | None = None) -> tuple[dict | None, dict[str, str]]:
    style.OUT = out or style.OUT
    path = folder / "arena_stats.json"
    d = json.loads(path.read_text()) if path.exists() else None
    stranger(d), teamwork(d), way(d)
    return d, texts(d)
