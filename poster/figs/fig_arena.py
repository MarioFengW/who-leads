"""The arena: every policy under test with every partner (experiments/arena on branch crasni/arena).

Reads arena.csv and arena_meta.json as aggregate.py writes them. A cell is the mean over the row
policy's training runs of its success rate with that partner (both ends of the bar; the partner's
runs pooled with equal weight). Pairs of one model with its own copy are left out: the diagonal is
"another training run of the same policy".

    python fig_arena.py [DIR]     # default: ../data/arena
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mc
from matplotlib.patches import FancyBboxPatch, Rectangle

from style import BLUES, INK, INK2, LABEL, SMALL, fig_mm, save

DATA = Path(__file__).resolve().parents[1] / "data" / "arena"
ROWS = [("A Ryan final", "A", "both roles"), ("B Lucas final", "B", "many partners"),
        ("C Ryan only-led", "C", "only led"), ("D Lucas self-play", "D", "only itself")]
TASKS = [("T1", "1 obstacle"), ("T4", "4 obstacles"), ("T8", "8 obstacles")]
NAMES = {"R_leads": "leads", "R_follows": "follows", "R_insists": "insists",
         "R_switch_A": "follow, lead,\nfollow", "R_switch_B": "lead, follow,\nlead",
         "L_easy": "follower\nscript", "L_firm": "firm\nscript",
         "Lucas practice robot": "B's practice\nrobots", "Lucas held-out robot": "held-out\nrobots"}
mpl.rcParams["hatch.linewidth"] = 1.2  # thin, so the number stays readable
CMAP = mc.LinearSegmentedColormap.from_list("b", ["#ffffff", *BLUES[:7]])


def load(folder: Path):
    rows = list(csv.DictReader((folder / "arena.csv").open()))
    return rows, json.loads((folder / "arena_meta.json").read_text())


def rate(rows, task, row_group, cols, by="col_id") -> tuple[float, int] | None:
    """Mean over the row group's runs of the mean over partners of success %. (value, runs)."""
    per = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # row run -> partner -> [success, n]
    for r in rows:
        if r["task"] == task and r["row_group"] == row_group and r[by] in cols and r["own_copy"] == "0":
            c = per[r["row_id"]][r["col_id"]]
            c[0] += int(r["success"])
            c[1] += int(r["n"])
    if not per:
        return None
    runs = [sum(100 * s / n for s, n in p.values()) / len(p) for p in per.values()]
    return sum(runs) / len(runs), len(runs)


def cell(ax, x, y, v, met=False, same=False, mark=False, size=LABEL):
    if v is None:
        ax.add_patch(Rectangle((x + 0.03, y + 0.04), 0.94, 0.92, fc="#f2f3f5", ec="none"))
        return
    ax.add_patch(FancyBboxPatch((x + 0.03, y + 0.04), 0.94, 0.92, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=CMAP(v / 100), ec=INK if mark else "#dfe3ea", lw=3 if mark else 1))
    if met:  # practised with this kind of partner: hatched, shown but not a zero-shot cell
        ax.add_patch(Rectangle((x + 0.03, y + 0.04), 0.94, 0.92, fc="none", ec=(1, 1, 1, 0.6), hatch="///", lw=0))
    ax.text(x + 0.5, y + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=size,
            color="white" if v > 58 else INK, fontweight="bold" if mark else "normal",
            fontstyle="italic" if same else "normal")


def four(rows, w=470, h=140):
    """Three 4 x 4 pictures: learned policies with each other."""
    fig = fig_mm(w, h)
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.80, bottom=0.02, wspace=0.14)
    for ax, (task, title) in zip(axes, TASKS):
        for j, (rg, rl, _) in enumerate(ROWS):
            for i, (cg, _, _) in enumerate(ROWS):
                got = rate(rows, task, rg, {cg}, by="col_group")
                cell(ax, i, j, got and got[0], same=i == j, mark={i, j} == {0, 1})
            ax.text(-0.18, j + 0.5, rl, ha="right", va="center", fontsize=LABEL, fontweight="bold")
            ax.text(j + 0.5, -0.12, rl, ha="center", va="bottom", fontsize=LABEL, fontweight="bold")
        ax.text(2, -0.75, title, ha="center", va="bottom", fontsize=LABEL, fontweight="bold")
        ax.set_xlim(-0.05, 4.02)
        ax.set_ylim(4.02, 0)
        ax.axis("off")
    save(fig, "arena4")


def strip(rows, meta, task="T1", w=760, h=100):
    """Each policy under test with every partner, one task; hatched = practised with this kind."""
    groups = meta["groups"]
    blocks = [("learned robots", [(g, "col_group", s) for g, s, _ in ROWS if g in groups])]
    for title, g, pooled in (("scripted: roles (Ryan)", "Ryan script", False), ("scripted (Lucas)", "Lucas script", False),
                             ("B trained with", "Lucas practice robot", True), ("never met", "Lucas held-out robot", True)):
        if g in groups:
            blocks.append((title, [(g, "col_group", NAMES.get(g, g))] if pooled else
                           [(e, "col_id", NAMES.get(e, e)) for e in groups[g]]))
    group_of = {e: g for g, ids in groups.items() for e in ids}  # met_in_training names ids or groups
    fig = fig_mm(w, h)
    ax = fig.add_axes([0.125, 0.02, 0.865, 0.70])
    x = 0.0
    for title, cols in blocks:
        x0 = x
        for key, by, label in cols:
            for j, (rg, _, _) in enumerate(ROWS):
                met = meta["met_in_training"].get(rg, [])
                got = rate(rows, task, rg, {key}, by=by)
                cell(ax, x, j, got and got[0], met=key in met or group_of.get(key) in met, same=key == rg, size=SMALL)
            ax.text(x + 0.5, -0.12, label, ha="center", va="bottom", fontsize=SMALL - 3, color=INK2, linespacing=0.95)
            x += 1
        ax.plot([x0 + 0.05, x - 0.05], [-1.05, -1.05], color=INK2, lw=1.5, clip_on=False)
        ax.text((x0 + x) / 2, -1.15, title, ha="center", va="bottom", fontsize=SMALL, fontweight="bold", linespacing=0.95)
        x += 0.3
    for j, (_, short, text) in enumerate(ROWS):
        ax.text(-0.15, j + 0.5, f"{short}  {text}", ha="right", va="center", fontsize=SMALL, fontweight="bold")
    ax.set_xlim(0, x - 0.3)
    ax.set_ylim(4.02, 0)
    ax.axis("off")
    save(fig, f"arena_strip_{task}")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA
    rows, meta = load(folder)
    four(rows)
    for task in meta["tasks"]:
        strip(rows, meta, task)
