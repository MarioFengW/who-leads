"""The arena: every policy under test with every partner (experiments/arena on branch crasni/arena).

Reads arena.csv, arena_meta.json (aggregate.py), arena_sides.csv (sides.py) and, for the score columns, arena_stats.json. A cell is the mean
over the row policy's training runs of its success rate with that partner (both ends of the bar; the
partner's runs pooled with equal weight), +- the standard deviation over those runs. Pairs of one
model with its own copy are left out: the diagonal is "another training run of the same policy".
R_insists is counted on scenes with a choice only (rule fixed before the run), so it needs
arena_sides.csv; without that file its cells stay empty.

    python fig_arena.py [DIR [OUT]]     # default: ../data/arena -> figs/out; no arena.csv there: empty cells

build.py calls draw() itself.
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.colors as mc
from matplotlib.patches import FancyBboxPatch, Rectangle

import style
from style import BLUE, BLUES, INK, INK2, LABEL, ORANGE, SMALL, fig_mm, save

DATA = Path(__file__).resolve().parents[1] / "data" / "arena"
ROWS = [("A Ryan final", "A", "Ryan's robot"), ("B Lucas final", "B", "Lucas's robot"),
        ("C Ryan only-led", "C", "Ryan's control"),
        ("D Lucas self-play", "D", "Lucas's control")]
TASKS = [("T1", "1 obstacle"), ("T4", "4 obstacles"), ("T8", "8 obstacles")]
# (heading, [(key, column of arena.csv, label)])
STRIP = [
    ("Ryan's scripts", [("R_leads", "col_id", "leads"), ("R_passive", "col_id", "passive"), ("R_follows", "col_id", "follows"),
                        ("R_insists", "col_id", "insists on\nits side*"), ("R_switch_A", "col_id", "insists\nmidway"),
                        ("R_switch_B", "col_id", "passive\nmidway")]),
    ("Lucas's scripts", [("L_easy", "col_id", "follower"), ("L_firm", "col_id", "firm\nleader")]),
    ("Lucas's robots", [("Lucas practice robot", "col_group", "practice\nrobots"), ("Lucas held-out robot", "col_group", "held-out\nrobots")]),
]
CHOICE_ONLY = "R_insists"
# What the empty figure (no data yet) marks; with data these come from arena.csv and arena_meta.json.
PLANNED = {
    "met_in_training": {"A Ryan final": ["Ryan script"], "C Ryan only-led": ["R_passive", "R_follows"],
                        "B Lucas final": ["own copy", "L_easy", "Lucas practice robot"], "D Lucas self-play": ["own copy"]},
    "same_root": {"s30": ["B Lucas final", "D Lucas self-play"]},
}
CMAP = mc.LinearSegmentedColormap.from_list("b", ["#ffffff", *BLUES[:7]])
NAVY = "#12305c"


def load(folder: Path):
    """(rows, meta), or (None, PLANNED) while there is no arena. Adds the R_insists rows of the sides file."""
    if not (folder / "arena.csv").exists():
        return None, PLANNED
    rows = list(csv.DictReader((folder / "arena.csv").open()))
    meta = json.loads((folder / "arena_meta.json").read_text())
    if meta.get("only"):
        sys.exit("fig_arena: this is a partial arena")
    rows = [r for r in rows if r["col_id"] != CHOICE_ONLY]
    if (folder / "arena_sides.csv").exists():
        for r in csv.DictReader((folder / "arena_sides.csv").open()):
            if r["col_id"] == CHOICE_ONLY and int(r["n_choice"]):
                e, c = meta["entries"][r["row_id"]], meta["entries"][r["col_id"]]
                rows.append({"task": r["task"], "row_id": r["row_id"], "row_group": e["group"], "col_id": r["col_id"],
                             "col_group": c["group"], "own_copy": "0", "n": r["n_choice"], "success": r["success_choice"], "same_root": ""})
    else:
        print(f"fig_arena: no arena_sides.csv, so {CHOICE_ONLY} stays empty")
    return rows, meta


def rate(rows, tasks, row_group, col, by) -> tuple[float, float] | None:
    """(mean, s.d.) over the row group's training runs of success %. In a run, tasks weigh the same,
    and within a task partners weigh the same."""
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0, 0])))  # run -> task -> partner -> [success, n]
    for r in rows or []:
        if r["task"] in tasks and r["row_group"] == row_group and r[by] == col and r["own_copy"] == "0":
            c = per[r["row_id"]][r["task"]][r["col_id"]]
            c[0] += int(r["success"])
            c[1] += int(r["n"])
    if not per:
        return None
    for run, t in per.items():
        assert set(t) == set(tasks), (run, col, "tasks missing", set(tasks) - set(t))
    runs = [statistics.mean(statistics.mean(100 * s / n for s, n in p.values()) for p in t.values()) for t in per.values()]
    return statistics.mean(runs), statistics.stdev(runs)


def kind(rows, meta, row_group, col, by) -> str:
    """'root' = both continue the same start robot, 'met' = practised with it, '' = never met."""
    if rows is None:
        roots = [g for g in meta["same_root"].values() if row_group in g and col in g]
    else:
        marks = {bool(r["same_root"]) for r in rows if r["row_group"] == row_group and r[by] == col and r["own_copy"] == "0"}
        assert len(marks) <= 1, (row_group, col, "some pairs share a root and some do not")
        roots = marks - {False}
    if roots:
        return "root"
    met = meta["met_in_training"].get(row_group, [])
    group = "Ryan script" if col.startswith("R_") else "Lucas script" if col.startswith("L_") else col
    return "met" if {col, group} & set(met) else ""


def cell(ax, x, y, w, h, got, kind="", mark=False, size=LABEL, italic=False):
    """One cell in mm. Outline: thick navy = the two designs meet; inner line = met; inner dashes = same root."""
    v = got[0] if got else None
    dark = v is not None and v > 74
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1",
                                fc="#e9edf3" if v is None else CMAP(v / 100), ec=NAVY if mark else "#dfe3ea", lw=5 if mark else 1,
                                zorder=3 if mark else 1))
    if kind:
        ax.add_patch(Rectangle((x + 0.8, y + 0.8), w - 1.6, h - 1.6, fc="none", ec="white" if dark else INK, lw=2,
                               ls=(0, (2.5, 1.8)) if kind == "root" else "-", zorder=4))
    if got:
        color = "white" if dark else INK
        split = 0.43 if round(got[1]) >= 10 else 0.49  # a two-digit spread needs the room on its right
        ax.text(x + split * w, y + h / 2 - 0.8, f"{v:.0f}", ha="right", va="center_baseline", fontsize=size, color=color, fontweight="bold", zorder=5,
                fontstyle="italic" if italic else "normal")  # italic: a design with other runs of itself, a reference
        ax.text(x + (split + 0.05) * w, y + h / 2 - 0.8, f"±{got[1]:.0f}", ha="left", va="center_baseline", fontsize=min(size, SMALL), color=color, zorder=5)


def canvas(w, h):
    """An axes in mm, y down."""
    fig = fig_mm(w, h)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis("off")
    return fig, ax


def tag(ax, x, y, letter, s=9):
    """Orange = Ryan, blue = Lucas; filled = the design, outlined = its control."""
    color = ORANGE if letter in "AC" else BLUE
    ax.add_patch(FancyBboxPatch((x - s / 2, y - s / 2), s, s, boxstyle="round,pad=0,rounding_size=1",
                                fc=color if letter in "AB" else "white", ec=color, lw=3))
    ax.text(x, y, letter, ha="center", va="center_baseline", fontsize=SMALL, fontweight="bold", color="white" if letter in "AB" else INK)


def four(rows, meta, w=776, h=65):
    """Three 4 x 4 pictures: learned policies with each other."""
    fig, ax = canvas(w, h)
    left, gap, top, ch = 77, 11, 18.5, 11.4
    cw = (w - left - 2 * gap - 1) / 12
    for j, (_, short, name) in enumerate(ROWS):
        y = top + (j + 0.5) * ch
        tag(ax, 6, y, short)
        ax.text(13, y, name, va="center_baseline", fontsize=LABEL, fontweight="bold")
    for t, (task, title) in enumerate(TASKS):
        x0 = left + t * (4 * cw + gap)
        ax.text(x0, 0.5, title, va="top", fontsize=LABEL, fontweight="bold")
        for i, (cg, short, _) in enumerate(ROWS):
            tag(ax, x0 + (i + 0.5) * cw, top - 4.4, short, 7.6)
            for j, (rg, _, _) in enumerate(ROWS):
                cell(ax, x0 + i * cw + 1, top + j * ch + 0.6, cw - 2, ch - 1.2, rate(rows, [task], rg, cg, "col_group"),
                     kind(rows, meta, rg, cg, "col_group"), mark={i, j} == {0, 1}, size=28, italic=i == j)
    save(fig, "arena4")


FAMILY = {"A Ryan final": "robots A", "B Lucas final": "robots B", "C Ryan only-led": "robots C", "D Lucas self-play": "robots D",
          "Ryan script": "Ryan's scripts", "Lucas script": "Lucas's scripts", "Lucas practice robot": "practice robots",
          "Lucas held-out robot": "held-out robots"}


def score_columns(ax, x, top, ch, scores):
    """Right of the strip: stranger score with its range, common panel, worst family (arena_stats.py)."""
    xs = (x, x + 93, x + 162)
    for at, end, title, sub in zip(xs, (84, 61, 135), ("Stranger score", "Common panel", "Worst family"),
                                   ("own never-met families", "same partners", "of the never met"), strict=True):
        ax.text(at, 0.5, title, va="top", fontsize=LABEL, fontweight="bold")
        ax.plot([at, min(at + end, 775)], [9.5, 9.5], color=INK2, lw=1.5)
        ax.text(at, top - 2.6, sub, va="baseline", fontsize=SMALL, color=INK2)
    ax.plot([x - 5, x - 5], [0, top + 4 * ch], color="#c3cad6", lw=1.5)

    def number(at, y, s, weight="normal", line=False):
        """Mean and spread; a design with two runs shows both values."""
        runs = list(s["runs"].values())
        big, small = (f"{s['mean']:.0f}", f"±{s['sd']:.0f}") if len(runs) > 2 else (" / ".join(f"{v:.0f}" for v in runs), "")
        t = ax.text(at, y, big, va="center_baseline", fontsize=28, fontweight=weight)
        ax.figure.canvas.draw()
        box = t.get_window_extent().transformed(ax.transData.inverted())
        if line:
            ax.plot([box.x0, box.x1], [y + 4.3] * 2, color=INK, lw=2.5)
        ax.text(box.x1 + 1.5, y, small, va="center_baseline", fontsize=SMALL, color=INK2)

    order = sorted((v["panel"]["mean"] for v in (scores or {}).values() if v["panel"]), reverse=True)
    for j, (g, _, _) in enumerate(ROWS):
        y, s = top + (j + 0.5) * ch, (scores or {}).get(g)
        if not s:
            for at, w in zip(xs, (86, 50, 112), strict=True):
                ax.add_patch(Rectangle((at, y - ch / 2 + 0.8), w, ch - 1.6, fc="#e9edf3", ec="none"))
            continue
        number(xs[0], y, s["stranger"])
        ax.text(xs[0] + 40, y, f"range {s['range']:.0f}", va="center_baseline", fontsize=SMALL, color=INK2)
        if s["panel"]:
            rank = order.index(s["panel"]["mean"])
            number(xs[1], y, s["panel"], "bold" if rank == 0 else "normal", line=rank == 1)
        number(xs[2], y, s["worst"])
        ax.text(xs[2] + 37, y, FAMILY[s["worst"]["family"]], va="center_baseline", fontsize=SMALL)


def strip(rows, meta, tasks, name, scores=None, w=776, h=73):
    """Each policy under test with ten more partners, then its scores; `tasks` are averaged with equal weight."""
    fig, ax = canvas(w, h)
    left, gap, top, ch, cw = 77, 5, 28, 11.2, 38
    for j, (_, short, text) in enumerate(ROWS):
        tag(ax, 6, top + (j + 0.5) * ch, short)
        ax.text(13, top + (j + 0.5) * ch, text, va="center_baseline", fontsize=LABEL, fontweight="bold")
    x = left
    for title, cols in STRIP:
        ax.text(x + 1, 0.5, title, va="top", fontsize=LABEL, fontweight="bold")
        ax.plot([x + 1, x + len(cols) * cw - 1], [9.5, 9.5], color=INK2, lw=1.5)
        for key, by, label in cols:
            ax.text(x + cw / 2, top - 2.6, label, ha="center", va="baseline", fontsize=SMALL, color=INK2, linespacing=0.9)
            for j, (rg, _, _) in enumerate(ROWS):
                cell(ax, x + 0.8, top + j * ch + 0.6, cw - 1.6, ch - 1.2, rate(rows, tasks, rg, key, by), kind(rows, meta, rg, key, by))
            x += cw
        x += gap
    score_columns(ax, x + 5, top, ch, scores)
    save(fig, name)


def draw(folder: Path = DATA, out: Path | None = None) -> dict | None:
    """Writes arena4 and the strips; returns the meta, or None if there is no data yet."""
    style.OUT = out or style.OUT
    rows, meta = load(folder)
    path = folder / "arena_stats.json"
    scores = json.loads(path.read_text())["scores"] if path.exists() else {}
    four(rows, meta)
    strip(rows, meta, [t for t, _ in TASKS], "arena_strip_all", scores.get("all"))
    if rows:
        for task, _ in TASKS:
            strip(rows, meta, [task], f"arena_strip_{task}", scores.get(task))
    return meta if rows else None


if __name__ == "__main__":
    draw(*[Path(a) for a in sys.argv[1:]])
