# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/11_figs_main.py
"""Figures from the summary tables (no trip is re-read): front/rear matrix, A x B by who starts in
front, hit rates by start position, sides, scene heatmap, variance split, B x D by keep run."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

plt = lib.setup_mpl()
OUTS = ("success", "collision", "detach", "timeout")
ONAME = {"success": "success", "collision": "collision", "detach": "bar torn loose", "timeout": "time out"}
DN = {"A": "A (Ryan final)", "B": "B (Lucas final)", "C": "C (Ryan only-led)", "D": "D (Lucas self-play)"}

# ---- F01 front x rear matrix ------------------------------------------------------------------------
M = lib.read_csv(lib.TAB / "front_rear_matrix.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9))
for ax, tk in zip(axes, lib.TASKS, strict=True):
    Z = np.zeros((4, 4))
    N = np.zeros((4, 4), int)
    for a, f in enumerate("ABCD"):
        for b, r in enumerate("ABCD"):
            x = next(m for m in M if m["task"] == tk and m["front"] == f and m["rear"] == r and m["which"] == "all")
            Z[a, b], N[a, b] = 100 * float(x["success_share"]), int(x["n"])
    im = ax.imshow(Z, vmin=0, vmax=100, cmap="viridis")
    for a in range(4):
        for b in range(4):
            ax.text(b, a, f"{Z[a, b]:.0f}%\nn={N[a, b]}", ha="center", va="center", fontsize=8,
                    color="white" if Z[a, b] < 60 else "black")
    ax.set_xticks(range(4), list("ABCD"))
    ax.set_yticks(range(4), list("ABCD"))
    ax.set_xlabel("design starting at the rear end")
    ax.set_ylabel("design starting at the front end")
    ax.set_title(f"{tk[1]} obstacle{'s' if tk != 'T1' else ''}: success")
    for s in ax.spines.values():
        s.set_visible(False)
fig.suptitle("Success by which design starts nearer the goal (bar along the trip at the start; arena key 2026)", y=1.02)
fig.savefig(lib.FIG / "F01_front_rear_matrix.png")
plt.close(fig)

# ---- F02 A x B (and A x D, A x C, B x C) by who is in front --------------------------------------------
C = lib.read_csv(lib.TAB / "front_rear_classes.csv")
O = lib.read_csv(lib.TAB / "pairing_outcomes.csv")
fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharey=True)
for row, (pair, refs) in enumerate((("A-B", ("A-A", "B-B")), ("A-C", ("A-A", "A-D")))):
    for ax, tk in zip(axes[row], lib.TASKS, strict=True):
        a, b = pair.split("-")
        bars = []
        r = next(o for o in O if o["task"] == tk and o["class"] == refs[0])
        bars.append((f"{refs[0]}\n(all)", {o: float(r[o + "_share"]) for o in OUTS}, int(r["n"])))
        for w, lab in (("first", f"{pair}\n{a} in front"), ("across", f"{pair}\nbar across"), ("second", f"{pair}\n{b} in front")):
            r = next(c for c in C if c["task"] == tk and c["class"] == pair and c["front"] == w)
            bars.append((lab, {o: float(r[o + "_share"]) for o in OUTS}, int(r["n"])))
        r = next(o for o in O if o["task"] == tk and o["class"] == refs[1])
        bars.append((f"{refs[1]}\n(all)", {o: float(r[o + "_share"]) for o in OUTS}, int(r["n"])))
        for j, (lab, sh, n) in enumerate(bars):
            bot = 0
            for o in OUTS:
                ax.bar(j, 100 * sh[o], bottom=bot, color=lib.OUTCOME_COLOR[o], width=0.75, label=ONAME[o] if j == 0 else None)
                if sh[o] > 0.06:
                    ax.text(j, bot + 50 * sh[o], f"{100 * sh[o]:.0f}", ha="center", va="center", fontsize=8, color="white")
                bot += 100 * sh[o]
            ax.text(j, 101, f"n={n}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(bars)), [b_[0] for b_ in bars], fontsize=7.5)
        ax.set_ylim(0, 108)
        ax.set_title(f"{tk[1]} obstacle{'s' if tk != 'T1' else ''}")
        if tk == "T1":
            ax.set_ylabel("share of trips (%)")
hs, ls = axes[0, 0].get_legend_handles_labels()
fig.legend(hs, ls, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.03))
fig.suptitle("The same two designs, split by which one starts at the front end of the bar", y=0.99)
fig.tight_layout()
fig.savefig(lib.FIG / "F02_outcome_by_front.png")
plt.close(fig)

# ---- F03 hit rate of one robot by start position -----------------------------------------------------
H = lib.read_csv(lib.TAB / "front_hit_rates.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, tk in zip(axes, lib.TASKS, strict=True):
    x = 0
    ticks = []
    for d in "ABD":
        for pos, hatch in (("front", ""), ("across", ".."), ("rear", "//")):
            for p in "ABD":
                r = next(h for h in H if h["task"] == tk and h["design"] == d and h["partner"] == p and h["position"] == pos)
                ax.bar(x, 100 * float(r["hit_rate"]), color=lib.DESIGN_COLOR[p], hatch=hatch, ec="k", lw=0.4, width=0.9)
                x += 1
            x += 0.6
        ticks.append((x - 6.2, d))
        x += 1.2
    ax.set_xticks([t[0] for t in ticks], [f"{t[1]} robot" for t in ticks])
    ax.set_title(f"{tk[1]} obstacle{'s' if tk != 'T1' else ''}")
    if tk == "T1":
        ax.set_ylabel("trips in which this robot hit\nan obstacle or wall (%)")
from matplotlib.patches import Patch  # noqa: E402

axes[0].legend(handles=[Patch(fc=lib.DESIGN_COLOR[p], ec="k", label=f"partner {p}") for p in "ABD"]
               + [Patch(fc="w", ec="k", label="starts in front"), Patch(fc="w", ec="k", hatch="..", label="bar across"),
                  Patch(fc="w", ec="k", hatch="//", label="starts at the rear")], fontsize=7, loc="upper right")
fig.suptitle("Who hits: a robot's own collisions by its start position and its partner's design", y=1.02)
fig.savefig(lib.FIG / "F03_hit_rate_by_position.png")
plt.close(fig)

# ---- F09 sides: whose own side ---------------------------------------------------------------------
S = lib.read_csv(lib.TAB / "sides_conflict.csv")
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9))
ax = axes[0]
labs, x = [], 0
for pair in ("A-B", "A-D", "B-D", "A-A"):
    for tk in lib.TASKS:
        r = next((s for s in S if s["pair"] == pair and s["task"] == tk), None)
        if not r or not r["differ_took_first_own_side"]:
            continue
        v = 100 * float(r["differ_took_first_own_side"])
        a, b = pair.split("-")
        ax.bar(x, v, color=lib.DESIGN_COLOR[a], width=0.8)
        ax.bar(x, 100 - v, bottom=v, color=lib.DESIGN_COLOR[b] if a != b else "#999999", width=0.8)
        ax.text(x, v / 2, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white")
        ax.text(x, 101, f"n={r['differ_passed']}", ha="center", fontsize=5.5)
        labs.append((x, f"{pair}\n{tk}"))
        x += 1
    x += 0.5
ax.set_xticks([l[0] for l in labs], [l[1] for l in labs], fontsize=7)
ax.set_ylabel("side the mixed pair passed on (%)")
ax.set_ylim(0, 110)
ax.set_title("Scenes where the two runs' own-copy pairs pass on\ndifferent sides. Lower part: the first design's own side", fontsize=9)
ax = axes[1]
labs, x = [], 0
for pair in ("A-B", "A-D"):
    a, b = pair.split("-")
    for tk in lib.TASKS:
        r = next(s for s in S if s["pair"] == pair and s["task"] == tk)
        for key, who in (("differ_front_first_took_front", a), ("differ_front_second_took_front", b)):
            v = 100 * float(r[key])
            n = r[key.replace("_took_front", "_n")]
            ax.bar(x, v, color=lib.DESIGN_COLOR[who], width=0.8)
            ax.text(x, v + 1, f"{v:.0f}\nn={n}", ha="center", fontsize=6)
            labs.append((x, f"{who}\n{tk}"))
            x += 1
        x += 0.4
    x += 0.6
ax.set_xticks([l[0] for l in labs], [l[1] for l in labs], fontsize=7)
ax.set_ylim(0, 118)
ax.set_xlabel("design that started in front (left six: pair A-B, right six: pair A-D)")
ax.set_ylabel("pair passed on the own side of the\ndesign that started in front (%)")
ax.set_title("Same scenes: does the front design's own side win?", fontsize=9)
fig.tight_layout()
fig.savefig(lib.FIG / "F09_sides_whose_side.png")
plt.close(fig)

# ---- F10 scene heatmap -------------------------------------------------------------------------------
R = lib.read_csv(lib.TAB / "scene_success.csv")
PAIRS = ["A-A", "A-B", "A-D", "B-B", "B-D", "D-D", "A-C", "B-C", "C-D", "C-C"]
fig, axes = plt.subplots(3, 1, figsize=(12, 8.2))
for ax, tk in zip(axes, lib.TASKS, strict=True):
    rr = sorted([r for r in R if r["task"] == tk], key=lambda r: -float(r["success_among14"]))
    Z = np.array([[float(r["s_" + p]) for r in rr] for p in PAIRS]) * 100
    im = ax.imshow(Z, aspect="auto", vmin=0, vmax=100, cmap="viridis")
    ax.set_yticks(range(len(PAIRS)), PAIRS, fontsize=7)
    ax.set_xticks(range(64), [r["i"] for r in rr], fontsize=5)
    ax.set_title(f"{tk}: success per scene (columns: the 64 scenes, sorted by overall success; numbers = scene index)", fontsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="success (%)")
fig.savefig(lib.FIG / "F10_scene_heatmap.png")
plt.close(fig)

# ---- F11 variance split -------------------------------------------------------------------------------
V = lib.read_csv(lib.TAB / "variance_split.csv")
fig, ax = plt.subplots(figsize=(7.5, 2.8))
parts = [("scene", "scene", lib.OKABE[0]), ("of_which_pair_of_designs", "pair of designs", lib.OKABE[1]),
         ("runs", "which runs of those designs", lib.OKABE[6]), ("scene_x_pair", "scene x pair of runs", lib.OKABE[2]),
         ("seat_order_within_cell", "seat order (same scene, same two robots)", lib.OKABE[3])]
for j, v in enumerate(V):
    left = 0
    vals = {k: float(v[k]) for k in v if k not in ("task",)}
    vals["runs"] = vals["pair_of_runs"] - vals["of_which_pair_of_designs"]
    for key, lab, col in parts:
        ax.barh(j, 100 * vals[key], left=left, color=col, label=lab if j == 0 else None)
        ax.text(left + 50 * vals[key], j, f"{100 * vals[key]:.0f}", ha="center", va="center", fontsize=8,
                color="white" if col != lib.OKABE[6] else "black")
        left += 100 * vals[key]
ax.set_yticks(range(3), [v["task"] for v in V])
ax.invert_yaxis()
ax.set_xlabel("share of the success/failure variance (%), trips among the 14 robots, two different runs")
ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
ax.set_title("What the outcome of a trip varies with")
fig.savefig(lib.FIG / "F11_variance_split.png")
plt.close(fig)

# ---- F12 B x D by keep run: settle at goal -----------------------------------------------------------
G = lib.read_csv(lib.TAB / "bd_goal_phase.csv")
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, tk in zip(axes, lib.TASKS, strict=True):
    x, labs = 0, []
    for label, col in (("B-D", lib.OKABE[1]), ("B-B", lib.OKABE[5]), ("A-B", lib.OKABE[0])):
        rows = [g for g in G if g["task"] == tk and g["pairing"] == label]
        keys = sorted({(g["run_2"] if label == "A-B" else g["run_1"]) for g in rows}) if label != "B-B" else sorted({g["run_1"] for g in rows} | {g["run_2"] for g in rows})
        for k in keys:
            if label == "B-B":
                rs = [g for g in rows if k in (g["run_1"], g["run_2"])]
            else:
                rs = [g for g in rows if (g["run_2"] if label == "A-B" else g["run_1"]) == k]
            reached, settled = sum(int(g["reached_1m"]) for g in rs), sum(int(g["settled"]) for g in rs)
            ax.bar(x, 100 * settled / reached, color=col, width=0.8)
            ax.text(x, 100 * settled / reached + 1, f"{100 * settled / reached:.0f}", ha="center", fontsize=6.5)
            labs.append((x, k.replace('keep_', '')))
            x += 1
        ax.text(x - 2.5, -13, {"B-D": "keep with D", "B-B": "keep with keep", "A-B": "keep with A"}[label], ha="center", fontsize=7.5)
        x += 0.6
    ax.set_xticks([l[0] for l in labs], [l[1] for l in labs], fontsize=7)
    ax.set_title(f"{tk}: by keep run")
    ax.set_ylim(0, 108)
    if tk == "T1":
        ax.set_ylabel("of the trips that came within 1 m\nof the goal: settled there (%)")
fig.suptitle("B with D fails at the goal, not on the way: share of arrivals that end in a success", y=1.03)
fig.savefig(lib.FIG / "F12_bd_settle_by_keep_run.png")
plt.close(fig)
print("done")
