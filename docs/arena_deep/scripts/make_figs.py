# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/report/make_figs.py
"""Figures of the owner report, drawn at the size they are printed (180 mm wide, text 8 to 9 pt), from
the tables in ../tables and the recorded bar-centre paths. Nothing is typed in: every bar, dot, count
in a title and choice of scene is read from a table written by the numbered scripts.
Writes report/figs/*.png (200 dpi). English labels; the Chinese captions are in make_report.py."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import lib  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = HERE / "figs"
OUT.mkdir(parents=True, exist_ok=True)
W = 7.09  # inches = 180 mm
plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
TASKS = lib.TASKS
TN = {"T1": "1 obstacle", "T4": "4 obstacles", "T8": "8 obstacles"}
OC = lib.OUTCOME_COLOR
DC = lib.DESIGN_COLOR
OCN = {"success": "success", "collision": "collision", "detach": "bar torn loose", "timeout": "time out"}


def rd(name):
    return lib.read_csv(lib.TAB / f"{name}.csv")


def pick(rows, **kw):
    r = [x for x in rows if all(x[k] == v for k, v in kw.items())]
    assert len(r) == 1, (kw, len(r))
    return r[0]


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(name)


# ======================================================================================== R01 front x rear
M = [r for r in rd("front_rear_matrix") if r["which"] == "all"]
fig, axes = plt.subplots(1, 3, figsize=(W, 2.75), sharey=True)
for ax, tk in zip(axes, TASKS, strict=True):
    Z = np.array([[100 * float(pick(M, task=tk, front=f, rear=r)["success_share"]) for r in "ABCD"] for f in "ABCD"])
    im = ax.imshow(Z, vmin=0, vmax=100, cmap="cividis")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{Z[i, j]:.0f}", ha="center", va="center", color="white" if Z[i, j] < 55 else "black", fontsize=10, fontweight="bold")
    ax.set_xticks(range(4), list("ABCD"))
    ax.set_yticks(range(4), list("ABCD"))
    ax.set_title(TN[tk])
    ax.set_xlabel("design at the REAR end")
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("design at the FRONT end")
cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
cb.set_label("success (%)")
save(fig, "R01_front_rear_matrix")

# ======================================================================================== R02 outcome by front
FC = rd("front_rear_classes")
ROWS = [("A-B", "first", "A front, B rear"), ("A-B", "second", "B front, A rear"), ("A-D", "first", "A front, D rear"), ("A-D", "second", "D front, A rear"),
        ("B-D", "first", "B front, D rear"), ("B-D", "second", "D front, B rear"), ("A-C", "first", "A front, C rear"), ("A-C", "second", "C front, A rear")]
fig, axes = plt.subplots(1, 3, figsize=(W, 3.1), sharey=True)
for ax, tk in zip(axes, TASKS, strict=True):
    for y, (c, f, lab) in enumerate(ROWS):
        r = pick(FC, task=tk, **{"class": c}, front=f)
        left = 0.0
        for oc in ("success", "collision", "detach", "timeout"):
            v = 100 * float(r[f"{oc}_share"])
            ax.barh(y, v, left=left, color=OC[oc], height=0.72)
            if oc == "success":
                ax.text(v / 2, y, f"{v:.0f}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
            left += v
    for y in (1.5, 3.5, 5.5):
        ax.axhline(y, color="#888888", lw=0.5)
    ax.set_yticks(range(len(ROWS)), [r[2] for r in ROWS])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title(TN[tk])
    ax.set_xlabel("share of trips (%)")
fig.legend(handles=[Patch(color=OC[o], label=OCN[o]) for o in ("success", "collision", "detach", "timeout")], loc="lower center", ncol=4, frameon=False,
           bbox_to_anchor=(0.55, -0.14))
save(fig, "R02_outcome_by_front")

# ======================================================================================== R03 own hit rate by position
H = [r for r in rd("front_hit_rates") if r["partner"] == "any"]
fig, ax = plt.subplots(figsize=(W, 2.9))
groups = [(d, p) for d in "ABD" for p in ("front", "rear")]
tcol = {"T1": "#56B4E9", "T4": "#0072B2", "T8": "#000000"}
for gi, (d, p) in enumerate(groups):
    for ti, tk in enumerate(TASKS):
        r = pick(H, task=tk, design=d, position=p)
        v = 100 * float(r["hit_rate"])
        x = gi + (ti - 1) * 0.26
        ax.bar(x, v, width=0.24, color=tcol[tk])
        ax.text(x, v + 1.0, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", fontsize=7.5)
ax.set_xticks(range(len(groups)), [f"{d} at the\n{p} end" for d, p in groups])
ax.set_ylabel("trips in which this robot itself\nhit an obstacle or wall (%)")
ax.set_ylim(0, 58)
ax.legend(handles=[Patch(color=tcol[t], label=TN[t]) for t in TASKS], frameon=False, loc="upper left")
save(fig, "R03_hit_rate_by_position")

# ======================================================================================== R04 time-outs
TT = rd("timeout_totals")
RS = rd("reach_vs_settle")
fig, axes = plt.subplots(1, 2, figsize=(W, 3.3), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.75})
ax = axes[0]
LAB = {("at_goal_unsettled", "creeping_or_circling"): "within 1 m of the goal:\ncreeping or circling",
       ("at_goal_unsettled", "parked_outside"): "within 1 m: standing still\noutside the 0.25 m circle",
       ("at_goal_unsettled", "inside_moving"): "inside the circle lately,\nnot at rest for 2 s",
       ("on_the_way", ""): "still on the way", ("wandering", ""): "moving, no progress",
       ("stalled", "*"): "standing still elsewhere", ("never_left", ""): "never left the start"}
vals = []
for (c, s), lab in LAB.items():
    n = sum(int(r["n"]) for r in TT if r["class"] == c and (s == "*" or r["sub"] == s))
    vals.append((lab, n, c))
tot = sum(v[1] for v in vals)
for y, (lab, n, c) in enumerate(vals):
    ax.barh(y, n, color=lib.OKABE[0] if c == "at_goal_unsettled" else "#999999", height=0.7)
    ax.text(n + tot * 0.01, y, f"{n:,} ({100 * n / tot:.1f}%)", va="center", fontsize=8)
ax.set_yticks(range(len(vals)), [v[0] for v in vals])
ax.invert_yaxis()
ax.set_xlim(0, tot * 0.95)
ax.set_xlabel(f"time-outs (all {tot:,})")
ax.set_title("What the bar was doing at 45 s")
ax = axes[1]
CL = [("A-A", "A with A"), ("A-B", "A with B"), ("B-B", "B with B"), ("B-D", "B with D"), ("A+R_follows", "A with R_follows"), ("B+R_follows", "B with R_follows"),
      ("A+L_easy", "A with L_easy"), ("B+L_easy", "B with L_easy"), ("D+L_easy", "D with L_easy"), ("D+LH", "D with validation robots")]
for y, (c, lab) in enumerate(CL):
    r = pick(RS, task="T1", **{"class": c})
    a, b, s = (100 * float(r[k]) for k in ("got_within_1m", "got_inside_circle", "success"))
    ax.plot([s, a], [y, y], color="#999999", lw=1.2, zorder=1)
    ax.plot(a, y, "o", color=lib.OKABE[0], ms=6, zorder=2)
    ax.plot(b, y, "s", color=lib.OKABE[1], ms=5, zorder=3)
    ax.plot(s, y, "D", color=lib.OKABE[2], ms=5.5, zorder=4)
ax.set_yticks(range(len(CL)), [c[1] for c in CL])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("share of trips (%), 1 obstacle")
ax.set_title("Got there, or settled there?")
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=lib.OKABE[0], label="came within 1 m"),
                   Line2D([], [], marker="s", ls="", color=lib.OKABE[1], label="was inside the circle"),
                   Line2D([], [], marker="D", ls="", color=lib.OKABE[2], label="success")], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3,
          frameon=False, handletextpad=0.1, columnspacing=0.8)
save(fig, "R04_timeouts")

# ======================================================================================== trips, paths (for the rest)
SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
FRONT = np.load(lib.TAB / "front.npz")["front_seat"]
SIDES = np.load(lib.TAB / "sides.npz")["sides"]
FAIL = {int(r["trip"]): r for r in rd("failures")}
CHO = rd("path_fig_choices")
CCOL = {"A-A": lib.OKABE[0], "B-B": lib.OKABE[1], "D-D": lib.OKABE[4], "A-B": lib.OKABE[2], "A-D": lib.OKABE[5], "B-D": lib.OKABE[3], "A-C": "#000000"}


def path(k):
    return XY[OFF[k]:OFF[k + 1]]


def front_group(k):
    return "x" if FRONT[k] < 0 else (g0[k], g1[k])[FRONT[k]]


# ======================================================================================== R05 collisions: when, speed
fig, axes = plt.subplots(1, 3, figsize=(W, 2.6), gridspec_kw={"wspace": 0.42})
for c in ("A-A", "B-B", "A-B", "B-D"):
    idx = np.concatenate([BY[(tk, c)] for tk in TASKS])
    idx = idx[out[idx] == "collision"]
    for ax, m in zip(axes[:2], ("time", "end_speed"), strict=True):
        v = np.sort(T[m][idx])
        ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=CCOL[c], lw=1.5, label=f"{c.replace('-', ' with ')} (n={len(v):,})")
EA = rd("event_aligned_speed")
for c in ("A-A", "B-B", "A-B", "B-D"):
    rr = [r for r in EA if r["outcome"] == "collision" and r["class"] == c and r["mean_speed"] != "" and int(r["n"]) >= 20]
    axes[2].plot([float(r["t"]) for r in rr], [float(r["mean_speed"]) for r in rr], color=CCOL[c], lw=1.5)
axes[0].set_xlabel("collision time (s)")
axes[0].set_ylabel("cumulative share of collisions (%)")
axes[0].set_xlim(0, 30)
axes[1].set_xlabel("bar speed, last second (m/s)")
axes[1].axvline(0.5, color="k", lw=0.6, ls=":")
axes[1].text(0.49, 4, "speed cap", ha="right", fontsize=7.5)
axes[2].set_xlabel("seconds before the collision")
axes[2].set_ylabel("mean bar speed (m/s)")
axes[2].set_ylim(0, 0.5)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.2), columnspacing=1.0)
save(fig, "R05_collision_when_speed")

# ======================================================================================== R06 B with D by keep run
GP = rd("bd_goal_phase")
fig, axes = plt.subplots(1, 3, figsize=(W, 2.7), sharey=True)
keeps = ["keep_s1", "keep_s2", "keep_s3", "keep_s4"]
for ax, tk in zip(axes, TASKS, strict=True):
    for j, (pairing, col, lab, who) in enumerate((("B-D", lib.OKABE[3], "with the four D runs", "run_1"), ("A-B", lib.OKABE[2], "with the four A runs", "run_2"))):
        for x, kp in enumerate(keeps):
            rr = [r for r in GP if r["task"] == tk and r["pairing"] == pairing and r[who] == kp]
            reached, settled = sum(int(r["reached_1m"]) for r in rr), sum(int(r["settled"]) for r in rr)
            v = 100 * settled / reached
            ax.bar(x + (j - 0.5) * 0.4, v, width=0.38, color=col, label=lab if x == 0 else None)
            ax.text(x + (j - 0.5) * 0.4, v + 1.5, f"{v:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(4), [k.replace("keep_", "keep\n") for k in keeps])
    ax.set_ylim(0, 112)
    ax.set_title(TN[tk])
axes[0].set_ylabel("of the trips that came within 1 m\nof the goal: ended in a success (%)")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
save(fig, "R06_bd_settle_by_keep_run")

# ======================================================================================== R07 sides
SCF = rd("sides_conflict")
fig, axes = plt.subplots(1, 2, figsize=(W, 2.8), sharey=True)
for ax, (pr, other) in zip(axes, (("A-B", "B"), ("A-D", "D")), strict=True):
    for ti, tk in enumerate(TASKS):
        r = pick(SCF, task=tk, pair=pr)
        vals = [(100 * (1 - float(r["differ_took_first_own_side"])), int(r["differ_passed"]), "#666666"),
                (100 * (1 - float(r["differ_front_first_took_front"])), int(r["differ_front_first_n"]), DC["A"]),
                (100 * float(r["differ_front_second_took_front"]), int(r["differ_front_second_n"]), DC[other])]
        for j, (v, n, col) in enumerate(vals):
            x = ti + (j - 1) * 0.27
            ax.bar(x, v, width=0.25, color=col)
            ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=8)
            ax.text(x, 3, f"n={n}", ha="center", fontsize=6.5, color="white", rotation=90, va="bottom")
    ax.axhline(50, color="k", lw=0.6, ls=":")
    ax.set_xticks(range(3), [TN[t] for t in TASKS])
    ax.set_ylim(0, 112)
    ax.set_title(f"A with {other}: scenes where the own sides differ")
axes[0].set_ylabel("passed on the side that B's (D's)\nown pairs take (%)")
fig.legend(handles=[Patch(color="#666666", label="all such trips"), Patch(color=DC["A"], label="A starts in front"), Patch(color=DC["B"], label="B starts in front"),
                    Patch(color=DC["D"], label="D starts in front")], frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.55, -0.1))
save(fig, "R07_sides_whose_side")

# ======================================================================================== R08 variance split, R09 scenes
VS = rd("variance_split")
fig, ax = plt.subplots(figsize=(W, 2.3))
PARTS = [("scene", "scene", lib.OKABE[0]), ("of_which_pair_of_designs", "pair of designs", lib.OKABE[1]), ("_runs", "which runs", lib.OKABE[6]),
         ("scene_x_pair", "scene x pair of runs", lib.OKABE[2]), ("seat_order_within_cell", "seat order (same scene, same two robots)", lib.OKABE[3])]
for y, tk in enumerate(TASKS):
    r = pick(VS, task=tk)
    left = 0.0
    for key, lab, col in PARTS:
        v = 100 * (float(r["pair_of_runs"]) - float(r["of_which_pair_of_designs"]) if key == "_runs" else float(r[key]))
        ax.barh(y, v, left=left, color=col, height=0.7, label=lab if y == 0 else None)
        if v >= 3:
            ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="black" if key == "_runs" else "white", fontweight="bold")
        left += v
ax.set_yticks(range(3), [TN[t] for t in TASKS])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("share of the success/failure variance (%)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=3, columnspacing=1.0)
save(fig, "R08_variance_split")

SS = rd("scene_success")
PAIRS = ["A-A", "A-B", "A-D", "B-B", "B-D", "D-D", "A-C", "B-C", "C-D", "C-C"]
fig, axes = plt.subplots(3, 1, figsize=(W, 6.6), gridspec_kw={"hspace": 0.32})
for ax, tk in zip(axes, TASKS, strict=True):
    rr = sorted([r for r in SS if r["task"] == tk], key=lambda r: -float(r["success_among14"]))
    Z = np.array([[100 * float(r[f"s_{p}"]) for r in rr] for p in PAIRS])
    im = ax.imshow(Z, vmin=0, vmax=100, cmap="cividis", aspect="auto", interpolation="nearest")
    ax.set_yticks(range(len(PAIRS)), [p.replace("-", " with ") for p in PAIRS])
    ax.set_xticks([])
    ax.set_title(f"{TN[tk]}: 64 scenes, easiest (left) to hardest (right)", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
cb = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
cb.set_label("success (%)")
save(fig, "R09_scene_heatmap")

# ======================================================================================== R10 movement of successes
PM = rd("paired_moves")
MEAS = [("arrive_s", "time to come within 1 m (s)"), ("path_m", "path length (m)"), ("heading_sum_deg", "total change of direction (deg)"),
        ("touch_count", "touches per trip")]
COMP = [("A-B", "A-A", "A with B  minus  A with A"), ("A-B", "B-B", "A with B  minus  B with B"), ("A-A", "B-B", "A with A  minus  B with B")]
fig, axes = plt.subplots(2, 2, figsize=(W, 4.4), sharey=True, gridspec_kw={"hspace": 0.5, "wspace": 0.08})
for ax, (m, lab) in zip(axes.ravel(), MEAS, strict=True):
    y, ticks = 0, []
    for c1, c2, cl in COMP:
        for tk in TASKS:
            r = pick(PM, task=tk, class_1=c1, class_2=c2, measure=m)
            d, lo, hi = float(r["diff"]), float(r["lo95"]), float(r["hi95"])
            ax.plot([lo, hi], [y, y], color=tcol[tk], lw=1.6)
            ax.plot(d, y, "o", color=tcol[tk], ms=4.5)
            ticks.append((y, cl if tk == "T4" else ""))
            y += 1
        y += 0.8
    ax.axvline(0, color="k", lw=0.7)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    ax.set_title(lab)
    ax.tick_params(axis="y", length=0)
axes[0, 0].invert_yaxis()
fig.legend(handles=[Line2D([], [], marker="o", color=tcol[t], label=TN[t]) for t in TASKS], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.6, -0.03))
save(fig, "R10_success_moves")

# ======================================================================================== R11 teamwork by front
TW = rd("teamwork_by_front")
fig, axes = plt.subplots(1, 2, figsize=(W, 2.7), sharey=True)
for ax, (pr, other) in zip(axes, (("A-B", "B"), ("A-D", "D")), strict=True):
    for ti, tk in enumerate(TASKS):
        for j, (fr, col) in enumerate((("A in front", DC["A"]), (f"{other} in front", DC[other]), ("across", "#999999"))):
            r = pick(TW, task=tk, pair=pr, front=fr)
            v = 100 * float(r["fail_share"])
            x = ti + (j - 1) * 0.27
            ax.bar(x, v, width=0.25, color=col, label=fr.replace("across", "bar across at the start") if ti == 0 else None)
            ax.text(x, v + 0.8, f"{v:.0f}", ha="center", fontsize=8)
            if v > 9:
                ax.text(x, 0.6, f"n={r['trips_both_can']}", ha="center", fontsize=6.5, color="white", rotation=90, va="bottom")
        r = pick(TW, task=tk, pair=pr, front="all")
        ax.plot([ti - 0.42, ti + 0.42], [100 * float(r["fail_share"])] * 2, color="k", lw=1.2, ls="--", label="all trips (the published number)" if ti == 0 else None)
    ax.set_xticks(range(3), [TN[t] for t in TASKS])
    ax.set_title(f"A with {other}")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
axes[0].set_ylabel("failed although both own-copy pairs\nsucceed in that scene (%)")
save(fig, "R11_teamwork_by_front")

# ======================================================================================== R12 run oddities
RO = [r for r in rd("run_outliers") if r["task"] == "T1"]
RO.sort(key=lambda r: -abs(float(r["odd_minus_siblings"] or 0)))
RO = RO[:9]
fig, ax = plt.subplots(figsize=(W, 3.2))
for y, r in enumerate(RO):
    runs = [(a.split("=")[0], 100 * float(a.split("=")[1])) for a in r["runs"].split()]
    ax.plot([min(v for _, v in runs), max(v for _, v in runs)], [y, y], color="#bbbbbb", lw=1.2, zorder=1)
    for name, v in runs:
        odd = name == r["odd_run"]
        ax.plot(v, y, "o", color=lib.OKABE[3] if odd else "#555555", ms=7 if odd else 5, zorder=3 if odd else 2)
        if odd:
            ax.text(v, y - 0.33, name, ha="center", fontsize=7.5, color=lib.OKABE[3])
ax.set_yticks(range(len(RO)), [f"{r['design']} with {r['partner']}" for r in RO])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("success (%), 1 obstacle; one dot per training run (128 trips each); orange = the run that stands apart")
save(fig, "R12_run_oddities")

# ======================================================================================== R13 scripted partners by seat
FP = rd("front_rear_paired")
CLS = ["A+R_leads", "B+R_leads", "A+L_firm", "B+L_firm", "A+R_insists", "B+R_insists", "A+R_passive", "B+R_passive", "A+LH", "B+LH"]
fig, axes = plt.subplots(1, 3, figsize=(W, 3.3), sharey=True)
for ax, tk in zip(axes, TASKS, strict=True):
    for y, c in enumerate(CLS):
        r = pick(FP, task=tk, **{"class": c})
        a, b = 100 * float(r["success_first_in_front"]), 100 * float(r["success_second_in_front"])
        ax.plot([a, b], [y, y], color="#999999", lw=1.2, zorder=1)
        ax.plot(a, y, "o", color=DC[c[0]], ms=6.5, zorder=3)
        ax.plot(b, y, "s", color="white", mec="black", ms=5.5, zorder=2)
    for y in (1.5, 3.5, 5.5, 7.5):
        ax.axhline(y, color="#cccccc", lw=0.5)
    ax.set_yticks(range(len(CLS)), [c.replace("+", " with ").replace("LH", "validation robots") for c in CLS])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title(TN[tk])
    ax.set_xlabel("success (%)")
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=DC["A"], label="A starts in front"), Line2D([], [], marker="o", ls="", color=DC["B"], label="B starts in front"),
                    Line2D([], [], marker="s", ls="", color="white", mec="black", label="the partner starts in front")], loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.6, -0.14))
save(fig, "R13_partner_by_seat")

# ======================================================================================== Qa B against D
BD = rd("b_vs_d")
ORDER = [("family", "A"), ("family", "C"), ("partner", "L_firm"), ("partner", "R_insists"), ("partner", "R_switch_B"), ("partner", "R_leads"),
         ("partner", "R_switch_A"), ("partner", "R_passive"), ("partner", "R_follows"), ("partner", "L_easy"), ("partner", "GB_g31"),
         ("partner", "GP_all_s65"), ("partner", "GB_s50"), ("partner", "GB_s53"), ("partner", "GB_s55"), ("partner", "GB_s57")]
NAMES = {"A": "A (4 runs)", "C": "C (2 runs)", "GB_g31": "GB_g31 (practice)", "GP_all_s65": "GP_all_s65 (practice)", "GB_s50": "GB_s50 (validation)",
         "GB_s53": "GB_s53 (validation)", "GB_s55": "GB_s55 (validation)", "GB_s57": "GB_s57 (validation)"}
fig, axes = plt.subplots(1, 4, figsize=(W, 4.5), sharey=True, gridspec_kw={"wspace": 0.12})
PAN = [("front", "success", "success (%),\nB or D in FRONT"), ("rear", "success", "success (%),\nB or D at the REAR"),
       ("all", "settled_of_reached", "came within 1 m:\nsettled there (%)"), ("front", "own_hit", "B or D itself hit (%),\nfrom the FRONT")]
for ax, (pos, key, lab) in zip(axes, PAN, strict=True):
    for y, (kind, p) in enumerate(ORDER):
        r = pick(BD, task="T1", kind=kind, partner=p, position=pos)
        b, d = 100 * float(r[f"{key}_B"]), 100 * float(r[f"{key}_D"])
        ax.plot([b, d], [y, y], color="#999999", lw=1.2, zorder=1)
        ax.plot(d, y, "s", color=DC["D"], ms=5.5, zorder=2)
        ax.plot(b, y, "o", color=DC["B"], ms=6, zorder=3)
    for y in (1.5, 9.5):
        ax.axhline(y, color="#888888", lw=0.6)
    ax.set_xlim(-3, 103)
    ax.set_title(lab, fontsize=8.5)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_yticks(range(len(ORDER)), [NAMES.get(p, p) for _, p in ORDER])
axes[0].invert_yaxis()
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=DC["B"], label="B (Lucas final)"), Line2D([], [], marker="s", ls="", color=DC["D"], label="D (its control)")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 0.0))
fig.suptitle("B against D with the same partner, 1 obstacle", y=1.0, fontsize=9.5)
save(fig, "Qa_B_against_D")

# ======================================================================================== Qb goal phase with L_easy
GC = rd("goal_phase_curves")
GT = rd("goal_phase_trips")
fig = plt.figure(figsize=(W, 6.3))
gs = fig.add_gridspec(2, 2, hspace=0.38, wspace=0.28)
ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
SHOW = [("A+L_easy", DC["A"], "-", "A with L_easy"), ("C+L_easy", "#D55E00", "-", "C with L_easy"), ("A+R_follows", DC["A"], "--", "A with R_follows"),
        ("A+R_passive", DC["A"], ":", "A with R_passive")]
for c, col, ls, lab in SHOW:
    rr = [r for r in GC if r["task"] == "T1" and r["class"] == c and r["group"] == "all" and float(r["t"]) <= 16]
    t = [float(r["t"]) for r in rr]
    n0 = int(rr[0]["running"])
    ax1.plot(t, [float(r["d_p50"]) for r in rr], color=col, ls=ls, lw=1.6, label=f"{lab} (n={n0})")
    rv = [r for r in rr if r["v_p50"] != ""]
    ax2.plot([float(r["t"]) for r in rv], [float(r["v_p50"]) for r in rv], color=col, ls=ls, lw=1.6)
    if ls == "-":
        ax1.fill_between(t, [float(r["d_p25"]) for r in rr], [float(r["d_p75"]) for r in rr], color=col, alpha=0.15, lw=0)
        ax2.fill_between([float(r["t"]) for r in rv], [float(r["v_p25"]) for r in rv], [float(r["v_p75"]) for r in rv], color=col, alpha=0.15, lw=0)
ax1.axhline(0.25, color="k", lw=0.7, ls="--")
ax1.set_ylim(0, 1.05)
ax1.set_xlabel("time since the bar first came within 1 m (s)")
ax1.set_ylabel("bar centre to goal (m)")
ax1.set_title("median, band = quartiles\ndashed: the goal circle (0.25 m)", fontsize=8.5)
ax2.set_title("median, band = quartiles\ndashed: 0.05 m/s, counts as at rest", fontsize=8.5)
ax1.legend(frameon=False, fontsize=7.5, loc="upper right")
ax2.axhline(lib.STILL, color="k", lw=0.7, ls="--")
ax2.set_ylim(0, 0.45)
ax2.set_xlabel("time since the bar first came within 1 m (s)")
ax2.set_ylabel("bar speed (m/s)")
rng = np.random.default_rng(19)
for j, (c, lab) in enumerate((("A+L_easy", "A with L_easy"), ("C+L_easy", "C with L_easy"))):
    ax = fig.add_subplot(gs[1, j])
    rows = [r for r in GT if r["task"] == "T1" and r["cls"] == c]
    sel = rng.choice(len(rows), size=min(40, len(rows)), replace=False)
    cnt = Counter()
    for s in sel:
        r = rows[s]
        k = int(r["trip"])
        p = path(k) - np.asarray(SC["T1"][int(T["i"][k])]["goal"])
        d = np.hypot(p[:, 0], p[:, 1])
        a = int(np.flatnonzero(d <= 1.0)[0])
        ax.plot(p[a:, 0], p[a:, 1], color=OC[out[k]], lw=0.7, alpha=0.75)
        if out[k] != "success":
            ax.plot(p[-1, 0], p[-1, 1], "o", color=OC[out[k]], ms=3.5, mfc="none", mew=0.9)
        cnt[out[k]] += 1
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(0.25 * np.cos(th), 0.25 * np.sin(th), "k--", lw=1.0)
    ax.plot(np.cos(th), np.sin(th), color="#999999", lw=0.6, ls=":")
    ax.plot(0, 0, "k+", ms=7)
    ax.set_aspect("equal")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("metres from the goal")
    ax.set_title(f"{lab}: {len(sel)} random trips, after arrival\n" + ", ".join(f"{n} {OCN[o]}" for o, n in cnt.most_common()), fontsize=8.5)
save(fig, "Qb_goal_phase_L_easy")

# ======================================================================================== path pictures


def bbox(sc, pad=1.2):
    core = np.array([sc["robot0_start"], sc["robot1_start"], sc["goal"]])
    x0, x1 = core[:, 0].min() - pad, core[:, 0].max() + pad
    y0, y1 = core[:, 1].min() - 2.2, core[:, 1].max() + 2.2
    return (max(x0, -0.2), min(x1, 14.2), max(y0, -0.2), min(y1, 10.2))


def panel(ax, tk, i, idx, title, zoom=None, lw=0.9, counts=True):
    sc = SC[tk][i]
    z = zoom or bbox(sc)
    lib.draw_scene(ax, sc, zoom=z)
    c = Counter(out[idx])
    for k in idx:
        lib.draw_path(ax, path(k), out[k], lw=lw)
    n = len(idx)
    t = title
    if counts:
        t += f"\n{c['success']} of {n} succeed" + "".join(f", {c[o]} {w}" for o, w in (("collision", "collide"), ("detach", "torn loose"), ("timeout", "time out")) if c[o])
    ax.set_title(t, fontsize=8.5)
    ax.plot([z[0] + 0.25, z[0] + 1.25], [z[2] + 0.3, z[2] + 0.3], "k-", lw=2)
    ax.text(z[0] + 0.75, z[2] + 0.42, "1 m", ha="center", fontsize=7.5)


def path_axes(nr, nc, zs, th=0.45, top=0.35, bottom=0.6, wsp=0.14):
    """Figure with nr x nc panels sized to the aspect of the zoom windows zs (inches: title th, margins top/bottom)."""
    pw = (W - wsp * (nc - 1)) / nc
    ph = max(pw * (z[3] - z[2]) / (z[1] - z[0]) for z in zs)
    H = top + nr * (ph + th) + bottom
    fig = plt.figure(figsize=(W, H))
    axes = np.array([[fig.add_axes([c * (pw + wsp) / W, (bottom + (nr - 1 - r) * (ph + th)) / H, pw / W, ph / H]) for c in range(nc)] for r in range(nr)])
    return fig, axes, H


def legend(fig, y=-0.02):
    hs = [Line2D([], [], color=OC["success"], lw=1.6, label="success"), Line2D([], [], color=OC["collision"], lw=1.6, marker="x", label="collision"),
          Line2D([], [], color=OC["detach"], lw=1.6, marker="D", mfc="none", label="bar torn loose"),
          Line2D([], [], color=OC["timeout"], lw=1.6, marker="o", mfc="none", label="time out"),
          Line2D([], [], color="k", lw=2, marker="s", label="start pose of the bar (square = end 0, triangle = end 1)")]
    fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, y), columnspacing=1.2)


def chosen(fig_name):
    r = pick(CHO, figure=fig_name)
    return r["task"], [int(x) for x in r["scene"].split()], r


# P1: seat order contrast (1 and 8 obstacles)
for name in ("P1_T1", "P1_T8"):
    tk, (i,), _ = chosen(name)
    idx = BY[(tk, "A-B")]
    m = idx[T["i"][idx] == i]
    fa = np.array([front_group(k) == "A" for k in m])
    aa, bb = BY[(tk, "A-A")], BY[(tk, "B-B")]
    fig, axes, H = path_axes(2, 2, [bbox(SC[tk][i])])
    panel(axes[0, 0], tk, i, m[fa], "A with B: A starts at the front end")
    panel(axes[0, 1], tk, i, m[~fa], "A with B: B starts at the front end")
    panel(axes[1, 0], tk, i, aa[T["i"][aa] == i], "A with A (two different runs)")
    panel(axes[1, 1], tk, i, bb[T["i"][bb] == i], "B with B (two different runs)")
    fig.suptitle(f"{TN[tk]}, scene {i}: same scene, same robots; the top two panels differ only in the seat order", y=1.0, va="top", fontsize=9.5)
    legend(fig, 0.0)
    save(fig, f"{name}_front_contrast")

# P2: C in front or at the rear
tk, (i,), _ = chosen("P2_T1")
idx = BY[(tk, "A-C")]
m = idx[T["i"][idx] == i]
fc = np.array([front_group(k) == "C" for k in m])
cc = np.concatenate([BY[(tk, "C-C")], BY[(tk, "C-C own")]])
fig, axes, H = path_axes(1, 3, [bbox(SC[tk][i])])
axes = axes[0]
panel(axes[0], tk, i, m[fc], "A with C: C at the front end")
panel(axes[1], tk, i, m[~fc], "A with C: A at the front end")
panel(axes[2], tk, i, cc[T["i"][cc] == i], "C with C")
fig.suptitle(f"{TN[tk]}, scene {i}", y=1.0, va="top", fontsize=9.5)
legend(fig, 0.0)
save(fig, "P2_C_front_or_rear")

# P3: B with D, the last metre
tk, scs, _ = chosen("P3_T1")
idx = BY[(tk, "B-D")]
fig, axes = plt.subplots(2, 2, figsize=(W, 6.9), gridspec_kw={"hspace": 0.16, "wspace": 0.05})
for col, i in enumerate(scs[:2]):
    gx, gy = SC[tk][i]["goal"]
    for row, run in enumerate(("keep_s4", "keep_s1")):
        m = idx[(T["i"][idx] == i) & ((e0[idx] == run) | (e1[idx] == run))]
        panel(axes[row, col], tk, i, m, f"scene {i}: {run} with the four D runs", zoom=(gx - 1.3, gx + 1.3, gy - 1.3, gy + 1.3), lw=1.0)
fig.suptitle("B with D, 1 obstacle: the last metre around the goal (dashed circle = 0.25 m)", y=0.95, fontsize=9.5)
legend(fig, 0.02)
save(fig, "P3_BD_goal_zoom")

# P5: early collisions
tk, scs, _ = chosen("P5_T1")
abd = np.nonzero((task == tk) & np.isin(g0, ("A", "B", "D")) & np.isin(g1, ("A", "B", "D")))[0]
fig, axes, H = path_axes(2, 2, [(0, 6, 0, 4.2)], bottom=0.1)
for ax, i in zip(axes.ravel(), scs, strict=True):
    sc = SC[tk][i]
    m = abd[T["i"][abd] == i]
    early = m[(out[m] == "collision") & (T["time"][m] < 6)]
    rest = m[~np.isin(m, early)]
    s = np.asarray(sc["start"]["bar_center"])
    z = (s[0] - 3, s[0] + 3, s[1] - 2.1, s[1] + 2.1)
    lib.draw_scene(ax, sc, zoom=z)
    for k in rest[:: max(1, len(rest) // 40)]:
        ax.plot(*path(k).T, color="#999999", lw=0.5, alpha=0.5, zorder=2)
    hit = Counter()
    for k in early:
        lib.draw_path(ax, path(k), "collision", lw=1.0)
        f = FAIL[k]
        fs = "" if f["hit_front_at_start"] == "" else ("in front" if f["hit_front_at_start"] == "1" else "at the rear")
        hit[(f["hit_group"] or f["hit_kind"], fs)] += 1
    ax.set_title(f"scene {i}: {len(early)} of {len(m)} trips collide before 6 s\nhit by: " + ", ".join(f"{a} {b}: {n}".replace("  ", " ") for (a, b), n in hit.most_common(2)), fontsize=8.5)
    ax.plot([z[0] + 0.25, z[0] + 1.25], [z[2] + 0.3, z[2] + 0.3], "k-", lw=2)
    ax.text(z[0] + 0.75, z[2] + 0.45, "1 m", ha="center", fontsize=7.5)
fig.suptitle("1 obstacle, trips among A, B and D: the four scenes with the most collisions before 6 s (grey = other trips)", y=1.0, va="top", fontsize=9.5)
save(fig, "P5_early_collisions")

# P6: whose side
tk, (i,), _ = chosen("P6_T1")
own = {(e0[k], int(T["i"][k])): int(SIDES[k, 0]) for k in np.nonzero((task == tk) & (e0 == e1))[0]}
Bruns = lib.meta()["groups"]["B Lucas final"]
sb = {own[(r, i)] for r in Bruns}
assert len(sb) == 1
sb = next(iter(sb))
idx = BY[(tk, "A-B")]
m = idx[T["i"][idx] == i]
fa = np.array([front_group(k) == "A" for k in m])
fb = np.array([front_group(k) == "B" for k in m])
ao, bo = BY[(tk, "A-A own")], BY[(tk, "B-B own")]
fig, axes, H = path_axes(2, 2, [bbox(SC[tk][i])])
panel(axes[0, 0], tk, i, ao[T["i"][ao] == i], "A with its own copy (the four A runs)")
panel(axes[0, 1], tk, i, bo[T["i"][bo] == i], "B with its own copy (the four B runs)")
panel(axes[1, 0], tk, i, m[fa], f"A with B, A starts in front\n{int((SIDES[m[fa], 0] == sb).sum())} of {int(fa.sum())} pass on B's own side", counts=False)
panel(axes[1, 1], tk, i, m[fb], f"A with B, B starts in front\n{int((SIDES[m[fb], 0] == sb).sum())} of {int(fb.sum())} pass on B's own side", counts=False)
fig.suptitle(f"{TN[tk]}, scene {i}: A's own pairs and B's own pairs pass the obstacle on different sides", y=1.0, va="top", fontsize=9.5)
legend(fig, 0.0)
save(fig, "P6_whose_side")

# P4: typical failures (a full page)
SPEC = [("T8", "B-B", "collision", "B with B"), ("T8", "A-B", "collision", "A with B"), ("T8", "A-A", "collision", "A with A"),
        ("T1", "C-C", "detach", "C with C"), ("T1", "A-C", "detach", "A with C"), ("T1", "B+R_leads", "detach", "B with R_leads"),
        ("T1", "A+L_easy", "timeout", "A with L_easy"), ("T1", "B+R_follows", "timeout", "B with R_follows"), ("T1", "D+LH", "timeout", "D with validation robots")]
P4S = []
for tk, c, oc, lab in SPEC:
    r = [x for x in CHO if x["figure"] == "P4" and x["task"] == tk and x["rule"] == f"scene with the most {oc} for {c}"]
    assert len(r) == 1
    P4S.append(int(r[0]["scene"]))
fig, axes, H = path_axes(3, 3, [bbox(SC[tk][i]) for (tk, _, _, _), i in zip(SPEC, P4S, strict=True)], th=0.62, top=0.45)
for ax, (tk, c, oc, lab) in zip(axes.ravel(), SPEC, strict=True):
    r = [x for x in CHO if x["figure"] == "P4" and x["task"] == tk and x["rule"] == f"scene with the most {oc} for {c}"]
    assert len(r) == 1
    i = int(r[0]["scene"])
    idx = BY[(tk, c)]
    m = idx[T["i"][idx] == i]
    panel(ax, tk, i, m, f"{lab}\n{TN[tk]}, scene {i}")
    ax.title.set_fontsize(8)
fig.suptitle("Typical failures. Rows: collision, bar torn loose, time out.\nEach panel: all trips of that pairing in the scene where it fails most often that way", y=1.0,
             va="top", fontsize=9)
legend(fig, 0.0)
save(fig, "P4_typical_failures")
