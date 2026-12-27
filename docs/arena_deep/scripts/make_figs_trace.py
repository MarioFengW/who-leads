# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/report/make_figs_trace.py
"""Figures of the report's second part (the traces), 180 mm wide, from ../tables/tr_*.csv only (written by scripts 21 to 23).
Writes report/figs/T*.png (200 dpi). English labels; the Chinese captions are in make_report.py."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import lib  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

OUT = HERE / "figs"
W = 7.09
plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
DC = lib.DESIGN_COLOR
OC = lib.OUTCOME_COLOR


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


# ======================================================================================== T1 does the start-front robot stay in front
F = [r for r in rd("tr_front") if r["task"] == "all tasks" and r["group"] == "all"]
ROWS = [("A-B", "A starts in front", "A with B: A starts in front"), ("A-B", "B starts in front", "A with B: B starts in front"),
        ("A-D", "A starts in front", "A with D: A starts in front"), ("A-D", "D starts in front", "A with D: D starts in front"),
        ("A-A", "A starts in front", "A with A (two runs)"), ("B-B", "B starts in front", "B with B (two runs)"), ("B-D", "B starts in front", "B with D: B starts in front"),
        ("B-D", "D starts in front", "B with D: D starts in front")]
fig, axes = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.95})
ax = axes[0]
MK = (("ahead_share_mean", "o", "#000000", "share of the moving time"), ("pass_ahead", "s", lib.OKABE[0], "at the first obstacle passed"),
      ("last_s_ahead", "D", lib.OKABE[3], "in the last second before a collision"))
for y, (pair, start, lab) in enumerate(ROWS):
    r = pick(F, pair=pair, start=start)
    vals = [100 * float(r[k]) for k, _, _, _ in MK]
    ax.plot([min(vals), max(vals)], [y, y], color="#bbbbbb", lw=1.0, zorder=1)
    for (k, m, col, _), v in zip(MK, vals, strict=True):
        ax.plot(v, y, m, color=col, ms=5.5, mfc=col if m == "o" else "none", mew=1.3, zorder=3)
    ax.text(101.3, y, f"{vals[0]:.1f}", va="center", fontsize=8)
ax.set_yticks(range(len(ROWS)), [lab for _, _, lab in ROWS])
ax.invert_yaxis()
ax.set_xlim(80, 101)
ax.set_xlabel("the robot that started in front is still ahead (%)")
ax.set_title("Bar starts along the way to the goal", loc="left")
ax.legend(handles=[Line2D([], [], marker=m, ls="", color=col, mfc=col if m == "o" else "none", mew=1.3, label=lab) for _, m, col, lab in MK], frameon=False, loc="upper center",
          bbox_to_anchor=(0.3, -0.2), ncol=1)
ax = axes[1]
AC = [("A-B", "across (reference: A)", "A with B", "B"), ("A-D", "across (reference: A)", "A with D", "D")]
for y, (pair, start, lab, other) in enumerate(AC):
    r = pick(F, pair=pair, start=start)
    for j, (pre, what) in enumerate((("", "moving time"), ("last_s_", "last second before a collision"))):
        if pre == "":
            a, x, b = float(r["ahead_share_mean"]), float(r["across_share_mean"]), float(r["behind_share_mean"])
        else:
            a, x, b = float(r["last_s_ahead"]), float(r["last_s_across"]), float(r["last_s_behind"])
        yy = y * 2.6 + j
        ax.barh(yy, 100 * a, color=DC["A"], height=0.8)
        ax.barh(yy, 100 * x, left=100 * a, color="#bbbbbb", height=0.8)
        ax.barh(yy, 100 * b, left=100 * (a + x), color=DC[other], height=0.8)
        ax.text(100 * a / 2, yy, f"{100 * a:.0f}", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.text(100 * (a + x) + 100 * b / 2, yy, f"{100 * b:.0f}", ha="center", va="center", color="black", fontsize=8, fontweight="bold")
ax.set_yticks([0, 1, 2.6, 3.6], ["A with B:\nmoving time", "last second before\na collision", "A with D:\nmoving time", "last second before\na collision"])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xlabel("who is ahead in the direction of travel (%)")
ax.set_title("Bar starts across", loc="left")
ax.legend(handles=[Patch(color=DC["A"], label="A ahead"), Patch(color="#bbbbbb", label="bar across"), Patch(color=DC["B"], label="B ahead"), Patch(color=DC["D"], label="D ahead")],
          frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.2), ncol=2)
save(fig, "T1_stays_in_front")

# ======================================================================================== T2 the 3 s before a collision
C = [r for r in rd("tr_precol_course") if r["task"] == "all tasks"]
SW = "swapped trip, same clock time"


def series(front, rear, which, k):
    rr = sorted([r for r in C if r["front_in_collision_trip"] == front and r["rear_in_collision_trip"] == rear and r["which"] == which], key=lambda r: float(r["s_before_collision"]))
    return [float(r["s_before_collision"]) for r in rr], [float(r[k]) for r in rr], max(int(r["rows"]) for r in rr)


fig, axes = plt.subplots(2, 3, figsize=(W, 4.6), gridspec_kw={"hspace": 0.62, "wspace": 0.42})
PAN = [("gap", "front base to the obstacle (m)", None), ("front_closing_speed", "front base closing on it (m/s)", None), ("bar_yaw_rate_away", "bar turning away from it (rad/s)", 0),
       ("front_turn_away", "FRONT seat asks: turn away", 0), ("rear_turn_away", "REAR seat asks: turn away", 0), ("rear_f_along", "REAR wrist force along the travel (N)", 0)]
for ax, (k, lab, zero) in zip(axes.ravel(), PAN, strict=True):
    for front, col in (("B", DC["B"]), ("D", DC["D"])):
        t, v, n = series(front, "A", "collision trip", k)
        ax.plot(t, v, color=col, lw=1.7)
        t, v, n2 = series(front, "A", SW, k)
        ax.plot(t, v, color=col, lw=1.5, ls="--")
    if k == "rear_f_along":
        t, v, n3 = series("A", "B", "collision trip", k)
        ax.plot(t, v, color=DC["A"], lw=1.4, ls=":")
    if zero is not None:
        ax.axhline(0, color="k", lw=0.6)
    ax.set_title(lab, fontsize=8.5)
    ax.set_xlim(-3, 0)
    ax.set_xticks([-3, -2, -1, 0])
for ax in axes[1]:
    ax.set_xlabel("seconds before the collision")
nB, nD = series("B", "A", "collision trip", "gap")[2], series("D", "A", "collision trip", "gap")[2]
fig.legend(handles=[Line2D([], [], color=DC["B"], lw=1.7, label=f"B in front, A behind: the collision trips (n={nB})"),
                    Line2D([], [], color=DC["B"], lw=1.5, ls="--", label="the same scene and seconds with A in front, B behind"),
                    Line2D([], [], color=DC["D"], lw=1.7, label=f"D in front, A behind: the collision trips (n={nD})"),
                    Line2D([], [], color=DC["D"], lw=1.5, ls="--", label="the same scene and seconds with A in front, D behind"),
                    Line2D([], [], color=DC["A"], lw=1.4, ls=":", label="A in front, B behind: the trips in which A's base hits (last panel only)")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.13), columnspacing=1.2)
save(fig, "T2_before_collision")

# ======================================================================================== T3 A's role estimate
R = [r for r in rd("tr_role") if r["task"] == "all tasks"]
CO = [r for r in rd("tr_role_course") if r["task"] == "all tasks"]
fig = plt.figure(figsize=(W, 7.4))
gs = fig.add_gridspec(3, 2, hspace=0.95, wspace=0.3, width_ratios=[1.05, 1])
ax = fig.add_subplot(gs[:, 0])
PCOL = {"B": DC["B"], "D": DC["D"], "A": DC["A"], "C": DC["C"]}
SCRIPTS = sorted({r["partner"] for r in R if r["partner"][:2] in ("R_", "L_")}, key=lambda q: -float(pick(R, partner=q, a_position="rear", outcome="all")["role_mean"]))
PART = [("B", "with B"), ("D", "with D"), ("A", "with another A"), ("C", "with C")] + [(q, f"with {q}") for q in SCRIPTS]
for y, (partner, _) in enumerate(PART):
    yy = y + (1.0 if y >= 4 else 0)
    col = PCOL.get(partner, "#555555")
    for pos, m, dy in (("rear", "o", -0.17), ("front", "s", 0.17)):
        r = pick(R, partner=partner, a_position=pos, outcome="all")
        v = float(r["role_mean"])
        ax.plot([float(r["p10"]), float(r["p90"])], [yy + dy, yy + dy], color="#cccccc", lw=3, zorder=1, solid_capstyle="butt")
        ax.plot([float(r["lo95"]), float(r["hi95"])], [yy + dy, yy + dy], color="k", lw=1.2, zorder=2)
        ax.plot(v, yy + dy, m, color=col, ms=6, mfc=col if m == "o" else "white", mew=1.4, zorder=3)
        ax.text(1.0, yy + dy, f"{v:.2f}", va="center", ha="right", fontsize=7.3)
    lab = pick(R, partner=partner, a_position="rear", outcome="all")["partner_own_label"]
    if lab not in ("", "nan"):
        ax.plot([float(lab)] * 2, [yy - 0.38, yy + 0.38], color="k", lw=1.6, zorder=4)
ax.axvspan(0.6, 0.93, color="#f3e9c6", zorder=0, lw=0)
ax.axvspan(0.0, 0.3, color="#e6eef5", zorder=0, lw=0)
ax.axhline(3.95, color="#999999", lw=0.6)
ax.text(0.765, -0.72, "label of the\nleading scripts", ha="center", va="center", fontsize=7.2, color="#7a6a1f")
ax.text(0.15, -0.72, "passive or\nassisting scripts", ha="center", va="center", fontsize=7.2, color="#48627a")
ax.text(0.0, 4.32, " scripted partners", fontsize=7.2, color="#555555", va="center")
ax.set_yticks([y + (1.0 if y >= 4 else 0) for y in range(len(PART))], [lab for _, lab in PART])
ax.set_ylim(len(PART) + 0.65, -1.15)
ax.set_xlim(0, 1)
ax.set_xlabel("A's role estimate, mean over the trip")
ax.set_title("circle: A at the rear, square: A in front", loc="left", fontsize=8.5)
ax.legend(handles=[Line2D([], [], color="#cccccc", lw=3, label="10th to 90th percentile of trips"), Line2D([], [], color="k", lw=1.6, marker="|", ms=9, ls="", label="the script's own label (mean)")],
          frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.07), ncol=1)


def course(partner, pos, outcome, align, lo, hi):
    rr = sorted([r for r in CO if r["partner"] == partner and r["a_position"] == pos and r["outcome"] == outcome and r["align"] == align and lo <= int(r["second"]) <= hi
                 and int(r["rows"]) >= 200], key=lambda r: int(r["second"]))
    return [int(r["second"]) for r in rr], [float(r["role_mean"]) for r in rr]


ax = fig.add_subplot(gs[0, 1])
for partner, pos, ls in (("B", "rear", "-"), ("B", "front", "--"), ("D", "rear", "-"), ("D", "front", "--"), ("A", "rear", "-"), ("A", "front", "--")):
    t, v = course(partner, pos, "all", "start", 1, 25)
    ax.plot(t, v, color=PCOL[partner], ls=ls, lw=1.6)
ax.axhspan(0.6, 1.0, color="#f3e9c6", zorder=0, lw=0)
ax.set_ylim(0.3, 0.85)
ax.set_xlabel("seconds since the start (trips still running)")
ax.set_ylabel("role estimate")
ax.set_title("solid: A at the rear, dashed: A in front", loc="left", fontsize=8.5)
ax.legend(handles=[Line2D([], [], color=PCOL[p], lw=1.6, label=f"with {p}") for p in ("B", "D", "A")], frameon=False, loc="lower left", ncol=3, columnspacing=1.0, fontsize=7.5)
ON = {"success": "success", "collision": "collision", "timeout": "time out", "detach": "torn loose"}
for j, (pos, title) in enumerate((("rear", "A at the rear, B in front: by how the trip ends"), ("front", "A in front, B at the rear: by how the trip ends"))):
    ax = fig.add_subplot(gs[1 + j, 1])
    for oc in ("success", "collision", "timeout", "detach"):
        t, v = course("B", pos, oc, "end", -12, 0)
        n = pick(R, partner="B", a_position=pos, outcome=oc)["seat_trips"]
        ax.plot(t, v, color=OC[oc], lw=1.6, label=f"{ON[oc]} ({int(n):,})")
    ax.axhspan(0.6, 1.0, color="#f3e9c6", zorder=0, lw=0)
    ax.set_ylim(0.3, 0.85)
    ax.set_xlabel("seconds before the end of the trip")
    ax.set_ylabel("role estimate")
    ax.set_title(title, loc="left", fontsize=8.5)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.36), fontsize=7.3, ncol=2, columnspacing=0.8, handlelength=1.2)
save(fig, "T3_role_estimate")
