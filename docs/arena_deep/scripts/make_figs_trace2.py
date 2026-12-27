# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/report/make_figs_trace2.py
"""Figures T4 to T9 of the report's second part, 180 mm wide. T4 to T8 are drawn from ../tables/tr_*.csv only (scripts 24 to 28);
T9 (the replay pictures) reads the chosen trips from the stage 1 trace folder itself and the scene numbers from
../tables/path_fig_choices.csv. Writes report/figs/T*.png (200 dpi). English labels; the Chinese captions are in make_report.py."""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import lib  # noqa: E402
import tracelib as tl  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Patch, Polygon  # noqa: E402

OUT = HERE / "figs"
W = 7.09
plt.rcParams.update({"figure.dpi": 200, "savefig.dpi": 200, "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})
DC = lib.DESIGN_COLOR
OC = lib.OUTCOME_COLOR
GREY = "#555555"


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


# ======================================================================================== T4 early collisions from second 0
SCN = rd("tr_early_scenes")
CMP = rd("tr_early_compare")
fig, axes = plt.subplots(1, 3, figsize=(W, 2.9), gridspec_kw={"wspace": 0.62, "width_ratios": [1.05, 1, 1]})
ax = axes[0]
for j, d in enumerate("ABCD"):
    for x, task in enumerate(tl.TASKS):
        rr = [r for r in SCN if r["task"] == task]
        k, n = sum(int(r[f"{d}_at_that_end_early_collisions"]) for r in rr), sum(int(r[f"{d}_at_that_end_trips"]) for r in rr)
        ax.bar(x + (j - 1.5) * 0.2, 100 * k / n, 0.19, color=DC[d])
        ax.text(x + (j - 1.5) * 0.2, 100 * k / n + 1.2, f"{100 * k / n:.0f}", ha="center", fontsize=7)
ax.set_xticks(range(3), ["1 obstacle", "4", "8"])
ax.set_ylabel("early collisions at that end and obstacle,\n% of the trips with this design there")
ax.set_title("by the design that holds\nthe end that gets hit", fontsize=8.3)
ax.legend(handles=[Patch(color=DC[d], label=d) for d in "ABCD"], frameon=False, ncol=4, loc="upper left", handlelength=0.9, columnspacing=0.8, fontsize=7.8)
ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
SEC = ("[0,1]", "[1,2]", "[2,3]")
LINES = (("early collision, the robot that hits", "B", "-", "o"), ("early collision, the robot that hits", "D", "-", "o"), ("early collision, the robot that hits", "A", "-", "o"),
         ("comparison trip, the robot at the same end", "B", "--", "s"), ("comparison trip, the robot at the same end", "D", "--", "s"), ("comparison trip, the robot at the same end", "A", "--", "s"))
for ax, key, yl, ttl in ((axes[1], "front_closing_speed", "m/s", "speed of that base\ntoward the obstacle"), (axes[2], "bar_yaw_rate_away", "rad/s  (> 0: swings that end away)", "the bar turns that end\naway from the obstacle")):
    for which, d, ls, mk in LINES:
        r = pick(CMP, task="all tasks", which=which, design_at_that_end=d)
        ax.plot([0.5, 1.5, 2.5], [float(r[key + s]) for s in SEC], ls, marker=mk, color=DC[d], ms=4, lw=1.4, mfc=DC[d] if ls == "-" else "white")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks([0.5, 1.5, 2.5], ["0-1 s", "1-2 s", "2-3 s"])
    ax.set_xlabel("time since the start")
    ax.set_ylabel(yl)
    ax.set_title(ttl, fontsize=8.3)
fig.legend(handles=[Line2D([], [], color=GREY, ls="-", marker="o", ms=4, label="trips with an early collision: the robot that hits"),
                    Line2D([], [], color=GREY, ls="--", marker="s", ms=4, mfc="white", label="other trips on the same scenes: the robot at that end")],
           frameon=False, loc="lower center", ncol=1, bbox_to_anchor=(0.66, -0.2))
save(fig, "T4_early_collisions")

# ======================================================================================== T5 the goal phase
RG = [r for r in rd("tr_goal_rings") if r["task"] == "all tasks" and r["outcome"] == "arrived" and r["rows_of"] == "first approach"]
GO = [r for r in rd("tr_goal") if r["task"] == "all tasks"]
SEATS = rd("tr_goal_seats")
RINGS = ("0.75 to 1 m", "0.5 to 0.75 m", "0.35 to 0.5 m", "0.25 to 0.35 m", "inside 0.25 m")
RL = ("1-0.75", "0.75-0.5", "0.5-0.35", "0.35-0.25", "< 0.25")
fig, axes = plt.subplots(2, 2, figsize=(W, 5.8), gridspec_kw={"wspace": 0.62, "hspace": 0.62, "width_ratios": [1.25, 1]})


def ring_panel(ax, pairs, title, loc="upper right"):
    for robot, partner, col, lab in pairs:
        own = [float(pick(RG, robot=robot, partner=partner, ring=g)["own_toward"]) for g in RINGS]
        par = [float(pick(RG, robot=robot, partner=partner, ring=g)["partner_toward"]) for g in RINGS]
        ax.plot(range(5), own, "-o", color=col, ms=4, lw=1.5, label=lab)
        ax.plot(range(5), par, "--s", color=col, ms=3.5, lw=1.1, mfc="white")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xticks(range(5), RL)
    ax.set_xlabel("distance of the bar centre to the goal (m)")
    ax.set_ylabel("asks toward the goal\n(fraction of the speed cap)")
    ax.set_title(title, fontsize=8.5)
    ax.legend(frameon=False, loc=loc, fontsize=7.4)


ring_panel(axes[0, 0], (("B", "validation robots", DC["B"], "B (solid), its partner (dashed)"), ("D", "validation robots", DC["D"], "D (solid), its partner (dashed)")),
           "B and D with the validation robots:\nfirst approach, before the bar first stands still")
ax = axes[0, 1]
VAL = ("GB_s50", "GB_s53", "GB_s55", "GB_s57")
for d in "BD":
    x = np.sort([float(r["first_rest_dist"]) for r in SEATS if r["robot"] == d and r["partner"] in VAL and r["first_rest_dist"] not in ("", "nan")])
    ax.plot(x, 100 * np.arange(1, len(x) + 1) / len(x), color=DC[d], lw=1.6, label=f"{d} ({len(x):,} trips)")
ax.axvline(0.25, color="#333333", lw=0.8, ls=":")
ax.text(0.262, 2, "edge of the goal circle", fontsize=7.3, color="#333333", rotation=90, va="bottom")
ax.set_xlim(0, 1.0)
ax.set_xlabel("distance to the goal where the bar first stands still (m)")
ax.set_ylabel("% of the trips that arrive")
ax.set_title("B and D with the validation robots:\nwhere the bar first comes to rest", fontsize=8.5)
ax.legend(frameon=False, loc="lower right", fontsize=7.6)
ring_panel(axes[1, 0], (("A", "L_easy", DC["A"], "A (solid), L_easy (dashed)"), ("C", "L_easy", DC["C"], "C (solid), L_easy (dashed)")), "A and C with the script L_easy:\nfirst approach", loc="center right")
ax = axes[1, 1]
TO = (("B", "D", "B with D"), ("B", "validation robots", "B with validation"), ("D", "validation robots", "D with validation"), ("A", "A", "A with A"), ("A", "B", "A with B"),
      ("A", "R_follows", "A with R_follows"), ("B", "R_follows", "B with R_follows"), ("C", "L_easy", "C with L_easy"), ("A", "L_easy", "A with L_easy"))
for y, (a, b, lab) in enumerate(TO):
    r = pick(GO, robot=a, partner=b, outcome="timeout")
    rest, dist = 100 * float(r["last10_bar_at_rest_share"]), float(r["last10_goal_dist"])
    ax.barh(y, rest, 0.62, color=OC["timeout"])
    ax.text(rest + 2 if rest < 60 else 3, y, f"{dist:.2f} m,  n = {int(r['seat_trips']):,}", va="center", fontsize=7.2, color="black" if rest < 60 else "white")
ax.set_yticks(range(len(TO)), [t[2] for t in TO])
ax.invert_yaxis()
ax.set_xlim(0, 100)
ax.set_xticks([0, 50, 100])
ax.set_xlabel("bar at rest, % of the last 10 s")
ax.set_title("time-outs after arriving, last 10 s\n(in the bar: mean distance to the goal)", fontsize=8.5)
save(fig, "T5_goal_phase")

# ======================================================================================== T6 torn loose
DT = [r for r in rd("tr_detach") if r["task"] == "all tasks"]
CO = [r for r in rd("tr_detach_course") if r["task"] == "all tasks"]
fig = plt.figure(figsize=(W, 3.5))
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], wspace=0.32, hspace=0.75)
ax = fig.add_subplot(gs[:, 0])
PAIRS = (("A", "C"), ("B", "C"), ("D", "C"), ("C", "A"), ("C", "B"), ("C", "D"), ("C", "C"), ("B", "A"), ("D", "A"), ("A", "B"))
ST = (("force_by_rear_share", "#CC79A7", "wrist force over the limit, rear grip lets go"), ("force_by_front_share", "#E8B8D2", "wrist force over the limit, front grip"),
      ("arm_limit_by_rear_share", "#333333", "rear base turned 120 deg against the bar"), ("arm_limit_by_front_share", "#999999", "front base turned 120 deg"))
for y, (f, r_) in enumerate(PAIRS):
    r = pick(DT, front=f, rear=r_)
    left = 0.0
    for k, col, _ in ST:
        v = 100 * float(r["share"]) * float(r[k])
        ax.barh(y, v, 0.62, left=left, color=col)
        left += v
    ax.text(100 * float(r["share"]) + 1.5, y, f"{100 * float(r['share']):.0f}%  ({int(r['torn_loose']):,} of {int(r['trips']):,})", va="center", fontsize=7.5)
ax.set_yticks(range(len(PAIRS)), [f"{f} in front, {r_} at the rear" for f, r_ in PAIRS])
ax.invert_yaxis()
ax.set_xlim(0, 135)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("trips that end torn loose (%)")
ax.legend(handles=[Patch(color=c, label=lab) for _, c, lab in ST], frameon=False, loc="upper center", bbox_to_anchor=(0.35, -0.16), fontsize=7.3, ncol=1)
for row, (key, yl, ttl) in enumerate((("rear_twist_deg", "degrees", "rear base turned against the bar"), ("tension", "N", "the two wrists pull the bar apart"))):
    ax = fig.add_subplot(gs[row, 1])
    for f, col in (("A", DC["A"]), ("B", DC["B"]), ("D", DC["D"])):
        rr = sorted((r for r in CO if r["front"] == f and r["rear"] == "C"), key=lambda r: float(r["s_before_end"]))
        ax.plot([float(r["s_before_end"]) for r in rr], [float(r[key]) for r in rr], color=col, lw=1.5, label=f"{f} in front, C at the rear")
    ax.set_title(ttl, fontsize=8.5)
    ax.set_ylabel(yl)
    if row == 1:
        ax.set_xlabel("seconds before the grip lets go")
        ax.legend(frameon=False, loc="upper left", fontsize=7.3)
save(fig, "T6_torn_loose")

# ======================================================================================== T7 who changes direction first
XC = [r for r in rd("tr_turn_xcorr") if r["task"] == "all tasks"]
LAG = [f"lag_{0.2 * k:+.1f}s" for k in range(-5, 6)]
fig, axes = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw={"wspace": 0.42})
for ax, pairs, ttl in ((axes[0], (("B", "A"), ("D", "A")), "B or D in front, A at the rear"), (axes[1], (("A", "B"), ("A", "D")), "A in front, B or D at the rear"),
                       (axes[2], (("A", "A"), ("B", "D"), ("D", "B")), "same family at both ends")):
    for f, r_ in pairs:
        r = pick(XC, front=f, rear=r_)
        y = [float(r[k]) for k in LAG]
        col = DC[f if f != "A" or r_ == "A" else r_]
        ax.plot([0.2 * k for k in range(-5, 6)], y, "-o" if (f, r_) != ("D", "B") else "--o", ms=3.2, lw=1.4, color=col, label=f"{f} front, {r_} rear ({int(r['trips']):,})")
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_title(ttl, fontsize=8.5)
    ax.set_xlabel("rear ask taken later by (s)")
    ax.legend(frameon=False, fontsize=7.0, loc="lower center")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.42 * (hi - lo), hi + 0.14 * (hi - lo))
    ax.text(0.03, 0.97, "front follows", transform=ax.transAxes, fontsize=6.8, color=GREY, va="top")
    ax.text(0.97, 0.97, "rear follows", transform=ax.transAxes, fontsize=6.8, color=GREY, va="top", ha="right")
axes[0].set_ylabel("correlation of the two sideways asks")
save(fig, "T7_who_changes_first")

# ======================================================================================== T8 the guess head of B
GU = [r for r in rd("tr_guess") if r["rows_taken"] == "all rows"]
PART = ["A", "B", "C", "D", "GB_s50", "GB_s53", "GB_s55", "GB_s57", "GB_g31", "GP_all_s65", "L_easy", "L_firm", "R_leads", "R_follows", "R_passive", "R_insists", "R_switch_A", "R_switch_B"]
fig, axes = plt.subplots(1, 3, figsize=(W, 4.1), sharey=True, gridspec_kw={"wspace": 0.1})
for ax, part in zip(axes, ("forward", "left", "turn"), strict=True):
    for y, p_ in enumerate(PART):
        r = pick(GU, partner=p_)
        g, l_ = float(r[f"{part}_r2_guess"]), float(r[f"{part}_r2_same_as_the_last_second"])
        ax.plot([max(g, -1), max(l_, -1)], [y, y], color="#cccccc", lw=1, zorder=1)
        ax.plot(max(l_, -1), y, "s" if l_ >= -1 else "<", color=GREY, mfc="white", ms=4.5, zorder=2)
        ax.plot(max(g, -1), y, "o" if g >= -1 else "<", color=DC["B"], ms=5, zorder=3)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_xlim(-1.08, 1.05)
    ax.set_title(f"{part}\n(all partners: r = {float(pick(GU, partner='all partners')[part + '_corr_guess']):.2f})", fontsize=8.3)
    ax.set_xlabel("R2 against what the\npartner then did")
    for yy in (3.5, 9.5):
        ax.axhline(yy, color="#dddddd", lw=0.6)
axes[0].set_yticks(range(len(PART)), [f"partner {p_}" for p_ in PART])
axes[0].invert_yaxis()
fig.legend(handles=[Line2D([], [], color=DC["B"], marker="o", ls="", ms=5, label="B's guess head"), Line2D([], [], color=GREY, marker="s", mfc="white", ls="", ms=4.5, label="no model: the partner's last second"),
                    Line2D([], [], color=GREY, marker="<", mfc="white", ls="", ms=4.5, label="below -1")], frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.13))
save(fig, "T8_guess_head")

# ======================================================================================== T9 replay pictures: both bases and the bar
CH = {r["figure"]: r for r in rd("path_fig_choices")}
BASE = (0.54, 0.50)


def base_poly(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(-BASE[0] / 2, -BASE[1] / 2), (BASE[0] / 2, -BASE[1] / 2), (BASE[0] / 2, BASE[1] / 2), (-BASE[0] / 2, BASE[1] / 2)]
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in pts]


def draw_scene(ax, sc, zoom):
    for o in sc["obstacles"]:
        if o["type"] == "cylinder":
            ax.add_patch(Circle(o["center"], o["radius"], color="#b8b8b8", zorder=1))
        else:
            c, s = math.cos(o.get("yaw", 0.0)), math.sin(o.get("yaw", 0.0))
            h = o["half"]
            ax.add_patch(Polygon([(o["center"][0] + px * c - py * s, o["center"][1] + px * s + py * c) for px, py in ((-h[0], -h[1]), (h[0], -h[1]), (h[0], h[1]), (-h[0], h[1]))],
                                 color="#b8b8b8", zorder=1))
    ax.add_patch(Circle(sc["goal"], 0.25, fill=False, color="#009E73", lw=1.3, zorder=2))
    ax.set_xlim(zoom[0], zoom[1])
    ax.set_ylim(zoom[2], zoom[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#aaaaaa")
    ax.plot([zoom[0] + 0.25, zoom[0] + 1.25], [zoom[2] + 0.25, zoom[2] + 0.25], "k-", lw=2)
    ax.text(zoom[0] + 0.75, zoom[2] + 0.37, "1 m", ha="center", fontsize=7)


def replay(ax, trip, sc, letters, zoom, every, t_from=0.0):
    draw_scene(ax, sc, zoom)
    t = trip["t"].astype(float)
    for i in (0, 1):
        ax.plot(trip["robot_pose"][:, i, 0], trip["robot_pose"][:, i, 1], color=DC[letters[i]], lw=0.7, alpha=0.6, zorder=3)
    marks = [k for k in range(len(t)) if t[k] >= t_from - 1e-6 and abs((t[k] - t_from) / every - round((t[k] - t_from) / every)) < 1e-3] + [len(t) - 1]
    for n, k in enumerate(dict.fromkeys(marks)):
        last = k == len(t) - 1
        a = 0.25 + 0.6 * n / max(len(marks) - 1, 1)
        p = trip["robot_pose"][k].astype(float)
        b = trip["bar"][k].astype(float)
        e = np.array([[b[0] - 0.8 * math.cos(b[2]), b[1] - 0.8 * math.sin(b[2])], [b[0] + 0.8 * math.cos(b[2]), b[1] + 0.8 * math.sin(b[2])]])
        ax.plot(e[:, 0], e[:, 1], color="#222222", lw=1.8 if last else 1.0, alpha=1.0 if last else a, zorder=5, solid_capstyle="butt")
        for i in (0, 1):
            ax.plot([p[i, 0], e[i, 0]], [p[i, 1], e[i, 1]], color="#222222", lw=0.6, alpha=1.0 if last else a, zorder=5)
        for i in (0, 1):
            ax.add_patch(Polygon(base_poly(*p[i]), closed=True, facecolor=DC[letters[i]], edgecolor="#000000" if last else "none", lw=0.9, alpha=1.0 if last else a, zorder=4 if not last else 6))


def find(task, scene, id_a, id_b, front_id=None):
    """The trips of the cell (id_a, id_b) on that scene; if front_id is given, the one where that robot starts at the front end."""
    for meta, scenes, trips in tl.cells(tl.STAGE, tasks=(task,)):
        if set(meta["ids"]) != {id_a, id_b}:
            continue
        out = []
        for tr in trips:
            if tr["i"] != scene:
                continue
            fs, _ = tl.start_front(tr, scenes[scene])
            if front_id is None or (fs >= 0 and tr["ends"][fs] == front_id):
                out.append((tr, scenes[scene], tl.seat_groups(meta, tr)))
        return out
    raise KeyError((task, scene, id_a, id_b))


WORD = {"success": "success", "collision": "collision", "detach": "torn loose", "timeout": "time-out"}
ROWS = [("T1", int(CH["P1_T1"]["scene"]), "P5H_s72", "keep_s1", ("P5H_s72", "keep_s1"), "A in front, B at the rear", "B in front, A at the rear"),
        ("T8", int(CH["P1_T8"]["scene"]), "P5H_s72", "keep_s1", ("P5H_s72", "keep_s1"), "A in front, B at the rear", "B in front, A at the rear"),
        ("T1", int(CH["P2_T1"]["scene"]), "P5H_s72", "B640x4_s26", ("P5H_s72", "B640x4_s26"), "A in front, C at the rear", "C in front, A at the rear")]
fig, axes = plt.subplots(4, 2, figsize=(W, 9.0), gridspec_kw={"hspace": 0.22, "wspace": 0.05})
for row, (task, scene, a, b, fronts, ta, tb) in enumerate(ROWS):
    got = [find(task, scene, a, b, f)[0] for f in fronts]
    sc = got[0][1]
    pts = np.concatenate([g[0]["robot_pose"][:, :, :2].reshape(-1, 2) for g in got] + [np.array([sc["goal"]])])
    cx, cy = (pts[:, 0].min() + pts[:, 0].max()) / 2, (pts[:, 1].min() + pts[:, 1].max()) / 2
    hw = max((pts[:, 0].max() - pts[:, 0].min()) / 2 + 0.7, 1.9 * ((pts[:, 1].max() - pts[:, 1].min()) / 2 + 0.7))
    zoom = (cx - hw, cx + hw, cy - hw / 1.9, cy + hw / 1.9)
    for ax, (tr, sc_, letters), ttl in zip(axes[row], got, (ta, tb), strict=True):
        replay(ax, tr, sc_, letters, zoom, every=2.0)
        ax.set_title(f"{task[1]} obstacle{'s' if task != 'T1' else ''}, scene {scene}\n{ttl}: {WORD[tr['outcome']]} at {float(tr['t'][-1]):.1f} s", fontsize=7.8)
# the goal phase: keep_s4 and keep_s1 with the same control robot, first of the four scenes with the most keep_s4 x D time-outs
scene = int(CH["P3_T1"]["scene"].split()[0])
got = [find("T1", scene, k, "PLB_s1")[0] for k in ("keep_s4", "keep_s1")]
for ax, (tr, sc_, letters), k in zip(axes[3], got, ("keep_s4", "keep_s1"), strict=True):
    g = sc_["goal"]
    t = tr["t"].astype(float)
    arr = np.flatnonzero(tr["goal_dist"] <= 1.0)
    t0 = float(t[arr[0]]) if len(arr) else float(t[-1])
    replay(ax, tr, sc_, letters, (g[0] - 2.4, g[0] + 2.4, g[1] - 1.25, g[1] + 1.25), every=4.0, t_from=t0)
    ax.set_title(f"scene {scene}, at the goal: {k} (B) with PLB_s1 (D)\n{WORD[tr['outcome']]} at {float(t[-1]):.1f} s; inside 1 m from {t0:.1f} s", fontsize=7.4)
fig.legend(handles=[Patch(color=DC[d], label=f"base of {d}") for d in "ABCD"] + [Line2D([], [], color="#222222", lw=1.6, label="the bar (1.6 m between the grips)"), Line2D([], [], color="#009E73", marker="o", mfc="none", ls="", ms=8, label="goal circle (0.25 m)"),
                                                                                  Patch(color="#b8b8b8", label="obstacle")], frameon=False, loc="lower center", ncol=7, bbox_to_anchor=(0.5, 0.065), fontsize=7.2, columnspacing=0.9,
           handlelength=1.3)
save(fig, "T9_replay_pictures")
