# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/12_figs_motion.py
"""Motion figures from the bar paths: what a time-out looks like, when and how fast pairs collide,
the speed in the seconds before a failure, speed profiles of the successes, and the distributions
of the trip measures. Writes tables/speed_profiles.csv and tables/event_aligned_speed.csv too.

Speed of the bar centre at 5 Hz = distance between consecutive recorded points / 0.2 s.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

plt = lib.setup_mpl()
SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
BY = lib.class_index(T)
FIELDS = np.load(lib.TAB / "scene_fields_2026.npz")
task, out = T["task"].astype(str), T["outcome"].astype(str)
rng = np.random.default_rng(5)
CCOL = {"A-A": lib.OKABE[0], "B-B": lib.OKABE[1], "D-D": lib.OKABE[4], "A-B": lib.OKABE[2], "A-D": lib.OKABE[5],
        "B-D": lib.OKABE[3], "A-C": lib.OKABE[7], "B-C": "#999999", "C-C": lib.OKABE[6]}
TN = {"T1": "1 obstacle", "T4": "4 obstacles", "T8": "8 obstacles"}


def path(k):
    return XY[OFF[k]:OFF[k + 1]]


def speeds(k):
    """Speeds of the full 0.2 s segments of trip k."""
    p = path(k)
    n = int(T["decisions"][k]) // 5
    return np.hypot(*np.diff(p[:n + 1], axis=0).T) / lib.DT


# ---- F04 time-outs --------------------------------------------------------------------------------------
TO = lib.read_csv(lib.TAB / "timeout_classes.csv")
fig = plt.figure(figsize=(12.5, 6.6))
gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.05])
ax = fig.add_subplot(gs[0, :])
classes = ["A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A+L_easy", "B+L_easy", "D+L_easy", "A+R_follows", "B+R_follows", "B+R_passive", "A+LH", "B+LH", "D+LH"]
subs = [("parked_outside", "stands still 0.25-1 m from the goal", lib.OKABE[0]), ("creeping_or_circling", "creeps or circles within 1 m of the goal", lib.OKABE[5]),
        ("inside_moving", "inside the 0.25 m circle but not at rest for 2 s", lib.OKABE[2]),
        ("other", "anything else (stalled elsewhere, wandering, still on the way, never left)", lib.OKABE[3])]
x, labs = 0, []
for c in classes:
    for tk in lib.TASKS:
        r = next((t for t in TO if t["task"] == tk and t["class"] == c), None)
        if r is None:
            continue
        n = int(r["trips"])
        vals = {s: int(r[s]) for s, _, _ in subs[:3]}
        vals["other"] = int(r["timeouts"]) - sum(vals.values())
        bot = 0
        for s, lab, col in subs:
            ax.bar(x, 100 * vals[s] / n, bottom=bot, color=col, width=0.85, label=lab if x == 0 else None)
            bot += 100 * vals[s] / n
        labs.append((x, tk[1]))
        x += 1
    ax.text(x - 2, -9.5, c, ha="center", fontsize=7.5)
    x += 0.7
ax.set_xticks([l[0] for l in labs], [l[1] for l in labs], fontsize=7)
ax.set_ylabel("time-outs (% of all trips)")
ax.legend(fontsize=7, loc="upper left", ncol=2)
ax.set_title("What a time-out is: the pair gets to the goal and does not settle (numbers under the bars: obstacles 1 / 4 / 8)")
for j, (c, tk) in enumerate((("B-D", "T1"), ("A-A", "T8"), ("A+L_easy", "T1"), ("D+LH", "T1"))):
    ax = fig.add_subplot(gs[1, j])
    idx = BY[(tk, c)]
    idx = idx[out[idx] == "timeout"]
    pick = rng.choice(idx, min(60, len(idx)), replace=False)
    for k in pick:
        p = path(k)
        d = np.hypot(*(p - np.asarray(SC[tk][int(T["i"][k])]["goal"])).T)
        ax.plot(np.arange(len(d)) * lib.DT, d, color=lib.OUTCOME_COLOR["timeout"], lw=0.5, alpha=0.5)
    ax.axhline(0.25, color="k", ls="--", lw=0.8)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 12)
    ax.set_xlabel("time (s)")
    if j == 0:
        ax.set_ylabel("bar centre to goal (m)")
    ax.set_title(f"{c}, {TN[tk]}: {len(pick)} of {len(idx)} time-outs", fontsize=9)
fig.tight_layout()
fig.savefig(lib.FIG / "F04_timeouts_at_goal.png")
plt.close(fig)

# ---- F05 collisions: when, how far, how fast ---------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
for c in ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C", "B-C"):
    idx = np.concatenate([BY[(tk, c)] for tk in ("T4", "T8")])
    idx = idx[out[idx] == "collision"]
    for ax, m, xl in zip(axes, ("time", "prog_route_end", "end_speed"), ("time of the collision (s)", "share of the route covered at the collision", "mean bar speed over the last second (m/s)"), strict=True):
        v = np.sort(T[m][idx])
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=CCOL[c], lw=1.4, label=f"{c} (n={len(v)})", ls="--" if "C" in c else "-")
        ax.set_xlabel(xl)
axes[0].set_ylabel("cumulative share of collisions")
axes[0].axvspan(2, 6, color="#eeeeee", zorder=0)
axes[0].text(4, 0.95, "2-6 s", ha="center", fontsize=7)
axes[1].set_xlim(-0.3, 1)
axes[2].axvline(0.5, color="k", lw=0.6, ls=":")
axes[2].text(0.495, 0.05, "speed cap", ha="right", fontsize=7)
axes[2].legend(fontsize=7, loc="upper left")
fig.suptitle("Collisions with 4 and 8 obstacles: early on the route and at cruising speed", y=1.02)
fig.savefig(lib.FIG / "F05_collision_when_where_speed.png")
plt.close(fig)

# ---- F06 the seconds before a failure -------------------------------------------------------------------
rows = []
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
W = 30  # 6 s
for ax, (oc, title, cls) in zip(axes, (("collision", "before a collision", ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C")),
                                       ("detach", "before the bar is torn loose", ("A-A", "A-B", "A-D", "A-C", "B-C", "C-C")),
                                       ("success", "successes: after the start (for comparison)", ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C"))), strict=True):
    for c in cls:
        idx = np.concatenate([BY[(tk, c)] for tk in lib.TASKS if (tk, c) in BY])
        idx = idx[out[idx] == oc]
        acc = np.full((len(idx), W), np.nan)
        for j, k in enumerate(idx):
            s = speeds(k)
            if oc == "success":
                m = min(W, len(s))
                acc[j, :m] = s[:m]
            else:
                m = min(W, len(s))
                acc[j, W - m:] = s[len(s) - m:]
        cnt = np.isfinite(acc).sum(0)
        mean = np.nanmean(acc, 0)
        tt = (np.arange(W) + 0.5) * lib.DT if oc == "success" else -(W - np.arange(W) - 0.5) * lib.DT
        ok = cnt >= 20
        ax.plot(tt[ok], mean[ok], color=CCOL[c], lw=1.4, label=f"{c} (n={len(idx)})", ls="--" if "C" in c else "-")
        for a, b, n_ in zip(tt, mean, cnt, strict=True):
            rows.append({"outcome": oc, "class": c, "t": round(float(a), 2), "mean_speed": round(float(b), 4) if n_ else "", "n": int(n_)})
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("time since the start (s)" if oc == "success" else "time before the end of the trip (s)")
    ax.legend(fontsize=6.5, loc="lower center", ncol=2)
    ax.axhline(0.5, color="k", lw=0.6, ls=":")
axes[0].set_ylabel("mean bar-centre speed (m/s)")
fig.suptitle("Bar speed in the last 6 s before a failure (all three tasks pooled)", y=1.02)
fig.savefig(lib.FIG / "F06_speed_before_failure.png")
plt.close(fig)
lib.write_csv(lib.TAB / "event_aligned_speed.csv", rows)

# ---- F07 speed profiles of the successes over route progress ----------------------------------------------
prow = []
bins = np.linspace(0, 1, 21)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
for ax, tk in zip(axes, lib.TASKS, strict=True):
    for c in ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C"):
        idx = BY[(tk, c)]
        idx = idx[out[idx] == "success"]
        acc = np.zeros(20)
        cn = np.zeros(20)
        for k in idx:
            p = path(k)
            f0 = FIELDS[f"{tk}_{int(T['i'][k])}_f0"]
            d = lib.bilinear(f0, p)
            prog = np.clip(1 - d / d[0], 0, 1)
            s = np.hypot(*np.diff(p, axis=0).T)[: int(T["decisions"][k]) // 5] / lib.DT
            b = np.clip(np.digitize(prog[:len(s)], bins) - 1, 0, 19)
            np.add.at(acc, b, s)
            np.add.at(cn, b, 1)
        mean = acc / np.maximum(cn, 1)
        ax.plot((bins[:-1] + bins[1:]) / 2, mean, color=CCOL[c], lw=1.4, label=f"{c} (n={len(idx)})", ls="--" if "C" in c else "-")
        for a, b_, n_ in zip((bins[:-1] + bins[1:]) / 2, mean, cn, strict=True):
            prow.append({"task": tk, "class": c, "progress": round(float(a), 3), "mean_speed": round(float(b_), 4), "samples": int(n_)})
    ax.set_title(TN[tk])
    ax.set_xlabel("share of the route covered")
    ax.legend(fontsize=6.5, loc="lower center", ncol=2)
axes[0].set_ylabel("mean bar-centre speed (m/s)")
fig.suptitle("Successful trips: speed along the route (time-weighted mean of the 5 Hz samples in each 5 % of the route)", y=1.02)
fig.savefig(lib.FIG / "F07_speed_over_progress.png")
plt.close(fig)
lib.write_csv(lib.TAB / "speed_profiles.csv", prow)

# ---- F08 distributions of the measures of successful trips -------------------------------------------------
MEAS = [("arrive_s", "time to reach the goal circle (s)"), ("detour", "path length / route length"),
        ("still_pre_s", "time standing still before arriving (s)"), ("heading_sum_deg", "summed change of direction (deg)"),
        ("back_route_m", "distance moved back along the route (m)"), ("touch_count", "touches of obstacles (mean)")]
classes = ["A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C", "B-C"]
fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.2))
for ax, (m, lab) in zip(axes.ravel(), MEAS, strict=True):
    x, ticks = 0, []
    for c in classes:
        for tk in lib.TASKS:
            idx = BY[(tk, c)]
            idx = idx[out[idx] == "success"]
            v = T["path_m"][idx] / T["route_m"][idx] if m == "detour" else T[m][idx].astype(float)
            if m == "touch_count":
                ax.bar(x, v.mean(), color=CCOL[c], width=0.8, alpha={"T1": 0.45, "T4": 0.7, "T8": 1.0}[tk])
            else:
                q = np.percentile(v, [10, 25, 50, 75, 90])
                ax.plot([x, x], [q[0], q[4]], color=CCOL[c], lw=0.8)
                ax.add_patch(plt.Rectangle((x - 0.35, q[1]), 0.7, q[3] - q[1], fc=CCOL[c], ec="k", lw=0.4, alpha={"T1": 0.45, "T4": 0.7, "T8": 1.0}[tk]))
                ax.plot([x - 0.35, x + 0.35], [q[2], q[2]], color="k", lw=1)
            x += 1
        ticks.append((x - 2, c))
        x += 0.6
    ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7.5)
    ax.set_title(lab, fontsize=9)
    if m in ("still_pre_s", "back_route_m"):
        ax.set_yscale("symlog", linthresh=0.5)
fig.suptitle("Successful trips by pairing: three bars per pairing = 1 / 4 / 8 obstacles (box: quartiles, whiskers: 10th-90th percentile)", y=1.0)
fig.tight_layout()
fig.savefig(lib.FIG / "F08_success_measures.png")
plt.close(fig)
print("done")
