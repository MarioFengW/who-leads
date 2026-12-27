# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/19_goal_phase.py
"""The goal phase from the bar-centre paths: what the bar does after it first comes within 1 m of the
goal, for A, B, C and D with the purely following script L_easy and, for comparison, with R_follows,
R_passive and L_firm and for the design pairs.

Goal phase of a trip = from the first recorded point within ARRIVE (1.0 m) of the goal to the end.
A success needs the bar centre within 0.25 m of the goal at no more than 0.05 m/s for 2 s (Params).
Per trip (only trips with a goal phase):
- t_arrive, length of the phase, closest distance, distance at the end;
- inside_s: seconds inside the 0.25 m circle; entries: times the centre crossed into the circle;
- slow_s: seconds at or below 0.05 m/s (anywhere in the phase); slow_in_s: seconds both inside the
  circle and at or below 0.05 m/s; best_hold_s: the longest unbroken stretch of that (2 s wins);
- speed_p50: median speed in the phase; path_m: path length in the phase;
- turns: net angle swept by the bar centre around the goal, in turns (circling shows as |turns| > 1);
- radius_last10: mean distance to the goal over the last 10 s.
Speeds are from consecutive 0.2 s points, so "seconds" are counted in steps of 0.2 s.

Writes tables/goal_phase_trips.csv (one row per trip with a goal phase, the classes below),
tables/goal_phase.csv (per task and class: counts and medians; failures and successes apart),
tables/goal_phase_curves.csv (distance to the goal and speed against time since arrival: quartiles
over the trips still running at that time).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

ARRIVE, R_GOAL, SLOW = 1.0, 0.25, lib.STILL
SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
FRONT = np.load(lib.TAB / "front.npz")["front_seat"]
g0 = T["g0"].astype(str)
CLASSES = ["A+L_easy", "B+L_easy", "C+L_easy", "D+L_easy", "A+R_follows", "C+R_follows", "A+R_passive", "C+R_passive",
           "A+L_firm", "C+L_firm", "A-A", "B-B", "A-B", "B-D", "A-C"]
trip_rows, sum_rows, curve_rows = [], [], []
NT = 100  # 20 s of curve


def phase(k):
    p = XY[OFF[k]:OFF[k + 1]]
    goal = np.asarray(SC[task[k]][int(T["i"][k])]["goal"])
    r = p - goal
    d = np.hypot(r[:, 0], r[:, 1])
    hit = np.flatnonzero(d <= ARRIVE)
    if len(hit) == 0:
        return None
    a = hit[0]
    d, r = d[a:], r[a:]
    seg = np.hypot(*np.diff(p[a:], axis=0).T) if len(d) > 1 else np.zeros(0)
    v = seg / lib.DT
    # the last segment of a trip may be shorter than 0.2 s; its speed is then overstated, so drop it
    n_full = len(v) - (1 if int(T["decisions"][k]) % 5 else 0)
    v = v[:max(n_full, 0)]
    dd = d[1:len(v) + 1]
    inside = dd <= R_GOAL
    slow = v <= SLOW
    both = inside & slow
    best = cur = 0
    for b in both:
        cur = cur + 1 if b else 0
        best = max(best, cur)
    ang = np.unwrap(np.arctan2(r[:, 1], r[:, 0]))
    far = d > 0.05  # the angle is meaningless on top of the goal
    turns = float(np.abs(np.diff(ang)[far[1:] & far[:-1]].sum()) / (2 * np.pi)) if len(ang) > 1 else 0.0
    return {"t_arrive": a * lib.DT, "phase_s": len(v) * lib.DT, "d_min": float(d.min()), "d_end": float(d[-1]),
            "inside_s": float(inside.sum() * lib.DT), "entries": int(((d[1:] <= R_GOAL) & (d[:-1] > R_GOAL)).sum() + (d[0] <= R_GOAL)),
            "slow_s": float(slow.sum() * lib.DT), "slow_in_s": float(both.sum() * lib.DT), "best_hold_s": best * lib.DT,
            "speed_p50": float(np.median(v)) if len(v) else float("nan"), "path_m": float(v.sum() * lib.DT), "turns": turns,
            "radius_last10": float(d[-50:].mean()), "_d": d, "_v": v}


def med(rows, key):
    v = [r[key] for r in rows if np.isfinite(r[key])]
    return round(float(np.median(v)), 3) if v else ""


def q(rows, key, p):
    v = [r[key] for r in rows if np.isfinite(r[key])]
    return round(float(np.percentile(v, p)), 3) if v else ""


for tk in lib.TASKS:
    for c in CLASSES:
        if (tk, c) not in BY:
            continue
        idx = BY[(tk, c)]
        rows = []
        for k in idx:
            ph = phase(k)
            if ph is None:
                continue
            first = c[0]
            seat = 0 if g0[k] == first else 1
            pos = "across" if FRONT[k] < 0 else ("front" if FRONT[k] == seat else "rear")
            ph.update(trip=int(k), task=tk, cls=c, outcome=out[k], first_design_position=pos)
            rows.append(ph)
        for r in rows:
            trip_rows.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not k.startswith("_")})
        for group, sel in (("all", rows), ("success", [r for r in rows if r["outcome"] == "success"]),
                           ("not_success", [r for r in rows if r["outcome"] != "success"]),
                           ("timeout", [r for r in rows if r["outcome"] == "timeout"])):
            if not sel:
                continue
            sum_rows.append({"task": tk, "class": c, "trips": len(idx), "arrived": len(rows), "group": group, "n": len(sel),
                             "success_of_arrived": round(sum(r["outcome"] == "success" for r in rows) / len(rows), 4),
                             "t_arrive_p50": med(sel, "t_arrive"), "phase_s_p50": med(sel, "phase_s"),
                             "d_min_p25": q(sel, "d_min", 25), "d_min_p50": med(sel, "d_min"), "d_min_p75": q(sel, "d_min", 75),
                             "d_end_p50": med(sel, "d_end"),
                             "was_inside_share": round(float(np.mean([r["d_min"] <= R_GOAL for r in sel])), 4),
                             "inside_s_p50": med(sel, "inside_s"), "entries_p50": med(sel, "entries"),
                             "entries_mean": round(float(np.mean([r["entries"] for r in sel])), 3),
                             "slow_s_p50": med(sel, "slow_s"), "slow_share_p50": round(float(np.median([r["slow_s"] / max(r["phase_s"], 0.2) for r in sel])), 4),
                             "slow_in_s_p50": med(sel, "slow_in_s"), "best_hold_s_p50": med(sel, "best_hold_s"),
                             "best_hold_s_p90": q(sel, "best_hold_s", 90),
                             "never_slow_inside_share": round(float(np.mean([r["slow_in_s"] == 0 for r in sel])), 4),
                             "speed_p50_p50": med(sel, "speed_p50"), "path_m_p50": med(sel, "path_m"),
                             "turns_p50": med(sel, "turns"), "turns_above_1_share": round(float(np.mean([r["turns"] > 1 for r in sel])), 4),
                             "radius_last10_p50": med(sel, "radius_last10")})
        # curves over time since arrival, trips that did not succeed (the goal phase that failed) and all
        for group, sel in (("not_success", [r for r in rows if r["outcome"] != "success"]), ("all", rows)):
            if len(sel) < 10:
                continue
            D = np.full((len(sel), NT), np.nan)
            V = np.full((len(sel), NT), np.nan)
            for j, r in enumerate(sel):
                m = min(NT, len(r["_d"]))
                D[j, :m] = r["_d"][:m]
                m = min(NT, len(r["_v"]))
                V[j, :m] = r["_v"][:m]
            for t in range(NT):
                dv, vv = D[:, t][np.isfinite(D[:, t])], V[:, t][np.isfinite(V[:, t])]
                if len(dv) < 10:
                    continue
                curve_rows.append({"task": tk, "class": c, "group": group, "t": round(t * lib.DT, 1), "running": len(dv),
                                   "d_p25": round(float(np.percentile(dv, 25)), 3), "d_p50": round(float(np.median(dv)), 3),
                                   "d_p75": round(float(np.percentile(dv, 75)), 3),
                                   "v_p25": round(float(np.percentile(vv, 25)), 4) if len(vv) else "",
                                   "v_p50": round(float(np.median(vv)), 4) if len(vv) else "",
                                   "v_p75": round(float(np.percentile(vv, 75)), 4) if len(vv) else "",
                                   "inside_share": round(float((dv <= R_GOAL).mean()), 4)})

lib.write_csv(lib.TAB / "goal_phase_trips.csv", trip_rows)
lib.write_csv(lib.TAB / "goal_phase.csv", sum_rows)
lib.write_csv(lib.TAB / "goal_phase_curves.csv", curve_rows)
print(len(trip_rows), "trips,", len(sum_rows), "summary rows,", len(curve_rows), "curve rows")
for r in sum_rows:
    if r["task"] == "T1" and r["group"] in ("all", "not_success") and "+" in r["class"]:
        print(r["class"], r["group"], "n", r["n"], "of arrived", r["arrived"], "succ/arr", r["success_of_arrived"], "dmin", r["d_min_p50"], "dend", r["d_end_p50"],
              "inside", r["was_inside_share"], "inside_s", r["inside_s_p50"], "entries", r["entries_mean"], "slowshare", r["slow_share_p50"],
              "hold", r["best_hold_s_p50"], r["best_hold_s_p90"], "neverslowin", r["never_slow_inside_share"], "v50", r["speed_p50_p50"],
              "turns", r["turns_p50"], r["turns_above_1_share"], "rad", r["radius_last10_p50"])
