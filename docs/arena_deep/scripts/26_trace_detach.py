# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/26_trace_detach.py [STAGE_DIR ...]
"""Trace item 6: the trips in which a grip lets go of the bar ("torn loose"), above all with C at the rear end.

A grip lets go (the env's rule, envs/tidycarry/env.py) when its wrist force is above 22 N or its wrist moment above 3.8 N.m for
0.02 s, or when the base has turned more than 120 degrees against the bar (the arm is at the end of its reach). Each wrist carries
half the bar's weight (9.4 N, vertical), so the force limit is reached at about 19.9 N of horizontal force.
The trace does not store the reason. It is read here from the last row: "force" if the peak force of a wrist is above 22 N,
"moment" if a peak moment is above 3.8 N.m, else "arm limit" if the base of the robot that let go stands more than 115 degrees
from where it stood against the bar at the start (twist = base yaw - bar yaw, minus its value in the first row), else "not seen".
Per trip of a pair with at least one of the designs A to D (a partner that is not A to D is named by its id; own copies kept and
named "own copy"): position at the start (front / rear / across) of each end. For every trip that ends torn loose:
  which end let go (end_event), which limit was passed in the last row (peak force > 22 N, peak moment > 3.8 N.m; peaks cover the
  five decisions before the row), and over the last 1 s and the second before it (-2..-1 s):
  tension: the horizontal wrist forces along the bar, positive when the two wrists pull the bar apart (N; mean of the two ends);
  shear: the horizontal wrist force across the bar (N, absolute, mean of the two ends);
  stretch_ask: (u_1 - u_0) . axis / 2, > 0 when the two ask to move away from each other along the bar (fraction of the cap);
  across_ask: |(u_1 - u_0) x axis| / 2, the two ask the ends to opposite sides; turn_gap: |turn_0 - turn_1|;
  rear_minus_front along the travel: the rear robot's asked speed along the direction of travel minus the front robot's (> 0: the rear asks for more);
  bar speed, |bar yaw rate|, distance of the nearest base to the nearest obstacle;
  per end (front, rear): |twist| in degrees, |turn command|, |base yaw rate| (rad/s).
The same measures over all rows of the trips of the same class that are not torn loose (t > 1 s) are the comparison.
Outputs: tables/tr_detach_trips.csv, tr_detach.csv (by task, front, rear), tr_detach_course.csv (last 3 s, row by row, by front and rear).
"""
from collections import defaultdict

import numpy as np
import tracelib as tl

M = ("tension", "shear", "stretch_ask", "across_ask", "turn_gap", "rear_minus_front_along", "front_asked_speed", "rear_asked_speed", "bar_speed", "bar_yaw_rate_abs", "obstacle_gap",
     "front_peak_force", "rear_peak_force", "front_peak_moment", "rear_peak_moment", "bar_accel", "front_twist_deg", "rear_twist_deg", "front_turn_abs", "rear_turn_abs",
     "front_base_yaw_rate_abs", "rear_base_yaw_rate_abs", "front_twist_over_60", "rear_twist_over_60")


def twist(trip):
    """(rows, 2): how far each base has turned against the bar since the first row, radians, unwrapped."""
    rel = np.unwrap((trip["robot_pose"][:, :, 2] - trip["bar"][:, 2:3]).astype(float), axis=0)
    return rel - rel[0]

M_ = M  # (kept for the reader: the tuple above is the column order of every output)


def meas(trip, sc, fs, rows):
    """Per row arrays of the measures (front seat fs; for a bar across, seat 1 stands in for 'front')."""
    f_, r_ = (fs, 1 - fs) if fs >= 0 else (1, 0)
    ax = (trip["robot_pose"][rows, 1, :2] - trip["robot_pose"][rows, 0, :2]).astype(float)
    ax /= np.hypot(ax[:, 0], ax[:, 1])[:, None]
    f = trip["force"][rows, :, :2].astype(float)
    u = tl.asked_velocity(trip)[rows]
    d = (u[:, 1] - u[:, 0]) / 2
    v = trip["bar_vel"][rows].astype(float)
    sp = np.hypot(v[:, 0], v[:, 1])
    vh = v[:, :2] / np.maximum(sp, 1e-9)[:, None]
    turn = np.clip(trip["action_mean"][rows, :, 2].astype(float), -1, 1)
    gap = np.full(len(rows), np.inf)
    for o in sc["obstacles"]:
        for i in (0, 1):
            gap = np.minimum(gap, tl.obstacle_gap(trip["robot_pose"][rows, i, :2], o)[0])
    pk = trip["wrench_peak"][rows].astype(float)
    tw = twist(trip)[rows]
    prev = trip["bar_vel"][np.maximum(rows - 1, 0), :2].astype(float)
    return {"tension": ((f[:, 1] * ax).sum(1) - (f[:, 0] * ax).sum(1)) / 2, "shear": (np.abs(f[:, 0, 0] * ax[:, 1] - f[:, 0, 1] * ax[:, 0]) + np.abs(f[:, 1, 0] * ax[:, 1] - f[:, 1, 1] * ax[:, 0])) / 2,
            "stretch_ask": (d * ax).sum(1), "across_ask": np.abs(ax[:, 0] * d[:, 1] - ax[:, 1] * d[:, 0]), "turn_gap": np.abs(turn[:, 0] - turn[:, 1]),
            "rear_minus_front_along": np.where(sp >= tl.MOVING, (u[:, r_] * vh).sum(1) - (u[:, f_] * vh).sum(1), np.nan),
            "front_asked_speed": np.hypot(u[:, f_, 0], u[:, f_, 1]), "rear_asked_speed": np.hypot(u[:, r_, 0], u[:, r_, 1]), "bar_speed": sp, "bar_yaw_rate_abs": np.abs(v[:, 2]),
            "obstacle_gap": gap, "front_peak_force": pk[:, f_, 0], "rear_peak_force": pk[:, r_, 0], "front_peak_moment": pk[:, f_, 1], "rear_peak_moment": pk[:, r_, 1],
            "bar_accel": np.hypot(*(v[:, :2] - prev).T) / 0.2,
            "front_twist_deg": np.degrees(np.abs(tw[:, f_])), "rear_twist_deg": np.degrees(np.abs(tw[:, r_])), "front_turn_abs": np.abs(turn[:, f_]), "rear_turn_abs": np.abs(turn[:, r_]),
            "front_base_yaw_rate_abs": np.abs(trip["robot_vel"][rows, f_, 2].astype(float)), "rear_base_yaw_rate_abs": np.abs(trip["robot_vel"][rows, r_, 2].astype(float)),
            "front_twist_over_60": (np.abs(tw[:, f_]) > np.radians(60)).astype(float), "rear_twist_over_60": (np.abs(tw[:, r_]) > np.radians(60)).astype(float)}


STAGES = tl.all_stages()
print("stages:", [str(x) for x in STAGES])
per = []
base = defaultdict(lambda: [np.zeros(len(M)), np.zeros(len(M))])
count = defaultdict(lambda: [0, 0])
course = defaultdict(lambda: [np.zeros(len(M)), np.zeros(len(M))])
for meta, scenes, trips in tl.cells(STAGES, want=lambda a, b: a in "ABCD" or b in "ABCD"):
    for trip in trips:
        sc = scenes[trip["i"]]
        g = tl.seat_groups(meta, trip)
        name = [x if x in "ABCD" else trip["ends"][i] for i, x in enumerate(g)]
        fs, _ = tl.start_front(trip, sc)
        own = trip["ends"][0] == trip["ends"][1]
        fr, re = (name[fs], name[1 - fs]) if fs >= 0 else ("across", "+".join(sorted(name)))
        if own:
            re = re + " (own copy)"
        t = trip["t"].astype(float)
        T = float(t[-1])
        keys = [(task, fr, re) for task in (trip["task"], "all tasks")]
        det = trip["outcome"] == "detach"
        for k in keys:
            count[k][0] += 1
            count[k][1] += det
        rows = np.flatnonzero(t > 1.0)
        if not det:
            if len(rows):
                m = meas(trip, sc, fs, rows)
                a = np.array([np.nansum(m[k]) for k in M])
                n = np.array([np.sum(~np.isnan(m[k])) for k in M])
                for k in keys:
                    base[k][0] += a
                    base[k][1] += n
            continue
        ev = trip.get("end_event") or ""
        seat = 0 if ev.endswith("robot0") else 1 if ev.endswith("robot1") else -1
        pk = trip["wrench_peak"][-1].astype(float)
        rec = {"task": trip["task"], "end0": trip["ends"][0], "end1": trip["ends"][1], "i": trip["i"], "front": fr, "rear": re, "time": T, "early": int(T < tl.EARLY),
               "end_that_let_go": "unknown" if seat < 0 else "across" if fs < 0 else "front" if seat == fs else "rear", "robot_that_let_go": name[seat] if seat >= 0 else "",
               "force_over": int((pk[:, 0] > 22.0).any()), "moment_over": int((pk[:, 1] > 3.8).any()),
               "twist_end_deg_of_robot_that_let_go": float(np.degrees(abs(twist(trip)[-1, seat]))) if seat >= 0 else float("nan"),
               "twist_end_deg_of_the_other": float(np.degrees(abs(twist(trip)[-1, 1 - seat]))) if seat >= 0 else float("nan"),
               "force_over_front": int(pk[fs, 0] > 22.0) if fs >= 0 else -1, "force_over_rear": int(pk[1 - fs, 0] > 22.0) if fs >= 0 else -1,
               "goal_dist": float(trip["goal_dist"][-1])}
        rec["reason"] = "force" if rec["force_over"] else "moment" if rec["moment_over"] else "arm limit" if rec["twist_end_deg_of_robot_that_let_go"] > 115 else "not seen"
        for nm, (a, b) in (("last1", (T - 1.0, T)), ("before", (T - 2.0, T - 1.0))):
            rr = tl.rows_between(t, a, b)
            rr = rr[rr >= 1]
            m = meas(trip, sc, fs, rr) if len(rr) else None
            for k in M:
                rec[f"{nm}_{k}"] = float(np.nanmean(m[k])) if m is not None and not np.isnan(m[k]).all() else float("nan")
        per.append(rec)
        for step in range(16):
            k = len(t) - 1 - step
            if k < 1:
                break
            m = meas(trip, sc, fs, np.array([k]))
            a = np.array([m[x][0] for x in M])
            for key in keys:
                c = course[key + (step,)]
                c[0] += np.nan_to_num(a)
                c[1] += ~np.isnan(a)
tl.write_csv(tl.TAB / "tr_detach_trips.csv", per)

G = defaultdict(list)
for r in per:
    for task in (r["task"], "all tasks"):
        G[(task, r["front"], r["rear"])].append(r)
out = []
for key, (n, nd) in sorted(count.items()):
    rr = G.get(key, [])
    row = {"task": key[0], "front": key[1], "rear": key[2], "trips": n, "torn_loose": nd, "share": nd / n}
    if rr:
        row |= {"time_p50": float(np.median([r["time"] for r in rr])), "early_share": float(np.mean([r["early"] for r in rr])),
                "front_let_go_share": float(np.mean([r["end_that_let_go"] == "front" for r in rr])), "rear_let_go_share": float(np.mean([r["end_that_let_go"] == "rear" for r in rr])),
                "force_over_share": float(np.mean([r["force_over"] for r in rr])), "moment_over_share": float(np.mean([r["moment_over"] for r in rr])),
                "arm_limit_share": float(np.mean([r["reason"] == "arm limit" for r in rr])), "reason_not_seen_share": float(np.mean([r["reason"] == "not seen" for r in rr])),
                "arm_limit_by_rear_share": float(np.mean([r["reason"] == "arm limit" and r["end_that_let_go"] == "rear" for r in rr])),
                "arm_limit_by_front_share": float(np.mean([r["reason"] == "arm limit" and r["end_that_let_go"] == "front" for r in rr])),
                "force_by_rear_share": float(np.mean([r["reason"] == "force" and r["end_that_let_go"] == "rear" for r in rr])),
                "force_by_front_share": float(np.mean([r["reason"] == "force" and r["end_that_let_go"] == "front" for r in rr])),
                "near_goal_share": float(np.mean([r["goal_dist"] <= 1.0 for r in rr]))}
        for nm in ("last1", "before"):
            for k in M:
                row[f"{nm}_{k}"] = float(np.nanmean([r[f"{nm}_{k}"] for r in rr]))
    b = base.get(key)
    if b is not None:
        for k, a, c in zip(M, b[0], b[1], strict=True):
            row[f"other_trips_{k}"] = float(a / c) if c else float("nan")
    out.append(row)
cols = list(dict.fromkeys(k for r in out for k in r))
tl.write_csv(tl.TAB / "tr_detach.csv", [{k: r.get(k, "") for k in cols} for r in out], cols)
tl.write_csv(tl.TAB / "tr_detach_course.csv", [dict({"task": k[0], "front": k[1], "rear": k[2], "s_before_end": -0.2 * k[3]}, **{m: float(a / c) if c else float("nan") for m, a, c in zip(M, v[0], v[1], strict=True)})
                                               for k, v in sorted(course.items())])
print("torn loose:", len(per))
for r in out:
    if r["task"] == "all tasks" and r["torn_loose"] >= 40 and (r["front"] in "ABCD" or r["rear"][0] in "ABCD") and "C" in (r["front"], r["rear"][0]) or (r["task"] == "all tasks" and r["front"] in "ABD" and r["rear"] in "ABD"):
        if "time_p50" not in r:
            print(f"{r['front']:10s} front {r['rear']:14s} rear n={r['trips']:5d} torn {r['torn_loose']:4d}")
            continue
        print(f"{r['front']:10s} front {r['rear']:14s} rear n={r['trips']:5d} torn {r['torn_loose']:4d} ({r['share']:.3f}) t50 {r['time_p50']:5.1f} early {r['early_share']:.2f} rear let go {r['rear_let_go_share']:.2f} force {r['force_over_share']:.2f} arm {r['arm_limit_share']:.2f} "
              f"not seen {r['reason_not_seen_share']:.2f} | last 1 s: tension {r['last1_tension']:+.1f} twist F {r['last1_front_twist_deg']:.0f} R {r['last1_rear_twist_deg']:.0f} turn F {r['last1_front_turn_abs']:.2f} R {r['last1_rear_turn_abs']:.2f} "
              f"base yaw rate F {r['last1_front_base_yaw_rate_abs']:.2f} R {r['last1_rear_base_yaw_rate_abs']:.2f} bar yaw {r['last1_bar_yaw_rate_abs']:.2f} rear-front {r['last1_rear_minus_front_along']:+.2f} | other trips: twist F {r.get('other_trips_front_twist_deg', float('nan')):.0f} R {r.get('other_trips_rear_twist_deg', float('nan')):.0f} "
              f">60deg F {r.get('other_trips_front_twist_over_60', float('nan')):.2f} R {r.get('other_trips_rear_twist_over_60', float('nan')):.2f} turn F {r.get('other_trips_front_turn_abs', float('nan')):.2f} R {r.get('other_trips_rear_turn_abs', float('nan')):.2f} tension {r.get('other_trips_tension', float('nan')):+.1f}")
