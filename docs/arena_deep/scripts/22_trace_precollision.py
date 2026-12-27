# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/22_trace_precollision.py [STAGE_DIR]
"""Trace item 2: what do both seats do in the 3 s before a collision, and what does the same pair do on the same scene with
the seats swapped?

Collisions taken: a robot's base hits an obstacle (named in end_event), the bar started along the way to the goal, and the robot
that hit is the one that started in front. Per recorded row of the last 3 s (windows -3..-2, -2..-1, -1..0 s), relative to the
obstacle that is hit:
  o    unit vector from the front base to the nearest point of that obstacle; gap = that distance (base centre to surface)
  v    direction of travel of the bar centre; n = the unit vector across v that points away from the obstacle
  u_i  the bar velocity seat i asks for (mean action since the row before, clipped to [-1, 1], world axes, fraction of the cap)
  asked speed |u_i|; forward u_i.v; away u_i.n (> 0: asks to move the bar away from the obstacle side);
  turn_away: its turn command, signed so that > 0 swings the front end away from the obstacle
  cos(u_rear, u_front): do the two seats ask for the same direction
  f_i.v, f_i.n: the horizontal force its wrist puts on the bar, along the travel and away from the obstacle (N).
  The two wrists' forces along the travel nearly cancel (the bar is light): rear > 0 and front < 0 means the rear robot pushes the
  bar and the front robot holds it back; rear < 0 and front > 0 means the front robot pulls and the rear one is dragged.
The swapped trip (same cell, same scene, other seat order) is measured against the same obstacle over the same seconds of the clock
(if it is still running then), and over the 3 s before its own front base is closest to that obstacle.
Also: for every trip, the clearance of each base at the first obstacle the bar passes abeam (minimum gap within 2 s of the pass).
Outputs: tables/tr_precol_trips.csv, tr_precol.csv, tr_precol_swap.csv, tr_pass_clearance.csv, and tr_precol_course.csv: the same
measures row by row (every 0.2 s) over the last 3 s, for the collision trips and for their swapped trips at the same clock time.
"""
from collections import defaultdict

import numpy as np
import tracelib as tl

WIN = ((-3.0, -2.0), (-2.0, -1.0), (-1.0, 0.0))
MEAS = ("gap", "bar_speed", "front_closing_speed", "front_asked_speed", "rear_asked_speed", "front_fwd", "rear_fwd", "front_away", "rear_away",
        "front_turn_away", "rear_turn_away", "cos_asked", "front_f_along", "rear_f_along", "front_f_away", "rear_f_away", "bar_yaw_rate_away")


def measures(trip, front, obstacle, rows):
    """Mean of each measure over the given rows (those where the bar moves), relative to the obstacle; None if no such row."""
    rows = np.asarray([k for k in rows if k >= 1], int)
    if not len(rows):
        return None
    rear = 1 - front
    c = trip["bar"][rows, :2].astype(float)
    v = trip["bar_vel"][rows, :2].astype(float)
    sp = np.hypot(v[:, 0], v[:, 1])
    ok = sp >= tl.MOVING
    if not ok.any():
        return None
    rows, c, v, sp = rows[ok], c[ok], v[ok], sp[ok]
    vh = v / sp[:, None]
    pf = trip["robot_pose"][rows, front, :2].astype(float)
    gap, near = tl.obstacle_gap(pf, obstacle)
    o = near - pf
    o /= np.maximum(np.hypot(o[:, 0], o[:, 1]), 1e-9)[:, None]
    n = np.stack([-vh[:, 1], vh[:, 0]], 1)
    n *= np.where((n * o).sum(1) > 0, -1.0, 1.0)[:, None]
    u = tl.asked_velocity(trip)[rows]
    turn = np.clip(trip["action_mean"][rows, :, 2].astype(float), -1, 1)
    lever = pf - c
    swing = np.sign((np.stack([-lever[:, 1], lever[:, 0]], 1) * n).sum(1))  # +1: a counter-clockwise turn moves the front end away
    f = trip["force"][rows, :, :2].astype(float)
    uf, ur = u[:, front], u[:, rear]
    nf, nr = np.hypot(uf[:, 0], uf[:, 1]), np.hypot(ur[:, 0], ur[:, 1])
    cosa = (uf * ur).sum(1) / np.maximum(nf * nr, 1e-9)
    vals = {
        "gap": gap, "bar_speed": sp, "front_closing_speed": (trip["robot_vel"][rows, front, :2].astype(float) * o).sum(1),
        "front_asked_speed": nf, "rear_asked_speed": nr, "front_fwd": (uf * vh).sum(1), "rear_fwd": (ur * vh).sum(1),
        "front_away": (uf * n).sum(1), "rear_away": (ur * n).sum(1), "front_turn_away": turn[:, front] * swing, "rear_turn_away": turn[:, rear] * swing,
        "cos_asked": cosa, "front_f_along": (f[:, front] * vh).sum(1), "rear_f_along": (f[:, rear] * vh).sum(1),
        "front_f_away": (f[:, front] * n).sum(1), "rear_f_away": (f[:, rear] * n).sum(1),
        "bar_yaw_rate_away": trip["bar_vel"][rows, 2].astype(float) * swing,
    }
    return {k: float(np.mean(x)) for k, x in vals.items()}


def rows_between(t, a, b):
    return np.flatnonzero((t > a + 1e-9) & (t <= b + 1e-9))


COURSE = ("gap", "front_closing_speed", "front_away", "rear_away", "front_turn_away", "rear_turn_away", "bar_yaw_rate_away", "front_f_along", "rear_f_along",
          "front_fwd", "rear_fwd", "cos_asked")
course = defaultdict(lambda: [np.zeros(len(COURSE)), 0])  # (task, front, rear, which, steps before the end) -> sums, count


def add_course(key, m):
    if m:
        c = course[key]
        c[0] += np.array([m[k] for k in COURSE])
        c[1] += 1


per_trip, clear = [], []
for meta, scenes, trips in tl.cells(want=lambda a, b: "C" not in (a, b)):
    by = {(tr["i"], tr["ends"][0], tr["ends"][1]): tr for tr in trips}
    for trip in trips:
        sc = scenes[trip["i"]]
        g0, g1 = tl.seat_groups(meta, trip)
        fs, _ = tl.start_front(trip, sc)
        t = trip["t"].astype(float)
        T = float(t[-1])
        # clearance at the first obstacle passed abeam (every trip that starts along the way)
        if fs >= 0:
            c = trip["bar"][:, :2].astype(float)
            v = trip["bar_vel"][:, :2].astype(float)
            mv = np.hypot(v[:, 0], v[:, 1]) >= tl.MOVING
            kp, jp = -1, -1
            for j, o in enumerate(sc["obstacles"]):
                s = ((np.asarray(o["center"], float) - c) * v).sum(1)
                gapc, _ = tl.obstacle_gap(c, o)
                ks = np.flatnonzero(mv[1:] & mv[:-1] & (s[:-1] > 0) & (s[1:] <= 0) & (gapc[1:] <= 1.5)) + 1
                if len(ks) and (kp < 0 or ks[0] < kp):
                    kp, jp = int(ks[0]), j
            if kp >= 0:
                w = rows_between(t, t[kp] - 2.0, t[kp] + 2.0)
                o = sc["obstacles"][jp]
                gf = tl.obstacle_gap(trip["robot_pose"][w, fs, :2], o)[0].min()
                gr = tl.obstacle_gap(trip["robot_pose"][w, 1 - fs, :2], o)[0].min()
                gb = tl.obstacle_gap(trip["bar"][w, :2], o)[0].min()
                clear.append({"task": trip["task"], "front": (g0, g1)[fs], "rear": (g0, g1)[1 - fs], "i": trip["i"], "outcome": trip["outcome"],
                              "front_gap": float(gf), "rear_gap": float(gr), "bar_centre_gap": float(gb)})
        hs, ho = tl.hit(trip)
        if trip["outcome"] != "collision" or fs < 0 or hs != fs or ho < 0:
            continue
        o = sc["obstacles"][ho]
        rec = {"task": trip["task"], "end0": trip["ends"][0], "end1": trip["ends"][1], "i": trip["i"], "front": (g0, g1)[fs], "rear": (g0, g1)[1 - fs],
               "time": T, "early": int(T < tl.EARLY)}
        for a, b in WIN:
            m = measures(trip, fs, o, rows_between(t, T + a, T + b))
            for k in MEAS:
                rec[f"{k}[{a:.0f},{b:.0f}]"] = m[k] if m else float("nan")
        # the swapped trip of the same pair on the same scene (not for a robot with its own copy)
        sw = by.get((trip["i"], trip["ends"][1], trip["ends"][0])) if trip["ends"][0] != trip["ends"][1] else None
        rec["swap_outcome"] = sw["outcome"] if sw else ""
        if sw:
            ts = sw["t"].astype(float)
            sfs = fs  # the front end is the same end of the bar; the other robot now holds it
            rec["swap_time"] = float(ts[-1])
            rec["swap_running_at_T"] = int(ts[-1] >= T - 1e-6)
            gs = tl.obstacle_gap(sw["robot_pose"][:, sfs, :2], o)[0]
            rec["swap_front_min_gap"] = float(gs.min())
            rec["swap_rear_min_gap"] = float(tl.obstacle_gap(sw["robot_pose"][:, 1 - fs, :2], o)[0].min())
            kT = int(np.argmin(np.abs(ts - T)))
            rec["swap_centre_apart_at_T-3"] = float(np.hypot(*(sw["bar"][int(np.argmin(np.abs(ts - (T - 3)))), :2] - trip["bar"][int(np.argmin(np.abs(t - (T - 3)))), :2])))
            rec["swap_centre_apart_at_T"] = float(np.hypot(*(sw["bar"][kT, :2] - trip["bar"][-1, :2]))) if rec["swap_running_at_T"] else float("nan")
            m = measures(sw, sfs, o, rows_between(ts, T - 3.0, T)) if rec["swap_running_at_T"] else None
            tc = float(ts[int(np.argmin(gs))])
            m2 = measures(sw, sfs, o, rows_between(ts, tc - 3.0, tc))
            for k in MEAS:
                rec[f"swap_clock_{k}"] = m[k] if m else float("nan")
                rec[f"swap_closest_{k}"] = m2[k] if m2 else float("nan")
            for a, b in WIN:
                mw = measures(sw, sfs, o, rows_between(ts, T + a, T + b)) if rec["swap_running_at_T"] else None
                for k in MEAS:
                    rec[f"swapw_{k}[{a:.0f},{b:.0f}]"] = mw[k] if mw else float("nan")
            mall = measures(trip, fs, o, rows_between(t, T - 3.0, T))
            for k in MEAS:
                rec[f"all3s_{k}"] = mall[k] if mall else float("nan")
        per_trip.append(rec)
        # row by row over the last 3 s; the swapped trip at the same clock time
        n = len(t)
        for step in range(0, 16):
            k = n - 1 - step
            if k < 1 or T - t[k] > 3.0 + 1e-6:
                break
            m = measures(trip, fs, o, [k])
            ms = None
            if sw:
                ks = int(np.argmin(np.abs(sw["t"].astype(float) - t[k])))
                if abs(float(sw["t"][ks]) - t[k]) < 0.11:
                    ms = measures(sw, fs, o, [ks])
            for task in (trip["task"], "all tasks"):
                add_course((task, rec["front"], rec["rear"], "collision trip", step), m)
                add_course((task, rec["front"], rec["rear"], "swapped trip, same clock time", step), ms)
tl.write_csv(tl.TAB / "tr_precol_course.csv", [dict({"task": k[0], "front_in_collision_trip": k[1], "rear_in_collision_trip": k[2], "which": k[3], "s_before_collision": -0.2 * k[4], "rows": v[1]},
                                                    **{name: float(x) for name, x in zip(COURSE, v[0] / max(v[1], 1), strict=True)}) for k, v in sorted(course.items())])
cols = list(dict.fromkeys(k for r in per_trip for k in r))
tl.write_csv(tl.TAB / "tr_precol_trips.csv", [{k: r.get(k, "") for k in cols} for r in per_trip], cols)


def mean(x):
    x = [v for v in x if isinstance(v, float) and not np.isnan(v)]
    return float(np.mean(x)) if x else float("nan")


def share_pos(x):
    x = [v for v in x if isinstance(v, float) and not np.isnan(v)]
    return float(np.mean([v > 0 for v in x])) if x else float("nan")


# summary by front and rear design
G = defaultdict(list)
for r in per_trip:
    for task in (r["task"], "all tasks"):
        G[(task, r["front"], r["rear"], "all")].append(r)
        G[(task, r["front"], r["rear"], "early" if r["early"] else "later")].append(r)
out = []
for (task, fr, re, grp), rr in sorted(G.items()):
    for a, b in WIN:
        w = f"[{a:.0f},{b:.0f}]"
        row = {"task": task, "front": fr, "rear": re, "group": grp, "window_s": f"{a:.0f}..{b:.0f}", "collisions": len(rr), "scenes": len({(r["task"], r["i"]) for r in rr}),
               "with_rows": sum(not np.isnan(r[f"gap{w}"]) for r in rr)}
        for k in MEAS:
            row[k] = mean([r[f"{k}{w}"] for r in rr])
        for k in ("front_away", "rear_away", "front_turn_away", "rear_turn_away", "rear_f_along", "front_f_along", "rear_f_away"):
            row[f"{k}_positive_share"] = share_pos([r[f"{k}{w}"] for r in rr])
        row["cos_asked_above_0.9_share"] = mean([float(r[f"cos_asked{w}"] > 0.9) for r in rr if not np.isnan(r[f"cos_asked{w}"])])
        out.append(row)
tl.write_csv(tl.TAB / "tr_precol.csv", out)

# the swapped trips
S = defaultdict(list)
for r in per_trip:
    if r["swap_outcome"]:
        for task in (r["task"], "all tasks"):
            S[(task, r["front"], r["rear"])].append(r)
sw_out = []
for (task, fr, re), rr in sorted(S.items()):
    run = [r for r in rr if r["swap_running_at_T"]]
    row = {"task": task, "collision_front": fr, "collision_rear": re, "collisions_with_a_swapped_trip": len(rr), "scenes": len({(r["task"], r["i"]) for r in rr}),
           "swapped_success": mean([float(r["swap_outcome"] == "success") for r in rr]), "swapped_collision": mean([float(r["swap_outcome"] == "collision") for r in rr]),
           "swapped_running_at_T": len(run), "centre_apart_at_T-3_p50": float(np.median([r["swap_centre_apart_at_T-3"] for r in rr])),
           "centre_apart_at_T_p50": float(np.median([r["swap_centre_apart_at_T"] for r in run])) if run else float("nan"),
           "swapped_front_min_gap_p50": float(np.median([r["swap_front_min_gap"] for r in rr])),
           "swapped_front_min_gap_under_0.5_share": mean([float(r["swap_front_min_gap"] < 0.5) for r in rr]),
           "swapped_rear_min_gap_p50": float(np.median([r["swap_rear_min_gap"] for r in rr]))}
    for k in MEAS:
        row[f"collision_{k}"] = mean([r[f"all3s_{k}"] for r in run])
        row[f"swap_clock_{k}"] = mean([r[f"swap_clock_{k}"] for r in run])
        row[f"swap_closest_{k}"] = mean([r[f"swap_closest_{k}"] for r in rr])
    for a, b in WIN:
        w = f"[{a:.0f},{b:.0f}]"
        for k in ("gap", "front_away", "rear_away", "front_turn_away", "rear_turn_away", "front_fwd", "rear_fwd", "front_f_along", "rear_f_along", "bar_yaw_rate_away",
                  "front_closing_speed"):
            row[f"collision_{k}{w}"] = mean([r[f"{k}{w}"] for r in run])
            row[f"swapped_{k}{w}"] = mean([r[f"swapw_{k}{w}"] for r in run])
    row["swapped_front_away_larger_share[-2,-1]"] = mean([float(r["swapw_front_away[-2,-1]"] > r["front_away[-2,-1]"]) for r in run
                                                         if not np.isnan(r["swapw_front_away[-2,-1]"]) and not np.isnan(r["front_away[-2,-1]"])])
    sw_out.append(row)
tl.write_csv(tl.TAB / "tr_precol_swap.csv", sw_out)

# clearance at the first obstacle passed
C = defaultdict(list)
for r in clear:
    for task in (r["task"], "all tasks"):
        C[(task, r["front"], r["rear"])].append(r)
        C[(task, r["front"], "any")].append(r)
cl_out = []
for (task, fr, re), rr in sorted(C.items()):
    gf = np.array([r["front_gap"] for r in rr])
    gr = np.array([r["rear_gap"] for r in rr])
    cl_out.append({"task": task, "front": fr, "rear": re, "passes": len(rr), "front_gap_p10": float(np.percentile(gf, 10)), "front_gap_p25": float(np.percentile(gf, 25)),
                   "front_gap_p50": float(np.median(gf)), "front_gap_under_0.45_share": float((gf < 0.45).mean()), "rear_gap_p10": float(np.percentile(gr, 10)),
                   "rear_gap_p50": float(np.median(gr)), "rear_gap_under_0.45_share": float((gr < 0.45).mean()),
                   "bar_centre_gap_p50": float(np.median([r["bar_centre_gap"] for r in rr]))})
tl.write_csv(tl.TAB / "tr_pass_clearance.csv", cl_out)

print("collisions taken:", len(per_trip))
for r in out:
    if r["task"] == "all tasks" and r["group"] == "all":
        print(f"{r['front']} front, {r['rear']} rear {r['window_s']:7s} n={r['collisions']:4d} gap={r['gap']:.2f} v={r['bar_speed']:.2f} asked F {r['front_asked_speed']:.2f} R {r['rear_asked_speed']:.2f} "
              f"fwd F {r['front_fwd']:.2f} R {r['rear_fwd']:.2f} away F {r['front_away']:+.2f} R {r['rear_away']:+.2f} turn F {r['front_turn_away']:+.2f} R {r['rear_turn_away']:+.2f} "
              f"cos {r['cos_asked']:.2f} f_along F {r['front_f_along']:+.2f} R {r['rear_f_along']:+.2f} f_away R {r['rear_f_away']:+.2f} R-away>0 {r['rear_away_positive_share']:.2f}")
for r in sw_out:
    if r["task"] == "all tasks":
        print(f"SWAP coll {r['collision_front']} front/{r['collision_rear']} rear n={r['collisions_with_a_swapped_trip']} swapped success {r['swapped_success']:.2f} collision {r['swapped_collision']:.2f} "
              f"apart T-3 {r['centre_apart_at_T-3_p50']:.2f} T {r['centre_apart_at_T_p50']:.2f} front min gap p50 {r['swapped_front_min_gap_p50']:.2f} | away F: coll {r['collision_front_away']:+.2f} "
              f"swap-clock {r['swap_clock_front_away']:+.2f} swap-closest {r['swap_closest_front_away']:+.2f} | gap coll {r['collision_gap']:.2f} swap-clock {r['swap_clock_gap']:.2f}")
        for a, b in WIN:
            w = f"[{a:.0f},{b:.0f}]"
            print(f"     {w} gap c {r['collision_gap' + w]:.2f} s {r['swapped_gap' + w]:.2f} | F away c {r['collision_front_away' + w]:+.2f} s {r['swapped_front_away' + w]:+.2f} | R away c {r['collision_rear_away' + w]:+.2f} "
                  f"s {r['swapped_rear_away' + w]:+.2f} | F turn c {r['collision_front_turn_away' + w]:+.2f} s {r['swapped_front_turn_away' + w]:+.2f} | R turn c {r['collision_rear_turn_away' + w]:+.2f} "
                  f"s {r['swapped_rear_turn_away' + w]:+.2f} | yaw c {r['collision_bar_yaw_rate_away' + w]:+.2f} s {r['swapped_bar_yaw_rate_away' + w]:+.2f} | R f_along c {r['collision_rear_f_along' + w]:+.2f} "
                  f"s {r['swapped_rear_f_along' + w]:+.2f} | closing c {r['collision_front_closing_speed' + w]:.2f} s {r['swapped_front_closing_speed' + w]:.2f}")
for r in cl_out:
    if r["task"] == "all tasks" and r["rear"] == "any":
        print(f"CLEAR front {r['front']} n={r['passes']} front gap p10 {r['front_gap_p10']:.2f} p50 {r['front_gap_p50']:.2f} <0.45: {r['front_gap_under_0.45_share']:.3f} rear p10 {r['rear_gap_p10']:.2f} p50 {r['rear_gap_p50']:.2f}")
