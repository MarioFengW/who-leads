# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/25_trace_goal.py [STAGE_DIR ...]
"""Trace item 5: the goal phase. Who still asks to move once the bar has arrived, do the two ask against each other, who stops?

Goal phase of a trip = its rows from the first row with the bar centre within 1 m of the goal to the end; taken for trips that end
in success or in a time-out and whose goal phase lasts at least 2 s. One record per seat held by a design A to D ("seat-trip"),
from that robot's side ("own") and its partner's ("partner"; a design letter, or the id of a script, practice or validation robot;
a robot with its own copy is left out). For B the keep run is kept too (keep_s1..4), for the look at B with D.
The four validation robots (GB_s50, s53, s55, s57) and the two practice robots (GB_g31, GP_all_s65) are also given together, as
the partners "validation robots" and "practice robots".
Per row of the goal phase, with u = the bar velocity a seat asks for (fraction of the 0.5 m/s cap, from the mean action since the
row before) and g = the unit vector from the bar centre to the goal:
  asked speed |u|; "asks to stop" when |u| < 0.1 (0.05 m/s, the speed the success rule needs);
  toward = u.g (only rows farther than 0.05 m from the goal); |turn| command;
  both ask to move and cos(u_own, u_partner) < -0.5: "opposed"; > 0.5: "same way";
  bar speed, bar at rest (<= 0.05 m/s), inside the 0.25 m circle, |bar yaw rate|.
The two asks together: net = |u_0 + u_1| / 2 (what is left for the bar centre when both bases comply); the half difference
(u_1 - u_0) / 2 has a part along the bar (stretch > 0: the two ask away from each other; squeeze < 0) and a part across the bar
(the two ask the ends to opposite sides, which turns the bar about its centre). across_goal = |u x g|: asks to move around the goal.
Steady asks: the robots of Lucas (B, D) give actions that jump between the two ends of the range from one decision to the next, so the
speed asked in one row says little; what moves the bar is the mean over a longer time. The goal phase is therefore also cut into
blocks of 2 s (10 rows; a last block shorter than 1 s is dropped) and per block: steady_own = |mean u_own|, steady_partner,
steady_net = |mean (u_0 + u_1) / 2|, bar_drift = the distance the bar centre moves over the block / its length (as a fraction of the cap),
steady_cos = the cosine between the two block means when both are above 0.05, and the same split along and across the bar.
Means are taken over the whole goal phase and, for time-outs, over the last 10 s as well.
By distance: every row of the goal phase is put in a ring by its distance to the goal (edges 0.25, 0.35, 0.5, 0.75, 1 m) and per ring
the mean of: own toward, partner toward (these are means over many rows, so the jumping actions average out), the bar's speed toward
the goal (fraction of the cap), bar at rest. Per seat-trip also: the smallest distance reached, and the distance at which the bar first
stands still (<= 0.05 m/s on 5 rows in a row = 1 s) after arriving. The rings are given twice: over the whole goal phase, and over
the first approach only (the rows before the bar first stands still), so that a bar parked for 20 s does not fill a ring with rows at rest.
Outputs: tables/tr_goal_seats.csv, tr_goal.csv (by task, robot, partner, outcome; "arrived" = success and time-out together),
tr_goal_course.csv (by second before the end), tr_goal_rings.csv (by distance ring).
"""
from collections import defaultdict

import numpy as np
import tracelib as tl

STOP = 0.1
PG = {"GB_s50": "validation robots", "GB_s53": "validation robots", "GB_s55": "validation robots", "GB_s57": "validation robots", "GB_g31": "practice robots",
      "GP_all_s65": "practice robots"}
plabs = lambda partner: (partner, PG[partner]) if partner in PG else (partner,)
COLS = ("own_asked_speed", "partner_asked_speed", "own_stop_share", "partner_stop_share", "both_stop_share", "only_own_asks_share", "only_partner_asks_share",
        "both_ask_share", "opposed_share", "same_way_share", "own_toward", "partner_toward", "own_turn_abs", "partner_turn_abs", "bar_speed", "bar_at_rest_share",
        "inside_share", "goal_dist", "bar_yaw_rate_abs", "own_force", "partner_force", "net_asked_speed", "stretch_ask", "stretch_ask_abs", "rotate_ask_abs",
        "own_across_goal_abs", "partner_across_goal_abs", "steady_own", "steady_partner", "steady_net", "bar_drift", "steady_opposed_share",
        "steady_same_way_share", "steady_stretch_abs", "steady_rotate_abs", "steady_own_under_0.1_share", "steady_partner_under_0.1_share", "wrench_own", "wrench_partner")
CC = ("own_asked_speed", "partner_asked_speed", "bar_speed", "goal_dist", "own_toward", "partner_toward", "opposed", "own_turn_abs", "partner_turn_abs")


def phase(trip, seat, rows):
    u = tl.asked_velocity(trip)[rows]
    uo, up = u[:, seat], u[:, 1 - seat]
    so, sp = np.hypot(uo[:, 0], uo[:, 1]), np.hypot(up[:, 0], up[:, 1])
    cos = (uo * up).sum(1) / np.maximum(so * sp, 1e-9)
    ao, ap = so >= STOP, sp >= STOP
    return u, uo, up, so, sp, cos, ao, ap


def measures(trip, sc, seat, rows):
    u, uo, up, so, sp, cos, ao, ap = phase(trip, seat, rows)
    c = trip["bar"][rows, :2].astype(float)
    g = np.asarray(sc["goal"], float) - c
    gd = np.hypot(g[:, 0], g[:, 1])
    far = gd > 0.05
    gh = g / np.maximum(gd, 1e-9)[:, None]
    v = trip["bar_vel"][rows].astype(float)
    bs = np.hypot(v[:, 0], v[:, 1])
    turn = np.abs(np.clip(trip["action_mean"][rows, :, 2].astype(float), -1, 1))
    f = trip["force"][rows, :, :2].astype(float)
    fm = np.hypot(f[..., 0], f[..., 1])
    both = ao & ap
    ax = (trip["robot_pose"][rows, 1, :2] - trip["robot_pose"][rows, 0, :2]).astype(float)
    ax /= np.hypot(ax[:, 0], ax[:, 1])[:, None]
    d = (u[:, 1] - u[:, 0]) / 2
    net = (u[:, 0] + u[:, 1]) / 2
    st = (d * ax).sum(1)
    cross = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    mfar = lambda x: float(x[far].mean()) if far.any() else float("nan")
    B = [np.arange(a, min(a + 10, len(rows))) for a in range(0, len(rows), 10)]
    B = [b for b in B if len(b) >= 5]
    blk = defaultdict(list)
    for b in B:
        mo, mp, mn, md = uo[b].mean(0), up[b].mean(0), net[b].mean(0), d[b].mean(0)
        a = ax[b].mean(0)
        a /= max(np.hypot(*a), 1e-9)
        no, npn = np.hypot(*mo), np.hypot(*mp)
        blk["steady_own"].append(no)
        blk["steady_partner"].append(npn)
        blk["steady_net"].append(np.hypot(*mn))
        dt = float(trip["t"][rows[b[-1]]] - trip["t"][rows[b[0]] - 1])
        blk["bar_drift"].append(np.hypot(*(c[b[-1]] - trip["bar"][rows[b[0]] - 1, :2])) / dt / 0.5)
        cs = float(mo @ mp / max(no * npn, 1e-9))
        blk["steady_opposed_share"].append(float(no > 0.05 and npn > 0.05 and cs < -0.5))
        blk["steady_same_way_share"].append(float(no > 0.05 and npn > 0.05 and cs > 0.5))
        blk["steady_stretch_abs"].append(abs(float(md @ a)))
        blk["steady_rotate_abs"].append(abs(float(a[0] * md[1] - a[1] * md[0])))
        blk["steady_own_under_0.1_share"].append(float(no < STOP))
        blk["steady_partner_under_0.1_share"].append(float(npn < STOP))
    steady = {k: (float(np.mean(v)) if v else float("nan")) for k, v in blk.items()} if B else {}
    wn = trip["wrench_norm"][rows, :, 0].astype(float)
    return steady | {"wrench_own": float(wn[:, seat].mean()), "wrench_partner": float(wn[:, 1 - seat].mean())} | {"own_asked_speed": float(so.mean()), "partner_asked_speed": float(sp.mean()), "own_stop_share": float((~ao).mean()), "partner_stop_share": float((~ap).mean()),
            "both_stop_share": float((~ao & ~ap).mean()), "only_own_asks_share": float((ao & ~ap).mean()), "only_partner_asks_share": float((~ao & ap).mean()),
            "both_ask_share": float(both.mean()), "opposed_share": float((both & (cos < -0.5)).mean()), "same_way_share": float((both & (cos > 0.5)).mean()),
            "own_toward": mfar((uo * gh).sum(1)), "partner_toward": mfar((up * gh).sum(1)), "own_turn_abs": float(turn[:, seat].mean()),
            "partner_turn_abs": float(turn[:, 1 - seat].mean()), "bar_speed": float(bs.mean()), "bar_at_rest_share": float((bs <= 0.05).mean()),
            "inside_share": float((gd <= 0.25).mean()), "goal_dist": float(gd.mean()), "bar_yaw_rate_abs": float(np.abs(v[:, 2]).mean()),
            "own_force": float(fm[:, seat].mean()), "partner_force": float(fm[:, 1 - seat].mean()),
            "net_asked_speed": float(np.hypot(net[:, 0], net[:, 1]).mean()), "stretch_ask": float(st.mean()), "stretch_ask_abs": float(np.abs(st).mean()),
            "rotate_ask_abs": float(np.abs(cross(ax, d)).mean()), "own_across_goal_abs": mfar(np.abs(cross(uo, gh))), "partner_across_goal_abs": mfar(np.abs(cross(up, gh)))}


STAGES = tl.all_stages()
print("stages:", [str(x) for x in STAGES])
seats = []
course = defaultdict(lambda: [[np.zeros(len(CC)), 0] for _ in range(15)])
EDGES = (0.25, 0.35, 0.5, 0.75, 1.0)
RINGS = ("inside 0.25 m", "0.25 to 0.35 m", "0.35 to 0.5 m", "0.5 to 0.75 m", "0.75 to 1 m", "beyond 1 m")
rings = defaultdict(lambda: np.zeros((len(RINGS), 5)))
rings_first = defaultdict(lambda: np.zeros((len(RINGS), 5)))
for meta, scenes, trips in tl.cells(STAGES):
    for trip in trips:
        if trip["outcome"] not in ("success", "timeout") or trip["ends"][0] == trip["ends"][1]:
            continue
        gd = trip["goal_dist"].astype(float)
        inside = np.flatnonzero(gd <= 1.0)
        if not len(inside):
            continue
        t = trip["t"].astype(float)
        T = float(t[-1])
        k0 = max(int(inside[0]), 1)
        if T - t[k0] < 2.0:
            continue
        sc = scenes[trip["i"]]
        g = tl.seat_groups(meta, trip)
        rows = np.arange(k0, len(t))
        last = rows[t[rows] > T - 10.0]
        for seat in (0, 1):
            if g[seat] not in "ABCD":
                continue
            partner = g[1 - seat] if g[1 - seat] in "ABCD" else trip["ends"][1 - seat]
            rec = {"task": trip["task"], "robot": g[seat], "robot_run": trip["ends"][seat], "partner": partner, "partner_run": trip["ends"][1 - seat], "i": trip["i"], "seat": seat,
                   "outcome": trip["outcome"], "time": T, "arrival_time": float(t[k0]), "goal_phase_s": T - float(t[k0])}
            bs_ = np.hypot(trip["bar_vel"][rows, 0], trip["bar_vel"][rows, 1]) <= 0.05
            run5 = np.flatnonzero(np.convolve(bs_.astype(int), np.ones(5, int), "valid") == 5)
            nfirst = int(run5[0]) if len(run5) else len(rows)
            rec["min_goal_dist"] = float(gd[rows].min())
            rec["first_rest_dist"] = float(gd[rows[run5[0]]]) if len(run5) else float("nan")
            rec["first_rest_after_s"] = float(t[rows[run5[0]]] - t[k0]) if len(run5) else float("nan")
            rec.update(measures(trip, sc, seat, rows))
            rec.update({f"last10_{k}": v for k, v in measures(trip, sc, seat, last).items()})
            seats.append(rec)
            # course by second before the end (goal-phase rows only)
            u, uo, up, so, sp, cos, ao, ap = phase(trip, seat, rows)
            c = trip["bar"][rows, :2].astype(float)
            gg = np.asarray(sc["goal"], float) - c
            gdr = np.hypot(gg[:, 0], gg[:, 1])
            gh = gg / np.maximum(gdr, 1e-9)[:, None]
            v = trip["bar_vel"][rows, :2].astype(float)
            turn = np.abs(np.clip(trip["action_mean"][rows, :, 2].astype(float), -1, 1))
            vals = np.stack([so, sp, np.hypot(v[:, 0], v[:, 1]), gdr, (uo * gh).sum(1), (up * gh).sum(1), (ao & ap & (cos < -0.5)).astype(float), turn[:, seat], turn[:, 1 - seat]], 1)
            ring = np.searchsorted(EDGES, gdr, side="left")
            rv = np.stack([np.ones(len(rows)), vals[:, 4], vals[:, 5], (v * gh).sum(1) / 0.5, (vals[:, 2] <= 0.05).astype(float)], 1)
            for run in ((g[seat], trip["ends"][seat]) if g[seat] == "B" else (g[seat],)):
                for task in (trip["task"], "all tasks"):
                    for oc in (trip["outcome"], "arrived"):
                        for pl in plabs(partner):
                            np.add.at(rings[(task, run, pl, oc)], ring, rv)
                            np.add.at(rings_first[(task, run, pl, oc)], ring[:nfirst], rv[:nfirst])
            sec = ((T - t[rows]) // 1.0).astype(int)
            for run in ((g[seat], trip["ends"][seat]) if g[seat] == "B" else (g[seat],)):
                for task in (trip["task"], "all tasks"):
                    for pl in plabs(partner):
                        cs = course[(task, run, pl, trip["outcome"])]
                        for b in range(15):
                            mk = sec == b
                            if mk.any():
                                cs[b][0] += vals[mk].mean(0)
                                cs[b][1] += 1
cols = list(dict.fromkeys(k for r in seats for k in r))
tl.write_csv(tl.TAB / "tr_goal_seats.csv", [{k: r.get(k, "") for k in cols} for r in seats], cols)

G = defaultdict(list)
for r in seats:
    for task in (r["task"], "all tasks"):
        for robot in ((r["robot"], r["robot_run"]) if r["robot"] == "B" else (r["robot"],)):
            for pl in plabs(r["partner"]):
                G[(task, robot, pl, r["outcome"])].append(r)
                G[(task, robot, pl, "arrived")].append(r)
out = []
for (task, robot, partner, oc), rr in sorted(G.items()):
    row = {"task": task, "robot": robot, "partner": partner, "outcome": oc, "seat_trips": len(rr), "scenes": len({(r["task"], r["i"]) for r in rr}),
           "goal_phase_s_p50": float(np.median([r["goal_phase_s"] for r in rr])), "success_share": float(np.mean([r["outcome"] == "success" for r in rr])),
           "min_goal_dist_p50": float(np.median([r["min_goal_dist"] for r in rr])), "reached_0.25_share": float(np.mean([r["min_goal_dist"] <= 0.25 for r in rr])),
           "came_to_rest_share": float(np.mean([not np.isnan(r["first_rest_dist"]) for r in rr])),
           "first_rest_dist_p50": float(np.nanmedian([r["first_rest_dist"] for r in rr])) if any(not np.isnan(r["first_rest_dist"]) for r in rr) else float("nan"),
           "first_rest_inside_0.25_share": float(np.mean([r["first_rest_dist"] <= 0.25 for r in rr])),
           "first_rest_after_s_p50": float(np.nanmedian([r["first_rest_after_s"] for r in rr])) if any(not np.isnan(r["first_rest_dist"]) for r in rr) else float("nan")}
    for k in COLS:
        row[k] = float(np.nanmean([r.get(k, np.nan) for r in rr]))
    for k in COLS:
        row[f"last10_{k}"] = float(np.nanmean([r.get(f"last10_{k}", np.nan) for r in rr]))
    row["own_asks_more_share"] = float(np.mean([r["last10_own_asked_speed"] > r["last10_partner_asked_speed"] for r in rr]))
    out.append(row)
cols = list(dict.fromkeys(k for r in out for k in r))
tl.write_csv(tl.TAB / "tr_goal.csv", out, cols)
tl.write_csv(tl.TAB / "tr_goal_course.csv", [dict({"task": k[0], "robot": k[1], "partner": k[2], "outcome": k[3], "s_before_end": -(b + 0.5), "seat_trips": cs[b][1]},
                                                  **{n: float(x) for n, x in zip(CC, cs[b][0] / max(cs[b][1], 1), strict=True)})
                                             for k, cs in sorted(course.items()) for b in range(15) if cs[b][1]])

tl.write_csv(tl.TAB / "tr_goal_rings.csv", [{"task": k[0], "robot": k[1], "partner": k[2], "outcome": k[3], "rows_of": name, "ring": RINGS[j], "rows": int(a[j, 0]), "own_toward": float(a[j, 1] / a[j, 0]),
                                             "partner_toward": float(a[j, 2] / a[j, 0]), "bar_speed_toward_goal": float(a[j, 3] / a[j, 0]), "bar_at_rest_share": float(a[j, 4] / a[j, 0])}
                                            for name, R_ in (("whole goal phase", rings), ("first approach", rings_first)) for k, a in sorted(R_.items()) for j in range(len(RINGS)) if a[j, 0] > 0])
print("seat-trips:", len(seats))
show = [("A", "A"), ("A", "B"), ("B", "A"), ("B", "B"), ("B", "D"), ("D", "D"), ("A", "C"), ("C", "C"), ("A", "L_easy"), ("C", "L_easy"), ("B", "L_easy"), ("D", "L_easy"), ("A", "R_follows"),
        ("B", "R_follows"), ("A", "R_passive"), ("B", "R_passive"), ("keep_s4", "D"), ("keep_s1", "D")]
ks = ["steady_own", "steady_partner", "steady_net", "bar_drift", "bar_speed", "steady_opposed_share", "steady_same_way_share", "steady_stretch_abs", "steady_rotate_abs", "bar_yaw_rate_abs",
      "own_toward", "partner_toward", "goal_dist", "inside_share", "bar_at_rest_share", "steady_own_under_0.1_share", "steady_partner_under_0.1_share", "wrench_own", "own_force"]
print(" " * 30 + " ".join(k.replace("steady_", "s_")[:9].rjust(9) for k in ks))
for a, b in show:
    for r in out:
        if r["task"] == "all tasks" and r["robot"] == a and r["partner"] == b:
            print(f"{a:8s}{b:10s}{r['outcome'][:4]} {r['seat_trips']:6d} " + " ".join(f"{r['last10_' + k]:9.2f}" for k in ks))

print()
for a, b in [("B", "validation robots"), ("D", "validation robots"), ("B", "practice robots"), ("D", "practice robots"), ("keep_s1", "validation robots"), ("keep_s2", "validation robots"),
             ("keep_s4", "validation robots"), ("B", "GB_s50"), ("D", "GB_s50"), ("B", "GB_s57"), ("D", "GB_s57"), ("B", "GB_s55"), ("D", "GB_s55"), ("B", "GB_g31"), ("D", "GB_g31"), ("keep_s1", "D"), ("keep_s4", "D"), ("keep_s2", "D"), ("D", "B"),
             ("A", "L_easy"), ("C", "L_easy"), ("A", "B"), ("B", "A"), ("A", "A"), ("A", "R_passive"), ("B", "R_passive"), ("D", "R_passive")]:
    r = next(r for r in out if r["task"] == "all tasks" and r["robot"] == a and r["partner"] == b and r["outcome"] == "arrived")
    k = rings_first[("all tasks", a, b, "arrived")]
    print(f"{a:8s}{b:10s} n={r['seat_trips']:5d} succ {r['success_share']:.2f} min dist p50 {r['min_goal_dist_p50']:.2f} reached .25 {r['reached_0.25_share']:.2f} first rest at {r['first_rest_dist_p50']:.2f} inside {r['first_rest_inside_0.25_share']:.2f} | toward own/partner/bar by ring: "
          + "  ".join(f"{k[j, 1] / max(k[j, 0], 1):+.2f}/{k[j, 2] / max(k[j, 0], 1):+.2f}/{k[j, 3] / max(k[j, 0], 1):+.2f}" for j in range(5)))
