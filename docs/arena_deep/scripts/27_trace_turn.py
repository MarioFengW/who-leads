# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/27_trace_turn.py [STAGE_DIR]
"""Trace item 7: who changes direction first, and whose ask shows in the bar's motion?

Trips of two designs among A, B, D (C left out; own copies left out) whose bar starts along the way to the goal. Rows on the way:
t >= 0.4 s and the bar centre farther than 1 m from the goal. g = unit vector from the bar centre to the goal.
Sideways ask of a seat: s_i = g x u_i (> 0: asks to go to the left of the straight line to the goal; fraction of the cap);
the bar's sideways motion: s_bar = g x v / 0.5.
1. Lead and lag. Per trip with at least 25 such rows, the correlation between s_front at one row and s_rear k rows later
   (k = -5..5, 0.2 s each), both with the trip's mean taken off. More correlation at k > 0 than at k < 0 means the rear robot's
   sideways ask follows the front robot's; the other way round means the front follows the rear. Mean over trips.
   The two robots see the same obstacles, so a correlation at k = 0 does not show that one follows the other; only the difference
   between the two sides does. For B and D the single rows are noisy (their actions jump), which lowers every correlation alike.
2. Whose ask the bar follows. Over blocks of 1 s (5 rows) the block mean of s_bar is regressed on the block means of s_front and
   s_rear (least squares with a constant, all blocks of a class together). Two bases that both do what their robot asks would give
   about 0.5 and 0.5.
3. The side taken at the first obstacle. For trips that pass a first obstacle abeam (same rule as 22_trace_precollision.py):
   side = on which side of the obstacle the bar centre passes (left or right of the obstacle seen along the travel). Early ask of a
   seat = its mean sideways ask, measured across the line from the start to that obstacle, from 0.4 s until 1 s before the pass
   (at most the first 3 s). Counted: how often the side taken is the side of the front robot's early ask, of the rear robot's, and
   whose side is taken when the two early asks point to opposite sides (both larger than 0.1).
Outputs: tables/tr_turn_xcorr.csv, tr_turn_follow.csv, tr_turn_side.csv, tr_turn_trips.csv.
"""
from collections import defaultdict

import numpy as np
import tracelib as tl

LAGS = range(-5, 6)
xc = defaultdict(lambda: [np.zeros(len(LAGS)), 0])
ne = defaultdict(lambda: [np.zeros((3, 3)), np.zeros(3), 0, 0.0])
side_rows, per = [], []
cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
for meta, scenes, trips in tl.cells(want=lambda a, b: a in "ABD" and b in "ABD"):
    for trip in trips:
        if trip["ends"][0] == trip["ends"][1]:
            continue
        sc = scenes[trip["i"]]
        fs, _ = tl.start_front(trip, sc)
        if fs < 0:
            continue
        g = tl.seat_groups(meta, trip)
        fr, re = g[fs], g[1 - fs]
        t = trip["t"].astype(float)
        c = trip["bar"][:, :2].astype(float)
        goal = np.asarray(sc["goal"], float)
        gv = goal - c
        gd = np.hypot(gv[:, 0], gv[:, 1])
        gh = gv / np.maximum(gd, 1e-9)[:, None]
        u = tl.asked_velocity(trip)
        v = trip["bar_vel"][:, :2].astype(float)
        sf, sr, sb = cross(gh, u[:, fs]), cross(gh, u[:, 1 - fs]), cross(gh, v) / 0.5
        ok = (t >= 0.4 - 1e-9) & (gd > 1.0)
        ok[0] = False
        rows = np.flatnonzero(ok)
        keys = [(task, fr, re) for task in (trip["task"], "all tasks")]
        rec = {"task": trip["task"], "i": trip["i"], "front": fr, "rear": re, "end0": trip["ends"][0], "end1": trip["ends"][1], "outcome": trip["outcome"], "rows": len(rows)}
        # 1. lead and lag (rows must be consecutive: take the first run of rows on the way)
        if len(rows) >= 25:
            stop = np.flatnonzero(np.diff(rows) > 1)
            run = rows[: stop[0] + 1] if len(stop) else rows
            if len(run) >= 25:
                x, y = sf[run] - sf[run].mean(), sr[run] - sr[run].mean()
                den = np.sqrt((x * x).mean() * (y * y).mean())
                if den > 1e-9:
                    cc = np.array([np.mean(x[max(0, -k): len(x) - max(0, k)] * y[max(0, k): len(y) - max(0, -k)]) / den for k in LAGS])
                    for key in keys:
                        xc[key][0] += cc
                        xc[key][1] += 1
                    rec["rear_follows_minus_front_follows"] = float(cc[6:].mean() - cc[:5].mean())
                    rec["corr_lag0"] = float(cc[5])
        # 2. whose ask the bar follows (blocks of 5 consecutive rows on the way)
        for a in range(0, len(rows) - 4, 5):
            b = rows[a: a + 5]
            if b[-1] - b[0] != 4:
                continue
            X = np.array([1.0, sf[b].mean(), sr[b].mean()])
            yb = sb[b].mean()
            for key in keys:
                e = ne[key]
                e[0] += np.outer(X, X)
                e[1] += X * yb
                e[2] += 1
                e[3] += yb * yb
        # 3. the side taken at the first obstacle
        mv = np.hypot(v[:, 0], v[:, 1]) >= tl.MOVING
        kp, jp = -1, -1
        for j, o in enumerate(sc["obstacles"]):
            s_ = ((np.asarray(o["center"], float) - c) * v).sum(1)
            gapc, _ = tl.obstacle_gap(c, o)
            ks = np.flatnonzero(mv[1:] & mv[:-1] & (s_[:-1] > 0) & (s_[1:] <= 0) & (gapc[1:] <= 1.5)) + 1
            if len(ks) and (kp < 0 or ks[0] < kp):
                kp, jp = int(ks[0]), j
        if kp >= 0:
            oc = np.asarray(sc["obstacles"][jp]["center"], float)
            line = oc - c[0]
            line /= max(np.hypot(*line), 1e-9)
            side = float(np.sign(cross(line, c[kp] - oc)))  # +1: the bar centre passes to the left of the obstacle
            er = np.flatnonzero((t >= 0.4 - 1e-9) & (t <= min(3.0, t[kp] - 1.0) + 1e-9))
            er = er[er >= 1]
            if len(er) >= 3 and side != 0:
                ef, eb = float(cross(line, u[er, fs]).mean()), float(cross(line, u[er, 1 - fs]).mean())
                rec |= {"pass_time": float(t[kp]), "side": side, "early_front": ef, "early_rear": eb}
                side_rows.append(rec)
        per.append(rec)
cols = list(dict.fromkeys(k for r in per for k in r))
tl.write_csv(tl.TAB / "tr_turn_trips.csv", [{k: r.get(k, "") for k in cols} for r in per], cols)

out = []
for (task, fr, re), (a, n) in sorted(xc.items()):
    cc = a / n
    row = {"task": task, "front": fr, "rear": re, "trips": n}
    row |= {f"lag_{0.2 * k:+.1f}s": float(x) for k, x in zip(LAGS, cc, strict=True)}
    row |= {"rear_follows_front": float(cc[6:].mean()), "front_follows_rear": float(cc[:5].mean()), "difference": float(cc[6:].mean() - cc[:5].mean()),
            "lag_of_the_peak_s": 0.2 * list(LAGS)[int(np.argmax(cc))]}
    tt = [r for r in per if (task in (r["task"], "all tasks")) and r["front"] == fr and r["rear"] == re and "rear_follows_minus_front_follows" in r]
    row["trips_with_rear_following_more_share"] = float(np.mean([r["rear_follows_minus_front_follows"] > 0 for r in tt]))
    out.append(row)
tl.write_csv(tl.TAB / "tr_turn_xcorr.csv", out)

fo = []
for (task, fr, re), (A, b, n, yy) in sorted(ne.items()):
    w = np.linalg.solve(A, b)
    sse = yy - 2 * w @ b + w @ A @ w
    sst = yy - b[0] ** 2 / n
    fo.append({"task": task, "front": fr, "rear": re, "blocks": n, "weight_front_ask": float(w[1]), "weight_rear_ask": float(w[2]), "constant": float(w[0]), "r2": float(1 - sse / sst)})
tl.write_csv(tl.TAB / "tr_turn_follow.csv", fo)

S = defaultdict(list)
for r in side_rows:
    for task in (r["task"], "all tasks"):
        S[(task, r["front"], r["rear"])].append(r)
so = []
for (task, fr, re), rr in sorted(S.items()):
    ef, eb, sd = (np.array([r[k] for r in rr]) for k in ("early_front", "early_rear", "side"))
    opp = (np.abs(ef) > 0.1) & (np.abs(eb) > 0.1) & (np.sign(ef) != np.sign(eb))
    same = (np.abs(ef) > 0.1) & (np.abs(eb) > 0.1) & (np.sign(ef) == np.sign(eb))
    so.append({"task": task, "front": fr, "rear": re, "trips_with_a_pass": len(rr), "side_is_front_early_ask_share": float((np.sign(ef) == sd).mean()),
               "side_is_rear_early_ask_share": float((np.sign(eb) == sd).mean()), "early_front_abs_mean": float(np.abs(ef).mean()), "early_rear_abs_mean": float(np.abs(eb).mean()),
               "both_ask_same_side": int(same.sum()), "side_taken_is_theirs_share": float((np.sign(ef[same]) == sd[same]).mean()) if same.any() else float("nan"),
               "ask_opposite_sides": int(opp.sum()), "front_side_taken_share": float((np.sign(ef[opp]) == sd[opp]).mean()) if opp.any() else float("nan"),
               "opposite_success_share": float(np.mean([r["outcome"] == "success" for r, m in zip(rr, opp, strict=True) if m])) if opp.any() else float("nan"),
               "same_success_share": float(np.mean([r["outcome"] == "success" for r, m in zip(rr, same, strict=True) if m])) if same.any() else float("nan")})
tl.write_csv(tl.TAB / "tr_turn_side.csv", so)

for r in out:
    if r["task"] == "all tasks":
        print(f"{r['front']} front {r['rear']} rear n={r['trips']:5d} lag0 {r['lag_+0.0s']:.3f} rear follows {r['rear_follows_front']:.3f} front follows {r['front_follows_rear']:.3f} diff {r['difference']:+.3f} peak {r['lag_of_the_peak_s']:+.1f} trips rear-following {r['trips_with_rear_following_more_share']:.2f}")
for r in fo:
    if r["task"] == "all tasks":
        print(f"{r['front']} front {r['rear']} rear blocks {r['blocks']:6d} weight front {r['weight_front_ask']:.2f} rear {r['weight_rear_ask']:.2f} r2 {r['r2']:.2f}")
for r in so:
    if r["task"] == "all tasks":
        print(f"{r['front']} front {r['rear']} rear passes {r['trips_with_a_pass']:5d} side=front ask {r['side_is_front_early_ask_share']:.2f} side=rear ask {r['side_is_rear_early_ask_share']:.2f} |early| F {r['early_front_abs_mean']:.2f} R {r['early_rear_abs_mean']:.2f} "
              f"same {r['both_ask_same_side']} (taken {r['side_taken_is_theirs_share']:.2f}, success {r['same_success_share']:.2f}) opposite {r['ask_opposite_sides']} (front's side {r['front_side_taken_share']:.2f}, success {r['opposite_success_share']:.2f})")
