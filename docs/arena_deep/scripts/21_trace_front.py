# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/21_trace_front.py [STAGE_DIR]
"""Trace item 1: does the robot that starts at the front end stay in front?

Reads every cell of the stage folder (default: role_trace_2026/stage1). Per trip:
- start: which seat starts at the end nearer the goal along the bar (|cos| > 0.3), else the bar starts across;
- per row with the bar centre moving at >= 0.10 m/s: the cosine between the bar axis and the direction of travel, signed so that
  +1 = the reference robot is ahead in the direction of travel. Reference robot = the one that started in front; for a bar that
  starts across, the robot of the first design of the pair (seat 0 when both are the same design).
  ahead: cos > 0.3, behind: cos < -0.3, across: in between;
- the same at the first obstacle the bar centre passes abeam (within 1.5 m of its surface), and over the last second of the trip;
- whether the reference robot's base is nearer the goal than the other base (every row, straight-line distance).
No trip is left out; trips that fail before 6 s are also shown as their own group ("early_fail"), the others as "rest".
Outputs: tables/tr_front_trips.csv (one row per trip), tables/tr_front.csv (summary), tables/tr_front_check.json.
"""
import json
from collections import defaultdict

import numpy as np
import tracelib as tl

rows = []
n_cells = 0
for meta, scenes, trips in tl.cells():
    n_cells += 1
    for trip in trips:
        sc = scenes[trip["i"]]
        g0, g1 = tl.seat_groups(meta, trip)
        pair, first_seat = tl.pair_label(g0, g1)
        fs, cos0 = tl.start_front(trip, sc)
        ref = fs if fs >= 0 else first_seat
        lead = tl.lead_cos(trip) * (1 if ref == 1 else -1)
        mv = ~np.isnan(lead)
        t = trip["t"].astype(float)
        T = float(t[-1])
        ahead, behind = lead > tl.ALONG, lead < -tl.ALONG
        nm = int(mv.sum())
        # longest time behind without a break
        run = best = 0
        for b in behind:
            run = run + 1 if b else 0
            best = max(best, run)
        # nearer the goal, straight line
        goal = np.asarray(sc["goal"], float)
        d = np.hypot(*(trip["robot_pose"][:, :, :2].astype(float) - goal).transpose(2, 0, 1))
        nearer = d[:, ref] < d[:, 1 - ref]
        # first obstacle passed abeam
        c = trip["bar"][:, :2].astype(float)
        v = trip["bar_vel"][:, :2].astype(float)
        sp = np.hypot(v[:, 0], v[:, 1])
        k_pass, j_pass = -1, -1
        for j, o in enumerate(sc["obstacles"]):
            oc = np.asarray(o["center"], float)
            s = ((oc - c) * v).sum(1)
            gap, _ = tl.obstacle_gap(c, o)
            ks = np.flatnonzero(mv[1:] & mv[:-1] & (s[:-1] > 0) & (s[1:] <= 0) & (gap[1:] <= 1.5)) + 1
            if len(ks) and (k_pass < 0 or ks[0] < k_pass):
                k_pass, j_pass = int(ks[0]), j
        last = (t >= T - 1.0) & mv
        lead_last = float(np.mean(lead[last])) if last.any() else float("nan")
        hs, ho = tl.hit(trip)
        ahead_seat_last = -1 if np.isnan(lead_last) or abs(lead_last) <= tl.ALONG else (ref if lead_last > 0 else 1 - ref)
        rows.append({
            "task": trip["task"], "end0": trip["ends"][0], "end1": trip["ends"][1], "i": trip["i"], "g0": g0, "g1": g1, "pair": pair,
            "start_front_seat": fs, "start_front_design": (g0, g1)[fs] if fs >= 0 else "across", "ref_seat": ref, "ref_design": (g0, g1)[ref],
            "start_cos": cos0, "outcome": trip["outcome"], "time": T, "early_fail": int(trip["outcome"] != "success" and T < tl.EARLY),
            "moving_rows": nm, "ahead_share": float(ahead.sum() / nm) if nm else float("nan"),
            "behind_share": float(behind.sum() / nm) if nm else float("nan"),
            "across_share": float((mv & ~ahead & ~behind).sum() / nm) if nm else float("nan"),
            "lead_mean": float(np.nanmean(lead)) if nm else float("nan"), "longest_behind_s": best * 0.2,
            "nearer_goal_share": float(nearer.mean()),
            "pass_row": k_pass, "pass_t": float(t[k_pass]) if k_pass >= 0 else float("nan"), "pass_obstacle": j_pass,
            "pass_lead": float(lead[k_pass]) if k_pass >= 0 else float("nan"),
            "last_s_lead": lead_last, "hit_seat": hs, "hit_obstacle": ho,
            "hit_is_ref": int(hs == ref) if hs >= 0 else -1,
            "hit_is_ahead_last_s": int(hs == ahead_seat_last) if hs >= 0 and ahead_seat_last >= 0 else -1,
        })
tl.write_csv(tl.TAB / "tr_front_trips.csv", rows)


def state_shares(vals):
    vals = np.asarray([x for x in vals if not np.isnan(x)], float)
    if not len(vals):
        return 0, float("nan"), float("nan"), float("nan")
    return len(vals), float((vals > tl.ALONG).mean()), float((np.abs(vals) <= tl.ALONG).mean()), float((vals < -tl.ALONG).mean())


G = defaultdict(list)
for r in rows:
    start = f"{r['start_front_design']} starts in front" if r["start_front_seat"] >= 0 else f"across (reference: {r['ref_design']})"
    for grp in ("all", "early_fail" if r["early_fail"] else "rest"):
        G[(r["task"], r["pair"], start, grp)].append(r)
        G[("all tasks", r["pair"], start, grp)].append(r)
out = []
for (task, pair, start, grp), rr in sorted(G.items()):
    mvr = [r for r in rr if r["moving_rows"] > 0]
    w = np.array([r["moving_rows"] for r in mvr], float)
    n_pass, p_a, p_x, p_b = state_shares([r["pass_lead"] for r in rr])
    col = [r for r in rr if r["outcome"] == "collision"]
    n_last, l_a, l_x, l_b = state_shares([r["last_s_lead"] for r in col])
    hit_known = [r for r in col if r["hit_is_ref"] >= 0]
    hit_ahead = [r for r in col if r["hit_is_ahead_last_s"] >= 0]
    out.append({
        "task": task, "pair": pair, "start": start, "group": grp, "trips": len(rr), "trips_moving": len(mvr),
        "time_mean_s": float(np.mean([r["time"] for r in rr])),
        "ahead_share_mean": float(np.mean([r["ahead_share"] for r in mvr])) if mvr else float("nan"),
        "across_share_mean": float(np.mean([r["across_share"] for r in mvr])) if mvr else float("nan"),
        "behind_share_mean": float(np.mean([r["behind_share"] for r in mvr])) if mvr else float("nan"),
        "ahead_share_of_all_moving_time": float(np.sum([r["ahead_share"] * r["moving_rows"] for r in mvr]) / w.sum()) if mvr else float("nan"),
        "trips_ahead_90pct": float(np.mean([r["ahead_share"] >= 0.9 for r in mvr])) if mvr else float("nan"),
        "trips_ahead_under_half": float(np.mean([r["ahead_share"] < 0.5 for r in mvr])) if mvr else float("nan"),
        "trips_behind_1s_or_more": float(np.mean([r["longest_behind_s"] >= 1.0 for r in rr])),
        "nearer_goal_share_mean": float(np.mean([r["nearer_goal_share"] for r in rr])),
        "pass_trips": n_pass, "pass_ahead": p_a, "pass_across": p_x, "pass_behind": p_b,
        "collisions": len(col), "last_s_trips": n_last, "last_s_ahead": l_a, "last_s_across": l_x, "last_s_behind": l_b,
        "hit_by_robot_known": len(hit_known), "hit_by_reference_robot": float(np.mean([r["hit_is_ref"] for r in hit_known])) if hit_known else float("nan"),
        "hit_ahead_known": len(hit_ahead),
        "hit_by_robot_ahead_in_last_s": float(np.mean([r["hit_is_ahead_last_s"] for r in hit_ahead])) if hit_ahead else float("nan"),
    })
tl.write_csv(tl.TAB / "tr_front.csv", out)

# check against the path-based tables of the first part, when they are there (same trips, same front rule)
chk = {"cells": n_cells, "trips": len(rows), "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in ("success", "collision", "detach", "timeout")},
       "start_across_trips": sum(r["start_front_seat"] < 0 for r in rows)}
try:
    T = np.load(tl.TAB / "trips.npz", allow_pickle=True)
    F = np.load(tl.TAB / "front.npz")
    key = {(str(a), str(b), str(c), int(d)): k for k, (a, b, c, d) in enumerate(zip(T["task"], T["end0"], T["end1"], T["i"], strict=True))}
    same = diff = 0
    for r in rows:
        k = key[(r["task"], r["end0"], r["end1"], r["i"])]
        ok = int(F["front_seat"][k]) == r["start_front_seat"] and str(T["outcome"][k]) == r["outcome"]
        same, diff = same + ok, diff + (not ok)
    chk["front_seat_and_outcome_equal_to_part_1"] = same
    chk["front_seat_or_outcome_different"] = diff
except FileNotFoundError:
    chk["front_seat_and_outcome_equal_to_part_1"] = "part 1 tables not found"
(tl.TAB / "tr_front_check.json").write_text(json.dumps(chk, indent=1))
print(json.dumps(chk))
for r in out:
    if r["task"] in tl.TASKS and r["pair"] in ("A-B", "A-D", "A-A", "B-B") and r["group"] == "all":
        print(f"{r['task']} {r['pair']:4s} {r['start']:28s} n={r['trips']:5d} ahead={r['ahead_share_mean']:.3f} across={r['across_share_mean']:.3f} behind={r['behind_share_mean']:.3f} "
              f">=90%:{r['trips_ahead_90pct']:.3f} swap1s:{r['trips_behind_1s_or_more']:.3f} pass[{r['pass_trips']}] a={r['pass_ahead']:.3f} b={r['pass_behind']:.3f} "
              f"coll[{r['last_s_trips']}] a={r['last_s_ahead']:.3f} b={r['last_s_behind']:.3f} hit_ref={r['hit_by_reference_robot']:.3f} hit_ahead={r['hit_by_robot_ahead_in_last_s']:.3f}")
