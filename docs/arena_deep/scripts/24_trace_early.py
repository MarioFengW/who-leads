# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/24_trace_early.py [STAGE_DIR]
"""Trace item 4: the early collisions (a robot's base hits an obstacle before 6 s), from second 0.

For each early collision: which end hit, which design holds that end, how far that base stood from the obstacle at the start, and per
second from the start (0..1, 1..2, 2..3, 3..4 s) the measures of tracelib.rel_measures relative to the obstacle that is hit, with the
end that hits in the place of "front" (so "front_*" = the robot that hits, "rear_*" = its partner).
Comparison trips: every other trip of the stage on the same scene that does not fail before 6 s (any pair, either seat order; the
bar starts in the same place, so the same end index is the same end of the bar). They are measured against the same obstacle and
the same end over the same seconds, and grouped by the design that holds that end. A comparison trip is counted once per collision
it is compared with, so scenes with many early collisions weigh more, on both sides alike.
Outputs: tables/tr_early_trips.csv, tr_early.csv (by task, design that hit, its partner's design), tr_early_compare.csv (collision trips
against comparison trips by design at that end), tr_early_scenes.csv (per scene: early collisions and trips by design at the end that hits).
"""
from collections import defaultdict

import numpy as np
import tracelib as tl

WIN = ((0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0))
KEEP = ("gap", "bar_speed", "front_closing_speed", "front_asked_speed", "rear_asked_speed", "front_away", "rear_away", "front_turn_away", "rear_turn_away",
        "bar_yaw_rate_away", "cos_asked", "front_f_along", "rear_f_along")

by_scene = defaultdict(list)  # (task, scene) -> [(meta-derived record, trip)]
for meta, scenes, trips in tl.cells():
    for trip in trips:
        g = tl.seat_groups(meta, trip)
        fs, _ = tl.start_front(trip, scenes[trip["i"]])
        by_scene[(trip["task"], trip["i"])].append((g, fs, scenes[trip["i"]], trip))

per, comp = [], []
scene_rows = []
for (task, i), items in sorted(by_scene.items()):
    sc = items[0][2]
    early = [(g, fs, tr) for g, fs, _, tr in items if tr["outcome"] == "collision" and float(tr["t"][-1]) < tl.EARLY and tl.hit(tr)[0] >= 0 and tl.hit(tr)[1] >= 0]
    rest = [(g, fs, tr) for g, fs, _, tr in items if not (tr["outcome"] != "success" and float(tr["t"][-1]) < tl.EARLY)]
    ends = defaultdict(int)
    for g, fs, tr in early:
        hs, ho = tl.hit(tr)
        ends[(hs, ho)] += 1
        o = sc["obstacles"][ho]
        t = tr["t"].astype(float)
        pos = "across" if fs < 0 else "front" if hs == fs else "rear"
        rec = {"task": task, "i": i, "end0": tr["ends"][0], "end1": tr["ends"][1], "hit_end": hs, "obstacle": ho, "hitter": g[hs], "partner": g[1 - hs], "hitter_position": pos,
               "time": float(t[-1]), "start_gap": float(tl.obstacle_gap(tr["robot_pose"][0, hs, :2], o)[0][0]),
               "partner_start_gap": float(tl.obstacle_gap(tr["robot_pose"][0, 1 - hs, :2], o)[0][0])}
        for a, b in WIN:
            m = tl.rel_measures(tr, hs, o, tl.rows_between(t, a, b))
            for k in KEEP:
                rec[f"{k}[{a:.0f},{b:.0f}]"] = m[k] if m else float("nan")
        per.append(rec)
        for g2, fs2, tr2 in rest:
            t2 = tr2["t"].astype(float)
            c = {"task": task, "i": i, "hit_end": hs, "obstacle": ho, "collision_hitter": g[hs], "at_that_end": g2[hs], "its_partner": g2[1 - hs], "outcome": tr2["outcome"],
                 "min_gap_first_6s": float(tl.obstacle_gap(tr2["robot_pose"][t2 <= 6.0, hs, :2], o)[0].min())}
            for a, b in WIN:
                m = tl.rel_measures(tr2, hs, o, tl.rows_between(t2, a, b))
                for k in KEEP:
                    c[f"{k}[{a:.0f},{b:.0f}]"] = m[k] if m else float("nan")
            comp.append(c)
    if early:
        (hs, ho), n = max(ends.items(), key=lambda kv: kv[1])
        row = {"task": task, "scene": i, "trips": len(items), "early_collisions": len(early), "most_hit_end": hs, "most_hit_obstacle": ho, "at_that_end_and_obstacle": n,
               "start_gap_of_that_end": float(tl.obstacle_gap(items[0][3]["robot_pose"][0, hs, :2], sc["obstacles"][ho])[0][0]),
               "that_end_is": "across" if items[0][1] < 0 else "front" if items[0][1] == hs else "rear"}
        for d in "ABCD":
            at = [(g, tr) for g, _, _, tr in items if g[hs] == d]
            row[f"{d}_at_that_end_trips"] = len(at)
            row[f"{d}_at_that_end_early_collisions"] = sum(1 for g, fs, tr in early if g[hs] == d and tl.hit(tr) == (hs, ho))
        scene_rows.append(row)
tl.write_csv(tl.TAB / "tr_early_trips.csv", per)
tl.write_csv(tl.TAB / "tr_early_scenes.csv", sorted(scene_rows, key=lambda r: (r["task"], -r["early_collisions"])))


def mean(x):
    x = [v for v in x if not np.isnan(v)]
    return float(np.mean(x)) if x else float("nan")


def summarise(rows, key):
    G = defaultdict(list)
    for r in rows:
        for task in (r["task"], "all tasks"):
            for k in key(r):
                G[(task,) + k].append(r)
    return G


out = []
for k, rr in sorted(summarise(per, lambda r: [(r["hitter"], r["partner"]), (r["hitter"], "any"), ("any", "any")]).items()):
    row = {"task": k[0], "hitter": k[1], "partner": k[2], "early_collisions": len(rr), "scenes": len({(r["task"], r["i"]) for r in rr}),
           "time_p50": float(np.median([r["time"] for r in rr])), "start_gap_p50": float(np.median([r["start_gap"] for r in rr])),
           "hitter_in_front_share": float(np.mean([r["hitter_position"] == "front" for r in rr])), "hitter_across_share": float(np.mean([r["hitter_position"] == "across" for r in rr])),
           "hitter_rear_share": float(np.mean([r["hitter_position"] == "rear" for r in rr]))}
    for a, b in WIN:
        w = f"[{a:.0f},{b:.0f}]"
        row[f"with_rows{w}"] = sum(not np.isnan(r[f"gap{w}"]) for r in rr)
        for m in KEEP:
            row[f"{m}{w}"] = mean([r[f"{m}{w}"] for r in rr])
    out.append(row)
tl.write_csv(tl.TAB / "tr_early.csv", out)

cmp_out = []
C = summarise(comp, lambda r: [(r["at_that_end"],), ("any",)])
P = summarise(per, lambda r: [(r["hitter"],), ("any",)])
for which, G in (("early collision, the robot that hits", P), ("comparison trip, the robot at the same end", C)):
    for k, rr in sorted(G.items()):
        row = {"task": k[0], "which": which, "design_at_that_end": k[1], "rows": len(rr), "scenes": len({(r["task"], r["i"]) for r in rr})}
        if "min_gap_first_6s" in rr[0]:
            row["min_gap_first_6s_p50"] = float(np.median([r["min_gap_first_6s"] for r in rr]))
            row["success_share"] = float(np.mean([r["outcome"] == "success" for r in rr]))
        for a, b in WIN:
            w = f"[{a:.0f},{b:.0f}]"
            for m in ("gap", "front_closing_speed", "front_away", "rear_away", "front_turn_away", "rear_turn_away", "bar_yaw_rate_away", "bar_speed"):
                row[f"{m}{w}"] = mean([r[f"{m}{w}"] for r in rr])
            row[f"front_away_positive_share{w}"] = mean([float(r[f"front_away{w}"] > 0) for r in rr if not np.isnan(r[f"front_away{w}"])])
        cmp_out.append(row)
cols = list(dict.fromkeys(k for r in cmp_out for k in r))
tl.write_csv(tl.TAB / "tr_early_compare.csv", [{k: r.get(k, "") for k in cols} for r in cmp_out], cols)

print("early collisions with a named robot and obstacle:", len(per), "comparison rows:", len(comp))
for r in out:
    if r["task"] == "all tasks" and r["partner"] == "any":
        print(f"hitter {r['hitter']:3s} n={r['early_collisions']:4d} scenes {r['scenes']:3d} t50 {r['time_p50']:.1f} start gap {r['start_gap_p50']:.2f} front {r['hitter_in_front_share']:.2f} across {r['hitter_across_share']:.2f} rear {r['hitter_rear_share']:.2f}")
for r in cmp_out:
    if r["task"] == "all tasks":
        print(f"{r['which'][:16]:16s} {r['design_at_that_end']:3s} n={r['rows']:6d} " + " | ".join(
            f"gap {r[f'gap[{a:.0f},{b:.0f}]']:.2f} cl {r[f'front_closing_speed[{a:.0f},{b:.0f}]']:+.2f} away {r[f'front_away[{a:.0f},{b:.0f}]']:+.2f} p {r[f'rear_away[{a:.0f},{b:.0f}]']:+.2f} turn {r[f'front_turn_away[{a:.0f},{b:.0f}]']:+.2f} p {r[f'rear_turn_away[{a:.0f},{b:.0f}]']:+.2f} yaw {r[f'bar_yaw_rate_away[{a:.0f},{b:.0f}]']:+.2f}" for a, b in WIN[:3]))
for r in sorted(scene_rows, key=lambda r: -r["early_collisions"])[:8]:
    print(r)
