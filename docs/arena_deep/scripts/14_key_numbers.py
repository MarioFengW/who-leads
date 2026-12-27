# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/14_key_numbers.py
"""Extra tables behind FINDINGS.md and a digest of the key numbers (tables/key_numbers.txt).

- tables/reach_vs_settle.csv: per task and pair class, the share of trips whose bar centre came
  within 1 m of the goal ("got there"), within the 0.25 m circle, and that succeeded; so "cannot get
  there" and "gets there but does not settle" are kept apart.
- tables/seat_swap.csv: for the same scene and the same two entries, how often the two seat orders
  end differently (success in one, failure in the other), per pair class.
- tables/teamwork_by_front.csv: the summary's "skill or teamwork" count (scenes where both runs
  succeed with their own copy; share of mixed trips that still fail), split by who starts in front.
- tables/timeout_totals.csv: all time-outs of the arena by class.
- tables/compare_arena_why.csv: my count of who hit in A x B collisions next to the count printed by
  ~/agent-workbench/scratch/who-leads/arena_why.py (its output is saved in
  tables/arena_why_output.txt by: python3 that_script > tables/arena_why_output.txt).
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
FRONT = np.load(lib.TAB / "front.npz")["front_seat"]
F = lib.read_csv(lib.TAB / "failures.csv")
FK = {int(r["trip"]): r for r in F}
L = []


def say(*a):
    s = " ".join(str(x) for x in a)
    L.append(s)
    print(s)


# ---- reach vs settle ------------------------------------------------------------------------------------
gmin = T["goal_dist_min"]
rows = []
for (tk, c), idx in sorted(BY.items()):
    n = len(idx)
    r1, r025, s = (gmin[idx] <= 1.0).sum(), (gmin[idx] <= 0.25).sum(), (out[idx] == "success").sum()
    rows.append({"task": tk, "class": c, "n": n, "got_within_1m": round(r1 / n, 4), "got_inside_circle": round(r025 / n, 4),
                 "success": round(s / n, 4), "settled_of_those_within_1m": round(s / r1, 4) if r1 else ""})
lib.write_csv(lib.TAB / "reach_vs_settle.csv", rows)

# ---- seat swap --------------------------------------------------------------------------------------------
rows2 = []
for (tk, c), idx in sorted(BY.items()):
    if " own" in c:
        continue
    key = defaultdict(dict)
    for k in idx:
        pair = tuple(sorted((e0[k], e1[k])))
        key[(pair, int(T["i"][k]))][e0[k]] = out[k] == "success"
    both = [list(v.values()) for v in key.values() if len(v) == 2]
    if not both:
        continue
    n = len(both)
    d = sum(a != b for a, b in both)
    rows2.append({"task": tk, "class": c, "scene_pairs": n, "both_succeed": sum(a and b for a, b in both),
                  "both_fail": sum((not a) and (not b) for a, b in both), "differ": d, "differ_share": round(d / n, 4)})
lib.write_csv(lib.TAB / "seat_swap.csv", rows2)

# ---- teamwork by front -------------------------------------------------------------------------------------
own = {}
for k in np.nonzero(e0 == e1)[0]:
    own[(task[k], e0[k], int(T["i"][k]))] = out[k] == "success"
rows3 = []
for X, Y in (("A", "B"), ("A", "D"), ("B", "D"), ("A", "A"), ("B", "B")):
    for tk in lib.TASKS:
        c = Counter()
        sel = np.nonzero((task == tk) & (e0 != e1) & (((g0 == X) & (g1 == Y)) | ((g0 == Y) & (g1 == X))))[0]
        for k in sel:
            i = int(T["i"][k])
            if not (own[(tk, e0[k], i)] and own[(tk, e1[k], i)]):
                continue
            fr = "across" if FRONT[k] < 0 else ((g0[k], g1[k])[FRONT[k]] + " in front")
            for key in ("all", fr):
                c[(key, "n")] += 1
                c[(key, "fail")] += out[k] != "success"
        for key in sorted({k[0] for k in c}):
            rows3.append({"task": tk, "pair": f"{X}-{Y}", "front": key, "trips_both_can": c[(key, "n")], "all_trips": len(sel),
                          "fail_share": round(c[(key, "fail")] / c[(key, "n")], 4)})
lib.write_csv(lib.TAB / "teamwork_by_front.csv", rows3)

# ---- timeout totals ------------------------------------------------------------------------------------------
to = [r for r in F if r["outcome"] == "timeout"]
cnt = Counter((r["to_class"], r["to_sub"]) for r in to)
lib.write_csv(lib.TAB / "timeout_totals.csv", [{"class": a, "sub": b, "n": n, "share": round(n / len(to), 4)} for (a, b), n in cnt.most_common()])

# ---- compare with arena_why.py ----------------------------------------------------------------------------------
cmp_rows = []
txt = (lib.TAB / "arena_why_output.txt").read_text().split("===== B =====")[0]  # the A block
W = lib.read_csv(lib.TAB / "collision_who.csv")
for tk in lib.TASKS:
    line = next(l for l in txt.splitlines() if l.startswith(f"{tk} vs B "))
    theirs = {m.group(1): int(m.group(2)) for m in re.finditer(r"'([^']+)': (\d+)", line.split("| hit")[1])}
    mine = next(w for w in W if w["task"] == tk and w["class"] == "A-B")
    cmp_rows.append({"task": tk, "collisions_mine": mine["collisions"],
                     "B_robot_obstacle_mine": mine["second_robot_obstacle"], "B_robot_obstacle_theirs": theirs.get("obstacle/partner robot", ""),
                     "A_robot_obstacle_mine": mine["first_robot_obstacle"], "A_robot_obstacle_theirs": theirs.get("obstacle/focus robot", ""),
                     "B_robot_wall_mine": mine["second_robot_wall"], "B_robot_wall_theirs": theirs.get("arena/partner robot", "not in its top 4"),
                     "A_robot_wall_mine": mine["first_robot_wall"], "bar_mine": mine["bar_hits"], "bar_share_mine": mine["bar_share"],
                     "B_share_of_robot_hits_mine": round(1 - float(mine["first_share_of_robot_hits"]), 4)})
lib.write_csv(lib.TAB / "compare_arena_why.csv", cmp_rows)

# ---- digest ------------------------------------------------------------------------------------------------------
say("== trips", len(task), "outcomes", dict(Counter(out)))
say("== timeouts by class (all 12,870):", dict(cnt.most_common()))
within1 = sum(1 for r in to if r["to_class"] == "at_goal_unsettled") + sum(1 for r in to if r["to_class"] == "never_left" and float(r["goal_dist_end"]) <= 1.0)  # unrounded rule of 05
say("   ended within 1 m of the goal:", within1, "of", len(to), "=", round(within1 / len(to), 4))
say("   time-outs whose bar centre was at some time within 1 m:", int(((out == 'timeout') & (gmin <= 1.0)).sum()),
    "; within the 0.25 m circle at some time:", int(((out == 'timeout') & (gmin <= 0.25)).sum()))
M = lib.read_csv(lib.TAB / "front_rear_matrix.csv")
for tk in lib.TASKS:
    say(f"== front x rear success {tk} (rows front A..D, cols rear A..D):")
    for f in "ABCD":
        say("   ", f, [next(m["success_share"] for m in M if m["task"] == tk and m["front"] == f and m["rear"] == r and m["which"] == "all") for r in "ABCD"])
P = lib.read_csv(lib.TAB / "front_rear_paired.csv")
for c in ("A-B", "A-D", "A-C", "B-C", "C-D", "B-D", "A+R_leads", "B+R_leads", "A+L_firm", "B+L_firm", "B+R_insists", "A+R_insists", "B+R_passive", "B+LH", "A+LH", "D+LH"):
    for p in (p for p in P if p["class"] == c):
        say("== paired", c, p["task"], "first in front", p["success_first_in_front"], "second in front", p["success_second_in_front"],
            "diff", p["diff_scene_mean"], [p["lo95"], p["hi95"]], "scenes", p["scenes"], "better first/second", p["scenes_first_better"], p["scenes_second_better"],
            "pairs", p["pairs"], "only-first", p["only_first_in_front"], "only-second", p["only_second_in_front"])
H = lib.read_csv(lib.TAB / "front_hit_rates.csv")
for d in "ABD":
    for pos in ("front", "rear", "across"):
        say("== hit rate", d, pos, {p: [next(h["hit_rate"] for h in H if h["task"] == tk and h["design"] == d and h["partner"] == p and h["position"] == pos) for tk in lib.TASKS] for p in ("A", "B", "D", "any")})
for r in cmp_rows:
    say("== compare who hit", r)
for r in rows3:
    say("== teamwork", r)
for r in rows2:
    if r["class"] in ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A-C", "B-C", "C-D"):
        say("== seat swap", r)
for r in rows:
    if r["class"] in ("A-A", "B-B", "D-D", "A-B", "A-D", "B-D", "A+L_easy", "B+L_easy", "D+L_easy", "C+L_easy", "A+R_follows", "B+R_follows", "D+LH", "B+LH", "A+LH", "B+R_passive"):
        say("== reach/settle", r)
# speed one second after the start, successes
E = lib.read_csv(lib.TAB / "event_aligned_speed.csv")
for c in ("A-A", "B-B", "D-D", "A-B"):
    say("== speed after start", c, {e["t"]: e["mean_speed"] for e in E if e["outcome"] == "success" and e["class"] == c and e["t"] in ("0.5", "0.9", "1.9", "2.9")})
# T1 early collisions among A, B, D by scene
abd = np.nonzero((task == "T1") & np.isin(g0, ("A", "B", "D")) & np.isin(g1, ("A", "B", "D")))[0]
ec = Counter(int(T["i"][k]) for k in abd if out[k] == "collision" and T["time"][k] < 6)
say("== T1 early collisions among A,B,D:", sum(ec.values()), "in", len(ec), "scenes; top:", ec.most_common(6))
who = Counter((FK[k]["hit_group"] or FK[k]["hit_kind"], FK[k]["hit_front_at_start"]) for k in abd if out[k] == "collision" and T["time"][k] < 6)
say("   who hit (design, front at start 1/0/blank=across):", dict(who))
for tk in ("T4", "T8"):
    abd = np.nonzero((task == tk) & np.isin(g0, ("A", "B", "D")) & np.isin(g1, ("A", "B", "D")))[0]
    ec = Counter(int(T["i"][k]) for k in abd if out[k] == "collision" and T["time"][k] < 6)
    v = sorted(ec.values(), reverse=True)
    say(f"== {tk} early collisions among A,B,D:", sum(v), "in", len(v), "scenes; top 8 scenes hold", sum(v[:8]))
# detach naming
de = out == "detach"
say("== detach named robot1:", int((T["end_event"].astype(str)[de] == "detach:robot1").sum()), "robot0:", int((T["end_event"].astype(str)[de] == "detach:robot0").sum()))
# collision totals over the arena
col = [r for r in F if r["outcome"] == "collision"]
say("== all collisions:", len(col), dict(Counter((r["hit_kind"], r["obj"]) for r in col)))
ob = [r for r in col if r["obj"] == "obstacle" and r["obj_rel"]]
say("   obstacle relative to motion:", dict(Counter(r["obj_rel"] for r in ob)), "of", len(ob))
say("   end speed above 0.35 m/s:", round(float(np.mean([float(r["end_speed"]) > 0.35 for r in col])), 4), "median", round(float(np.median([float(r["end_speed"]) for r in col])), 3))
(lib.TAB / "key_numbers.txt").write_text("\n".join(L) + "\n")
