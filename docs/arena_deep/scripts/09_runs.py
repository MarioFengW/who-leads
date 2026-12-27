# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/09_runs.py
"""Run-level oddities: every run under test against every partner group, next to its siblings, and
a close look at B with D by keep run.

Writes
- tables/run_profiles.csv: per task, run and partner group (a design, a script, a robot family):
  trips, the four outcome shares, median arrival time of the successes.
- tables/run_outliers.csv: for each task, design and partner group, the spread of success across
  the design's runs and the run furthest from the mean of its siblings (leave-one-out), sorted by
  that distance.
- tables/bd_by_run.csv: B with D per keep run and per PLB run: outcomes, the classes of the
  timeouts, where the bar ended relative to the goal, how long after arriving near the goal.
- tables/bd_goal_phase.csv: for B-D, B-B, D-D, A-B per run pair, what happens after the bar first
  comes within 1 m of the goal: share of such trips that settle (success), median final distance of
  the ones that do not.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
F = {int(r["trip"]): r for r in lib.read_csv(lib.TAB / "failures.csv")}
M = lib.meta()
LET = lib.entry_letter()
RUNS = [e for e in M["entries"] if LET[e] in lib.DESIGNS]
OUTS = ("success", "collision", "detach", "timeout")

# ---- profiles -------------------------------------------------------------------------------------------
prof = defaultdict(list)
for k in range(len(task)):
    for me, other, og in ((e0[k], e1[k], g1[k]), (e1[k], e0[k], g0[k])):
        if LET[me] not in lib.DESIGNS:
            continue
        if me == other and (me, other) == (e1[k], e0[k]):
            continue  # own copy: count once
        grp = "own copy" if me == other else og
        prof[(task[k], me, grp)].append(k)
        if og in ("RS", "LS", "LP", "LH") and me != other:
            prof[(task[k], me, other)].append(k)
rows = []
for (tk, run, grp), idx in sorted(prof.items()):
    idx = np.asarray(idx)
    c = Counter(out[idx])
    arr = T["arrive_s"][idx][out[idx] == "success"]
    rows.append({"task": tk, "run": run, "design": LET[run], "partner": grp, "n": len(idx),
                 **{o: round(c.get(o, 0) / len(idx), 4) for o in OUTS},
                 "arrive_p50": round(float(np.median(arr)), 2) if len(arr) else ""})
lib.write_csv(lib.TAB / "run_profiles.csv", rows)

orow = []
for tk in lib.TASKS:
    for d in lib.DESIGNS:
        runs = [r for r in RUNS if LET[r] == d]
        for grp in sorted({r["partner"] for r in rows if r["task"] == tk and r["design"] == d}):
            v = {r["run"]: r["success"] for r in rows if r["task"] == tk and r["design"] == d and r["partner"] == grp}
            if len(v) < len(runs):
                continue
            vals = np.array([v[r] for r in runs])
            loo = np.array([vals[j] - np.delete(vals, j).mean() for j in range(len(vals))])
            j = int(np.abs(loo).argmax())
            orow.append({"task": tk, "design": d, "partner": grp, "runs": " ".join(f"{r}={v[r]:.2f}" for r in runs),
                         "range": round(float(vals.max() - vals.min()), 4), "sd": round(float(vals.std(ddof=1)), 4),
                         "odd_run": runs[j], "odd_minus_siblings": round(float(loo[j]), 4)})
orow.sort(key=lambda r: -abs(r["odd_minus_siblings"]))
lib.write_csv(lib.TAB / "run_outliers.csv", orow)


# ---- goal phase ------------------------------------------------------------------------------------------
def goal_phase(k):
    """(reached 1 m, time first within 1 m, min distance, final distance, seconds inside 0.25 m)."""
    p = XY[OFF[k]:OFF[k + 1]]
    g = np.asarray(SC[task[k]][int(T["i"][k])]["goal"])
    d = np.hypot(*(p - g).T)
    w = np.nonzero(d <= 1.0)[0]
    if not len(w):
        return None
    return w[0] * lib.DT, float(d.min()), float(d[-1]), float((d <= 0.25).sum() * lib.DT)


bd, gp = [], []
B, Dn = M["groups"]["B Lucas final"], M["groups"]["D Lucas self-play"]
A = M["groups"]["A Ryan final"]
for tk in lib.TASKS:
    for label, set1, set2 in (("B-D", B, Dn), ("B-B", B, B), ("D-D", Dn, Dn), ("A-B", A, B), ("A-D", A, Dn), ("A-A", A, A)):
        for r1 in set1:
            for r2 in set2:
                if set1 is set2 and r2 < r1:
                    continue
                idx = np.nonzero((task == tk) & (((e0 == r1) & (e1 == r2)) | ((e0 == r2) & (e1 == r1))))[0]
                if len(idx) == 0:
                    continue
                c = Counter(out[idx])
                toc = Counter(F[k]["to_sub"] or F[k]["to_class"] for k in idx if out[k] == "timeout")
                ph = [(k, goal_phase(k)) for k in idx]
                reached = [(k, x) for k, x in ph if x]
                settle = sum(out[k] == "success" for k, _ in reached)
                notset = [x for k, x in reached if out[k] == "timeout"]
                gp.append({"task": tk, "pairing": label, "run_1": r1, "run_2": r2, "trips": len(idx),
                           "reached_1m": len(reached), "settled": settle,
                           "settled_share_of_reached": round(settle / len(reached), 4) if reached else "",
                           "timeout_after_reaching": len(notset),
                           "not_settled_final_dist_p50": round(float(np.median([x[2] for x in notset])), 3) if notset else "",
                           "not_settled_min_dist_p50": round(float(np.median([x[1] for x in notset])), 3) if notset else "",
                           "not_settled_s_inside_p50": round(float(np.median([x[3] for x in notset])), 2) if notset else "",
                           "not_settled_time_reached_p50": round(float(np.median([x[0] for x in notset])), 1) if notset else ""})
                if label == "B-D":
                    bd.append({"task": tk, "keep": r1, "plb": r2, "n": len(idx), **{o: c.get(o, 0) for o in OUTS},
                               "success_share": round(c.get("success", 0) / len(idx), 4),
                               "timeout_share": round(c.get("timeout", 0) / len(idx), 4),
                               **{x: toc.get(x, 0) for x in ("parked_outside", "inside_moving", "creeping_or_circling", "never_left", "near_obstacle", "in_the_open", "wandering", "on_the_way")}})
lib.write_csv(lib.TAB / "bd_by_run.csv", bd)
lib.write_csv(lib.TAB / "bd_goal_phase.csv", gp)

for r in orow[:25]:
    print(r)
print()
for r in bd:
    if r["task"] == "T1":
        print({k: v for k, v in r.items() if v != 0})
print()
# settle share by run, pooled over partner runs
for tk in lib.TASKS:
    for label in ("B-D", "B-B", "D-D", "A-B", "A-D", "A-A"):
        R = [r for r in gp if r["task"] == tk and r["pairing"] == label]
        reached, settled = sum(r["reached_1m"] for r in R), sum(r["settled"] for r in R)
        print(tk, label, "reached 1 m:", reached, "of", sum(r["trips"] for r in R), "settled %.3f" % (settled / reached),
              "| by first run:", {r1: round(sum(r["settled"] for r in R if r["run_1"] == r1) / max(sum(r["reached_1m"] for r in R if r["run_1"] == r1), 1), 3) for r1 in sorted({r["run_1"] for r in R})})
