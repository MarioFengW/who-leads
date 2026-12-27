# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/06_front_rear.py
"""Which robot starts at the front end of the bar, and what that does to the outcome.

Definition. cos = (unit vector along the bar from end 0 to end 1 at the start) . (unit vector from
start to goal). cos > 0.3: the robot at end 1 starts nearer the goal ("in front"); cos < -0.3: the
robot at end 0; otherwise the bar starts across the trip ("across"). This is the start pose only:
the trip files do not say whether the pair turned round later (the traces will).

Every scene is played in both seat orders, so for a mixed pair each scene with |cos| > 0.3 is played
once with either design in front: a paired comparison on the same scenes and the same two robots.

Writes tables/front_rear_classes.csv (per task and pair class: outcome by who starts in front),
tables/front_rear_matrix.csv (front design x rear design, per task), tables/front_rear_paired.csv
(scene-paired difference in success between the two seat orders, bootstrap over scenes, 4000 draws,
seed 3), tables/front_hit_rates.csv (how often a robot of each design hits an obstacle or wall when
it starts in front, at the rear, or across; by the partner's design), tables/seat_effect.csv (end 0
against end 1 as such).
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

T = lib.load_trips()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
S = {(r["task"], int(r["i"])): float(r["bar_vs_trip_cos"]) for r in lib.read_csv(lib.TAB / "start_clearance.csv")}
COS = np.array([S[(task[k], int(T["i"][k]))] for k in range(len(task))])
FRONT = np.where(COS > 0.3, 1, np.where(COS < -0.3, 0, -1))  # seat in front, -1 = across
F = {int(r["trip"]): r for r in lib.read_csv(lib.TAB / "failures.csv")}
OUTS = ("success", "collision", "detach", "timeout")
rng = np.random.default_rng(3)

np.savez_compressed(lib.TAB / "front.npz", cos=COS, front_seat=FRONT)

# ---- per class: outcome by who is in front --------------------------------------------------------
rows = []
for (tk, c), idx in sorted(BY.items()):
    if "+" in c:
        d1 = c.split("+")[0]
        first = np.where(np.isin(g0[idx], lib.DESIGNS), 0, 1)  # seat of the design under test
        names = (d1, "partner")
    else:
        a, b = c.replace(" own", "").split("-")
        if a == b:
            first = np.zeros(len(idx), int)
            names = (a, a)
        else:
            first = np.where(g0[idx] == a, 0, 1)
            names = (a, b)
    fr = FRONT[idx]
    who = np.where(fr < 0, "across", np.where(fr == first, "first", "second"))
    if names[0] == names[1]:
        who = np.where(fr < 0, "across", "along")
    for w in ("first", "second", "along", "across"):
        sub = idx[who == w]
        if len(sub) == 0:
            continue
        cnt = Counter(out[sub])
        rows.append({"task": tk, "class": c, "front": w,
                     "front_is": {"first": names[0], "second": names[1], "along": names[0], "across": "across"}[w],
                     "n": len(sub), "scenes": len(set(T["i"][sub])), **{o: cnt.get(o, 0) for o in OUTS},
                     **{o + "_share": round(cnt.get(o, 0) / len(sub), 4) for o in OUTS}})
lib.write_csv(lib.TAB / "front_rear_classes.csv", rows)

# ---- front design x rear design -------------------------------------------------------------------
mat = defaultdict(Counter)
for k in range(len(task)):
    if FRONT[k] < 0 or g0[k] not in lib.DESIGNS or g1[k] not in lib.DESIGNS:
        continue
    f, r = (g1[k], g0[k]) if FRONT[k] == 1 else (g0[k], g1[k])
    own = e0[k] == e1[k]
    for key in ((task[k], f, r, "all"), (task[k], f, r, "own" if own else "other_runs")):
        mat[key][out[k]] += 1
        mat[key]["n"] += 1
mrows = [{"task": k[0], "front": k[1], "rear": k[2], "which": k[3], "n": c["n"], **{o: c.get(o, 0) for o in OUTS},
          **{o + "_share": round(c.get(o, 0) / c["n"], 4) for o in OUTS}} for k, c in sorted(mat.items())]
lib.write_csv(lib.TAB / "front_rear_matrix.csv", mrows)

# ---- paired by scene: the same two robots, the seat order swapped ----------------------------------
prow = []
for (tk, c), idx in sorted(BY.items()):
    if "+" in c:
        d1 = c.split("+")[0]
        first_seat = np.where(np.isin(g0[idx], lib.DESIGNS), 0, 1)
        d2 = "partner"
    else:
        a, b = c.split("-") if " own" not in c else ("", "")
        if a == b:
            continue
        first_seat = np.where(g0[idx] == a, 0, 1)
        d1, d2 = a, b
    ok = FRONT[idx] >= 0
    sub, fs = idx[ok], first_seat[ok]
    first_front = FRONT[sub] == fs
    suc = out[sub] == "success"
    scenes = np.unique(T["i"][sub])
    a_ = np.array([suc[(T["i"][sub] == s) & first_front].mean() for s in scenes])
    b_ = np.array([suc[(T["i"][sub] == s) & ~first_front].mean() for s in scenes])
    d = a_ - b_
    lo, hi = lib.boot_ci(d, rng)
    # trip-level pairs: same scene, same two entries, seats swapped
    key = defaultdict(dict)
    for k, ff in zip(sub, first_front, strict=True):
        pair = tuple(sorted((e0[k], e1[k])))
        key[(pair, int(T["i"][k]))][bool(ff)] = out[k] == "success"
    both = [v for v in key.values() if len(v) == 2]
    n11 = sum(v[True] and v[False] for v in both)
    n10 = sum(v[True] and not v[False] for v in both)
    n01 = sum((not v[True]) and v[False] for v in both)
    n00 = sum((not v[True]) and (not v[False]) for v in both)
    prow.append({"task": tk, "class": c, "first": d1, "second": d2, "scenes": len(scenes), "trips_each": int(first_front.sum()),
                 "success_first_in_front": round(float(suc[first_front].mean()), 4),
                 "success_second_in_front": round(float(suc[~first_front].mean()), 4),
                 "diff_scene_mean": round(float(d.mean()), 4), "lo95": round(float(lo), 4), "hi95": round(float(hi), 4),
                 "scenes_first_better": int((d > 0).sum()), "scenes_second_better": int((d < 0).sum()),
                 "pairs": len(both), "both_succeed": n11, "only_first_in_front": n10, "only_second_in_front": n01, "both_fail": n00})
lib.write_csv(lib.TAB / "front_rear_paired.csv", prow)

# ---- hit rate of a robot by its starting position and its partner's design ---------------------------
hit = defaultdict(Counter)
for k in range(len(task)):
    if g0[k] not in lib.DESIGNS or g1[k] not in lib.DESIGNS:
        continue
    f = F.get(k)
    hs = int(f["hit_seat"]) if (f and f["outcome"] == "collision" and f["hit_kind"] == "robot") else -1
    for seat in (0, 1):
        d, p = (g0[k], g1[k]) if seat == 0 else (g1[k], g0[k])
        pos = "across" if FRONT[k] < 0 else ("front" if FRONT[k] == seat else "rear")
        for key in ((task[k], d, p, pos), (task[k], d, "any", pos), (task[k], d, p, "any")):
            hit[key]["n"] += 1
            hit[key]["hit"] += hs == seat
hrows = [{"task": k[0], "design": k[1], "partner": k[2], "position": k[3], "robot_trips": c["n"], "hits": c["hit"],
          "hit_rate": round(c["hit"] / c["n"], 4)} for k, c in sorted(hit.items())]
lib.write_csv(lib.TAB / "front_hit_rates.csv", hrows)

# ---- the end of the bar as such (seat 0 against seat 1) ---------------------------------------------
srows = []
m = lib.meta()
for tk in lib.TASKS:
    for d, ids in (("A", m["groups"]["A Ryan final"]), ("B", m["groups"]["B Lucas final"]),
                   ("C", m["groups"]["C Ryan only-led"]), ("D", m["groups"]["D Lucas self-play"])):
        sel = (task == tk) & (e0 != e1)
        s0 = sel & np.isin(e0, ids) & ~np.isin(e1, ids)  # the design at end 0, partner not of the design
        s1 = sel & np.isin(e1, ids) & ~np.isin(e0, ids)
        suc = out == "success"
        sc = np.arange(64)
        d_ = np.array([suc[s0 & (T["i"] == s)].mean() - suc[s1 & (T["i"] == s)].mean() for s in sc])
        lo, hi = lib.boot_ci(d_, rng)
        # the same split by who is in front
        ff = (s0 & (FRONT == 0)) | (s1 & (FRONT == 1))
        rr = (s0 & (FRONT == 1)) | (s1 & (FRONT == 0))
        ac = (s0 | s1) & (FRONT < 0)
        srows.append({"task": tk, "design": d, "trips_end0": int(s0.sum()), "success_end0": round(float(suc[s0].mean()), 4),
                      "success_end1": round(float(suc[s1].mean()), 4), "diff": round(float(d_.mean()), 4),
                      "lo95": round(float(lo), 4), "hi95": round(float(hi), 4),
                      "n_front": int(ff.sum()), "success_in_front": round(float(suc[ff].mean()), 4),
                      "n_rear": int(rr.sum()), "success_at_rear": round(float(suc[rr].mean()), 4),
                      "n_across": int(ac.sum()), "success_across": round(float(suc[ac].mean()), 4)})
lib.write_csv(lib.TAB / "seat_effect.csv", srows)
print(len(rows), len(mrows), len(prow), len(hrows), len(srows))
