# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/08_scenes.py
"""Scenes: success per scene across all pairings, how much of the variation is the scene and how
much the pairing, and what in a scene goes with failure.

Writes
- tables/scene_success.csv: per task and scene, success over all trips, over the trips among the 14
  robots under test, per design pair, own copies per design, plus scene features.
- tables/scene_special.csv: scenes nobody solves, scenes only one design's own copies solve, ...
- tables/variance_split.csv: split of the 0/1 success variance of the trips among the 14 robots
  (two different runs, 91 run pairs x 64 scenes x 2 seat orders, balanced) into scene, pair of runs
  (of which: pair of designs), scene x pair, and seat order within a cell. Sums of squares on the
  0/1 scale; shares of the total.
- tables/logit_blocks.csv: logistic models of success fitted by Newton steps (numpy, ridge 1e-3 on
  the dummies): null, + scene, + front design, + rear design, + front x rear; McFadden pseudo-R2 and
  the gain of each block. Trips among the 14 robots with the bar along the trip at the start.
- tables/scene_feature_corr.csv: Spearman correlation of a scene's success (trips among the 14
  robots) with scene features.
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

SC = lib.scenes()
T = lib.load_trips()
BY = lib.class_index(T)
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
FR = np.load(lib.TAB / "front.npz")
FRONT, COS = FR["front_seat"], FR["cos"]
suc = (out == "success").astype(float)
SCL = {(r["task"], int(r["i"])): r for r in lib.read_csv(lib.TAB / "start_clearance.csv")}
FIELDS = np.load(lib.TAB / "scene_fields_2026.npz")
D = lib.DESIGNS
among = np.isin(g0, D) & np.isin(g1, D)
PAIRS = ["A-A", "A-B", "A-C", "A-D", "B-B", "B-C", "B-D", "C-C", "C-D", "D-D"]


def rank(v):
    o = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[o] = np.arange(len(v))
    # average ties
    v = np.asarray(v)
    for x in np.unique(v):
        m = v == x
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    return float(np.corrcoef(ra, rb)[0, 1])


rows, feats = [], defaultdict(list)
for tk in lib.TASKS:
    for sc in SC[tk]:
        i = sc["i"]
        m = (task == tk) & (T["i"] == i)
        row = {"task": tk, "i": i, "n_all": int(m.sum()), "success_all": round(float(suc[m].mean()), 4),
               "n_among14": int((m & among).sum()), "success_among14": round(float(suc[m & among].mean()), 4)}
        for p in PAIRS:
            idx = BY[(tk, p)]
            idx = idx[T["i"][idx] == i]
            row["s_" + p] = round(float(suc[idx].mean()), 4)
            if (tk, p + " own") in BY:
                io = BY[(tk, p + " own")]
                io = io[T["i"][io] == i]
                row["own_" + p[0]] = int(suc[io].sum())
                row["own_n_" + p[0]] = len(io)
        # features
        rt = sc["route"]
        f0 = FIELDS[f"{tk}_{i}_f0"]
        clear = FIELDS[f"{tk}_{i}_clear"]
        # bottleneck: the smallest clearance along the steepest-descent route from the start (0.1 m steps)
        p = np.asarray(sc["start"]["bar_center"], float)
        goal = np.asarray(sc["goal"], float)
        minc, steps = np.inf, 0
        while np.hypot(*(p - goal)) > 0.3 and steps < 600:
            best, bp = np.inf, None
            for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                q = p + 0.1 * np.array((np.cos(a), np.sin(a)))
                v = float(lib.bilinear(f0, q[None])[0])
                if v < best:
                    best, bp = v, q
            p = bp
            minc = min(minc, float(lib.bilinear(clear, p[None])[0]))
            steps += 1
        scl = SCL[(tk, i)]
        fe = {"straight_m": round(sc["trip_m"], 3), "route_m": round(rt["start_cost"], 3),
              "detour": round(rt["start_cost"] / sc["trip_m"], 4), "n_dec": rt["n_decisions"],
              "route_margin": rt["margin"], "route_min_clear": round(minc, 3),
              "start_clear_min": min(float(scl["clear0"]), float(scl["clear1"])),
              "abs_cos": abs(float(scl["bar_vs_trip_cos"])), "in_the_way": int(sc["seed"] % 5 != 0),
              "obst_near_line": sum(1 for c in sc["clusters"] if 0 < c["along"] < sc["trip_m"] and abs(c["lat"]) < 1.5)}
        row.update(fe)
        rows.append(row)
lib.write_csv(lib.TAB / "scene_success.csv", rows)

# ---- special scenes -----------------------------------------------------------------------------------
sp = []
for tk in lib.TASKS:
    R = [r for r in rows if r["task"] == tk]
    none_all = [r["i"] for r in R if r["success_all"] == 0]
    none14 = [r["i"] for r in R if r["success_among14"] == 0]
    owns = {d: {r["i"] for r in R if r["own_" + d] > 0} for d in "ABD"}
    only = {d: sorted(owns[d] - set().union(*(owns[x] for x in "ABD" if x != d))) for d in "ABD"}
    noown = sorted(set(range(64)) - set().union(*owns.values()))
    allown = sorted(i for i in range(64) if all(next(r for r in R if r["i"] == i)["own_" + d] == next(r for r in R if r["i"] == i)["own_n_" + d] for d in "ABD"))
    v = np.array([r["success_among14"] for r in R])
    sp.append({"task": tk, "scenes_no_success_any_trip": len(none_all), "which": " ".join(map(str, none_all)),
               "scenes_no_success_among14": len(none14), "which14": " ".join(map(str, none14)),
               "only_A_own_copies_succeed": " ".join(map(str, only["A"])), "only_B_own": " ".join(map(str, only["B"])),
               "only_D_own": " ".join(map(str, only["D"])), "no_own_copy_of_A_B_D_succeeds": " ".join(map(str, noown)),
               "every_own_copy_of_A_B_D_succeeds": len(allown),
               "scene_success_min": float(v.min()), "p25": float(np.percentile(v, 25)), "median": float(np.median(v)),
               "p75": float(np.percentile(v, 75)), "max": float(v.max()),
               "scenes_below_0.2": int((v < 0.2).sum()), "scenes_above_0.8": int((v > 0.8).sum())})
lib.write_csv(lib.TAB / "scene_special.csv", sp)

# ---- feature correlations ------------------------------------------------------------------------------
fc = []
FEATS = ["straight_m", "route_m", "detour", "n_dec", "route_min_clear", "start_clear_min", "abs_cos", "in_the_way", "obst_near_line"]
for tk in lib.TASKS:
    R = [r for r in rows if r["task"] == tk]
    for target in ("success_among14", "s_A-A", "s_B-B", "s_A-B", "s_D-D"):
        y = np.array([r[target] for r in R])
        fc.append({"task": tk, "target": target, **{f: round(spearman(np.array([r[f] for r in R], float), y), 3) for f in FEATS}})
lib.write_csv(lib.TAB / "scene_feature_corr.csv", fc)

# ---- variance split (balanced: two different runs, both seat orders) -----------------------------------
vs = []
for tk in lib.TASKS:
    m = np.nonzero((task == tk) & among & (e0 != e1))[0]
    y = suc[m]
    pair = np.array(["|".join(sorted((a, b))) for a, b in zip(e0[m], e1[m], strict=True)])
    dpair = np.array([lib.pair_label(a, b) for a, b in zip(g0[m], g1[m], strict=True)])
    scn = T["i"][m]
    tot = float(((y - y.mean()) ** 2).sum())

    def ss(*keys):
        lab = np.array(["#".join(map(str, k)) for k in zip(*keys, strict=True)])
        s = 0.0
        for u in np.unique(lab):
            mm = lab == u
            s += mm.sum() * (y[mm].mean() - y.mean()) ** 2
        return float(s)

    s_scene, s_pair, s_dpair, s_cell = ss(scn), ss(pair), ss(dpair), ss(scn, pair)
    # front / rear: the ordered cell (scene, pair, who is in front) is the single trip, so the within
    # part is all seat order; how much of it the front design explains:
    front_d = np.where(FRONT[m] < 0, "x", np.where(FRONT[m] == 0, g0[m], g1[m]))
    s_scene_dpair = ss(scn, dpair)
    s_scene_dpair_front = ss(scn, dpair, front_d)
    vs.append({"task": tk, "trips": len(m), "mean_success": round(float(y.mean()), 4), "total_ss": round(tot, 2),
               "scene": round(s_scene / tot, 4), "pair_of_runs": round(s_pair / tot, 4),
               "of_which_pair_of_designs": round(s_dpair / tot, 4),
               "scene_x_pair": round((s_cell - s_scene - s_pair) / tot, 4),
               "seat_order_within_cell": round((tot - s_cell) / tot, 4),
               "scene_x_design_pair_cells": round(s_scene_dpair / tot, 4),
               "added_by_front_design_in_those_cells": round((s_scene_dpair_front - s_scene_dpair) / tot, 4)})
lib.write_csv(lib.TAB / "variance_split.csv", vs)


# ---- logistic blocks ------------------------------------------------------------------------------------
def dummies(lab):
    u = np.unique(lab)
    return (lab[:, None] == u[None, 1:]).astype(float)  # first level is the reference


def fit(X, y, ridge=1e-3, iters=60):
    X = np.column_stack([np.ones(len(y)), X]) if X is not None else np.ones((len(y), 1))
    b = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge)
    pen[0] = 0
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - p) - pen * b
        H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(pen)
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    eta = np.clip(X @ b, -30, 30)
    ll = float((y * eta - np.log1p(np.exp(eta))).sum())
    return ll, X.shape[1]


lg = []
for tk in lib.TASKS:
    m = np.nonzero((task == tk) & among & (FRONT >= 0))[0]
    y = suc[m]
    fd = np.where(FRONT[m] == 0, g0[m], g1[m])
    rd = np.where(FRONT[m] == 0, g1[m], g0[m])
    S, Fd, Rd = dummies(T["i"][m].astype(str)), dummies(fd), dummies(rd)
    FR_ = dummies(np.char.add(np.char.add(fd, ">"), rd))
    ll0, _ = fit(None, y)
    seq = [("scene", S), ("scene+front", np.column_stack([S, Fd])), ("scene+rear", np.column_stack([S, Rd])),
           ("scene+front+rear", np.column_stack([S, Fd, Rd])), ("scene+front x rear", np.column_stack([S, FR_])),
           ("front", Fd), ("rear", Rd), ("front x rear", FR_)]
    for name, X in seq:
        ll, k = fit(X, y)
        lg.append({"task": tk, "trips": len(m), "model": name, "params": k, "loglik": round(ll, 1),
                   "null_loglik": round(ll0, 1), "mcfadden_r2": round(1 - ll / ll0, 4)})
lib.write_csv(lib.TAB / "logit_blocks.csv", lg)
for r in sp:
    print(r)
for r in vs:
    print(r)
for r in lg:
    print(r["task"], r["model"], r["params"], r["mcfadden_r2"])
for r in fc:
    print(r)
