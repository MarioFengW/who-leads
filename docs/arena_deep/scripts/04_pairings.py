# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/04_pairings.py
"""Per-pairing distributions of the trip measures, for successes and for each kind of failure, and
same-scene comparisons of how strangers move against pairs of the same design.

Pair classes: "A-A own" (a run with its own copy), "A-A" (two different runs of A), "A-B", ...;
"A+R_leads" (a design with one script or robot, by partner id) and "A+LH" (with a partner family).

Writes tables/pairing_outcomes.csv, tables/pairing_measures.csv (long: task, class, outcome,
measure, n, mean, p10, p25, p50, p75, p90) and tables/paired_moves.csv (scene-paired differences
between two pair classes on successful trips, with a bootstrap over scenes, 4000 draws, seed 1).
"""
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

T = lib.load_trips()
n = len(T["task"])
D = lib.DESIGNS
g0, g1 = T["g0"].astype(str), T["g1"].astype(str)
e0, e1 = T["end0"].astype(str), T["end1"].astype(str)
task, out = T["task"].astype(str), T["outcome"].astype(str)


def classes(k):
    """All pair classes trip k belongs to."""
    a, b = g0[k], g1[k]
    res = []
    if a in D and b in D:
        lab = lib.pair_label(a, b)
        res.append(lab + (" own" if e0[k] == e1[k] else ""))
    else:
        d, o, oid = (a, b, e1[k]) if a in D else (b, a, e0[k])
        res += [f"{d}+{oid}", f"{d}+{o}"]
    return res


CLS = [classes(k) for k in range(n)]
by = defaultdict(list)
for k in range(n):
    for c in CLS[k]:
        by[(task[k], c)].append(k)
by = {k: np.asarray(v) for k, v in by.items()}

MEAS = ["time", "arrive_s", "path_m", "eff_straight", "eff_route", "detour_ratio", "mean_speed", "move_speed",
        "peak_speed", "still_s", "still_pre_s", "back_route_m", "back_u_m", "heading_sum_deg", "lat_absmax",
        "touch_count", "contact_time", "prog_route_end", "prog_route_max", "goal_dist_end", "end_speed",
        "pre_speed", "turn_end_deg", "clear_end"]
V = {m: T[m].astype(float) for m in MEAS if m in T}
with np.errstate(divide="ignore", invalid="ignore"):
    V["eff_straight"] = T["straight_m"] / T["path_m"]  # 1 = a straight line
    V["eff_route"] = T["route_m"] / T["path_m"]  # 1 = as short as the route map's route (0.25 m margin)
    V["detour_ratio"] = T["path_m"] / T["route_m"]
    V["move_speed"] = T["path_m"] / np.maximum(T["time"] - T["still_s"], 1e-9)  # speed while moving

orows, mrows = [], []
for (tk, c), idx in sorted(by.items()):
    cnt = Counter(out[idx])
    N = len(idx)
    orows.append({"task": tk, "class": c, "n": N, **{o: cnt.get(o, 0) for o in ("success", "collision", "detach", "timeout")},
                  **{o + "_share": round(cnt.get(o, 0) / N, 4) for o in ("success", "collision", "detach", "timeout")},
                  "fail_time_median": round(float(np.median(T["time"][idx][out[idx] != "success"])), 2) if (out[idx] != "success").any() else ""})
    for o in ("success", "collision", "detach", "timeout"):
        sub = idx[out[idx] == o]
        if len(sub) == 0:
            continue
        for m in MEAS:
            v = V[m][sub]
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            q = np.percentile(v, [10, 25, 50, 75, 90])
            mrows.append({"task": tk, "class": c, "outcome": o, "measure": m, "n": len(v), "mean": round(float(v.mean()), 4),
                          **{f"p{p}": round(float(x), 4) for p, x in zip((10, 25, 50, 75, 90), q, strict=True)}})
lib.write_csv(lib.TAB / "pairing_outcomes.csv", orows)
lib.write_csv(lib.TAB / "pairing_measures.csv", mrows)

# ---- same scenes: does a mixed pair move differently when both succeed? --------------------------
rng = np.random.default_rng(1)
PM = ["arrive_s", "time", "path_m", "detour_ratio", "mean_speed", "move_speed", "still_pre_s", "back_route_m",
      "heading_sum_deg", "lat_absmax", "touch_count"]
COMP = [("A-B", "A-A"), ("A-B", "B-B"), ("A-B", "A-A own"), ("A-B", "B-B own"), ("A-D", "A-A"), ("A-D", "D-D"),
        ("B-D", "B-B"), ("B-D", "D-D"), ("A-C", "A-A"), ("B-C", "B-B"), ("A-A", "A-A own"), ("B-B", "B-B own"),
        ("D-D", "D-D own"), ("A-A", "B-B"), ("A-A own", "B-B own"), ("A+LH", "A-A"), ("B+LH", "B-B"), ("A+L_firm", "A-A"),
        ("B+L_firm", "B-B"), ("B+R_leads", "B-B"), ("B+R_follows", "B-B"), ("A+R_leads", "A-A"), ("A+R_follows", "A-A")]
prow = []
for tk in lib.TASKS:
    for c1, c2 in COMP:
        if (tk, c1) not in by or (tk, c2) not in by:
            continue
        i1, i2 = by[(tk, c1)], by[(tk, c2)]
        s1, s2 = i1[out[i1] == "success"], i2[out[i2] == "success"]
        sc1, sc2 = T["i"][s1], T["i"][s2]
        common = np.intersect1d(sc1, sc2)
        for m in PM:
            a = np.array([np.nanmean(V[m][s1[sc1 == s]]) for s in common])
            b = np.array([np.nanmean(V[m][s2[sc2 == s]]) for s in common])
            d = a - b
            ok = np.isfinite(d)
            d, a, b = d[ok], a[ok], b[ok]
            if len(d) < 5:
                continue
            boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            prow.append({"task": tk, "class_1": c1, "class_2": c2, "measure": m, "scenes": len(d),
                         "trips_1": int(np.isin(sc1, common).sum()), "trips_2": int(np.isin(sc2, common).sum()),
                         "mean_1": round(float(a.mean()), 4), "mean_2": round(float(b.mean()), 4),
                         "diff": round(float(d.mean()), 4), "lo95": round(float(lo), 4), "hi95": round(float(hi), 4),
                         "share_scenes_1_larger": round(float((d > 0).mean()), 3)})
lib.write_csv(lib.TAB / "paired_moves.csv", prow)
print(len(orows), len(mrows), len(prow))
