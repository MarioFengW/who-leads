# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/18_b_vs_d.py
"""What does B's recipe change against its control D, and where: B against D with the same partner,
split by the seat (B or D starts at the front end, at the rear end, or the bar starts across).

Partners: every partner that is neither B nor D (A, C as designs; each script; each practice and
validation robot), and the partner families. For each task, partner and position: trips, success,
how the trips ended, how often the B or D robot itself hit, how often the bar came within 1 m of the
goal and how often it then settled; and the difference B minus D in success with a 95 % percentile
bootstrap over scenes (2000 draws, seed 18; scenes resampled, the same draw for B and for D).

Writes tables/b_vs_d.csv (one row per task, partner or family, position).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

T = lib.load_trips()
FR = np.load(lib.TAB / "front.npz")
FRONT = FR["front_seat"]
task, out = T["task"].astype(str), T["outcome"].astype(str)
e0, e1, g0, g1 = (T[k].astype(str) for k in ("end0", "end1", "g0", "g1"))
ev = T["end_event"].astype(str)
scene = T["i"]
gmin = T["goal_dist_min"]
MET = lib.meta()["met_in_training"]["B Lucas final"]
FAMNAME = {"A": "A (Ryan final)", "C": "C (Ryan control)", "RS": "Ryan scripts (all six)", "LS": "Lucas scripts (both)",
           "LP": "Lucas practice robots", "LH": "validation robots"}
rng = np.random.default_rng(18)
rows = []


def stats(mask_x, seat_x):
    """Counts for the trips in mask_x (boolean over all trips); seat_x = seat of the B or D robot."""
    n = int(mask_x.sum())
    if n == 0:
        return None
    o = out[mask_x]
    hit = np.array([o_ == "collision" and e.endswith(f"robot{s}") for o_, e, s in zip(o, ev[mask_x], seat_x[mask_x], strict=True)])
    reached = gmin[mask_x] <= 1.0
    return {"n": n, "success": float((o == "success").mean()), "collision": float((o == "collision").mean()),
            "detach": float((o == "detach").mean()), "timeout": float((o == "timeout").mean()),
            "own_hit": float(hit.mean()), "reached_1m": float(reached.mean()),
            "settled_of_reached": float(((o == "success") & reached).sum() / max(1, reached.sum()))}


def boot_diff(mb, md):
    """B minus D success, scenes resampled."""
    sb = np.zeros(64); nb = np.zeros(64); sd = np.zeros(64); nd = np.zeros(64)
    np.add.at(nb, scene[mb], 1); np.add.at(sb, scene[mb], out[mb] == "success")
    np.add.at(nd, scene[md], 1); np.add.at(sd, scene[md], out[md] == "success")
    use = np.flatnonzero((nb > 0) & (nd > 0))
    if len(use) < 5:
        return float("nan"), float("nan"), len(use)
    idx = use[rng.integers(0, len(use), (2000, len(use)))]
    d = sb[idx].sum(1) / nb[idx].sum(1) - sd[idx].sum(1) / nd[idx].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi), len(use)


def partner_masks(X):
    """For design X (B or D): seat of X, and for each partner key the mask of its trips."""
    x0, x1 = g0 == X, g1 == X
    other_g = np.where(x0, g1, g0)
    other_e = np.where(x0, e1, e0)
    mixed = (x0 ^ x1) & ~np.isin(other_g, ("B", "D"))
    seat = np.where(x0, 0, 1)
    return mixed, seat, other_g, other_e


PB = partner_masks("B")
PD = partner_masks("D")
partners = []
for fam in ("A", "C", "RS", "LS", "LP", "LH"):
    partners.append(("family", fam, FAMNAME[fam]))
ids = sorted({e for e, g in zip(np.concatenate([e0, e1]), np.concatenate([g0, g1]), strict=True) if g in ("RS", "LS", "LP", "LH")})
for e in ids:
    partners.append(("partner", e, e))

for tk in lib.TASKS:
    for kind, key, name in partners:
        sel = {}
        for X, (mixed, seat, og, oe) in (("B", PB), ("D", PD)):
            m = mixed & (task == tk) & ((og == key) if kind == "family" else (oe == key))
            sel[X] = (m, seat)
        if not sel["B"][0].any():
            continue
        for pos in ("all", "front", "rear", "across"):
            mm = {}
            for X in ("B", "D"):
                m, seat = sel[X]
                if pos == "front":
                    m = m & (FRONT == seat)
                elif pos == "rear":
                    m = m & (FRONT >= 0) & (FRONT != seat)
                elif pos == "across":
                    m = m & (FRONT < 0)
                mm[X] = m
            sb, sd = stats(mm["B"], sel["B"][1]), stats(mm["D"], sel["D"][1])
            if sb is None or sd is None:
                continue
            lo, hi, ns = boot_diff(mm["B"], mm["D"])
            met = (key in MET) or (kind == "family" and FAMNAME[key].startswith("Lucas practice") and "Lucas practice robot" in MET)
            row = {"task": tk, "kind": kind, "partner": key, "name": name, "position": pos, "scenes": ns,
                   "B_met_in_training": int(bool(met)) if kind == "partner" or key == "LP" else (0 if key != "LS" else -1)}
            for X, s in (("B", sb), ("D", sd)):
                row.update({f"{k}_{X}": (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
            row.update(diff=round(sb["success"] - sd["success"], 4), lo95=round(lo, 4), hi95=round(hi, 4))
            rows.append(row)

# B's practice robots are met in training by group name; mark their single rows too
for r in rows:
    if r["kind"] == "partner" and r["partner"].startswith(("GB_g", "GP_")):
        r["B_met_in_training"] = 1
lib.write_csv(lib.TAB / "b_vs_d.csv", rows)
print(len(rows), "rows -> tables/b_vs_d.csv")
for r in rows:
    if r["task"] == "T1" and r["position"] in ("all", "front", "rear"):
        print(r["task"], r["name"], r["position"], "B", r["success_B"], "D", r["success_D"], "diff", r["diff"], [r["lo95"], r["hi95"]],
              "to", r["timeout_B"], r["timeout_D"], "hit", r["own_hit_B"], r["own_hit_D"], "settle", r["settled_of_reached_B"], r["settled_of_reached_D"])
