# Run: ~/agent-workbench/worktrees/who-leads/unified-env/.venv/bin/python ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/03_sides.py
"""Which side of each obstacle decision every trip passed, re-implemented in numpy from the rule in
routes.DecisionTracker (a decision is passed at the first recorded point level with or beyond the
cluster centre along start->goal; side = sign of the lateral offset there, exactly 0 -> right).
This is a second, independent count: it does not import the arena code. It is checked against
arena_sides.csv (all six numbers of every line).

Writes tables/sides.npz (per trip: side at decision 0..3, +1 right / -1 left / 0 not reached or no
such decision), tables/decisions.csv (one row per trip and decision of its scene) and
tables/checks_03.json.

Extra definitions of this analysis (not Ryan's):
- shorter side of a decision = the side with the smaller route length (dec_cost); equal -> none.
- lean: while the bar centre is between 2.5 m before the cluster centre and the centre (along the
  trip) and the earlier decisions are passed, its side of the line through the cluster centre along
  the trip direction, counted only when it is at least 0.3 m off that line. changed_side = the
  sequence of leans, with the side finally passed appended, changes sign at least once.
- backed_m: how far the bar centre moved back along the trip direction inside that window.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import lib  # noqa: E402

SC = lib.scenes()
T = lib.load_trips()
XY, OFF = lib.load_paths()
XY = XY.astype(np.float64)
n = len(T["task"])
sides = np.zeros((n, 4), np.int8)
rows = []
for k in range(n):
    sc = SC[str(T["task"][k])][int(T["i"][k])]
    rt = sc["route"]
    nd = rt["n_decisions"]
    if nd == 0:
        continue
    p = XY[OFF[k]:OFF[k + 1]]
    u, r = np.asarray(sc["u"]), np.asarray(sc["r"])
    cen = np.asarray(rt["centers"])
    passed_at = []
    for j in range(nd):
        rel = p - cen[j]
        al, la = rel @ u, rel @ r
        idx = np.nonzero(al >= 0)[0]
        side, kpass = 0, -1
        if len(idx):
            kpass = int(idx[0])
            side = int(np.sign(la[kpass])) or 1
        sides[k, j] = side
        passed_at.append(kpass)
        cl, cr = rt["dec_cost"][j]
        shorter = -1 if cl < cr else (1 if cr < cl else 0)
        longer = int(rt["longer_side"][j])
        # approach window: after the previous decision was passed, from 2.5 m before the centre
        k0 = 0 if j == 0 else (passed_at[j - 1] if passed_at[j - 1] >= 0 else len(p))
        k1 = kpass if kpass >= 0 else len(p)
        w = np.arange(k0, k1)
        w = w[(al[w] >= -2.5)]
        lean = np.sign(la[w]) * (np.abs(la[w]) >= 0.3)
        seq = [int(x) for x in lean if x != 0]
        if side:
            seq.append(side)
        flips = sum(1 for x, y in zip(seq[:-1], seq[1:], strict=True) if x != y)
        backed = float(np.maximum(-np.diff(al[w]), 0).sum()) if len(w) > 1 else 0.0
        rows.append({
            "trip": k, "task": str(T["task"][k]), "i": int(T["i"][k]), "j": j, "side": side,
            "shorter_side": shorter, "longer_side": longer,
            "rel_cost_gap": round(abs(cl - cr) / min(cl, cr), 4),
            "took_shorter": int(side != 0 and side == shorter), "reached_window": int(len(w) > 0),
            "changed_side": int(flips >= 1), "flips": flips, "backed_m": round(backed, 3),
            "t_pass": round(kpass * lib.DT, 1) if kpass >= 0 else -1,
            "first_lean": seq[0] if seq else 0,
        })
np.savez_compressed(lib.TAB / "sides.npz", sides=sides)
lib.write_csv(lib.TAB / "decisions.csv", rows)

# ---- check against arena_sides.csv ----------------------------------------------------------------
ref = lib.read_csv(lib.ARENA_OUT / "arena_sides.csv")
cnt = defaultdict(lambda: defaultdict(int))
insist = {"R_insists", "R_switch_A", "R_switch_B"}
for k in range(n):
    e0, e1 = str(T["end0"][k]), str(T["end1"][k])
    for seat, (row, col) in enumerate(((e0, e1), (e1, e0))):
        if col not in insist:
            continue
        task = str(T["task"][k])
        sc = SC[task][int(T["i"][k])]
        c = cnt[(task, row, col, str(seat))]
        ok = str(T["outcome"][k]) == "success"
        c["n_all"] += 1
        c["success_all"] += ok
        nd = sc["route"]["n_decisions"]
        if nd > 0:
            fol = all(sides[k, j] == int(sc["route"]["longer_side"][j]) for j in range(nd))
            c["n_choice"] += 1
            c["success_choice"] += ok
            c["followed_choice"] += fol
            c["followed_success_choice"] += fol and ok
names = ("n_all", "success_all", "n_choice", "success_choice", "followed_choice", "followed_success_choice")
same = sum(all(int(row[x]) == cnt[(row["task"], row["row_id"], row["col_id"], row["row_seat"])][x] for x in names) for row in ref)
res = {"arena_sides_lines": len(ref), "lines_equal_to_recount": same, "lines_different": len(ref) - same,
       "scenes_with_choice": {t: sum(s["route"]["n_decisions"] > 0 for s in SC[t]) for t in lib.TASKS},
       "decisions_per_scene": {t: np.bincount([s["route"]["n_decisions"] for s in SC[t]], minlength=5).tolist() for t in lib.TASKS},
       "decision_rows": len(rows)}
(lib.TAB / "checks_03.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
