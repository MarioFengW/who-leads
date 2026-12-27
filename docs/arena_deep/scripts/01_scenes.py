# Run: source ~/agent-workbench/scratch/who-leads/poster/arena-dev/env.sh && $PY ~/agent-workbench/scratch/who-leads/orch/arena_deep/scripts/01_scenes.py
"""Rebuild the 3 x 64 scenes of key 2026 exactly as the arena runner does (run.scenes_of) and Ryan's
route map of each (agents.ROUTES, the same object sides.py uses). Builds scenes and route fields
only: no env is created, nothing is stepped.

Writes tables/scenes_2026.json (geometry, route info) and tables/scene_fields_2026.npz (per scene:
field 0 = shortest route distance to the goal, and the clearance field; 0.1 m cells).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

ARENA = Path.home() / "agent-workbench/worktrees/who-leads/arena"
sys.path.insert(0, str(ARENA / "experiments/arena"))
OUT = Path.home() / "agent-workbench/scratch/who-leads/orch/arena_deep/tables"

from agents import ROUTES, forced_sides  # noqa: E402
from run import PARAMS, scenes_of  # noqa: E402

from who_leads.rolecarry import routes as R  # noqa: E402

KEY, N = 2026, 64
out, fields = {}, {}
for task in ("T1", "T4", "T8"):
    rows = []
    for i, sc in enumerate(scenes_of(task, N, KEY)):
        rm = ROUTES.get(sc)
        u, r = rm.u, rm.r
        start, goal = np.asarray(sc.start_center, float), np.asarray(sc.goal, float)
        trip = float(np.hypot(*(goal - start)))
        # every cluster of obstacles (Ryan's clusters), with the route length on either side
        free = None
        for margin, min_yaws in R.FREE_PASSES:
            fm = R.free_mask(sc, PARAMS, R.CELL, margin, min_yaws)
            g, s = R._nearest_free(fm, sc.goal, R.CELL), R._nearest_free(fm, sc.start_center, R.CELL)
            if g is None or s is None:
                continue
            base = R.geodesic(fm, g, R.CELL)
            if math.isfinite(float(base[s])):
                free = fm
                break
        cl = []
        for group in R.clusters(sc.obstacles):
            shapes = [sc.obstacles[k] for k in group]
            c = R.cluster_center(shapes)
            along, lat = float((c - start) @ u), float((c - start) @ r)
            costs = [None, None]
            if free is not None and 0.0 < along < trip:
                for k, side in enumerate((-1, 1)):
                    wall = R._wall_cells(sc, shapes, side, r, R.CELL)
                    v = float(R.geodesic(free & ~wall, g, R.CELL)[s])
                    costs[k] = v if math.isfinite(v) else None
            cl.append({"members": list(group), "center": c.tolist(), "along": along, "lat": lat,
                       "cost_left": costs[0], "cost_right": costs[1],
                       "half_width_r": max(R.support_extent(sh, r) + abs(float((np.asarray(sh.center) - c) @ r)) for sh in shapes)})
        fs = forced_sides("detour_strong", rm)
        rows.append({
            "i": i, "seed": sc.seed, **sc.to_json(),
            "trip_m": trip, "u": u.tolist(), "r": r.tolist(),
            "robot0_start": (start - PARAMS.grasp_offset * np.array((math.cos(sc.start_yaw), math.sin(sc.start_yaw)))).tolist(),
            "robot1_start": (start + PARAMS.grasp_offset * np.array((math.cos(sc.start_yaw), math.sin(sc.start_yaw)))).tolist(),
            "route": {
                "n_decisions": rm.n_decisions, "decisions": [list(d) for d in rm.decisions],
                "centers": [rm.center(j).tolist() for j in range(rm.n_decisions)],
                "dec_cost": rm.dec_cost.tolist(), "start_cost": rm.start_cost, "margin": rm.margin,
                "longer_side": [fs[j] for j in range(rm.n_decisions)],
            },
            "clusters": cl,
        })
        fields[f"{task}_{i}_f0"] = np.asarray(rm.fields[0], np.float32)
        fields[f"{task}_{i}_clear"] = np.asarray(rm.fields[rm.clear_id], np.float32)
        print(task, i, sc.seed, "dec", rm.n_decisions, "route %.2f straight %.2f" % (rm.start_cost, trip), flush=True)
    out[task] = rows
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "scenes_2026.json").write_text(json.dumps({"key": KEY, "params": {
    "base_length": PARAMS.base_length, "base_width": PARAMS.base_width, "bar_length": PARAMS.bar_length,
    "bar_width": PARAMS.bar_width, "grasp_offset": PARAMS.grasp_offset, "success_radius": PARAMS.success_radius,
    "max_speed": PARAMS.max_speed, "decision_dt": PARAMS.decision_dt, "cell": R.CELL}, "scenes": out}, indent=1))
np.savez_compressed(OUT / "scene_fields_2026.npz", **fields)
print("wrote", OUT / "scenes_2026.json")
