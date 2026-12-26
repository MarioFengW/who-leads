"""How a base approaches the obstacle it hits: clearance, speed toward it and the command, over the
last seconds of each collision episode (own base hits only), plus the same numbers for the
closest approach in successful episodes.

usage: approach.py TRACE_DIR SUBJECT [N_SHOW]
"""

import glob
import json
import sys

import numpy as np

from who_leads.envs.tidycarry.scene import Scene, _shape_distance

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from who_hit import base_points  # noqa: E402

d, subj = sys.argv[1], sys.argv[2]
n_show = int(sys.argv[3]) if len(sys.argv) > 3 else 6
eps = {m["k"]: m for m in json.load(open(f"{d}/episodes.json")) if m["subject"] == subj}
files = sorted(glob.glob(f"{d}/{subj}/*.replay.json"))
shown = 0
rows = {"collision": [], "success": []}
for i, f in enumerate(files):
    r = json.load(open(f))
    if r["outcome"] not in rows:
        continue
    seat = eps[i]["seat"]
    tr = np.load(f.replace(".replay.json", ".npz"))
    scene = Scene.from_json(r["scene"])
    shapes = scene.all_walls() + scene.obstacles
    fr = r["frames"]
    t = np.array([x["t"] for x in fr])
    pos = np.array([[x["robots"][seat]["x"], x["robots"][seat]["y"]] for x in fr])
    clr = np.array(
        [
            _shape_distance(
                base_points(
                    x["robots"][seat]["x"], x["robots"][seat]["y"], x["robots"][seat]["yaw"]
                ),
                shapes,
            ).min()
            for x in fr
        ]
    )
    # speed toward the nearest surface = -d clearance / dt
    closing = -np.gradient(clr, t)
    vel = np.linalg.norm(np.gradient(pos, t, axis=0), axis=1)
    j = int(np.argmin(clr)) if r["outcome"] == "success" else len(fr) - 1

    # clearance 1 s and 2 s before
    def at(dt):
        k = int(np.searchsorted(t, t[j] - dt))
        return clr[k], closing[k], vel[k]

    rows[r["outcome"]].append([clr[j], *at(0.5), *at(1.0), *at(2.0)])
    if r["outcome"] == "collision" and shown < n_show:
        shown += 1
        print(f"ep{i:04d} {r['scene']['task']} t_end {t[-1]:.1f}s")
        ta = tr["t"]
        for back in (3.0, 2.0, 1.5, 1.0, 0.5, 0.2, 0.0):
            k = int(np.searchsorted(t, t[-1] - back))
            ka = min(int(np.searchsorted(ta, t[k])), len(ta) - 1)
            a = tr["a"][ka]
            print(
                f"   -{back:.1f}s clear {clr[k]:5.2f} m  closing {closing[k]:+.2f} m/s  speed {vel[k]:.2f}"
                f"  a=({a[0]:+.2f},{a[1]:+.2f},{a[2]:+.2f})  f_own {tr['f_own'][ka]:5.1f}"
            )
for k, v in rows.items():
    if v:
        v = np.array(v)
        print(
            f"{k:9s} n={len(v):2d}  min-clear {v[:, 0].mean():.2f} | -0.5s clr {v[:, 1].mean():.2f} close {v[:, 2].mean():+.2f} | "
            f"-1s clr {v[:, 4].mean():.2f} close {v[:, 5].mean():+.2f} | -2s clr {v[:, 7].mean():.2f} close {v[:, 8].mean():+.2f}"
        )
