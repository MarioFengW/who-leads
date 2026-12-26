"""Start-of-episode push / pull: the learner-frame command a0 (+ = toward the partner, a push;
- = away, a pull) and a1 (sideways) over the first seconds, geo vs G_anneal on the same real-start
scenes (seed 5, k paired), grouped by G_anneal's outcome."""
import json
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
T0, T1 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0, float(sys.argv[2]) if len(sys.argv) > 2 else 3.0


def load(path):
    z = np.load(path, allow_pickle=True)
    m = json.loads(str(z["meta"]))
    t = z["t"]
    w = (t >= T0) & (t < T1)
    a = z["a"][w]
    # bar-centre displacement over the window in the learner's frame at T0 (x toward the partner)
    yaw = z["yaw"][w][0]
    u = np.array([np.cos(yaw), np.sin(yaw)])
    p = np.array([-u[1], u[0]])
    a0w = z["a_world"][w][0]
    s = 1.0 if np.linalg.norm(a[0, 0] * u + a[0, 1] * p - a0w) < np.linalg.norm(-a[0, 0] * u - a[0, 1] * p - a0w) else -1.0
    d = z["bar"][w][-1] - z["bar"][w][0]
    return m, a[:, 0].mean(), a[:, 1].mean(), float(d @ (s * u)), float(d @ (s * p))


rows = []
for k in range(48):
    g = load(D / f"skip0/geo/ep{k:04d}.npz")
    n = load(D / f"G_skip0/G_anneal/ep{k:04d}.npz")
    rows.append((k, n[0]["outcome"], g[0]["outcome"], g[1], n[1], g[3], n[3], g[2], n[2], n[0]["time"], n[0]["kind"]))
print(f"window {T0}-{T1} s; a0 + = push toward partner; dx = bar move along the learner axis")
for kind in ("success", "collision", "timeout"):
    R = [r for r in rows if r[1] == kind]
    if not R:
        continue
    A = np.array([r[3:9] for r in R])
    print(f"G_anneal {kind:9s} n={len(R):2d}  geo a0 {A[:,0].mean():+.2f}  ours a0 {A[:,1].mean():+.2f}"
          f" | geo dx {A[:,2].mean():+.2f} ours dx {A[:,3].mean():+.2f} | geo a1 {A[:,4].mean():+.2f} ours a1 {A[:,5].mean():+.2f}"
          f" | geo pushes (a0>0.2) {np.mean(A[:,0] > 0.2):.2f} ours {np.mean(A[:,1] > 0.2):.2f}")
print("per-scene (collisions): k, geo outcome, geo a0, ours a0, geo dx, ours dx, t_coll")
for r in rows:
    if r[1] == "collision":
        print(f"  k{r[0]:2d} geo {r[2]:9s} a0 {r[3]:+.2f} / {r[4]:+.2f}  dx {r[5]:+.2f} / {r[6]:+.2f}  t {r[9]:.1f} {r[10]}")
