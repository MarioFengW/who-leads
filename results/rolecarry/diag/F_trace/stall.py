"""Anatomy of the last 5 s of traced episodes: where the bar centre, both bases and both bar ends sit
relative to the goal, and what the learner commands there."""
import json, math, sys
from pathlib import Path
import numpy as np

def analyse(folder, outcome="timeout", last_s=5.0):
    rows = []
    for f in sorted(Path(folder).glob("ep*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"]))
        if m["outcome"] != outcome:
            continue
        rp = json.loads(f.with_suffix(".replay.json").read_text())
        goal = np.asarray(rp["scene"]["goal"], float)
        fr = rp["frames"][-1]
        seat = m["seat"]
        own, par = fr["robots"][seat], fr["robots"][1 - seat]
        bar = np.asarray(fr["bar"]["pos"][:2]); w, x, y, zq = fr["bar"]["quat"]
        yaw = math.atan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
        ax = np.array([math.cos(yaw), math.sin(yaw)])
        # own bar frame: x from own end toward partner
        if np.dot(np.array([par["x"], par["y"]]) - [own["x"], own["y"]], ax) < 0:
            ax = -ax
        lat = np.array([-ax[1], ax[0]])
        off = goal - bar
        n = int(last_s / 0.04)
        t = z["t"]; aw = z["a_world"][-n:]; a = z["a"][-n:]
        gdir = goal - z["bar"][-n:]; gdir = gdir / np.linalg.norm(gdir, axis=1, keepdims=True)
        cosg = np.sum(aw * gdir, 1) / (np.linalg.norm(aw, axis=1) + 1e-9)
        rows.append(dict(
            k=m["k"], task=m["task"], e=round(float(np.linalg.norm(off)), 2),
            off_along=round(float(off @ ax), 2), off_lat=round(float(off @ lat), 2),
            own_base=round(float(np.hypot(own["x"] - goal[0], own["y"] - goal[1])), 2),
            par_base=round(float(np.hypot(par["x"] - goal[0], par["y"] - goal[1])), 2),
            aw=round(float(np.linalg.norm(aw, axis=1).mean()), 3),
            aw_mean=round(float(np.linalg.norm(aw.mean(0))), 3),
            cos_goal=round(float(cosg.mean()), 2), a_abs=np.round(np.abs(a).mean(0), 2).tolist(),
            a_mean=np.round(a.mean(0), 2).tolist(), v=round(float(z["speed"][-n:].mean()), 3),
            yawrate=round(float(np.abs(np.diff(np.unwrap(z["yaw"][-n:]))).mean() / 0.04), 3)))
    return rows

if __name__ == "__main__":
    rows = analyse(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "timeout")
    for r in rows:
        print(r)
    keys = ["e", "off_along", "off_lat", "own_base", "par_base", "aw", "aw_mean", "cos_goal", "v", "yawrate"]
    print("MEAN", {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys},
          "abs_along", round(float(np.mean([abs(r["off_along"]) for r in rows])), 2),
          "abs_lat", round(float(np.mean([abs(r["off_lat"]) for r in rows])), 2))
