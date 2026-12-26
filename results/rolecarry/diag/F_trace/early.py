"""Early failures from the real start: per episode, the first seconds of commands, turn, speed and
force, for the learner and for geo on the same episode k."""
import json, sys
from pathlib import Path
import numpy as np

def load(folder):
    out = {}
    for f in sorted(Path(folder).glob("ep*.npz")):
        z = np.load(f); m = json.loads(str(z["meta"])); out[m["k"]] = (m, z)
    return out

root = Path(sys.argv[1]); subj = sys.argv[2]
L, G = load(root / subj), load(root / "geo")
rows = []
for k, (m, z) in L.items():
    if m["outcome"] not in ("detach", "collision"):
        continue
    n = len(z["t"])
    a = z["a"]; yr = np.abs(np.diff(np.unwrap(z["yaw"]))) / 0.04
    i_peak = int(np.argmax(z["f_own"])) if m["outcome"] == "detach" else n - 1
    gm, gz = G[k]
    gy = np.abs(np.diff(np.unwrap(gz["yaw"]))) / 0.04
    m2 = min(n, len(gz["t"]))
    rows.append((k, m["task"], m["kind"], round(m["time"], 1), round(m["start_skip"], 2),
                 np.round(np.abs(a).mean(0), 2).tolist(), round(float((np.abs(a) > .98).mean()), 2),
                 round(float(yr.mean()), 2), round(float(gy[:m2].mean()), 2),
                 round(float(z["speed"].mean()), 2), round(float(gz["speed"][:m2].mean()), 2),
                 round(float(z["f_own"].max()), 1), round(float(z["f_partner"].max()), 1),
                 round(float(gz["f_own"][:m2].max()), 1), gm["outcome"], round(m["progress_m"], 2)))
print("k task kind t skip |a| sat yawrate(geo) speed(geo) Fown Fpar Fgeo geo_outcome progress")
for r in rows:
    print(*r)
arr = np.array([[r[7], r[8], r[9], r[10]] for r in rows])
print("MEAN yawrate %.2f geo %.2f | speed %.2f geo %.2f" % tuple(arr.mean(0)))
