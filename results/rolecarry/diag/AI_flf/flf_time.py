"""Where does the time of a timeout go? (own, P3S) and what decides crawl or finish at 1 m?"""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = [e for k in range(3) for e in json.loads((H / f"p3s_{k}.json").read_text()) if e["variant"] == "own" and e["t_sw2"]]
P = lambda e, p: np.array([r for r in e["log"] if r[1] == p])  # noqa: E731
for q in ("success", "timeout"):
    Y = [e for e in E if e["outcome"] == q]
    a = np.array([[e["t_sw1"], e["t_sw2"] - e["t_sw1"], e["time"] - e["t_sw2"]] for e in Y])
    print(f"{q}: median s in phase A/B/C {np.median(a, 0).round(1)}")
T = [e for e in E if e["outcome"] == "timeout"]
r = []
for e in T:
    z = P(e, 2); i = np.where(z[:, 5] < 1.5)[0]
    r.append(45 - z[i[0], 0] if len(i) else -1)
r = np.array(r)
print("timeouts by time left when 1.5 m from the goal (a success needs 6-8 s from there):", {k: round(float(v), 3) for k, v in (("never there", np.mean(r < 0)), ("< 8 s", np.mean((r >= 0) & (r < 8))), ("8-12 s", np.mean((r >= 8) & (r < 12))), (">= 12 s", np.mean(r >= 12)))})
X = []
for e in E:
    if e["outcome"] in ("success", "timeout"):
        z = P(e, 2); i = np.where(z[:, 5] < 1.0)[0]
        if len(i) and 45 - z[i[0], 0] >= 10:
            w = z[i[0]]; hd = np.asarray(w[15:17])
            X.append((e["outcome"] == "success", w[8], w[10], w[14], w[6], w[0] - e["t_sw2"], e["name"]))
print("episodes entering 1 m with >= 10 s left:", len(X), "success", round(np.mean([x[0] for x in X]), 2))
v = np.array([x[1] for x in X]); s = np.array([x[0] for x in X], float); o = np.array([x[2] for x in X]); h = np.array([x[3] for x in X])
for n, y, b in (("bar speed on entering 1 m", v, (0, .15, .25, .35, .45, 9)), ("own command size", o, (0, .3, .5, .7, .9, 2)), ("role head (partner leads)", h, (0, .2, .4, .6, 1.01))):
    print(f"  {n}:", "  ".join(f"{lo}-{hi}: n {((y >= lo) & (y < hi)).sum()} finish {s[(y >= lo) & (y < hi)].mean():.2f}" for lo, hi in zip(b, b[1:]) if ((y >= lo) & (y < hi)).any()))
print("  by seed", {n: round(np.mean([x[0] for x in X if x[6] == n]), 2) for n in sorted({x[6] for x in X})})
