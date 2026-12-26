"""Phase B (the partner leads the longer way): why is it twice as long in the episodes that time out? (own, P3S)"""
import collections, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = [e for k in range(3) for e in json.loads((H / f"p3s_{k}.json").read_text()) if e["variant"] == "own" and e["t_sw2"]]
P = lambda e, p: np.array([r for r in e["log"] if r[1] == p])  # noqa: E731
R = []
for e in E:
    z = P(e, 1)
    d = np.hypot(*np.diff(z[:, 2:4], axis=0).T)
    R.append(dict(sc=(e["task"], e["i"]), ok=e["outcome"], b=e["t_sw2"] - e["t_sw1"], path=d.sum(), slow=0.2 * np.sum(z[:, 8] < 0.05), slowish=0.2 * np.sum(z[:, 8] < 0.15), v=z[:, 8].mean(),
                  partner=z[:, 12].mean(), own=z[:, 10].mean(), force=z[:, 13].mean(), role=z[:, 14].mean(), clr=np.median(z[:, 6]), back=max(0, z[:, 4].max() - z[0, 4])))
f = lambda Y, k: np.median([r[k] for r in Y])  # noqa: E731
for q in ("success", "timeout", "collision"):
    Y = [r for r in R if r["ok"] == q]
    print(f"{q:9s} n {len(Y):3d}", " ".join(f"{k} {f(Y, k):.2f}" for k in ("b", "path", "v", "slow", "slowish", "partner", "own", "force", "role", "clr", "back")))
b = np.array([r["b"] for r in R]); sc = sorted({r["sc"] for r in R}); m = {s: np.mean([r["b"] for r in R if r["sc"] == s]) for s in sc}
print("variance of phase B length explained by the scene:", round(1 - np.mean([(r["b"] - m[r["sc"]]) ** 2 for r in R]) / b.var(), 2))
T = {s: np.mean([r["ok"] == "timeout" for r in R if r["sc"] == s]) for s in sc}
print("scenes by mean phase B length: timeouts share", [(lo, hi, len(X), round(float(np.mean(X)), 2)) for lo, hi in ((4, 9), (9, 14), (14, 20), (20, 40)) for X in [[T[s] for s in sc if lo <= m[s] < hi]] if X])
print("all episodes, phase B seconds:", np.percentile(b, [10, 25, 50, 75, 90]).round(1), "path/ideal at 0.4 m/s:", round(float(np.median([r['path'] / 0.4 for r in R])), 1))
cl = lambda a, lo, hi: (a >= lo) & (a < hi)  # noqa: E731
A = np.concatenate([P(e, 1) for e in E if e["outcome"] == "timeout"]); S = np.concatenate([P(e, 1) for e in E if e["outcome"] == "success"])
for n, Z in (("timeout", A), ("success", S)):
    print(n, "phase B by clearance (m): share of time / bar speed / partner size / own size:", "  ".join(f"{lo}-{hi}: {np.mean(c):.2f}/{Z[c, 8].mean():.2f}/{Z[c, 12].mean():.2f}/{Z[c, 10].mean():.2f}" for lo, hi in ((0, .15), (.15, .3), (.3, .6), (.6, 5)) for c in [cl(Z[:, 6], lo, hi)] if c.sum() > 5))
