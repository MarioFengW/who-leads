"""P5H diagnosis (after the registered read, exploratory): where the timeouts stop, crawl, scene concentration, training curves."""
import csv, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[3] / "runs/rolecarry"
E = [e for k in range(4) for e in json.loads((H / f"p5h_end_{k}.json").read_text())]
arm = lambda e: e["name"][:3]  # noqa: E731
m = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
rng = np.random.default_rng(0)
for a in ("P3S", "P5C", "P5H"):
    Y = [e for e in E if arm(e) == a]; T = [e for e in Y if e["outcome"] == "timeout"]; N = len(Y)
    d = np.array([e["d_end"] for e in T])
    print(a, "n", N, {o: round(m([e["outcome"] == o for e in Y]), 3) for o in ("success", "timeout", "collision", "detach")})
    print("   timeouts per episode by final distance:", {f"{lo}-{hi}": round(float(np.sum((d >= lo) & (d < hi)) / N), 4) for lo, hi in ((0, .25), (.25, .27), (.27, .3), (.3, .4), (.4, .7), (.7, 1), (1, 1.5), (1.5, 99))})
    c = np.array([e["crawl_s"] for e in Y]); print("   crawl s: mean", c.mean().round(2), "share >=5 s", m(c >= 5), ">=15 s", m(c >= 15), "| success time", round(m([e["time"] for e in Y if e["outcome"] == "success"]), 2))
def mat(a, f):
    k = sorted({(e["row"], e["task"], e["i"]) for e in E}); s = ("72", "73", "78", "79"); M = {}
    for e in E:
        if arm(e) == a: M.setdefault((e["name"][-2:], e["row"], e["task"], e["i"]), []).append(f(e))
    return np.array([[m(M[(x,) + y]) for y in k] for x in s])
def pr(d):
    b = [d[rng.integers(0, 4, 4)][:, rng.integers(0, d.shape[1], d.shape[1])].mean() for _ in range(3000)]
    return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] seeds {d.mean(1).round(3)}"
near = lambda e: e["outcome"] == "timeout" and .25 <= e["d_end"] < 1.5  # noqa: E731
far = lambda e: e["outcome"] == "timeout" and e["d_end"] >= 1.5  # noqa: E731
F = dict(success=lambda e: e["outcome"] == "success", near_timeout=near, far_timeout=far, collision=lambda e: e["outcome"] == "collision", drop=lambda e: e["outcome"] == "detach")
for a, b in (("P5H", "P5C"), ("P5H", "P3S"), ("P5C", "P3S")):
    for n, f in F.items(): print(f"  {a}-{b} {n:13s}", pr(mat(a, f) - mat(b, f)))
X = {a: mat(a, near) for a in ("P3S", "P5C", "P5H")}
for a, b in (("P3S", "P5C"), ("P3S", "P5H"), ("P5C", "P5H")): print("near-timeout share per scene, correlation", a, b, np.corrcoef(X[a].mean(0), X[b].mean(0))[0, 1].round(2))
z = np.sort(X["P5H"].mean(0))[::-1]; print("P5H: share of near timeouts in the worst 10% / 25% of scenes", (z[:len(z)//10].sum() / z.sum()).round(2), (z[:len(z)//4].sum() / z.sum()).round(2))
print("by task", {a: {t: round(m([near(e) for e in E if arm(e) == a and e["task"] == t]), 3) for t in sorted({e["task"] for e in E})} for a in X})
print("TRAINING (mean of iterations)")
for c in ("success", "timeout", "detach", "collision", "std"):
    for a in ("P5C", "P5H"):
        L = np.array([[float(r[c]) for r in csv.DictReader(open(R / f"{a}_s{s}/log.csv"))] for s in (72, 73, 78, 79)])
        print(f"  {c:9s} {a}", [round(float(np.nanmean(L[:, i:i + 20])), 3) for i in range(3, 163, 20)], "seeds last 40", np.nanmean(L[:, -40:], 1).round(3))
