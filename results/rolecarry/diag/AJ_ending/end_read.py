import collections, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = [e for k in range(3) for e in json.loads((H / f"pool_{k}.json").read_text())]
G = {(e["arm"], e["mode"], e["n"]): e for e in E}
rng = np.random.default_rng(0)
m = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
def boot(x):
    x = np.asarray(x, float); b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(4000)]
    return f"{x.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] n {len(x)}"
print("TRAINING POOL, whole episodes")
for a, q in (("S2IB", "own"), ("S2GB", "own"), ("P3S", "own"), ("P3S", "nudge")):
    Y = [e for e in E if e["arm"] == a and e["mode"] == q]
    c = [s for e in Y for s in e["spells"]]
    print(f"  {a:5s}{q:6s}", " ".join(f"{o} {m([e['out'] == o for e in Y]):.3f}" for o in ("success", "collision", "detach", "timeout")), f"| return {m([e['ret'] for e in Y]):+.3f} | episodes with a crawl {m([bool(e['spells']) for e in Y]):.3f}, crawl s per such episode {sum(s['s'] for s in c) / max(1, sum(bool(e['spells']) for e in Y)):.1f}, episodes crawling >= 5 s {m([sum(s['s'] for s in e['spells']) >= 5 for e in Y]):.3f}")
    X = [e for e in Y if e["out"] == "collision"]
    print("        collisions by distance to goal:", {f"<{b}": round(sum(lo <= e["d_end"] < b for e in X) / len(Y), 4) for lo, b in ((0, 1), (1, 2), (2, 99))}, "| by leader:", {n: round(sum(e["lead_end"] == v for e in X) / len(Y), 4) for n, v in (("partner leads", True), ("partner does not", False))})
P = [e for e in E if e["arm"] == "P3S" and e["mode"] == "own"]
c = [s for e in P for s in e["spells"] if s["s"] >= 1.0]
print("P3S crawls of 1 s or more:", len(c), "how they end:", {k: round(v / len(c), 2) for k, v in collections.Counter(s["end"] for s in c).items()}, "median length", round(float(np.median([s["s"] for s in c])), 1), "clearance at the start", np.percentile([s["clr"] for s in c], [10, 50, 90]).round(2), "distance", np.percentile([s["d"] for s in c], [10, 50, 90]).round(2))
print("  start: role head", round(m([s["head"] for s in c]), 2), "partner family", dict(collections.Counter(("leader", "steer", "assist", "passive", "hesit")[s["fam"]] + ("/silent" if s["silent"] else "") for s in c)))
print("NUDGE against own, same episodes, from the first crawl on, unchanged reward")
K = [e["n"] for e in P if e["t_c"] is not None]
print("  same first-crawl time:", m([abs(G["P3S", "nudge", n]["t_c"] - G["P3S", "own", n]["t_c"]) < 1e-9 for n in K]))
print("  return from there: own", round(m([G["P3S", "own", n]["ret_c"] for n in K]), 2), "nudge", round(m([G["P3S", "nudge", n]["ret_c"] for n in K]), 2), "| difference", boot([G["P3S", "nudge", n]["ret_c"] - G["P3S", "own", n]["ret_c"] for n in K]))
for o in ("success", "collision", "detach", "timeout"):
    print(f"  {o:9s} own {m([G['P3S', 'own', n]['out'] == o for n in K]):.3f} nudge {m([G['P3S', 'nudge', n]['out'] == o for n in K]):.3f}")
L = [n for n in K if sum(s["s"] for s in G["P3S", "own", n]["spells"]) >= 5]
print("  only episodes with >= 5 s of crawl (chosen by own, so biased for the nudge):", boot([G["P3S", "nudge", n]["ret_c"] - G["P3S", "own", n]["ret_c"] for n in L]))
print("S2GB - S2IB, same scenes and partners:", {o: boot([float(G["S2GB", "own", n]["out"] == o) - float(G["S2IB", "own", n]["out"] == o) for n in range(1536)]) for o in ("success", "collision", "timeout")})
