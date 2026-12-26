"""Controls (geo1m, stoch) and the closed final-stretch arms on the v4 v3-rows. Exploratory, no verdict."""
import collections, json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
from score4 import P3S, S2IB, V3_ROWS, compare, line, load, mean  # noqa: E402
key = lambda e: (e["name"], e["task"], e["i"], e["seat"])  # noqa: E731
E = [e for f in ("p3s", "p3s2") for k in range(3) for e in json.loads((H / f"{f}_{k}.json").read_text())]
for e in E: e.pop("log"); e["row"] = "F>L>F"; e["success"] = e["outcome"] == "success"
print("P3S, change only after the partner's second switch; whole F>L>F row (384 episodes)")
for v in ("own", "fresh", "stoch", "geo1m", "geo", "long"):
    Y = [e for e in E if e["variant"] == v]
    print(f"  {v:6s} n {len(Y)}", " ".join(f"{o} {mean(e['outcome'] == o for e in Y):.3f}" for o in ("success", "timeout", "collision", "detach")))
for v in ("fresh", "stoch", "geo1m", "geo", "long"):  # pairs of the same seed and scene
    a = {key(e): e["success"] for e in E if e["variant"] == v}; b = {key(e): e["success"] for e in E if e["variant"] == "own"}
    sc = sorted({k[1:3] for k in a}); M = np.array([[np.mean([a[s, *c, q] - float(b[s, *c, q]) for q in (0, 1)]) for c in sc] for s in P3S])
    rng = np.random.default_rng(0); B = [M[rng.integers(0, 4, 4)][:, rng.integers(0, len(sc), len(sc))].mean() for _ in range(4000)]
    print(f"    {v} - own {M.mean():+.3f} [{np.percentile(B, 2.5):+.3f}, {np.percentile(B, 97.5):+.3f}]")
F = [json.loads(x) for k in range(3) for x in open(H / f"final_{k}.jsonl")]
G, M = [f"S2GB_s{k}" for k in (60, 61, 64, 65)], ["P4MG_s84", "P4MG_s85"]
V = load("cand_v3") + F
print(collections.Counter(e["name"] for e in F))
print("PER ROW success / collision / detach / timeout")
for r in V3_ROWS:
    print(f"  {r:16s}", " | ".join(f"{a} " + " ".join(f"{mean(e['outcome'] == o for e in V if e['row'] == r and e['name'] in X):.2f}" for o in ("success", "collision", "detach", "timeout")) for a, X in (("S2IB", S2IB), ("S2GB", G), ("P3S", P3S), ("P4MG", M))))
for a, X, b, Y in (("S2GB", G, "S2IB", S2IB), ("S2GB", G, "P3S", P3S), ("P4MG", M, "P3S", P3S)):
    print(f"{a} (left) against {b} (right)")
    line("F>L>F success", compare(V, ("F>L>F",), lambda e: e["success"], X, Y))
    line("LEAD_side success", compare(V, ("follower", "leader>follower"), lambda e: e["success"], X, Y))
    line("success, 8 rows", compare(V, V3_ROWS, lambda e: e["success"], X, Y))
    line("timeouts, 8 rows", compare(V, V3_ROWS, lambda e: e["outcome"] == "timeout", X, Y))
    line("collisions, 8 rows", compare(V, V3_ROWS, lambda e: e["outcome"] == "collision", X, Y))
    line("detach, 8 rows", compare(V, V3_ROWS, lambda e: e["outcome"] == "detach", X, Y))
    line("clean drops, 8 rows", compare(V, V3_ROWS, lambda e: e["clean_drop"], X, Y))
