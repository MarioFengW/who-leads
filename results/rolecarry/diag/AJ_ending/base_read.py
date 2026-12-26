"""Baseline, ceiling and expected precision of a paired comparison (same parent seed), 144 scenes."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = [e for k in range(3) for e in json.loads((H / f"base_{k}.json").read_text())]
old = {(e["name"], e["row"], e["task"], e["i"], e["seat"]): e["outcome"] for e in map(json.loads, open(H.parent / "V4_eval/cand_v3.jsonl"))}
s = [(old[k], e["outcome"]) for e in E if e["variant"] == "own" for k in [(e["name"], e["row"], e["task"], e["i"], e["seat"])] if k in old]
print("episodes shared with the registered rows:", len(s), "identical", sum(a == b for a, b in s))
R = ("follower", "leader>follower", "F>L>F"); S = sorted({e["name"] for e in E})
m = lambda x: float(np.mean(x))  # noqa: E731
rng = np.random.default_rng(0)
def pair(rows, f, sub=None):
    M = {}
    for e in E:
        if e["row"] in rows and (sub is None or sub(e)):
            M.setdefault((e["row"], e["task"], e["i"]), {}).setdefault((e["variant"], e["name"]), []).append(f(e))
    c = sorted(M); d = np.array([[m(M[k]["geo1m", s]) - m(M[k]["own", s]) for k in c] for s in S])
    b = [d[rng.integers(0, 4, 4)][:, rng.integers(0, len(c), len(c))].mean() for _ in range(3000)]
    return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
for r in [(x,) for x in R] + [R]:
    for v in ("own", "geo1m"):
        Y = [e for e in E if e["row"] in r and e["variant"] == v]
        print(f"{'+'.join(r):40s} {v:6s} n {len(Y)}", " ".join(f"{o} {m([e['outcome'] == o for e in Y]):.3f}" for o in ("success", "timeout", "collision", "detach")), f"| timeout within 1.5 m of the goal {m([e['outcome'] == 'timeout' and e['d_end'] < 1.5 for e in Y]):.3f}")
    print("    success, ceiling - own:", pair(r, lambda e: e["outcome"] == "success"), "| timeouts", pair(r, lambda e: e["outcome"] == "timeout"))
print("by seed, success own:", {s: round(m([e["outcome"] == "success" for e in E if e["name"] == s and e["variant"] == "own"]), 3) for s in S})
