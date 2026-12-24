import json, sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
from score4 import P3S, S2IB, compare, line  # noqa: E402
E = [e for k in range(3) for e in json.loads((H / f"rows_{k}.json").read_text())]
G = [f"S2GB_s{q}" for q in (60, 61, 64, 65)]
old = {(e["name"], e["row"], e["task"], e["i"], e["seat"]): e for f in ("V4_eval/cand_v3", "AI_flf/final_0", "AI_flf/final_1", "AI_flf/final_2") for e in map(json.loads, open(H.parent / f"{f}.jsonl"))}
print("replay equals the record:", sum(old[e["name"], e["row"], e["task"], e["i"], e["seat"]]["outcome"] == e["outcome"] for e in E), "of", len(E))
R = sorted({e["row"] for e in E}); A = (("S2IB", S2IB), ("S2GB", G), ("P3S", P3S))
m = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
print("COLLISIONS per episode by distance to the goal at the end | partner leading at the end / not")
for r in R + [None]:
    print(f"  {r or 'all five':16s}", " | ".join(f"{a} " + " ".join(f"{lo}-{hi}m {m([e['outcome'] == 'collision' and lo <= e['end'][0] < hi for e in Y]):.3f}" for lo, hi in ((0, 1), (1, 2), (2, 99))) + f" lead {m([e['outcome'] == 'collision' and e['lead_end'] for e in Y]):.3f} not {m([e['outcome'] == 'collision' and not e['lead_end'] for e in Y]):.3f}" for a, X in A for Y in [[e for e in E if e["name"] in X and r in (None, e["row"])]]))
print("mean bar speed: farther than 2 m / 1-2 m / inside 1 m")
for a, X in A:
    print(f"  {a}", " ".join(f"{m([e[k] for e in E if e['name'] in X and e[k] is not None]):.3f}" for k in ("vfar", "v12", "v01")))
c = lambda f, X, Y, n: line(n, compare(E, R, f, X, Y, draws=2000))  # noqa: E731
for a, X, b, Y in (("S2GB", G, "S2IB", S2IB), ("S2GB", G, "P3S", P3S), ("S2IB", S2IB, "P3S", P3S)):
    print(f"{a} (left) - {b} (right), five rows")
    c(lambda e: e["outcome"] == "collision", X, Y, "collisions")
    c(lambda e: e["outcome"] == "collision" and e["end"][0] < 2, X, Y, "collisions within 2 m of the goal")
    c(lambda e: e["outcome"] == "collision" and e["lead_end"], X, Y, "collisions, partner leading")
    c(lambda e: e["outcome"] == "timeout", X, Y, "timeouts")
