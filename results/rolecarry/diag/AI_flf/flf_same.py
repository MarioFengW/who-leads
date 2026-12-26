"""Is the crawl special to F>L>F? Timeouts of the other rows with a finally passive partner, and what finishing the last metre could add (P3S)."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = {(e["variant"], e["name"], e["task"], e["i"], e["seat"]): e for f in ("p3s", "p3s2") for k in range(3) for e in json.loads((H / f"{f}_{k}.json").read_text())}
T = [k[1:] for k, e in E.items() if k[0] == "own" and e["outcome"] == "timeout"]
for v in ("geo1m", "geo", "long"):
    o = [E[v, *k]["outcome"] for k in T]
    print(f"the {len(T)} timeouts under {v}:", {q: o.count(q) for q in sorted(set(o))})
S = [k[1:] for k, e in E.items() if k[0] == "own" and e["outcome"] == "success"]
print("successes lost under geo1m:", sum(E["geo1m", *k]["outcome"] != "success" for k in S), "of", len(S), "| under geo:", sum(E["geo", *k]["outcome"] != "success" for k in S))
x = np.array([E["long", *k]["time"] for k in T if E["long", *k]["outcome"] == "success"])
print("timeouts that finish with 90 s: extra seconds beyond 45, quartiles", np.percentile(x - 45, [10, 25, 50, 75, 90]).round(1))
