"""Phase C collisions (own, P3S) and the same episodes with the scripted agent."""
import collections, json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = [e for k in range(3) for e in json.loads((H / f"p3s_{k}.json").read_text()) if e["t_sw2"]]
P = lambda e: np.array([r for r in e["log"] if r[1] == 2] or [e["log"][-1]])  # noqa: E731
for v in ("own", "geo"):
    Y = [e for e in E if e["variant"] == v and e["outcome"] == "collision"]
    t = np.array([e["time"] - e["t_sw2"] for e in Y]); d = np.array([P(e)[-1, 5] for e in Y])
    print(v, "n", len(Y), "first", dict(collections.Counter(str(e["first"]) for e in Y)), "| s after the switch", np.percentile(t, [10, 25, 50, 75, 90]).round(1), "| within 3 s", np.mean(t < 3).round(2), "| distance to goal", np.percentile(d, [10, 50, 90]).round(2),
          "| touch already before the switch", np.mean([e["contacts"] != [] and e["contacts"][0][0] < e["t_sw2"] for e in Y]).round(2), "| scenes", len({(e["task"], e["i"]) for e in Y}), "tasks", dict(collections.Counter(e["task"] for e in Y)))
o = {(e["name"], e["task"], e["i"], e["seat"]): e for e in E if e["variant"] == "own"}
c0 = np.array([P(e)[0, 6] for e in o.values()]); q = np.array([e["outcome"] for e in o.values()])
print("own outcome by clearance at the switch:", "  ".join(f"{a}-{b} m n {m.sum()}: collision {np.mean(q[m] == 'collision'):.2f} timeout {np.mean(q[m] == 'timeout'):.2f} success {np.mean(q[m] == 'success'):.2f}" for a, b in ((0, .15), (.15, .3), (.3, .6), (.6, 9)) for m in [(c0 >= a) & (c0 < b)]))
