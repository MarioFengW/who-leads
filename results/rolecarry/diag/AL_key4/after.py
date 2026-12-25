"""After the key-4 read (exploratory, no verdict): tasks, when clean drops happen, held-out styles, single seeds on key 1 and key 4."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
END = ("follower", "leader>follower", "F>L>F"); V3 = END + ("detour_strong", "detour_weak", "detour_tap", "follower>leader", "L>F>L")
D = {k: [e for f in sorted(H.glob(f"key{k}_*.jsonl")) for e in map(json.loads, open(f)) if "cond" not in e] for k in (1, 4)}
m = lambda x: float(np.mean(x)) if len(x) else float("nan")  # noqa: E731
E = D[4]; A = ("P3S", "P5H", "S2IB")
arm = lambda e: e["name"].split("_s")[0]  # noqa: E731
print("success over the three rows by task", {a: {t: round(m([e["success"] for e in E if arm(e) == a and e["row"] in END and e["task"] == t]), 3) for t in ("T1", "T4", "T8")} for a in A})
print("same, timeouts", {a: {t: round(m([e["outcome"] == "timeout" for e in E if arm(e) == a and e["row"] in END and e["task"] == t]), 3) for t in ("T1", "T4", "T8")} for a in A})
print("clean drops: share within 3 s after the partner starts to lead (F>L>F, follower>leader)")
for a in A:
    X = [e["time"] - e["t_sw1"] for e in E if arm(e) == a and e["row"] in ("F>L>F", "follower>leader") and e["clean_drop"] and e.get("t_sw1") is not None]
    Y = [e for e in E if arm(e) == a and e["row"] in V3 and e["clean_drop"]]
    print(f"  {a}: {len(X)} drops, within 3 s {m([0 <= x <= 3 for x in X]):.2f}, median {np.median(X):.1f} s | share of all clean drops in the 8 rows from these two rows {len(X) / len(Y):.2f}")
print("held-out: clean drops by seed, median time of the drop")
for r in ("H1", "H2", "H3"):
    for a in A:
        Y = [e for e in E if arm(e) == a and e["row"] == r]
        print(f"  {r} {a}", {n[-3:]: round(m([e["clean_drop"] for e in Y if e["name"] == n]), 3) for n in sorted({e["name"] for e in Y})}, "median time", round(float(np.median([e["time"] for e in Y if e["clean_drop"]])), 1), {t: round(m([e["clean_drop"] for e in Y if e["task"] == t]), 2) for t in ("T1", "T4", "T8")})
print("single seeds: key 1 | key 4")
Q = {"3 rows": lambda e: (e["row"] in END, e["success"]), "F>L>F": lambda e: (e["row"] == "F>L>F", e["success"]), "follow": lambda e: (e["row"] == "detour_strong", e["success"]), "clean drops": lambda e: (e["row"] in V3, e["clean_drop"]),
     "opening 135/180": lambda e: (e["row"] == "open" and e["ang"] >= 135, e["outcome"] == "detach"), "reversal 0.25": lambda e: (e["row"] == "sudden" and e["ev"] == "rev" and e["acc"] == .25, e["outcome"] == "detach"),
     "one key released": lambda e: (e["row"] == "holdrel", e["success"]), "H2 clean": lambda e: (e["row"] == "H2", e["clean_drop"]), "H3 clean": lambda e: (e["row"] == "H3", e["clean_drop"])}
for n in [f"{a}_s{s}" for a in ("P3S", "P5H") for s in (72, 73, 78, 79)]:
    o = []
    for q, f in Q.items():
        v = [m([f(e)[1] for e in D[k] if e["name"] == n and f(e)[0]]) for k in (1, 4)]
        o.append(f"{q} {v[0]:.2f}|{v[1]:.2f}" if v[0] == v[0] else f"{q} -|{v[1]:.2f}")
    print(" ", n, "; ".join(o))
