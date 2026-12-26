"""P5F side effects over the 8 v3 rows (exploratory, after the registered read): who hits what, and is it more than chance?"""
import collections, csv, json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
from score4 import P3S, V3_ROWS, compare, load  # noqa: E402

P5F = [f"P5F_s{k}" for k in (90, 91, 92, 93)]
E = load("cand_v3") + load("p5f_v3")
show = lambda n, r: print(f"  {n:38s} {r['a'] if 'a' in r else ''} {r}")  # noqa: E731
q = {"collision, 8 rows": (V3_ROWS, lambda e: e["outcome"] == "collision"),
     "any failure by hitting (coll+contact drop)": (V3_ROWS, lambda e: e["outcome"] == "collision" or bool(e["contact_drop"])),
     "success, 8 rows": (V3_ROWS, lambda e: e["success"]),
     "LEAD_side success (2 rows)": (("follower", "leader>follower"), lambda e: e["success"]),
     "LEAD_side collision": (("follower", "leader>follower"), lambda e: e["outcome"] == "collision")}
for n, (rows, f) in q.items():
    show(n, compare(E, rows, f, P5F, P3S, draws=4000))
for a, X in (("P5F", P5F), ("P3S", P3S)):
    Y = [e for e in E if e["name"] in X and e["row"] in V3_ROWS and e["outcome"] == "collision"]
    print(a, "collisions", len(Y), "first contact", dict(collections.Counter(str(e["first"]) for e in Y)))
R = H.parents[3] / "runs/rolecarry"
for s in P3S + P5F:
    L = list(csv.DictReader(open(R / s / "log.csv")))[-50:]
    print(s, "training, last 50 iterations:", " ".join(f"{k} {np.mean([float(l[k]) for l in L]):.3f}" for k in ("success", "detach", "collision", "timeout", "strain", "role_tug", "role_idle", "success_full", "collision_full")))
