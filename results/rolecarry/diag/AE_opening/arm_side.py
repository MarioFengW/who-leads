"""Report without a verdict, per PLAN Dec 23 12:16 (written before any P5G result): outcomes per v3 row, arm against arm, 48-scene
opening by angle and onset, training logs.  usage: arm_side.py P5G   (compares with P3S and, for P5G, with P5F)"""
import collections, csv, json, sys
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "V4_eval"))
from score4 import P3S, V3_ROWS, compare, line, load, mean  # noqa: E402

P5F, P5G = [f"P5F_s{k}" for k in (90, 91, 92, 93)], [f"P5G_s{k}" for k in (94, 95, 96, 97)]
new = {"P5F": P5F, "P5G": P5G}[sys.argv[1]]
arms = {"P3S": P3S, "P5F": P5F, "P5G": P5G} if new is P5G else {"P3S": P3S, "P5F": P5F}
V = load("cand_v3", "p5f_v3") + (load("p5g_v3") if new is P5G else [])
K = load("cand_keys", "p5f_keys") + (load("p5g_keys") if new is P5G else [])
O = load("../AE_opening/open48_now") + (load("../AE_opening/open48_p5g") if new is P5G else [])
det = lambda e: e["outcome"] == "detach"  # noqa: E731
col = lambda e: e["outcome"] == "collision"  # noqa: E731
print("PER v3 ROW: success / collision / detach / timeout")
for r in V3_ROWS:
    print(f"  {r:16s}", " | ".join(f"{a} " + " ".join(f"{mean(e['outcome'] == o for e in V if e['row'] == r and e['name'] in X):.3f}" for o in ("success", "collision", "detach", "timeout")) for a, X in arms.items()))
for ref in [a for a in arms if arms[a] is not new]:
    print(f"{sys.argv[1]} (left) against {ref} (right)")
    line("opening drops, 48 scenes", compare(O, ("open",), det, new, arms[ref]))
    line("opening drops, old 12-scene row", compare([e for e in K if e["row"] == "open" and e["ang"] >= 135], ("open",), det, new, arms[ref]))
    line("opening collisions, 48 scenes", compare(O, ("open",), col, new, arms[ref]))
    line("success, 8 rows", compare(V, V3_ROWS, lambda e: e["success"], new, arms[ref]))
    line("collisions, 8 rows", compare(V, V3_ROWS, col, new, arms[ref]))
    line("timeouts, 8 rows", compare(V, V3_ROWS, lambda e: e["outcome"] == "timeout", new, arms[ref]))
    line("LEAD_side", compare(V, ("follower", "leader>follower"), lambda e: e["success"], new, arms[ref]))
    line("F>L>F", compare(V, ("F>L>F",), lambda e: e["success"], new, arms[ref]))
    line("detour_* success", compare(V, ("detour_strong", "detour_weak", "detour_tap"), lambda e: e["success"], new, arms[ref]))
print("OPENING, 48 scenes, drops by angle x onset")
for a, X in arms.items():
    print(f"  {a}", " ".join(f"{g}@{o}s {mean(det(e) for e in O if e['name'] in X and e['ang'] == g and e['onset'] == o):.3f}" for g in (135, 180) for o in sorted({e['onset'] for e in O})), "| outcomes", dict(collections.Counter(str(e["outcome"]) for e in O if e["name"] in X)))
for a, X in arms.items():
    Y = [e for e in V if e["name"] in X and e["row"] in V3_ROWS and col(e)]
    print(a, "v3 collisions", len(Y), "first contact", dict(collections.Counter(str(e["first"]) for e in Y)))
R = H.parents[3] / "runs/rolecarry"
for a, X in arms.items():
    for s in X:
        L = list(csv.DictReader(open(R / s / "log.csv")))[-50:]
        print(s, "training, last 50 iterations:", " ".join(f"{k} {np.mean([float(l[k]) for l in L]):.3f}" for k in ("success", "detach", "collision", "timeout", "strain", "role_tug", "role_idle", "success_full", "collision_full")))
