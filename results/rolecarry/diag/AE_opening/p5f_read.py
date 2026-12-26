"""Print the numbers of `p5f_diag.json` (P3S openings come from `open_diag.json`, same episodes)."""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
E = json.loads((H / "p5f_diag.json").read_text())
O = [e for e in json.loads((H / "open_diag.json").read_text()) if e["kind"] != "pool"]
rng = np.random.default_rng(0)


def boot(d):  # d: scenes x seeds, already paired
    d = np.asarray(d, float)
    B = [d[rng.integers(0, d.shape[0], d.shape[0])][:, rng.integers(0, d.shape[1], d.shape[1])].mean() for _ in range(4000)]
    return f"{d.mean():+.3f} [{np.percentile(B, 2.5):+.3f}, {np.percentile(B, 97.5):+.3f}]"


C = [e for e in E if e["kind"] == "choice"]
names = {a: sorted({e["name"] for e in C if e["name"].startswith(a)}) for a in ("P3S", "P5F")}
G = {(e["name"], e["mode"], e["n"]): e for e in C}
print("CHOICE: first 3 s forced, then own policy")
for a, X in names.items():
    for m in ("free", "along", "push", "still"):
        Y = [G[s, m, n] for s in X for n in range(48)]
        o = [e["out"] for e in Y]
        print(f"  {a} {m:5s} return old {np.mean([e['old'] for e in Y]):+.2f} new {np.mean([e['new'] for e in Y]):+.2f} | drop<=4s {np.mean([e['out'] == 'detach' and e['t'] <= 4 for e in Y]):.2f} | success {o.count('success') / len(o):.2f} coll {o.count('collision') / len(o):.2f} detach {o.count('detach') / len(o):.2f} timeout {o.count('timeout') / len(o):.2f} | ends inside the drag: coll {np.mean([e['out'] == 'collision' and e['end_in_drag'] for e in Y]):.2f} | own push along the drag {np.mean([e['own'] for e in Y]):+.2f}, speed {np.mean([e['spd'] for e in Y]):.3f}")
    for r in ("old", "new"):
        for m in ("push", "still"):
            print(f"     {r} reward, along - {m}: {boot([[G[s, 'along', n][r] - G[s, m, n][r] for s in X] for n in range(48)])}")
d = lambda k: [[k(G[a, "free", n]) - k(G[b, "free", n]) for a, b in zip(names["P5F"], names["P3S"])] for n in range(48)]  # noqa: E731
print("free, P5F - P3S: drop<=4s", boot(d(lambda e: e["out"] == "detach" and e["t"] <= 4)), "own push", boot(d(lambda e: e["own"])), "collision", boot(d(lambda e: e["out"] == "collision")))
for k in ("drag", "keys"):
    for a, src in (("P3S", O), ("P5F", E)):
        Y = [e for e in src if e["kind"] == k and e["name"].startswith(a)]
        print(f"{k} straight back, {a}: n {len(Y)} drop {np.mean([e['out'] == 'detach' for e in Y]):.2f} by seed", [round(float(np.mean([e['out'] == 'detach' for e in Y if e['name'] == s])), 2) for s in names[a]])
        print("     t | own, partner, bar speed (+ = goal), force N, role head")
        for q in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4):
            r = [e["log"][int(round(q / 0.04))] for e in Y if len(e["log"]) > round(q / 0.04)]
            print(f"      {q:.1f} ({len(r):3d})", " ".join(f"{v:+.2f}" for v in np.mean(r, 0)[1:]))
