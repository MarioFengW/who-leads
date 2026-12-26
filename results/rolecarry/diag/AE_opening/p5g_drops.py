"""What does the policy do in the straight-back openings it still loses? (exploratory; training scenes, logs of open_diag / p5f_diag / p5g_diag)"""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
rd = lambda f: json.loads((H / f).read_text())  # noqa: E731
E = [e for f in ("open_diag.json", "p5f_diag.json", "p5g_diag_0.json", "p5g_diag_1.json") for e in rd(f) if e["kind"] in ("drag", "keys")]
rng = np.random.default_rng(0)
Ts = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4)
for k in ("drag", "keys"):
    M = {}
    for a in ("P3S", "P5F", "P5G"):
        Y = [e for e in E if e["kind"] == k and e["name"].startswith(a)]
        M[a] = np.array([[e["out"] == "detach" for e in Y if e["name"] == s] for s in sorted({e["name"] for e in Y})], float)
        print(f"{k} straight back, {a}: n {len(Y)} drop {M[a].mean():.3f} seeds {M[a].mean(1).round(2).tolist()}, median drop time {np.median([e['t'] for e in Y if e['out'] == 'detach']):.2f} s")
        for o, n in (("detach", "dropped"), (None, "kept")):
            Z = [np.array(e["log"]) for e in Y if e["out"] == o]
            print(f"   {n:8s}{len(Z):4d}  t: own | partner | bar speed (+ = goal) | force N :", "  ".join(f"{q}: " + "/".join(f"{v:+.2f}" for v in np.mean([z[int(round(q / 0.04))][1:4] for z in Z if len(z) > round(q / 0.04)], 0)) + f"/{np.mean([z[int(round(q / 0.04))][4] for z in Z if len(z) > round(q / 0.04)]):.0f}" for q in Ts if any(len(z) > round(q / 0.04) for z in Z)))
    for b in ("P3S", "P5F"):
        A, B = M["P5G"], M[b]
        d = [A[rng.integers(0, 4, 4)][:, c].mean() - B[rng.integers(0, 4, 4)][:, c].mean() for c in (rng.integers(0, 36, 36) for _ in range(4000))]
        print(f"   P5G - {b}: {A.mean() - B.mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
