import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
E = json.loads((H / "p5g_rule.json").read_text())
rng = np.random.default_rng(0)
print("POOL (natural training partners, from the scene start)")
for r in ("", "here", "heading"):
    Y = [e for e in E if e["kind"] == "pool" and e["rule"] == r]
    Z = [e for e in Y if e["drags"]]
    d, c = np.concatenate([e["drags"] for e in Z]), np.concatenate([e["clr0"] for e in Z])
    s = lambda X, o: np.mean([e["out"] == o for e in X])  # noqa: E731
    print(f"  {r or 'as trained':10s} n {len(Y)} with a drag {len(Z) / len(Y):.3f} | drag length s: mean {d.mean():.1f} quartiles {np.percentile(d, [25, 50, 75]).round(1)}, under 1 s {np.mean(d < 1):.2f} | starts with clearance < 0.30 m {np.mean(c < 0.3):.2f} | cut in {np.mean([e['early'] for e in Z]):.2f} of drag episodes")
    print(f"     drag episodes: success {s(Z, 'success'):.2f} coll {s(Z, 'collision'):.2f} (in the drag {np.mean([e['in_drag'] and e['out'] == 'collision' for e in Z]):.2f}) detach {s(Z, 'detach'):.2f} (in the drag {np.mean([e['in_drag'] and e['out'] == 'detach' for e in Z]):.2f}) timeout {s(Z, 'timeout'):.2f} | all: success {s(Y, 'success'):.3f} coll {s(Y, 'collision'):.3f} | seconds dragged per episode {sum(map(sum, (e['drags'] for e in Y))) / len(Y):.2f}")
print("CHOICE (96 drags x 4 seeds, first 3 s forced, old reward)")
for r in ("", "here", "heading"):
    G = {(e["name"], e["mode"], e["n"]): e for e in E if e["kind"] == "choice" and e["rule"] == r}
    S = sorted({k[0] for k in G})
    for m in ("free", "along", "push"):
        Y = [G[k] for k in G if k[1] == m]
        print(f"  {r or 'as trained':10s} {m:5s} return {np.mean([e['ret'] for e in Y]):+.2f}", " ".join(f"{o} {np.mean([e['out'] == o for e in Y]):.2f}" for o in ("success", "collision", "detach", "timeout")), f"dragged {np.mean([sum(e['drags']) for e in Y]):.1f} s")
    D = np.array([[G[s, "along", n]["ret"] - G[s, "push", n]["ret"] for s in S] for n in range(96)])
    B = [D[rng.integers(0, 96, 96)][:, rng.integers(0, 4, 4)].mean() for _ in range(4000)]
    print(f"     along - push {D.mean():+.3f} [{np.percentile(B, 2.5):+.3f}, {np.percentile(B, 97.5):+.3f}]")
