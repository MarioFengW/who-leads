"""P5G on training scenes (reported without a verdict, PLAN Dec 23 12:16; run after the registered read).

  pool: natural training partners, old ("") and with the stop rule ("src"), same episodes as P3S had in `p5g_rule.json`.
  drag / keys: `open_diag.py`'s straight-back openings.   usage: p5g_diag.py WORKERS K/N (shard K of N, writes
  p5g_diag_K.json), then p5g_diag.py report. "test" as a third argument: few episodes with P5F.
"""
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import open_diag as od  # noqa: E402
import p5g_rule as pr  # noqa: E402


def run(j):
    return pr.run(j) if j["kind"] == "pool" else od.run(j)


def table(E, n, rule):
    Y = [e for e in E if e["kind"] == "pool" and e["rule"] in rule]
    Z = [e for e in Y if e["drags"]]
    s = lambda X, o: np.mean([e["out"] == o for e in X])  # noqa: E731
    print(f"  {n:22s} n {len(Y)} dragged s/ep {sum(sum(e['drags']) for e in Y) / len(Y):.2f} | all:", " ".join(f"{o} {s(Y, o):.3f}" for o in ("success", "collision", "detach", "timeout")),
          f"| drag episodes {len(Z) / len(Y):.3f}:", " ".join(f"{o} {s(Z, o):.2f}" for o in ("success", "collision", "detach", "timeout")), "| in the drag:", " ".join(f"{o} {np.mean([e['in_drag'] and e['out'] == o for e in Z]):.2f}" for o in ("collision", "detach")))


if __name__ == "__main__":
    if sys.argv[1] != "report":
        k, m = map(int, sys.argv[2].split("/"))
        test = sys.argv[3:] == ["test"]
        S = [f"P5F_s{q}" for q in (90, 91, 92, 93)] if test else [f"P5G_s{q}" for q in (94, 95, 96, 97)]
        J = [dict(kind="pool", rule=r, name=S[n % 4], n=n) for r in ("", "src") for n in range(1536)]
        J += [dict(kind=q, name=s, n=n) for q in ("drag", "keys") for s in S for n in range(36)]
        J = J[::80] if test else J[k::m]
        t0 = time.time()
        with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=od.init) as ex:
            E = list(ex.map(run, J, chunksize=4))
        (HERE / f"p5g_diag_{'test' if test else k}.json").write_text(json.dumps(E))
        print(len(E), "episodes", round(time.time() - t0), "s")
        sys.exit()
    E = [e for f in sorted(HERE.glob("p5g_diag_[0-9].json")) for e in json.loads(f.read_text())]
    assert len(E) == len({(e["kind"], e.get("rule"), e["name"], e["n"]) for e in E}) == 3360, len(E)
    old = json.loads((HERE / "p5g_rule.json").read_text())
    print("TRAINING POOL")
    for n, X, r in (("P3S, drags as before", old, ("",)), ("P3S, stop rule", old, ("heading",)), ("new, drags as before", E, ("",)), ("new, stop rule", E, ("src",))):
        table(X, n, r)
    prev = json.loads((HERE / "open_diag.json").read_text()) + [e for e in json.loads((HERE / "p5f_diag.json").read_text()) if e["kind"] in ("drag", "keys")]
    for k in ("drag", "keys"):
        for a, X in (("P3S", prev), ("P5F", prev), ("new", E)):
            Y = [e for e in X if e["kind"] == k and (a == "new" or e["name"].startswith(a))]
            own = [e["log"][50][1] for e in Y if len(e["log"]) > 50]
            print(f"  {k} straight back, {a}: n {len(Y)} drop {np.mean([e['out'] == 'detach' for e in Y]):.2f} by seed", [round(float(np.mean([e['out'] == 'detach' for e in Y if e['name'] == s])), 2) for s in sorted({e['name'] for e in Y})], f"own push toward the goal at 2 s {np.mean(own or [0]):+.2f}")
