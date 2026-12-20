"""Block summary of rolecarry training logs: all episodes and real starts (start_skip 0) apart.
Usage: agg.py RUN [RUN...] [--block N]"""

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
args = sys.argv[1:]
B = 20
if "--block" in args:
    i = args.index("--block")
    B = int(args[i + 1])
    del args[i : i + 2]
for run in args:
    rows = list(csv.DictReader(open(REPO / f"runs/rolecarry/{run}/log.csv")))
    print(f"== {run} iters={len(rows)} steps={float(rows[-1]['env_steps']) / 1e6:.2f}M")
    print(
        " iters     M   | all: succ  det  col  tout | real starts (n): succ  det  col  tout | T1   T4   T8  | skip  std   fps"
    )
    for s in range(0, len(rows), B):
        b = rows[s : s + B]
        E = sum(float(r["episodes"]) for r in b)
        nf = sum(float(r["n_full"]) for r in b)

        def w(k):
            return sum(float(r[k]) * float(r["episodes"]) for r in b) / max(E, 1)

        def wf(k):
            v = [(float(r[k]), float(r["n_full"])) for r in b if r.get(k, "nan") != "nan"]
            return sum(x * n for x, n in v) / max(sum(n for _, n in v), 1) if v else float("nan")

        def m(k):
            v = [float(r[k]) for r in b if r.get(k, "nan") not in ("nan", "")]
            return sum(v) / len(v) if v else float("nan")

        print(
            f"{b[0]['iter']:>4}-{b[-1]['iter']:<4} {float(b[-1]['env_steps']) / 1e6:5.1f} | "
            f"{w('success'):.2f} {w('detach'):.2f} {w('collision'):.2f} {w('timeout'):.2f} | "
            f"({int(nf):4d}) {wf('success_full'):.2f} {wf('detach_full'):.2f} {wf('collision_full'):.2f} {wf('timeout_full'):.2f} | "
            f"{m('success_T1'):.2f} {m('success_T4'):.2f} {m('success_T8'):.2f} | {m('start_skip'):.2f} {m('std'):.3f} {m('fps'):.0f}"
        )
