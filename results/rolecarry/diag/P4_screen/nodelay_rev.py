"""Report-only diagnostic: zero-delay post_reverse (matching real laptop demo3d.py physics).

Uses the exact same key-1 decision scenes (T1/T4/T8 x 16 x 2 seats = 96 eps/subject) and
post_reverse behaviour as Z_demo_suite/suite.py, except partner reaction delay = 0 (eliminating the
vinit-during-delay 0.15 speed jump artifact discovered in SUMMARY section AA2).
Never replaces unchanged suite.py; always reported alongside it.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Z_demo_suite"))
import suite  # noqa: E402

_ORIG_INIT = suite._init


def _init():
    _ORIG_INIT()
    import who_leads.rolecarry.evaluation as ev

    base = ev.EvalRolePartner

    class ZeroDelayDemoPartner(base):
        def reset(self, routes, tracker, seat) -> None:
            super().reset(routes, tracker, seat)
            self.delay = 0
            self.buf = [None]

    ev.EvalRolePartner = ZeroDelayDemoPartner


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", type=int, default=1)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    if a.key in (0, 2):
        raise SystemExit(f"FORBIDDEN scene key {a.key}")
    picked = suite.v3._pick_decision_scenes(a.key, 16, 64)
    jobs = []
    for spec in a.ckpt:
        nm, path = spec.split("=", 1)
        for k, t, i, _rank, forced in picked:
            for seat in (0, 1):
                jobs.append(
                    dict(
                        name=nm,
                        spec=path,
                        row="post_reverse",
                        task=t,
                        i=i,
                        seat=seat,
                        key=a.key,
                        pool=64,
                        rng_seed=7 + 1000 * k + i,
                        forced=forced,
                    )
                )
    print(f"nodelay_rev key={a.key} subjects={len(a.ckpt)} jobs={len(jobs)}", flush=True)
    ctx = mp.get_context("spawn")
    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init) as ex:
        for idx, e in enumerate(ex.map(suite._job, jobs, chunksize=2), 1):
            rows.append(e)
            if idx % 200 == 0 or idx == len(jobs):
                print(f"{idx}/{len(jobs)}", flush=True)
    out_p.write_text("".join(json.dumps(r, default=float) + "\n" for r in rows))
    print(f"subject     | rch  kept drp1 tug01 res16 auth16 col  succ")
    print("-" * 60)
    for nm in dict.fromkeys(r["name"] for r in rows):
        E = [r for r in rows if r["name"] == nm]
        rv = [e for e in E if e.get("t_rev") is not None]
        kept = 1 - sum(e["outcome"] in ("detach", "drop") for e in E) / len(E)
        drp1 = (
            sum(e["outcome"] in ("detach", "drop") and (e["time"] - e["t_rev"]) <= 1.0 for e in rv)
            / len(rv)
            if rv
            else math.nan
        )
        n01 = sum(e["dm"]["rev_n01"] for e in rv)
        t01 = sum(e["dm"]["rev_tug01"] for e in rv) / n01 if n01 else math.nan
        n16 = sum(e["dm"]["rev_n16"] for e in rv)
        r16 = sum(e["dm"]["rev_res16"] for e in rv) / n16 if n16 else math.nan
        a16 = sum(e["dm"]["rev_auth16"] for e in rv) / n16 if n16 else math.nan
        col = sum(e["outcome"] == "collision" for e in E) / len(E)
        succ = sum(e["success"] for e in E) / len(E)
        print(
            f"{nm:11s} | {len(rv)/len(E):4.2f} {kept:4.2f} {drp1:4.2f}  {t01:4.2f}  "
            f"{r16:4.2f}   {a16:4.2f}  {col:4.2f} {succ:4.2f}"
        )


if __name__ == "__main__":
    main()
