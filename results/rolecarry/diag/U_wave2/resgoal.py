"""Wave-2 diagnosis (PLAN Dec 21 07:18): where does the yield-resistance guardrail come from?

Re-runs the scorecard's `follower>leader` row (key 1, tier train, geo leaders, same scenes,
seats and rng seeds as calib.py run) and splits the 1-3 s resistance (the guardrail) by the
bar's distance to the goal: near (< 0.3 m, where the scripted leader is in its final stretch
and the route direction is ill-defined) vs en route. Report-only; the rule is unchanged.

    .venv/bin/python results/rolecarry/diag/U_wave2/resgoal.py \
        --ckpt S2X_s55=runs/rolecarry/S2X_s55/final.pt --workers 12
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Q_scorecard"))
import calib  # noqa: E402

TASKS = ("T1", "T4", "T8")
NEAR = 0.3


def _init():
    calib._init()
    import who_leads.rolecarry.evaluation as ev

    orig = ev._Metrics.update

    def update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat):
        orig(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat)
        if scripted is None or not hasattr(self, "rg"):
            self.rg = np.zeros(4)  # res near, cnt near, res far, cnt far
        if scripted is None:
            return
        lead = scripted.leading() and float(np.hypot(*scripted.plan_dir)) > 0.5
        if lead and 1.0 < scripted.lead_t <= 3.0:
            ws = ev.world_cmd(sv, a_s)
            bar = np.asarray(raw["bar_pos"][:2], float)
            near = float(np.hypot(*(bar - self.routes.scene.goal))) < NEAR
            k = 0 if near else 2
            self.rg[k] += max(0.0, -float(ws @ scripted.plan_dir))
            self.rg[k + 1] += 1
        ev._LAST_RG = self.rg

    ev._Metrics.update = update


def _job(job):
    import who_leads.rolecarry.evaluation as ev

    ev._LAST_RG = np.zeros(4)
    out = calib._job(job)
    return job["name"], out["outcome"], ev._LAST_RG.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    jobs = []
    for c in a.ckpt:
        name, spec = c.split("=", 1)
        for k, t in enumerate(TASKS):
            for i in range(16):
                for seat in (0, 1):
                    jobs.append(
                        dict(name=name, spec=spec, row="follower>leader", task=t, i=i,
                             seat=seat, n=16, rng_seed=7 + 1000 * k + i)
                    )
    tot = {}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init) as ex:
        for name, _, rg in ex.map(_job, jobs, chunksize=2):
            tot[name] = tot.get(name, np.zeros(4)) + np.asarray(rg)
    for name, r in tot.items():
        n = r[1] + r[3]
        print(
            f"{name:10s} res1-3s {(r[0] + r[2]) / max(n, 1):.4f} | near (<{NEAR} m): share of"
            f" steps {r[1] / max(n, 1):.2f}, of resistance {r[0] / max(r[0] + r[2], 1e-9):.2f},"
            f" mean {r[0] / max(r[1], 1):.4f} | en route: mean {r[2] / max(r[3], 1):.4f}"
        )


if __name__ == "__main__":
    main()
