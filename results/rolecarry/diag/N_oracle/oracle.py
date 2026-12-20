"""Feasibility of the leading rows (PLAN Dec 20 18:05, item 2): an ORACLE follower that reads the
scripted leader's current intent field and drives it with geo's controller. It sees the partner's
route, so it is not a fair ceiling and is never used for training; it only says whether a row can
be won at all. Rows: leader_strong, leader_weak, leader_tap, leader>mind; key 1; tier train.

    uv run --extra rolecarry python results/rolecarry/diag/N_oracle/oracle.py --out ...
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HOLDER: dict = {}


def _patch():
    import who_leads.rolecarry.evaluation as ev

    base = ev.EvalRolePartner
    if getattr(base, "_oracle_patched", False):
        return

    class Registered(base):
        _oracle_patched = True

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            HOLDER["partner"] = self

    ev.EvalRolePartner = Registered


class OracleAgent:
    def __init__(self, c: float, align: bool = True):
        from who_leads.envs.tidycarry.params import Params
        from who_leads.rolecarry.driver import Driver

        self.params, self.c, self.align = Params(), c, align
        self.driver = Driver(self.params)

    def reset(self, scene) -> None:
        self.driver.reset()

    def act(self, view) -> np.ndarray:
        from who_leads.rolecarry.agents import ROUTE_ALIGN_GAIN
        from who_leads.rolecarry.partners import (
            ALIGN_MAX,
            GOAL_HOLD,
            GOAL_SLOW,
            _wrap,
            slow_near_obstacles,
        )

        p = HOLDER["partner"]
        routes = p.routes
        bar = np.asarray(view.bar_pos[:2], float)
        d = np.asarray(routes.direction(bar, p.shaping_fid), float) * slow_near_obstacles(
            routes, bar
        )
        axis_d = d
        dist = math.dist(bar, routes.scene.goal)
        if dist < GOAL_SLOW:
            d = (np.asarray(routes.scene.goal) - bar) / max(dist, 1e-9)
        v = d * min(1.0, dist / GOAL_SLOW) * (dist >= GOAL_HOLD)
        if not self.align:  # the first run (18:05): no turn, which is not geo's controller
            return self.driver.step(view, v, 0.0, self.c)
        axis = view.bar_mat[:2, 0]  # geo's lengthwise turn, as agents.RouteAgent
        err = _wrap(2 * (math.atan2(axis_d[1], axis_d[0]) - math.atan2(axis[1], axis[0]))) / 2
        turn = float(np.clip(ROUTE_ALIGN_GAIN * err, -ALIGN_MAX, ALIGN_MAX))
        return self.driver.step(view, v, turn, self.c)


def run(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    _patch()
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.bank import RouteCache
    from who_leads.rolecarry.evaluation import run_episode, scenario

    cache = RouteCache()
    scene = test_scenes(job["task"], 16, key=1)[job["i"]]
    out = run_episode(
        scene,
        cache.get(scene),
        job["seat"],
        OracleAgent(job["c"], job["align"]),
        role=scenario(job["role"]),
        tier="train",
        rng_seed=job["rng_seed"],
        leader_ctl=job["ctl"],
    )
    return {k: job[k] for k in ("role", "ctl", "c", "task")} | {"outcome": out["outcome"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--no-align", action="store_true", help="the 18:05 run: no lengthwise turn")
    a = ap.parse_args()
    roles = ("leader_strong", "leader_weak", "leader_tap", "leader>mind")
    jobs = [
        dict(
            role=r,
            ctl=ctl,
            c=c,
            task=t,
            i=i,
            seat=seat,
            rng_seed=1000 * k + i,
            align=not a.no_align,
        )
        for r in roles
        for ctl in ("geo", "v7")
        for c in (0.0, 0.5)
        for k, t in enumerate(("T1", "T4", "T8"))
        for i in range(16)
        for seat in (0, 1)
    ]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        eps = list(ex.map(run, jobs, chunksize=4))
    res = {}
    for r in roles:
        for ctl in ("geo", "v7"):
            for c in (0.0, 0.5):
                e = [x for x in eps if (x["role"], x["ctl"], x["c"]) == (r, ctl, c)]
                n = len(e)
                row = {
                    o: round(sum(x["outcome"] == o for x in e) / n, 3)
                    for o in ("success", "collision", "detach", "drop", "timeout")
                }
                res[f"{r}|{ctl}|c{c}"] = {"n": n, **row}
                print(
                    f"{r:14s} {ctl:3s} c{c}: " + " ".join(f"{k} {v:.2f}" for k, v in row.items()),
                    flush=True,
                )
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
