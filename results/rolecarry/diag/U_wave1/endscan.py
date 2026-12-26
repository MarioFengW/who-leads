"""Wave-1 diagnosis: how do lead-side episodes end? For the scorecard's lead rows (`follower` =
passive partner, `leader>follower` = takeover; key 1, tier train, geo leaders, same scenes, seats
and rng seeds as calib.py run), per episode: outcome, the bar's closest approach to the goal, its
distance at the end, and the first time it came within success_radius (0.25 m). Separates
"never got there" from "got there and did not hold still" (success = 2 s inside 0.25 m at
<= 0.05 m/s).

    .venv/bin/python results/rolecarry/diag/U_wave1/endscan.py \
        --ckpt S2I_s40=runs/rolecarry/S2I_s40/final.pt --out results/rolecarry/diag/U_wave1/end
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

TASKS = ("T1", "T4", "T8")
ROWS = ("follower", "leader>follower")
SEED, N = 7, 16  # calib.py run defaults


def _job(job: dict) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.bank import RouteCache
    from who_leads.rolecarry.evaluation import run_episode, scenario
    from who_leads.rolecarry.policy import RoleCarryAgent

    k = TASKS.index(job["task"])
    scene = test_scenes(job["task"], N, key=1)[job["i"]]
    goal = np.asarray(scene.goal, float)
    agent = RoleCarryAgent.load(job["spec"], deterministic=True)
    d = []
    act0 = agent.act

    def act(view):
        d.append(float(np.hypot(*(np.asarray(view.bar_pos[:2], float) - goal))))
        return act0(view)

    agent.act = act
    out = run_episode(
        scene,
        RouteCache().get(scene),
        job["seat"],
        agent,
        role=scenario(job["row"]),
        tier="train",
        rng_seed=SEED + 1000 * k + job["i"],
        leader_ctl="geo",
    )
    d = np.asarray(d) if d else np.array([np.nan])
    inside = np.nonzero(d <= 0.25)[0]
    return {k2: job[k2] for k2 in ("name", "row", "task", "i", "seat")} | dict(
        outcome=out["outcome"],
        time=float(out.get("time", 0.0) or 0.0),
        d_min=float(np.nanmin(d)),
        d_end=float(d[-1]),
        t_in=float(inside[0] * 0.04) if len(inside) else None,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    jobs = [
        dict(name=nm, spec=sp, row=row, task=t, i=i, seat=seat)
        for nm, sp in (c.split("=", 1) for c in a.ckpt)
        for row in ROWS
        for t in TASKS
        for i in range(N)
        for seat in (0, 1)
    ]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        res = list(ex.map(_job, jobs, chunksize=2))
    Path(a.out + ".jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
    for nm in dict.fromkeys(r["name"] for r in res):
        for row in ROWS:
            R = [r for r in res if r["name"] == nm and r["row"] == row]
            n = len(R)
            to = [r for r in R if r["outcome"] == "timeout"]
            near = [r for r in to if r["d_min"] <= 0.25]
            close = [r for r in to if 0.25 < r["d_min"] <= 1.0]
            succ = sum(r["outcome"] == "success" for r in R) / n
            far = (len(to) - len(near) - len(close)) / n
            d_end = np.mean([r["d_end"] for r in near]) if near else float("nan")
            print(
                f"{nm:12s} {row:16s} n {n} success {succ:.2f}"
                f" timeout {len(to) / n:.2f} = reached-not-held {len(near) / n:.2f}"
                f" + within-1m {len(close) / n:.2f} + far {far:.2f}"
                f" | d_end of reached-not-held {d_end:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
