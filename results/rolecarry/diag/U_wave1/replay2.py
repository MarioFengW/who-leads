"""Wave-1 diagnosis (PLAN Dec 21 00:20, section 5): record scorecard episodes for `trace.py render`,
including the v2 detour rows (strong / weak / tap leader forced to the longer side at every
decision). Wraps N_oracle/replay.py; the episode is the scorecard's own (same scene, seat and
rng seed as calib.py run / run2 with --seed 7), so a recorded outcome can be checked against the
scorecard's.

    .venv/bin/python results/rolecarry/diag/U_wave1/replay2.py \
        --jobs '[{"row": "detour_strong", "task": "T4", "i": 3, "seat": 1, "subject": "ck.pt"}]' \
        --out results/rolecarry/diag/U_wave1/videos
"""

from __future__ import annotations

import argparse
import functools
import json
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "N_oracle"))
import replay as rp  # noqa: E402

TASKS = ("T1", "T4", "T8")
SEED = 7  # calib.py's default --seed
POOL = 64  # calib.py run2 --pool (scene i is the same for any n)


def _forced(task: str, i: int) -> dict:
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.bank import RouteCache

    r = RouteCache().get(test_scenes(task, POOL, key=1)[i])
    c = r.dec_cost
    return {j: (1.0 if c[j][0] <= c[j][1] else -1.0) for j in range(r.n_decisions)}


def _job(job: dict) -> dict:
    import who_leads.envs.tidycarry.scene as sc
    import who_leads.rolecarry.evaluation as ev

    k = TASKS.index(job["task"])
    orig = ev.run_episode
    kw = {}
    row = job["row"]
    if row.startswith("detour_"):
        kw["forced_sides"] = _forced(job["task"], job["i"])
        job = dict(job, role="leader_" + row[7:])
    else:
        job = dict(job, role=row)

    @functools.wraps(orig)
    def run_episode(*a, **k2):
        k2["rng_seed"] = SEED + 1000 * k + job["i"]
        return orig(*a, **(k2 | kw))

    ts = sc.test_scenes
    ev.run_episode = run_episode
    sc.test_scenes = lambda task, n, key=0: ts(task, max(n, POOL), key=key)
    try:
        out = rp.episode(dict(job, out=str(Path(job["out"]) / row)), record=True)
    finally:
        ev.run_episode, sc.test_scenes = orig, ts
    return out | {"row": row}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    jobs = [dict(j, out=a.out) for j in json.loads(a.jobs)]
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver")) as ex:
        for res in ex.map(_job, jobs):
            print(
                res["subject"],
                res["row"],
                res["task"],
                res["i"],
                res["seat"],
                res["outcome"],
                round(res["time"], 1),
                res["npz"],
                flush=True,
            )


if __name__ == "__main__":
    main()
