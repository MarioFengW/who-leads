"""Record evaluation-scenario episodes (scripted leader rows) in trace.py's npz + replay format, so
`trace.py render` can draw them. Subjects: comply, oracle (geo turn), oracle_noturn (see oracle.py).

    scan:   outcome of every (task, scene, seat) for the subjects on one row
    record: one episode -> <out>/<subject>/<row>_<task>_<i>_s<seat>.npz (+ .replay.json)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import oracle as orc  # noqa: E402

TASKS = ("T1", "T4", "T8")


def make(subject: str):
    from who_leads.rolecarry.agents import ComplianceAgent

    if subject == "comply":
        return ComplianceAgent()
    if subject == "oracle":
        return orc.OracleAgent(0.5, align=True)
    if subject == "oracle_noturn":
        return orc.OracleAgent(0.5, align=False)
    from who_leads.rolecarry.policy import RoleCarryAgent

    return RoleCarryAgent.load(subject)  # a checkpoint (deterministic expected action)


def episode(job: dict, record: bool = False) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    orc._patch()
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.bank import RouteCache
    from who_leads.rolecarry.evaluation import run_episode, scenario

    p = Params()
    k = TASKS.index(job["task"])
    scene = test_scenes(job["task"], 16, key=1)[job["i"]]
    routes = RouteCache().get(scene)
    subj = make(job["subject"])
    log = {"sv": [], "a": []}
    act0 = subj.act

    def act(view):
        a = np.clip(np.asarray(act0(view), float), -1, 1)
        log["sv"].append(view)
        log["a"].append(a)
        part = orc.HOLDER.get("partner")
        log.setdefault("pc", []).append(
            np.asarray(part.last_cmd, float).copy() if part is not None else np.zeros(3)
        )
        return a

    subj.act = act
    out = run_episode(
        scene,
        routes,
        job["seat"],
        subj,
        role=scenario(job["role"]),
        tier="train",
        rng_seed=1000 * k + job["i"],
        leader_ctl="geo",
        record=record,
    )
    res = dict(job, outcome=out["outcome"], time=float(out.get("time", 0.0) or 0.0))
    if not record:
        return res
    goal = np.asarray(scene.goal, float)
    cols = {
        c: []
        for c in (
            "t",
            "bar",
            "dist",
            "edist",
            "speed",
            "a",
            "a_world",
            "p_cmd",
            "f_own",
            "f_partner",
            "f_own_xy",
            "bumped",
        )
    }
    for n, (v, a) in enumerate(zip(log["sv"], log["a"], strict=True)):
        bar = np.asarray(v.bar_pos[:2], float)
        x = np.asarray(v.bar_mat[:2, 0], float)
        x /= max(float(np.hypot(*x)), 1e-9)
        y = np.array((-x[1], x[0]))
        cols["t"].append(n * p.decision_dt)
        cols["bar"].append(bar)
        cols["dist"].append(routes.value(bar, 0))
        cols["edist"].append(float(np.hypot(*(bar - goal))))
        cols["speed"].append(float(np.hypot(*v.bar_lin_vel[:2])))
        cols["a"].append(a)
        cols["a_world"].append(np.array((*(a[0] * x + a[1] * y), a[2])))
        cols["p_cmd"].append(log["pc"][n])
        cols["f_own"].append(float(np.linalg.norm(v.wrench[:3])))
        cols["f_partner"].append(np.nan)
        cols["f_own_xy"].append(np.asarray(v.wrench[:2], float))
        cols["bumped"].append(False)
    arr = {c: np.asarray(v) for c, v in cols.items()}
    rp = out["replay"]
    every = max(1, int(round(p.decision_dt / rp["dt"])))
    rp["frames"] = rp["frames"][::every]
    meta = dict(
        subject=job["subject"],
        task=job["task"],
        bank_index=job["i"],
        start_skip=0.0,
        fam0=job["role"],
        kind=out["outcome"],
        time=len(arr["t"]) * p.decision_dt,
        seat=job["seat"],
    )
    d = Path(job["out"]) / job["subject"]
    d.mkdir(parents=True, exist_ok=True)
    stem = f"{job['role'].replace('>', '-')}_{job['task']}_{job['i']:02d}_s{job['seat']}"
    np.savez_compressed(d / f"{stem}.npz", meta=json.dumps(meta), **arr)
    (d / f"{stem}.replay.json").write_text(json.dumps(rp))
    return res | {"npz": str(d / f"{stem}.npz")}


def _rec(job):
    return episode(job, record=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--role", required=True)
    s.add_argument("--subjects", nargs="+", default=["comply", "oracle", "oracle_noturn"])
    s.add_argument("--workers", type=int, default=12)
    s.add_argument("--out", required=True)
    r = sub.add_parser("record")
    r.add_argument("--jobs", required=True, help="JSON list of {role, task, i, seat, subject}")
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    ctx = mp.get_context("forkserver")
    if a.cmd == "scan":
        jobs = [
            dict(role=a.role, subject=sj, task=t, i=i, seat=seat)
            for sj in a.subjects
            for t in TASKS
            for i in range(16)
            for seat in (0, 1)
        ]
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
            res = list(ex.map(episode, jobs, chunksize=4))
        Path(a.out).write_text(json.dumps(res))
        print("saved", a.out)
    else:
        jobs = [dict(j, out=a.out) for j in json.loads(a.jobs)]
        with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
            for res in ex.map(_rec, jobs):
                print(
                    res["subject"],
                    res["role"],
                    res["task"],
                    res["i"],
                    res["seat"],
                    res["outcome"],
                    res["npz"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
