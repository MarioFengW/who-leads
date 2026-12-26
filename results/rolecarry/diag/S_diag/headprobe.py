"""D1 of PLAN Dec 21 00:20: does a learner tell a passive partner from a leader, and does it act on
it? Per decision: the role head's output (partner authority estimate), whether the scripted
partner leads, and the learner's own push along the shortest route (a . g). Key 1, tier train, geo
leaders, both seats; the partner is read through the oracle module's registration hook
(measurement only).

    uv run --extra rolecarry python results/rolecarry/diag/S_diag/headprobe.py \
        --ckpt S2P_s32=runs/rolecarry/S2P_s32/final.pt --out results/rolecarry/diag/S_diag/head
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = (
    "follower",
    "hesit",
    "leader_strong",
    "leader_weak",
    "leader_tap",
    "leader>follower",
    "follower>leader",
)
TASKS = ("T1", "T4", "T8")
_S: dict = {}


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("oracle", HERE.parent / "N_oracle/oracle.py")
    om = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(om)
    om._patch()
    from who_leads.rolecarry.bank import RouteCache

    _S["om"], _S["cache"] = om, RouteCache()


def _job(job):
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import run_episode, scenario
    from who_leads.rolecarry.policy import RoleCarryAgent
    from who_leads.rolecarry.runner import own_frame

    key = job["name"]
    if key not in _S:
        _S[key] = RoleCarryAgent.load(job["path"], deterministic=True)
    agent = _S[key]
    scene = test_scenes(job["task"], 16, key=1)[job["i"]]
    routes = _S["cache"].get(scene)
    rec = []
    act0 = agent.act

    def act(view):
        a = np.clip(np.asarray(act0(view), float), -1, 1)
        p = _S["om"].HOLDER["partner"]
        r = agent.role()
        bar = np.asarray(view.bar_pos[:2], float)
        g = routes.direction(bar, 0)
        a_w = a[0] * own_frame(view)[0] + a[1] * own_frame(view)[1]
        rec.append(
            (
                float(r[0]) if r is not None else np.nan,
                bool(p.leading()),
                float(a_w @ g),
                float(p.t),
                float(getattr(p, "t_switch", np.inf)),
            )
        )
        return a

    agent.act = act
    try:
        out = run_episode(
            scene,
            routes,
            job["seat"],
            agent,
            role=scenario(job["row"]),
            tier="train",
            rng_seed=7 + 1000 * TASKS.index(job["task"]) + job["i"],
            leader_ctl="geo",
        )
    finally:
        agent.act = act0
    return dict(name=key, row=job["row"], outcome=out["outcome"], rec=rec)


def _auc(pos, neg):
    if not len(pos) or not len(neg):
        return None
    allv = np.concatenate((pos, neg))
    ranks = allv.argsort().argsort() + 1.0
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    jobs = [
        dict(name=c.split("=")[0], path=c.split("=")[1], row=row, task=t, i=i, seat=seat)
        for c in a.ckpt
        for row in ROWS
        for t in TASKS
        for i in range(16)
        for seat in (0, 1)
    ]
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init) as ex:
        eps = list(ex.map(_job, jobs, chunksize=2))
    res = {}
    for c in a.ckpt:
        nm = c.split("=")[0]
        r = {}
        lead_all, idle_all = [], []
        for row in ROWS:
            E = [e for e in eps if e["name"] == nm and e["row"] == row]
            recs = [x for e in E for x in e["rec"]]
            head = np.array([x[0] for x in recs])
            lead = np.array([x[1] for x in recs])
            push = np.array([x[2] for x in recs])
            cell = dict(
                n_dec=len(recs),
                head_mean=float(np.nanmean(head)),
                head_when_lead=float(np.nanmean(head[lead])) if lead.any() else None,
                head_when_not=float(np.nanmean(head[~lead])) if (~lead).any() else None,
                push_when_lead=float(np.mean(push[lead])) if lead.any() else None,
                push_when_not=float(np.mean(push[~lead])) if (~lead).any() else None,
                outcomes={
                    o: sum(e["outcome"] == o for e in E)
                    for o in ("success", "timeout", "collision", "detach", "drop")
                },
            )
            if ">" in row:
                pre, post = [], []
                for e in E:
                    for h, _, _, t, ts in e["rec"]:
                        if ts - 3 <= t < ts:
                            pre.append(h)
                        elif ts + 1 <= t < ts + 4:
                            post.append(h)
                cell["head_3s_before_switch"] = float(np.nanmean(pre)) if pre else None
                cell["head_1to4s_after_switch"] = float(np.nanmean(post)) if post else None
            lead_all += list(head[lead])
            idle_all += list(head[~lead])
            r[row] = cell
        r["auc_head_lead_vs_not"] = _auc(np.array(lead_all), np.array(idle_all))
        res[nm] = r
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    for nm, r in res.items():
        print(f"== {nm}  AUC(head: leading vs not) {r['auc_head_lead_vs_not']}")
        for row in ROWS:
            c = r[row]

            def f(x):
                return "  -  " if x is None else f"{x:5.2f}"

            extra = ""
            if "head_3s_before_switch" in c:
                extra = (
                    f" | head before {f(c['head_3s_before_switch'])} "
                    f"after {f(c['head_1to4s_after_switch'])}"
                )
            print(
                f"  {row:16s} head lead {f(c['head_when_lead'])} not {f(c['head_when_not'])} | "
                f"push lead {f(c['push_when_lead'])} not {f(c['push_when_not'])}{extra} | "
                f"{c['outcomes']}"
            )


if __name__ == "__main__":
    main()
