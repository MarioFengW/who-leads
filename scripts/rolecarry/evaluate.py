"""Evaluate rolecarry subjects on the spec's fixed test scenes (port of zsc-carry g5b_role_eval.py
and the follow test of g5b_adapt_eval.py; definitions in docs/rolecarry/EVAL.md).

Subjects (--subject NAME=SPEC, repeatable): SPEC = a rolecarry checkpoint path, "geo" (RouteAgent:
shortest route, ignores the partner), "comply" (ComplianceAgent: gives way, no intent) or
"assist[c]" (AssistAgent: adds effort along the bar's motion, following share c, default 0.3).

Role scenarios (--roles): axis (default; leader_strong, leader_weak, leader_tap, follower, hesit;
leader>follower, follower>leader, leader>mind), quad (the 2D names below), all.

Sets (--set):
  spec    the spec's outcome table (success / detach / collision / drop / timeout, time, touches,
  contact
          time) with --partner: "self" (the subject in both seats), geo, comply, a checkpoint path,
          or role:<scenario> (a scripted partner, scenarios below)
  fixed   E1: one scripted role for the whole episode: leader_eff, leader_test, steer_cont,
  steer_tap,
          assist, passive, hesit
  switch  E2: role A until t ~ U(15, 35) s, then role B: leader>passive, passive>leader,
  leader>steer,
          steer>passive, assist>leader, leader>assist, leader>mind
  follow  E3, paired: for each scene and each of its first --max-j real decisions j, two episodes
  identical up
          to j (same scene, seat, partner draws, earlier sides) whose stubborn leader insists on
          opposite sides at j; follow = the bar passed j on the leader's side in both. --variants
          base weak tap_slow
Tiers (--tier) = how the scripted partner expresses its role: train (training styles), val (delay
0.7-0.9 s, +-35 deg offset, continuous direction for half, slow taps, switch back after 1.5-3 s),
test (SEALED: bursts, fading force, switch back after 0.5-1.5 s; needs --unseal). Scenes
(--scene-key): 1 = our validation set (default; for choosing checkpoints), 0 = the team's official
test set (final numbers only; needs --official). Both seats are always run.

    uv run --extra rolecarry python scripts/rolecarry/evaluate.py --subject
    R1=runs/rolecarry/R1_s1/final.pt \
        --set spec fixed switch follow --tasks T4 --n 64 --tier val --out results/rolecarry/R1_val
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from who_leads.envs.tidycarry.scene import test_scenes
from who_leads.rolecarry.agents import AssistAgent, ComplianceAgent, RouteAgent
from who_leads.rolecarry.bank import RouteCache
from who_leads.rolecarry.evaluation import (
    AXIS_FIXED,
    AXIS_SWITCH,
    FIXED,
    FOLLOW_VARIANTS,
    QUAD_FIXED,
    QUAD_SWITCH,
    SWITCH,
    aggregate,
    follow_pair_outcome,
    run_episode,
    scenario,
)
from who_leads.rolecarry.partners import LEADER, TESTING

_STATE: dict = {}


def make_agent(spec: str, cache: RouteCache, stochastic: bool = False, raw_mean: bool = False):
    if spec == "geo":
        return RouteAgent(cache=cache)
    if spec == "comply":
        return ComplianceAgent()
    if spec.startswith("assist"):  # "assist" (c 0.3) or "assist<c>"
        return AssistAgent(cache=cache, c=float(spec[6:] or 0.3))
    import torch

    torch.set_num_threads(1)
    from who_leads.rolecarry.policy import RoleCarryAgent

    return RoleCarryAgent.load(spec, deterministic=not stochastic, raw_mean=raw_mean)


def _init(
    subject_spec: str, partner_spec: str | None, stochastic: bool = False, raw_mean: bool = False
):
    cache = RouteCache()
    _STATE["cache"] = cache
    _STATE["stochastic"] = stochastic
    _STATE["subject"] = make_agent(subject_spec, cache, stochastic, raw_mean)
    _STATE["partner"] = None
    if partner_spec and not partner_spec.startswith("role:"):
        _STATE["partner"] = make_agent(
            subject_spec if partner_spec == "self" else partner_spec, cache, stochastic, raw_mean
        )


def _job(job: dict) -> dict:
    cache = _STATE["cache"]
    scene = job["scene"]
    routes = cache.get(scene)
    kw = dict(
        tier=job.get("tier", "train"),
        rng_seed=job["rng_seed"],
        leader_ctl=job.get("leader_ctl", "v7"),
    )
    if job.get("role"):
        kw["role"] = scenario(job["role"])
    else:
        kw["partner_agent"] = _STATE["partner"]
    if job.get("forced") is not None:
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
        kw["role"] = job["role_obj"]
    if job.get("overrides"):
        kw["partner_overrides"] = job["overrides"]
    if _STATE.get("stochastic"):
        import torch

        torch.manual_seed(2 * int(job["rng_seed"]) + int(job["seat"]))  # same draws for any worker
    out = run_episode(scene, routes, job["seat"], _STATE["subject"], **kw)
    out["task"] = scene.task
    out["scene_seed"] = scene.seed
    out["n_decisions"] = routes.n_decisions
    return {**{k: job[k] for k in ("tag",) if k in job}, **out}


def run_jobs(subject_spec, partner_spec, jobs, workers, stochastic=False, raw_mean=False):
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(
        workers,
        mp_context=ctx,
        initializer=_init,
        initargs=(subject_spec, partner_spec, stochastic, raw_mean),
    ) as pool:
        return list(pool.map(_job, jobs, chunksize=max(1, len(jobs) // (workers * 8) or 1)))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--subject", action="append", default=[], help="NAME=SPEC (repeatable)")
    ap.add_argument("--out", required=True, help="output path without .json")
    ap.add_argument(
        "--set", nargs="+", default=["spec"], choices=["spec", "fixed", "switch", "follow"]
    )
    ap.add_argument("--partner", default="self", help="partner for --set spec")
    ap.add_argument("--tasks", nargs="+", default=["T1", "T4", "T8"])
    ap.add_argument("--n", type=int, default=128, help="scenes per task")
    ap.add_argument("--scene-key", type=int, default=1)
    ap.add_argument("--official", action="store_true", help="allow --scene-key 0 (team test set)")
    ap.add_argument("--tier", default="train", choices=["train", "val", "val2", "test"])
    ap.add_argument("--unseal", action="store_true")
    ap.add_argument(
        "--leader-ctl",
        default="v7",
        choices=["v7", "geo"],
        help="how scripted leaders steer (partners.LEADER_CTLS; v7 = every result before Dec 20)",
    )
    ap.add_argument(
        "--roles",
        default="axis",
        choices=["axis", "quad", "all"],
        help="role scenarios of fixed / switch: axis (one-axis names), quad (2D names), all",
    )
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--max-j", type=int, default=2)
    ap.add_argument("--variants", nargs="+", default=["base"], choices=sorted(FOLLOW_VARIANTS))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument(
        "--stochastic",
        action="store_true",
        help="sample checkpoint actions (default: the expected executed action E[clip(a)])",
    )
    ap.add_argument(
        "--raw-mean", action="store_true", help="deterministic clip(mu) (before Dec 19)"
    )
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    if a.scene_key == 0 and not a.official:
        sys.exit(
            "--scene-key 0 is the team's official test set: add --official (final numbers only)"
        )
    if a.tier == "test" and not a.unseal:
        sys.exit("the test tier is sealed until a checkpoint is chosen: add --unseal")
    scenes = {t: test_scenes(t, a.n, key=a.scene_key) for t in a.tasks}
    results = {"args": vars(a)}
    for item in a.subject:
        name, spec = item.split("=", 1)
        res = {"spec": spec}
        t0 = time.time()
        for st in a.set:
            if st == "spec":
                role_partner = a.partner[5:] if a.partner.startswith("role:") else None
                jobs = [
                    dict(
                        scene=s,
                        seat=seat,
                        rng_seed=a.seed + i,
                        role=role_partner,
                        tier=a.tier,
                        leader_ctl=a.leader_ctl,
                    )
                    for t in a.tasks
                    for i, s in enumerate(scenes[t])
                    for seat in (0, 1)
                ]
                eps = run_jobs(spec, a.partner, jobs, a.workers, a.stochastic, a.raw_mean)
                res["spec"] = {
                    "partner": a.partner,
                    "all": aggregate(eps),
                    **{t: aggregate([e for e in eps if e["task"] == t]) for t in a.tasks},
                }
                print(name, "spec", json.dumps(res["spec"]["all"]), flush=True)
            elif st in ("fixed", "switch"):
                if a.roles == "axis":
                    names = list(AXIS_FIXED if st == "fixed" else AXIS_SWITCH)
                elif a.roles == "quad":
                    names = list(QUAD_FIXED if st == "fixed" else QUAD_SWITCH)
                else:
                    names = list(FIXED if st == "fixed" else SWITCH)
                for sname in names:
                    if a.only and sname not in a.only:
                        continue
                    jobs = [
                        dict(
                            scene=s,
                            seat=seat,
                            rng_seed=a.seed + 1000 * k + i,
                            role=sname,
                            tier=a.tier,
                            leader_ctl=a.leader_ctl,
                        )
                        for k, t in enumerate(a.tasks)
                        for i, s in enumerate(scenes[t])
                        for seat in (0, 1)
                    ]
                    eps = run_jobs(spec, None, jobs, a.workers, a.stochastic, a.raw_mean)
                    res[sname] = aggregate(eps)
                    print(name, sname, json.dumps(res[sname]), flush=True)
            elif st == "follow":
                res["follow"] = follow_test(spec, scenes, a)
                print(name, "follow", json.dumps(res["follow"]["summary"]), flush=True)
        res["seconds"] = round(time.time() - t0, 1)
        results[name] = res
    out = Path(a.out + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, default=float))
    print("saved", out)


def follow_test(spec: str, scenes: dict, a) -> dict:
    """E3: paired counterfactual follow test (stubborn leader, testing route, earlier sides random
    but shared, efficient after j)."""
    from who_leads.rolecarry.evaluation import RoleScenario

    cache = RouteCache()
    jobs, keys = [], []
    for t, sc in scenes.items():
        for i, s in enumerate(sc):
            nd = cache.get(s).n_decisions
            for j in range(min(a.max_j, nd)):
                rng = np.random.default_rng([a.seed, i, j])
                earlier = {k: float(rng.choice((-1.0, 1.0))) for k in range(j)}
                seat = int(rng.integers(2))
                for var in a.variants:
                    for side in (-1.0, 1.0):
                        forced = {**earlier, j: side}
                        jobs.append(
                            dict(
                                scene=s,
                                seat=seat,
                                rng_seed=a.seed + 7919 * i + j,
                                tier="train",
                                leader_ctl=a.leader_ctl,
                                forced={str(k): v for k, v in forced.items()},
                                role_obj=RoleScenario(LEADER, TESTING),
                                overrides=FOLLOW_VARIANTS[var],
                                tag=f"{t}|{i}|{j}|{var}|{side}",
                            )
                        )
                    keys.append((t, i, j, var))
    eps = run_jobs(spec, None, jobs, a.workers, a.stochastic, a.raw_mean)
    by = {e["tag"]: e for e in eps}
    per = {}
    for t, i, j, var in keys:
        ea, eb = by[f"{t}|{i}|{j}|{var}|-1.0"], by[f"{t}|{i}|{j}|{var}|1.0"]
        o = follow_pair_outcome(ea["sides"], eb["sides"], j, -1.0)
        succ = ea["success"] and eb["success"]
        per.setdefault(var, []).append({"task": t, "j": j, "outcome": o, "both_success": succ})
    summary = {}
    for var, rows in per.items():
        n = len(rows)
        summary[var] = {
            "pairs": n,
            **{
                o: round(sum(r["outcome"] == o for r in rows) / n, 4) if n else math.nan
                for o in ("follow", "ignore", "anti", "stuck")
            },
            "follow_success": round(
                sum(r["outcome"] == "follow" and r["both_success"] for r in rows) / n, 4
            )
            if n
            else math.nan,
            "by_j": {
                j: round(np.mean([r["outcome"] == "follow" for r in rows if r["j"] == j]), 4)
                for j in sorted({r["j"] for r in rows})
            },
        }
    return {"summary": summary, "pairs": per}


if __name__ == "__main__":
    main()
