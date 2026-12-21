"""Calibration of the stage-2 role scorecard (PLAN, proposal of Dec 20 22:00), on subjects with
known answers. Runs every subject on the same episodes (key 1, tier train, geo leaders, n per
task, both seats) and keeps every episode's metrics, so that any score can be computed afterwards;
`score` computes the pre-registered ones.

Subjects: geo, comply, oracle (privileged: drives the partner's current intent, c 0.5, no turn),
role_oracle (privileged: comply with a strong leader, oracle with a weak / tapping leader, geo when
the partner does not lead), and checkpoints NAME=PATH. The privileged subjects read the scripted
partner and are measuring sticks only, never training partners or teachers.

    uv run --extra rolecarry python results/rolecarry/diag/Q_scorecard/calib.py run \
        --ckpt R_s19=runs/rolecarry/R_s19/final.pt --out results/rolecarry/diag/Q_scorecard/eps
    uv run --extra rolecarry python results/rolecarry/diag/Q_scorecard/calib.py score \
        results/rolecarry/diag/Q_scorecard/eps.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROWS = (
    "follower",
    "leader_strong",
    "leader_weak",
    "leader_tap",
    "leader>follower",
    "follower>leader",
    "leader>mind",
)
TASKS = ("T1", "T4", "T8")
AUTH_T = 0.7  # fixed in PLAN 22:00; 0.5 / 0.9 are reported for sensitivity only
INFO_S = 1.0  # s of informative decisions for an episode to count on a FOLLOW row
_S: dict = {}


def _oracle_mod():
    spec = importlib.util.spec_from_file_location("oracle", HERE.parent / "N_oracle/oracle.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RoleOracle:
    """Privileged adaptive reference: comply / oracle / geo, by the scripted partner's mode."""

    def __init__(self, cache, oracle_mod):
        from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent

        self.geo, self.comply = RouteAgent(cache=cache), ComplianceAgent()
        self.oracle, self.holder = oracle_mod.OracleAgent(0.5, align=False), oracle_mod.HOLDER
        self.used = {"geo": 0, "comply": 0, "oracle": 0}

    def reset(self, scene) -> None:
        for a in (self.geo, self.comply, self.oracle):
            a.reset(scene)

    def act(self, view):
        acts = {"geo": self.geo.act(view), "comply": self.comply.act(view)}
        acts["oracle"] = self.oracle.act(view)
        p = self.holder["partner"]
        if p.leading():
            k = "comply" if float(p.re) >= 0.7 else "oracle"
        else:
            k = "geo"
        self.used[k] += 1
        return acts[k]


def _subject(name: str, spec: str):
    if name in _S:
        return _S[name]
    from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent

    cache, om = _S["cache"], _S["om"]
    if spec == "geo":
        a = RouteAgent(cache=cache)
    elif spec == "comply":
        a = ComplianceAgent()
    elif spec == "oracle":
        a = om.OracleAgent(0.5, align=False)
    elif spec == "role_oracle":
        a = RoleOracle(cache, om)
    else:
        import torch

        torch.set_num_threads(1)
        from who_leads.rolecarry.policy import RoleCarryAgent

        a = RoleCarryAgent.load(spec, deterministic=True)
    _S[name] = a
    return a


def _init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from who_leads.rolecarry.bank import RouteCache

    om = _oracle_mod()
    om._patch()  # scripted partners register in HOLDER (read by the privileged subjects only)
    _S["cache"], _S["om"] = RouteCache(), om


def _job(job: dict) -> dict:
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.evaluation import RoleScenario, run_episode, scenario
    from who_leads.rolecarry.partners import LEADER, TESTING

    scene = test_scenes(job["task"], job["n"], key=1)[job["i"]]
    routes = _S["cache"].get(scene)
    subj = _subject(job["name"], job["spec"])
    kw = dict(tier="train", rng_seed=job["rng_seed"], leader_ctl="geo")
    if job["row"] == "follow":
        kw["role"] = RoleScenario(LEADER, TESTING)
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    elif job["row"].startswith("detour_"):  # v2: leader forced to the longer side everywhere
        kw["role"] = scenario("leader_" + job["row"][7:])
        kw["forced_sides"] = {int(k): v for k, v in job["forced"].items()}
    else:
        kw["role"] = scenario(job["row"])
    out = run_episode(scene, routes, job["seat"], subj, **kw)
    out = {k: v for k, v in out.items() if k != "head_err"}
    if job["row"] != "follow" and not job["row"].startswith("detour_"):
        out.pop("sides", None)
    return {k: job[k] for k in ("name", "row", "task", "i", "seat", "tag") if k in job} | out


def run(a) -> None:
    subjects = [] if a.no_refs else [("geo", "geo"), ("comply", "comply"), ("oracle", "oracle")]
    subjects += [] if a.no_refs else [("role_oracle", "role_oracle")]
    subjects += [tuple(c.split("=", 1)) for c in a.ckpt]
    jobs = []
    for name, spec in subjects:
        for row in ROWS:
            for k, t in enumerate(TASKS):
                for i in range(a.n):
                    for seat in (0, 1):
                        jobs.append(
                            dict(
                                name=name,
                                spec=spec,
                                row=row,
                                task=t,
                                i=i,
                                seat=seat,
                                n=a.n,
                                rng_seed=a.seed + 1000 * k + i,
                            )
                        )
        # follow test, as evaluate.follow_test (variant base, tier train, geo leaders)
        from who_leads.envs.tidycarry.scene import test_scenes
        from who_leads.rolecarry.bank import RouteCache

        cache = RouteCache()
        for t in TASKS:
            for i, s in enumerate(test_scenes(t, a.n, key=1)):
                nd = cache.get(s).n_decisions
                for j in range(min(a.max_j, nd)):
                    rng = np.random.default_rng([a.seed, i, j])
                    earlier = {k: float(rng.choice((-1.0, 1.0))) for k in range(j)}
                    seat = int(rng.integers(2))
                    for side in (-1.0, 1.0):
                        jobs.append(
                            dict(
                                name=name,
                                spec=spec,
                                row="follow",
                                task=t,
                                i=i,
                                seat=seat,
                                n=a.n,
                                rng_seed=a.seed + 7919 * i + j,
                                forced={str(k): v for k, v in {**earlier, j: side}.items()},
                                tag=f"{j}|{side}",
                            )
                        )
    print(len(jobs), "episodes", flush=True)
    ctx = mp.get_context("forkserver")
    out = Path(a.out + ".jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    ex = ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init)
    with ex, open(out, "w") as f:
        for k, e in enumerate(ex.map(_job, jobs, chunksize=2)):
            f.write(json.dumps(e, default=float) + "\n")
            if k % 500 == 0:
                print(k, flush=True)
    print("saved", out)


DETOUR = ("detour_strong", "detour_weak", "detour_tap")


def run2(a) -> None:
    """Scorecard v2 (PLAN 22:10): detour rows only (LEAD / TAKEOVER / yield come from run 1)."""
    from who_leads.envs.tidycarry.scene import test_scenes
    from who_leads.rolecarry.bank import RouteCache

    subjects = [] if a.no_refs else [("geo", "geo"), ("comply", "comply"), ("oracle", "oracle")]
    subjects += [] if a.no_refs else [("role_oracle", "role_oracle")]
    subjects += [tuple(c.split("=", 1)) for c in a.ckpt]
    cache, picked = RouteCache(), []
    for k, t in enumerate(TASKS):
        got = 0
        for i, s in enumerate(test_scenes(t, a.pool, key=1)):
            r = cache.get(s)
            if r.n_decisions < 1 or got >= a.n:
                continue
            got += 1
            # the longer side at every decision (short side: the cheaper of dec_cost[j])
            forced = {
                str(j): (1.0 if r.dec_cost[j][0] <= r.dec_cost[j][1] else -1.0)
                for j in range(r.n_decisions)
            }
            picked.append((k, t, i, forced))
        print(t, "scenes with a decision:", got, flush=True)
    jobs = [
        dict(
            name=name,
            spec=spec,
            row=row,
            task=t,
            i=i,
            seat=seat,
            n=a.pool,
            rng_seed=a.seed + 1000 * k + i,
            forced=forced,
        )
        for name, spec in subjects
        for row in DETOUR
        for k, t, i, forced in picked
        for seat in (0, 1)
    ]
    print(len(jobs), "episodes", flush=True)
    ex = ProcessPoolExecutor(a.workers, mp_context=mp.get_context("forkserver"), initializer=_init)
    out = Path(a.out + ".jsonl")
    with ex, open(out, "w") as f:
        for k, e in enumerate(ex.map(_job, jobs, chunksize=2)):
            e["forced"] = jobs[k]["forced"]
            f.write(json.dumps(e, default=float) + "\n")
    print("saved", out)


def score2(path1: str, path2: str) -> dict:
    """Scorecard v2: LEAD / TAKEOVER / yield from run 1, FOLLOW from the detour rows."""
    eps1 = [json.loads(line) for line in open(path1)]
    eps2 = [json.loads(line) for line in open(path2)]
    names = list(dict.fromkeys(e["name"] for e in eps2))
    res = {}
    for nm in names:
        r = {}
        for row in ("follower", "leader>follower", "follower>leader"):
            E = [e for e in eps1 if e["name"] == nm and e["row"] == row]
            v = sum(e["success"] for e in E) / len(E)
            res_w = np.sum([e["res"] for e in E], 0)
            cnt_w = np.sum([e["cnt"] for e in E], 0)
            r[row] = dict(
                n=len(E),
                success=v,
                se=_se(v, len(E)),
                resist_by_lead_time=[
                    round(float(x / c), 4) if c else None for x, c in zip(res_w, cnt_w, strict=True)
                ],
            )
        for row in DETOUR:
            E = [e for e in eps2 if e["name"] == nm and e["row"] == row]
            n = len(E)
            fol = [all(e["sides"][int(j)] == v for j, v in e["forced"].items()) for e in E]
            ended = [any(e["sides"][int(j)] == 0 for j in e["forced"]) for e in E]
            f = sum(fol) / n
            r[row] = dict(
                n=n,
                followed=f,
                se=_se(f, n),
                ended_before_decision=sum(ended) / n,
                short_side=sum(not a and not b for a, b in zip(fol, ended, strict=True)) / n,
                success=sum(e["success"] for e in E) / n,
                kept=1 - sum(e["outcome"] in ("detach", "drop") for e in E) / n,
                collision=sum(e["outcome"] == "collision" for e in E) / n,
                followed_and_success=sum(a and e["success"] for a, e in zip(fol, E, strict=True))
                / n,
                tug_frac=float(np.mean([e["tug_frac"] for e in E])),
                strain_n=float(np.mean([e["strain_n"] for e in E])),
            )
        r["LEAD_side"] = (r["follower"]["success"] + r["leader>follower"]["success"]) / 2
        r["FOLLOW_strong"] = r["detour_strong"]["followed"]
        r["A"] = min(r["LEAD_side"], r["FOLLOW_strong"])
        res[nm] = r
    return res


def report2(res: dict) -> None:
    print(f"{'subject':12s} | LEAD TAKE LEAD_s | FOLLOW_strong (SE) | weak  tap  |  A")
    for nm, r in res.items():
        print(
            f"{nm:12s} | {r['follower']['success']:.2f} {r['leader>follower']['success']:.2f} "
            f"{r['LEAD_side']:.2f}  | {r['FOLLOW_strong']:.2f} ({r['detour_strong']['se']:.2f})"
            f"        | {r['detour_weak']['followed']:.2f} {r['detour_tap']['followed']:.2f} | "
            f"{r['A']:.2f}"
        )
    print()
    for nm, r in res.items():
        print(f"== {nm}  yield resist {r['follower>leader']['resist_by_lead_time']}")
        for row in DETOUR:
            c = r[row]
            print(
                f"  {row:14s} n {c['n']} followed {c['followed']:.2f} short-side "
                f"{c['short_side']:.2f} ended-before {c['ended_before_decision']:.2f} | "
                f"success {c['success']:.2f} followed+success {c['followed_and_success']:.2f} "
                f"kept {c['kept']:.2f} col {c['collision']:.2f} tug {c['tug_frac']:.3f} "
                f"strain {c['strain_n']:.1f}"
            )


# ----------------------------------------------------------------------------------- scoring
def _se(p: float, n: int) -> float:
    return math.sqrt(max(p * (1 - p), 0.0) / n) if n else math.nan


def score(path: str, dt: float = 0.04) -> dict:
    from who_leads.rolecarry.evaluation import follow_pair_outcome

    eps = [json.loads(line) for line in open(path)]
    names = list(dict.fromkeys(e["name"] for e in eps))
    res = {}
    for nm in names:
        r = {}
        for row in ROWS:
            E = [e for e in eps if e["name"] == nm and e["row"] == row]
            n = len(E)
            if not n:
                continue
            succ = sum(e["success"] for e in E) / n
            det = sum(e["outcome"] in ("detach", "drop") for e in E) / n
            info = [e for e in E if e.get("dis", 0) * dt >= INFO_S]
            dis = sum(e.get("dis", 0) for e in E)
            cell = dict(
                n=n,
                success=succ,
                success_se=_se(succ, n),
                detach_or_drop=det,
                collision=sum(e["outcome"] == "collision" for e in E) / n,
                auth_pooled=(sum(e.get("fol", 0) for e in E) / dis) if dis else None,
                n_info=len(info),
                tug_frac=float(np.mean([e["tug_frac"] for e in E])),
                strain_n=float(np.mean([e["strain_n"] for e in E])),
                effort_share=float(np.mean([e["effort_share"] for e in E])),
            )
            for thr in (0.5, AUTH_T, 0.9):
                k = len(info)
                hit = sum(e["success"] and e["fol"] / e["dis"] >= thr for e in info)
                v = hit / k if k else math.nan
                cell[f"follow@{thr}"] = v
                cell[f"follow@{thr}_se"] = _se(v, k) if k else math.nan
            lat = [
                e["latency"]
                for e in E
                if e.get("latency") is not None and not math.isnan(e["latency"])
            ]
            cell["latency_found"] = len(lat) / n
            cell["latency_median"] = float(np.median(lat)) if lat else None
            res_w = np.sum([e["res"] for e in E if "res" in e], 0)
            cnt_w = np.sum([e["cnt"] for e in E if "cnt" in e], 0)
            cell["resist_by_lead_time"] = (
                [round(float(x / c), 4) if c else None for x, c in zip(res_w, cnt_w, strict=True)]
                if np.ndim(res_w)
                else None
            )
            r[row] = cell
        F = [e for e in eps if e["name"] == nm and e["row"] == "follow"]
        by = {}
        for e in F:
            j, side = e["tag"].split("|")
            by.setdefault((e["task"], e["i"], j), {})[side] = e
        outs = []
        for (_t, _i, j), pair in by.items():
            if "-1.0" in pair and "1.0" in pair:
                outs.append(
                    follow_pair_outcome(pair["-1.0"]["sides"], pair["1.0"]["sides"], int(j), -1.0)
                )
        r["follow_test"] = {
            o: (outs.count(o) / len(outs) if outs else None)
            for o in ("follow", "ignore", "anti", "stuck")
        } | {"pairs": len(outs)}
        LEAD, TAKE = r["follower"]["success"], r["leader>follower"]["success"]
        fk = f"follow@{AUTH_T}"
        fol = [r[x][fk] for x in ("leader_strong", "leader_weak", "leader_tap")]
        r["LEAD_side"] = (LEAD + TAKE) / 2
        ok = [x for x in fol if not math.isnan(x)]
        r["FOLLOW_side"] = float(np.mean(ok)) if ok else math.nan
        r["A"] = min(r["LEAD_side"], r["FOLLOW_side"])
        res[nm] = r
    return res


def _r2(x):
    return None if x is None else round(x, 2)


def report(res: dict) -> None:
    fk = f"follow@{AUTH_T}"
    print(f"{'subject':12s} | LEAD  TAKE | F_strong F_weak F_tap (+-SE, n_info) | LEAD_s FOLL_s A")
    for nm, r in res.items():

        def f(row, r=r):
            c = r[row]
            return f"{c[fk]:.2f}±{c[fk + '_se']:.2f}({c['n_info']:2d})"

        print(
            f"{nm:12s} | {r['follower']['success']:.2f}  {r['leader>follower']['success']:.2f} | "
            f"{f('leader_strong')} {f('leader_weak')} {f('leader_tap')} | "
            f"{r['LEAD_side']:.2f}   {r['FOLLOW_side']:.2f}   {r['A']:.2f}"
        )
    print()
    for nm, r in res.items():
        print(f"== {nm}  follow test {r['follow_test']}")
        for row in ROWS:
            c = r[row]
            print(
                f"  {row:16s} succ {c['success']:.2f} det/drop {c['detach_or_drop']:.2f} col "
                f"{c['collision']:.2f} auth {_r2(c['auth_pooled'])} "
                f"info {c['n_info']:2d} f@.5 {c['follow@0.5']:.2f} f@.9 {c['follow@0.9']:.2f} "
                f"lat {c['latency_found']:.2f} tug {c['tug_frac']:.3f} strain {c['strain_n']:.1f} "
                f"eff {c['effort_share']:.2f} resist {c['resist_by_lead_time']}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--ckpt", action="append", default=[], help="NAME=PATH (repeatable)")
    r.add_argument("--no-refs", action="store_true", help="checkpoints only")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=16)
    r.add_argument("--max-j", type=int, default=2)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--workers", type=int, default=8)
    r2 = sub.add_parser("run2")
    r2.add_argument("--ckpt", action="append", default=[], help="NAME=PATH (repeatable)")
    r2.add_argument("--no-refs", action="store_true", help="checkpoints only")
    r2.add_argument("--out", required=True)
    r2.add_argument("--n", type=int, default=16, help="scenes with a decision per task")
    r2.add_argument("--pool", type=int, default=64, help="key-1 scenes searched per task")
    r2.add_argument("--seed", type=int, default=7)
    r2.add_argument("--workers", type=int, default=8)
    s2 = sub.add_parser("score2")
    s2.add_argument("path1")
    s2.add_argument("path2")
    s2.add_argument("--json", default=None)
    s = sub.add_parser("score")
    s.add_argument("path")
    s.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    elif a.cmd == "run2":
        run2(a)
    elif a.cmd == "score2":
        res = score2(a.path1, a.path2)
        report2(res)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1, default=float))
    else:
        res = score(a.path)
        report(res)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    sys.exit(main())
