"""Diagnose batch 1: run learners (scripted or checkpoints) on the *training* distribution.

Each subject sits in the learner seat of `CarryEpisode` with a `RolePartner` from a pool, on the
training banks, exactly as in training (training reward, spec rules unless --soft-contacts). For
every episode it records the outcome, the training return, the partner's first family and, for
failures, the event that ended the episode. This answers:

- what the scripted ceilings are on the training distribution (geo, comply, zero);
- whether the training reward ranks the good scripted agents above the learned policies;
- which partner families and which failure kinds dominate.

    uv run --extra rolecarry python scripts/rolecarry/diagnose.py \
        --subjects geo comply zero runs/rolecarry/B1_axis_s1/final.pt \
        --pools axis passive leaders --n 96 --workers 12 --out results/rolecarry/diag/scripted.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from who_leads.envs.tidycarry import Params  # noqa: E402
from who_leads.rolecarry.agents import AssistAgent, ComplianceAgent, RouteAgent  # noqa: E402
from who_leads.rolecarry.bank import SceneBank, bank_name  # noqa: E402
from who_leads.rolecarry.partners import FAM_NAMES, RolePartner  # noqa: E402
from who_leads.rolecarry.runner import CarryEpisode  # noqa: E402

TASKS = ("T1", "T4", "T8")


class ZeroAgent:
    def reset(self, scene) -> None:
        pass

    def act(self, view) -> np.ndarray:
        return np.zeros(3)


class LazyAgent:
    """A learner seat that behaves like the pool's passive partner: wishes to stand still and goes
    with the bar by a following share c (the Driver's admittance rule)."""

    def __init__(self, params: Params, c: float = 0.9):
        from who_leads.rolecarry.driver import Driver

        self.driver, self.c = Driver(params), c

    def reset(self, scene) -> None:
        self.driver.reset()

    def act(self, view) -> np.ndarray:
        return self.driver.step(view, np.zeros(2), 0.0, self.c)


def make_subject(name: str, params: Params, stochastic: bool, raw_mean: bool = False):
    if name.startswith("lazy"):
        return LazyAgent(params, float(name[4:] or 0.9))
    if name == "geo":
        return RouteAgent(params)
    if name == "comply":
        return ComplianceAgent(params)
    if name.startswith("assist"):  # "assist" (c 0.3) or "assist<c>"
        return AssistAgent(params, c=float(name[6:] or 0.3))
    if name == "zero":
        return ZeroAgent()
    from who_leads.rolecarry.policy import RoleCarryAgent

    return RoleCarryAgent.load(name, params, deterministic=not stochastic, raw_mean=raw_mean)


def fail_kind(info: dict, seat: int) -> str:
    """The outcome, refined by the first matching event: who hit (own / partner robot / bar) or
    which grasp let go (own / partner)."""
    out = info["outcome"]
    for ev in info.get("events") or []:
        text = json.dumps(ev, default=str) if not isinstance(ev, str) else ev
        if out in text:
            who = "bar" if "bar" in text else "?"
            for r in (0, 1):
                if f"robot{r}" in text:
                    who = "own" if r == seat else "partner"
            return f"{out}:{who}"
    return out


def run_chunk(job: dict) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch

    torch.set_num_threads(1)
    if job.get("align_gain") is not None:  # diagnostic: scripted leaders align the bar lengthwise
        import who_leads.rolecarry.partners as partners_mod

        partners_mod.ALIGN_GAIN = job["align_gain"]
    if job.get("route_p"):  # diagnostic: leader route mix (efficient, testing, drag)
        import who_leads.rolecarry.partners as partners_mod

        partners_mod.ROUTE_P = tuple(job["route_p"])
    if job.get("no_quant"):  # diagnostic: scripted partners steer continuously, not by 8 keys
        from who_leads.rolecarry.partners import RolePartner as _RP

        _RP._quant = lambda self, d: np.asarray(d, float)
    params = Params(contact_ends_episode=not job["soft"])
    rng = np.random.default_rng(job["seed"])
    banks = {
        t: SceneBank(REPO / "cache/rolecarry/banks" / bank_name(t, "eval", 0, 512)) for t in TASKS
    }
    subj = make_subject(job["subject"], params, job["stochastic"])
    out = []
    for k in range(job["n"]):
        task = TASKS[k % 3]
        bank = banks[task]
        i = int(rng.integers(len(bank)))
        partner = RolePartner(
            np.random.default_rng([job["seed"], k]),
            params,
            pool=job["pool"],
            p_dead_end=job["dead"],
            style=job["style"],
            **job.get("partner_kw", {}),
        )
        ep = CarryEpisode(partner, params)
        seat = int(rng.integers(2))
        ep.reset(bank.scenes[i], bank.routes(i), seat)
        subj.reset(bank.scenes[i])
        fams = Counter()
        while True:
            _, _, term, trunc, info = ep.step(subj.act(ep.view))
            fams[FAM_NAMES[partner.fam]] += 1
            if term or trunc:
                break
        fam0 = fams.most_common(1)[0][0]  # the family that held longest
        s = ep.episode_summary(info)
        s.update(fam0=fam0, kind=fail_kind(info, seat), return_=float(s.pop("return")))
        out.append({k2: (v.item() if hasattr(v, "item") else v) for k2, v in s.items()})
    return out


def summarize(eps: list[dict]) -> dict:
    n = len(eps)
    oc = Counter(e["outcome"] for e in eps)
    res = {
        "n": n,
        "return": round(float(np.mean([e["return_"] for e in eps])), 3),
        **{k: round(v / n, 3) for k, v in sorted(oc.items())},
    }
    by_task = defaultdict(list)
    by_fam = defaultdict(list)
    for e in eps:
        by_task[e["task"]].append(e["success"])
        by_fam[e["fam0"]].append(e)
    res["success_by_task"] = {t: round(float(np.mean(v)), 3) for t, v in sorted(by_task.items())}
    res["by_family"] = {
        f: {
            "n": len(v),
            "success": round(float(np.mean([e["success"] for e in v])), 3),
            "collision": round(float(np.mean([e["outcome"] == "collision" for e in v])), 3),
            "detach": round(float(np.mean([e["outcome"] == "detach" for e in v])), 3),
            "timeout": round(float(np.mean([e["outcome"] == "timeout" for e in v])), 3),
        }
        for f, v in sorted(by_fam.items())
    }
    res["kinds"] = dict(Counter(e["kind"] for e in eps if not e["success"]).most_common(6))
    return res


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", nargs="+", default=["geo", "comply", "zero"])
    p.add_argument("--pools", nargs="+", default=["axis", "passive", "leaders"])
    p.add_argument("--n", type=int, default=96, help="episodes per (subject, pool)")
    p.add_argument("--chunk", type=int, default=24)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--dead-end", type=float, default=0.15)
    p.add_argument("--soft-contacts", action="store_true")
    p.add_argument("--stochastic", action="store_true", help="sample checkpoint actions")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--route-p", type=float, nargs=3, default=None, help="override ROUTE_P")
    p.add_argument("--partner-kw", default="{}", help="RolePartner kwargs, e.g. '{\"p_mind\": 0}'")
    p.add_argument(
        "--no-quant", action="store_true", help="partners steer without 8-key quantization"
    )
    p.add_argument("--align-gain", type=float, default=None, help="override partners.ALIGN_GAIN")
    p.add_argument(
        "--style", default="{}", help="partner style overrides, e.g. '{\"noise_rate\": 0}'"
    )
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    jobs = []
    for s in a.subjects:
        for pool in a.pools:
            dead = 0.0 if pool in ("passive", "leaders") else a.dead_end
            for c in range(0, a.n, a.chunk):
                jobs.append(
                    dict(
                        subject=s,
                        pool=pool,
                        dead=dead,
                        soft=a.soft_contacts,
                        stochastic=a.stochastic,
                        style=json.loads(a.style),
                        align_gain=a.align_gain,
                        no_quant=a.no_quant,
                        route_p=a.route_p,
                        partner_kw=json.loads(a.partner_kw),
                        n=min(a.chunk, a.n - c),
                        seed=a.seed * 1000 + c,
                    )
                )
    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(a.workers, mp_context=ctx) as ex:
        chunks = list(ex.map(run_chunk, jobs))
    grouped = defaultdict(list)
    for job, eps in zip(jobs, chunks, strict=True):
        grouped[(job["subject"], job["pool"])].extend(eps)
    result = {"args": vars(a), "cells": {}}
    for (s, pool), eps in grouped.items():
        key = f"{Path(s).parent.name or s}|{pool}"
        result["cells"][key] = summarize(eps)
        r = result["cells"][key]
        print(key, json.dumps({k: v for k, v in r.items() if k not in ("by_family", "kinds")}))
        print("   by_family", json.dumps(r["by_family"]))
        print("   kinds", json.dumps(r["kinds"]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
