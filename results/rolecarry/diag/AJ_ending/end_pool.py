"""Groundwork for an ending arm (Dec 23; training scenes and training partners, existing checkpoints, nothing trained).

Crawl = the partner has not led for > 1 s, bar 0.25-1.5 m from the goal, slower than 0.15 m/s.
  own   : the policy as it is
  nudge : while crawling (and until the goal, unless the partner leads again) the learner is made to go straight to the goal as a scripted
          leader would; return under the unchanged training reward. Is finishing already worth more than crawling?
usage: end_pool.py WORKERS K/N OUT ARM:MODE ...    (ARM = P3S, S2GB, S2IB)
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "AE_opening"))
import open_diag as od  # noqa: E402
import v4  # noqa: E402

GAMMA = 0.998
ARMS = dict(P3S=("P3S", (72, 73, 78, 79)), S2IB=("S2IB", (52, 53, 66, 67)), S2GB=("S2GB", (60, 61, 64, 65)))


def run(j) -> dict:
    from who_leads.envs.tidycarry import Params
    from who_leads.rolecarry import partners as P
    from who_leads.rolecarry.runner import CarryEpisode, RewardConfig

    n, mode = j["n"], j["mode"]
    ro = v4._S["banks"][n % 3].routes((n // 3) % 512)
    rng, p = np.random.default_rng([17, n]), Params()
    par = P.RolePartner(rng, p, p_dead_end=0.15, leader_ctl="geo", smooth_switch=True)
    ep = CarryEpisode(par, p, RewardConfig(role_idle_per_s=0.2, hold_potential=1.0, proximity_per_s=0.2))
    ep.reset(ro.scene, ro, n % 2)
    agent = v4.learner(j["name"]).a
    agent.reset(ro.scene)
    goal = np.asarray(ro.scene.goal, float)
    k, done, info, idle, spells, nudging, rew = 0, False, {}, 0.0, [], False, []
    crawl = False
    cr_ret0 = None
    while not done:
        bar = np.asarray(ep.view.bar_pos[:2], float)
        d, v = float(np.hypot(*(goal - bar))), float(np.hypot(*ep.view.bar_lin_vel[:2]))
        lead = par.leading()
        idle = 0.0 if lead else idle + 0.04
        now = (not lead) and idle > 1.0 and 0.25 <= d < 1.5 and v < 0.15
        if now and not crawl:
            spells.append(dict(t=k * 0.04, d=d, clr=float(ro.clearance(bar)), fam=int(par.fam), silent=bool(par.silent), s=0.0, end=None, head=float(agent.role()[0]) if k else -1.0))
            if cr_ret0 is None:
                cr_ret0 = k
        if crawl and not now and spells[-1]["end"] is None:
            spells[-1]["end"] = "partner leads" if lead else "at goal" if d < 0.25 else "moves on"
        if now:
            spells[-1]["s"] += 0.04
        crawl = now
        a = agent.act(ep.view)
        if mode == "nudge":
            nudging = (nudging or now) and not lead
            if nudging:
                w = np.zeros(2) if d < 0.08 else (goal - bar) / d * min(1.0, d) * float(P.slow_near_obstacles(ro, bar))
                a = v4.to_own(ep.view, w)
        _, r, te, tr, info = ep.step(a)
        rew.append(r)
        k += 1
        done = te or tr
    if spells and spells[-1]["end"] is None:
        spells[-1]["end"] = info["outcome"]
    g = GAMMA ** np.arange(len(rew))
    c = cr_ret0
    return dict(j, out=info["outcome"], t=k * 0.04, ret=float(g @ rew), ret_c=float(g[: len(rew) - c] @ rew[c:]) if c is not None else None, t_c=c * 0.04 if c is not None else None,
                spells=spells, d_end=float(np.hypot(*(goal - ep._prev_bar))), lead_end=bool(par.leading()), fam=int(par.fam), lead_s=float(ep.stats["lead_s"]))


if __name__ == "__main__":
    k, m = map(int, sys.argv[2].split("/"))
    J = []
    for am in sys.argv[4:]:
        a, mode = am.split(":")
        pre, S = ARMS[a]
        J += [dict(arm=a, mode=mode, name=f"{pre}_s{S[(n // 6) % 4]}", n=n) for n in range(1536)]
    J = J[k::m]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=od.init) as ex:
        E = list(ex.map(run, J, chunksize=4))
    (HERE / f"{sys.argv[3]}_{k}.json").write_text(json.dumps(E))
    print(len(E), "episodes", round(time.time() - t0), "s")
