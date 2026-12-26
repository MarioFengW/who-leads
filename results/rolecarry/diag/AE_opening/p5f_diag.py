"""P5F diagnosis (Dec 23, after the registered read; training scenes, existing checkpoints, key 0 untouched).

  open  : `open_diag.py`'s two hard openings (training drag / demo keys, straight back) on the P5F seeds, same episodes as P3S had.
  choice: a controlled comparison. The training leader drags from the first decision (as `pay.py`). For the first 3 s the
          learner is FORCED to go along / push to the goal / stand still, or is free; then its own policy goes on.
          Every episode is paid by both rewards (drag pay off and on), so "does the new reward prefer following?" is read
          on the same episodes.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import open_diag as od  # noqa: E402
import v4  # noqa: E402

GAMMA, FORCED_S = 0.998, 3.0
P5F = [f"P5F_s{k}" for k in (90, 91, 92, 93)]


def choice(j) -> dict:
    from who_leads.envs.tidycarry import Params
    from who_leads.rolecarry import partners as P
    from who_leads.rolecarry.runner import CarryEpisode, RewardConfig

    n, name, mode = j["n"], j["name"], j["mode"]
    ro = v4._S["banks"][n % 3].routes((n // 3) % 512)
    rng = np.random.default_rng([11, n])
    p = Params()
    cfg = RewardConfig(role_idle_per_s=0.2, hold_potential=1.0, proximity_per_s=0.2, drag_pay=1.0)
    par = P.RolePartner(rng, p, p_dead_end=0.0, leader_ctl="geo", smooth_switch=True)
    ep = CarryEpisode(par, p, cfg)
    ep.reset(ro.scene, ro, n % 2)
    par.single = True
    par._new_decision(ep.tracker.current)
    par._set_role(P.LEADER)
    g0 = np.asarray(ro.direction(np.asarray(ro.scene.start_center, float), 0), float)
    par.route, par.patience, par.seg_end, par.drift_t0 = P.DRAG, math.inf, math.inf, 0.0
    par.drift_len, par.drift_silent = float(rng.uniform(4, 20)), bool(rng.random() < 0.5)
    par.drift_dir = v4.turned(-g0, float(rng.uniform(-45, 45)))
    care = j.get("care", "")  # "slow": the drag slows near obstacles (as mid-episode drags do); "stop": it also ends there
    par._drag_switch = bool(care)
    agent = v4.learner(name).a
    agent.reset(ro.scene)
    new = old = pay_new = pay_old = 0.0
    k, drag_s, own, spd, done, info, in_drag = 0, 0.0, [], [], False, {}, False
    while not done:
        if care == "stop" and par.drifting and P.slow_near_obstacles(ro, ep.view.bar_pos[:2]) < 0.7:
            par.drift_len = min(par.drift_len, par.t - par.drift_t0)
        a = agent.act(ep.view)
        if k * 0.04 < FORCED_S and mode != "free":
            w = {"along": np.asarray(par.last_cmd[:2], float), "push": 0.6 * g0, "still": np.zeros(2)}[mode]
            a = v4.to_own(ep.view, w)
        pr0, geo0, fid0, bar0 = ep.stats["progress"], ep._prev_geo, ep._fid, ep._prev_bar
        _, r, te, tr, info = ep.step(a)
        got = ep.stats["progress"] - pr0
        base = geo0 - ep._prev_geo if fid0 == ep._fid else 0.0
        lim = cfg.shaping_clip * float(np.hypot(*(ep._prev_bar - bar0))) + cfg.shaping_slack_m
        base = max(min(base, lim), -lim)
        g = GAMMA**k
        new += g * r
        old += g * (r - cfg.progress_per_m * (got - base))
        in_drag = bool(par.drifting)
        if in_drag:
            drag_s += 0.04
            pay_new += g * got * cfg.progress_per_m
            pay_old += g * base * cfg.progress_per_m
            own.append(float(info["learner_world_cmd"] @ par.drift_dir))
            spd.append(float((ep._prev_bar - bar0) @ par.drift_dir) / 0.04)
        k += 1
        done = te or tr
    return dict(kind="choice", care=care, mode=mode, name=name, n=n, out=info["outcome"], t=k * 0.04, new=new, old=old, pay_new=pay_new,
                pay_old=pay_old, end_in_drag=in_drag, len=par.drift_len, drag_s=drag_s, own=float(np.mean(own or [0])), spd=float(np.mean(spd or [0])))


def run(j):
    return choice(j) if j["kind"] == "choice" else od.run(j)


if __name__ == "__main__":
    J = [dict(kind="choice", mode=m, name=s, n=n) for n in range(48) for s in od.P3S + P5F for m in ("free", "along", "push", "still")]
    J += [dict(kind=k, name=s, n=n) for k in ("drag", "keys") for s in P5F for n in range(36)]
    if sys.argv[2:] == ["care"]:
        J = [dict(kind="choice", care=c, mode=m, name=s, n=n) for c in ("", "slow", "stop") for n in range(48) for s in od.P3S + P5F for m in ("free", "along", "push")]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=od.init) as ex:
        E = list(ex.map(run, J, chunksize=4))
    (HERE / ("p5f_care.json" if sys.argv[2:] else "p5f_diag.json")).write_text(json.dumps(E))
    print(len(E), "episodes", round(time.time() - t0), "s")
