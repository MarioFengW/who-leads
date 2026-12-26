"""What does the training reward pay for following a partner that drags the pair away from the goal?
Training scenes, the training leader dragging from the first decision (as `open_diag.py`, but with the
pool's own drag length U(4, 20) s and what follows it). Also: does more drag in training help (P3D, P4MD)?"""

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

GAMMA = 0.998


def run(j) -> dict:
    if j["kind"] == "keys":
        return od.run(j) | {"log": None}
    from who_leads.envs.tidycarry import Params
    from who_leads.rolecarry import partners as P
    from who_leads.rolecarry.runner import CarryEpisode, RewardConfig

    n, name = j["n"], j["name"]
    ro = v4._S["banks"][n % 3].routes((n // 3) % 512)
    rng = np.random.default_rng([11, n])
    p = Params()
    par = P.RolePartner(rng, p, p_dead_end=0.0, leader_ctl="geo", smooth_switch=True)
    ep = CarryEpisode(par, p, RewardConfig(role_idle_per_s=0.2, hold_potential=1.0, proximity_per_s=0.2))
    ep.reset(ro.scene, ro, n % 2)
    par.single = True
    par._new_decision(ep.tracker.current)
    par._set_role(P.LEADER)
    g0 = np.asarray(ro.direction(np.asarray(ro.scene.start_center, float), 0), float)
    par.route, par.patience, par.seg_end, par.drift_t0 = P.DRAG, math.inf, math.inf, 0.0
    par.drift_len, par.drift_silent = float(rng.uniform(4, 20)), bool(rng.random() < 0.5)
    par.drift_dir = v4.turned(-g0, float(rng.uniform(-45, 45)))
    agent = v4.learner(name).a
    agent.reset(ro.scene)
    ret = pay = 0.0
    k, back, info, done = 0, 0.0, {}, False
    x0 = np.asarray(ep.view.bar_pos[:2], float).copy()
    while not done:
        prog = ep.stats["progress"]
        _, r, te, tr, info = ep.step(agent.act(ep.view))
        ret += GAMMA**k * r
        if par.drifting:
            pay += GAMMA**k * (ep.stats["progress"] - prog) * ep.reward_cfg.progress_per_m
            back = float((np.asarray(ep.view.bar_pos[:2], float) - x0) @ par.drift_dir)
        k += 1
        done = te or tr
    return dict(kind="pay", name=name, out=info["outcome"], t=k * 0.04, ret=ret, pay=pay, back=back, len=par.drift_len, silent=par.drift_silent)


if __name__ == "__main__":
    J = [dict(kind="pay", name=s, n=n) for s in ("P3S_s72", "P3S_s78") for n in range(72)]
    J += [dict(kind="keys", name=s, n=n) for s in ("P3D_s74", "P3D_s75", "P4M_s80", "P4M_s81", "P4MD_s82", "P4MD_s83") for n in range(36)]
    t0 = time.time()
    with ProcessPoolExecutor(12, mp_context=mp.get_context("spawn"), initializer=od.init) as ex:
        E = list(ex.map(run, J, chunksize=4))
    (HERE / "pay.json").write_text(json.dumps(E))
    print(len(E), "episodes", round(time.time() - t0), "s")
    X = [e for e in E if e["kind"] == "pay"]
    early = lambda e: e["out"] == "detach" and e["t"] <= 4  # noqa: E731
    for nm, Y in (("tears the bar within 4 s", [e for e in X if early(e)]), ("follows the drag", [e for e in X if not early(e)])):
        print(f"{nm}: n {len(Y)}, discounted return {np.mean([e['ret'] for e in Y]):+.2f} (median {np.median([e['ret'] for e in Y]):+.2f}), of it progress pay during the drag {np.mean([e['pay'] for e in Y]):+.2f}, carried back {np.mean([e['back'] for e in Y]):.1f} m, success {np.mean([e['out'] == 'success' for e in Y]):.2f}")
    for lo, hi in ((4, 9), (9, 14), (14, 20)):
        Y = [e for e in X if not early(e) and lo <= e["len"] < hi]
        print(f"   follows, drag of {lo}-{hi} s: n {len(Y)} return {np.mean([e['ret'] for e in Y]):+.2f}, progress pay {np.mean([e['pay'] for e in Y]):+.2f}, success {np.mean([e['out'] == 'success' for e in Y]):.2f}, collision {np.mean([e['out'] == 'collision' for e in Y]):.2f}")
    for a in ("P3D", "P4M", "P4MD"):
        Y = [e for e in E if e["kind"] == "keys" and e["name"].startswith(a + "_s")]
        print(f"opening straight back with keys, {a}: drop {np.mean([e['out'] == 'detach' for e in Y]):.2f} (n {len(Y)}; P3S 0.51 on the same episodes)")
