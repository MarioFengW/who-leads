"""P5G draft: which rule should end a training drag at an obstacle? (Dec 23; training scenes, P3S checkpoints, no training,
no change in src/: the rule is a subclass here.)

  here   : the drag ends when the bar's clearance is below 0.30 m
  heading: ... and the drag is taking it closer (clearance 0.10 m ahead along the drag is smaller)
pool  : natural training partners from the scene start, whole episodes. choice: as `p5f_diag.py` (forced first 3 s), old reward.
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

GAMMA, CLR, AHEAD = 0.998, 0.30, 0.10


def partner(rule, rng, p, dead):
    from who_leads.rolecarry import partners as P

    class Careful(P.RolePartner):
        early = False

        def intent(self, view, bar_xy, bar_v):
            rel = self.t - self.drift_t0
            if rule and 0 <= rel < self.drift_len:
                c = self.routes.clearance(bar_xy)
                nearer = self.routes.clearance(bar_xy + AHEAD * self.drift_dir) < c
                if c < CLR and (rule == "here" or nearer):
                    self.drift_len, self.early = rel, True
            return super().intent(view, bar_xy, bar_v)

    if rule == "src":  # the option as built (PLAN Dec 23, 12:16)
        return P.RolePartner(rng, p, p_dead_end=dead, leader_ctl="geo", smooth_switch=True, drag_stop=CLR)
    return Careful(rng, p, p_dead_end=dead, leader_ctl="geo", smooth_switch=True)


def run(j) -> dict:
    from who_leads.envs.tidycarry import Params
    from who_leads.rolecarry import partners as P
    from who_leads.rolecarry.runner import CarryEpisode, RewardConfig

    n, name, rule, kind, mode = j["n"], j["name"], j["rule"], j["kind"], j.get("mode", "free")
    ro = v4._S["banks"][n % 3].routes((n // 3) % 512)
    rng, p = np.random.default_rng([11 if kind == "choice" else 13, n]), Params()
    par = partner(rule, rng, p, 0.0 if kind == "choice" else 0.15)
    ep = CarryEpisode(par, p, RewardConfig(role_idle_per_s=0.2, hold_potential=1.0, proximity_per_s=0.2))
    ep.reset(ro.scene, ro, n % 2)
    g0 = np.asarray(ro.direction(np.asarray(ro.scene.start_center, float), 0), float)
    if kind == "choice":
        par.single = True
        par._new_decision(ep.tracker.current)
        par._set_role(P.LEADER)
        par.route, par.patience, par.seg_end, par.drift_t0 = P.DRAG, math.inf, math.inf, 0.0
        par.drift_len, par.drift_silent = float(rng.uniform(4, 20)), bool(rng.random() < 0.5)
        par.drift_dir = v4.turned(-g0, float(rng.uniform(-45, 45)))
    agent = v4.learner(name).a
    agent.reset(ro.scene)
    ret, k, done, info, drags, clr0 = 0.0, 0, False, {}, [], []
    was = False
    while not done:
        a = agent.act(ep.view)
        if mode != "free" and k * 0.04 < 3.0:
            a = v4.to_own(ep.view, np.asarray(par.last_cmd[:2], float) if mode == "along" else 0.6 * g0)
        pre = ro.clearance(ep.view.bar_pos[:2])
        _, r, te, tr, info = ep.step(a)
        ret += GAMMA**k * r
        if par.drifting and not was:
            drags.append(0.0)
            clr0.append(float(pre))
        if par.drifting:
            drags[-1] += 0.04
        was = bool(par.drifting)
        k += 1
        done = te or tr
    return dict(j, out=info["outcome"], t=k * 0.04, ret=ret, drags=drags, clr0=clr0, in_drag=was, early=getattr(par, "early", None), lead_s=float(ep.stats["lead_s"]))


if __name__ == "__main__":
    R = ("", "here", "heading")
    J = [dict(kind="pool", rule=r, name=od.P3S[n % 4], n=n) for r in R for n in range(1536)]
    J += [dict(kind="choice", rule=r, mode=m, name=s, n=n) for r in R for m in ("free", "along", "push") for s in od.P3S for n in range(96)]
    chk = sys.argv[2:] == ["check"]
    if chk:  # does src reproduce the stored numbers? ("" = option off, "src" = option on, against "heading")
        J = [j | {"rule": "src" if j["rule"] else ""} for j in J if j["rule"] in ("", "heading") and j["n"] % 2 == 0]
    elif sys.argv[2:]:
        J = J[::200]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=od.init) as ex:
        E = list(ex.map(run, J, chunksize=4))
    if not sys.argv[2:]:
        (HERE / "p5g_rule.json").write_text(json.dumps(E))
    if chk:
        key = lambda e, r: (e["kind"], r, e.get("mode"), e["name"], e["n"])  # noqa: E731
        old = {key(e, e["rule"]): e for e in json.loads((HERE / "p5g_rule.json").read_text())}
        for r, o in (("", ""), ("src", "heading")):
            X = [(e, old[key(e, o)]) for e in E if e["rule"] == r]
            print(f"rule {r or 'off'}: {sum(a['ret'] == b['ret'] and a['t'] == b['t'] and a['drags'] == b['drags'] for a, b in X)} of {len(X)} identical")
    print(len(E), "episodes", round(time.time() - t0), "s")
