"""Why does the opening conflict tear the bar? (Dec 22; training scenes only, existing checkpoints.)

  rare : the training pool itself: how often does a partner lead away from the route in the first 3 s,
         and how often does the policy lose the bar then?
  hard : the same opening, straight back, by the training leader (drag) and by the demo keys.
"""

from __future__ import annotations

import collections
import json
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "V4_eval"))
import v4  # noqa: E402

P3S = ["P3S_s72", "P3S_s73", "P3S_s78", "P3S_s79"]


def init():
    v4.init()
    from who_leads.rolecarry.bank import SceneBank

    v4._S["banks"] = [SceneBank(REPO / f"cache/rolecarry/banks/{t}_eval_s0_n512") for t in v4.TASKS]


def run(j) -> dict:
    from who_leads.envs.tidycarry import Params, TidyCarryEnv
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.rolecarry import partners as P
    from who_leads.rolecarry.demo3d import KeyboardDriver
    from who_leads.rolecarry.routes import DecisionTracker

    kind, name, n = j["kind"], j["name"], j["n"]
    bank, i, seat = v4._S["banks"][n % 3], (n // 3) % 512, n % 2
    ro = bank.routes(i)
    sc, p = ro.scene, Params()
    env = TidyCarryEnv(sc.task, p)
    env.reset(scene=sc)
    raw = env.raw_state()
    tr = DecisionTracker(ro)
    tr.update(raw["bar_pos"])
    agent = v4.learner(name)
    agent.reset(sc)
    st = v4.State()
    st.routes, st.scene = ro, sc
    rng = np.random.default_rng([7, n])
    par = P.RolePartner(rng, p, p_dead_end=0.15, leader_ctl="geo", smooth_switch=True)
    par.reset(ro, tr, 1 - seat)
    kb = KeyboardDriver(p)
    kb.reset()
    g0 = np.asarray(ro.direction(np.asarray(sc.start_center, float), 0), float)
    if kind == "drag":  # the training leader, dragging straight back from the first decision
        par.single, par.t_dead = True, math.inf
        par._new_decision(tr.current)
        par._set_role(P.LEADER)
        par.route, par.patience, par.seg_end = P.DRAG, math.inf, math.inf
        par.drift_t0, par.drift_len, par.drift_dir, par.drift_silent = 0.0, 20.0, -g0, False
        par.drift_dir = -g0
    L, out, t, first = [], None, 0.0, None
    while t < 3.0 - 1e-6 and out is None:
        sv, pv = robot_view(raw, seat), robot_view(raw, 1 - seat)
        st.t, st.bar = t, np.asarray(raw["bar_pos"][:2], float)
        a_p = kb.act(pv, v4.keys(-g0)) if kind == "keys" else par.act(pv)
        if kind != "keys" and first is None and par.leading() and np.hypot(*par.plan_dir) > 0.5:
            g = v4.route_dir(st)
            first = (round(t, 2), float(np.degrees(np.arccos(np.clip(par.plan_dir @ g, -1, 1)))), bool(par.drifting))
        a_s = np.clip(np.asarray(agent.act(sv, st), float), -1, 1)
        A = np.zeros((2, 3))
        A[seat], A[1 - seat] = a_s, a_p
        _, _, te, trc, info = env.step(A)
        raw = env.raw_state()
        L.append((t, float(v4.world(sv, a_s) @ g0), float(v4.world(pv, a_p) @ g0), float(np.asarray(raw["bar_vel"][:2]) @ g0),
                  float(np.max(info["peak_wrench_norm"][:, 0])), float(agent.a.role()[0]) if hasattr(agent, "a") and agent.a.role() is not None else 0.0))
        t = round(t + p.decision_dt, 4)
        if te or trc:
            out = info["outcome"]
    return dict(kind=kind, name=name, n=n, first=first, out=out, t=t, delay=par.delay * 0.04, comp=float(par.comp), gain=float(par.gain), log=np.round(L, 3).tolist() if kind != "pool" else None)


if __name__ == "__main__":
    J = [dict(kind="pool", name=P3S[n % 4], n=n) for n in range(2400)]
    J += [dict(kind=k, name=s, n=n) for k in ("drag", "keys") for s in P3S for n in range(36)]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=init) as ex:
        E = list(ex.map(run, J, chunksize=8))
    (HERE / "open_diag.json").write_text(json.dumps(E))
    print(len(E), "episodes", round(time.time() - t0), "s")
    X = [e for e in E if e["kind"] == "pool"]
    print("TRAINING POOL, real starts, first 3 s")
    for lo, hi in ((0, 60), (60, 120), (120, 181)):
        Y = [e for e in X if e["first"] and lo <= e["first"][1] < hi]
        print(f"  partner leads {lo}-{hi} deg from the route: {len(Y) / len(X):.3f} of episodes, drop within 3 s {np.mean([e['out'] == 'detach' for e in Y]):.2f}")
    print(f"  partner does not lead: {np.mean([e['first'] is None for e in X]):.3f}, drop {np.mean([e['out'] == 'detach' for e in X if e['first'] is None]):.2f}; ends {dict(collections.Counter(e['out'] for e in X))}")
    for k in ("drag", "keys"):
        Y = [e for e in E if e["kind"] == k]
        print(f"{k}: straight back from the start, n {len(Y)}, drop {np.mean([e['out'] == 'detach' for e in Y]):.2f}, by seed", [round(float(np.mean([e['out'] == 'detach' for e in Y if e['name'] == s])), 2) for s in P3S], "median drop time", np.median([e["t"] for e in Y if e["out"] == "detach"] or [np.nan]))
        for o in ("detach", None):
            Z = [np.array(e["log"]) for e in Y if e["out"] == o]
            if Z:
                print(f"   {'dropped' if o else 'kept   '} n {len(Z)}: t | own cmd, partner cmd, bar speed along the route, force N, role head")
                for q in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 2.4):
                    r = [z[int(round(q / 0.04))] for z in Z if len(z) > round(q / 0.04)]
                    if r:
                        print(f"      {q:.1f} ({len(r):3d})", " ".join(f"{v:+.2f}" for v in np.mean(r, 0)[1:]))
