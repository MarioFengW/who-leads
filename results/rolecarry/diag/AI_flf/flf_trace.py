"""Why does F>L>F fail? (Dec 23, exploratory; key 1, existing checkpoints, no training.)

The registered row is replayed through the locked v3/v4 engine with a trace. Phase C = after the partner's second switch
(it led the longer way and has just gone passive: the learner should take over and finish).
Variants change only what happens from that moment:
  own   the policy, unchanged (must reproduce the recorded outcomes)
  geo   the scripted route agent takes the learner's seat (it knows the map's route: what was still possible?)
  fresh the policy with its force memory cleared (is it stuck in "being led"?)
  geo1m only within 1 m of the goal the scripted agent acts (is the last metre the problem?)
  stoch the policy with sampled instead of expected actions, as in training
  long  the policy, 90 s instead of 45 s (would it get there?)
usage: flf_trace.py WORKERS K/N OUT VARIANTS(comma) SEEDS...
"""
from __future__ import annotations

import dataclasses
import json
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "V4_eval"))
import v4  # noqa: E402

T: dict = {}


class Subject:
    """The policy, handing over to `variant` at the partner's second switch."""

    def __init__(self, name, spec):
        from who_leads.rolecarry.agents import RouteAgent
        from who_leads.rolecarry.policy import RoleCarryAgent

        self.a = RoleCarryAgent.load(spec, deterministic=True)
        self.geo = RouteAgent(cache=v4._S["cache"])
        self.actor = self.a.actor

    def reset(self, scene):
        self.scene, self.done = scene, False
        self.last, self.a.deterministic = False, True
        self.a.reset(scene)
        self.geo.reset(scene)

    def role(self):
        return self.a.role()

    def act(self, view):
        p = v4._S["v3"]._S["om"].HOLDER["partner"]
        if not self.done and getattr(p, "switched_back", False):
            self.done = True
            if T["variant"] == "fresh":
                self.a.reset(self.scene)
            elif T["variant"] == "stoch":
                import torch

                torch.manual_seed(T["seed"])
                self.a.deterministic = False
            elif T["variant"] == "geo":
                bv, bw = self.geo.driver.bar_motion(view)
                self.geo.driver.v, self.geo.driver.turn = bv.copy(), bw
        a = self.a.act(view)
        if self.done and T["variant"] == "geo1m" and np.hypot(*(np.asarray(view.bar_pos[:2]) - self.scene.goal)) < 1.0:
            if not self.last:
                bv, bw = self.geo.driver.bar_motion(view)
                self.geo.driver.v, self.geo.driver.turn, self.last = bv.copy(), bw, True
            return self.geo.act(view)
        return self.geo.act(view) if self.done and T["variant"] == "geo" else a


def init():
    v4.init()
    import who_leads.rolecarry.evaluation as ev

    up, run = ev._Metrics.update, ev.run_episode

    def update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat):
        up(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat)
        T["n"] += 1
        if T["n"] % 5:
            return
        bar, ro = np.asarray(raw["bar_pos"][:2], float), self.routes
        g = np.asarray(ro.direction(bar, 0), float)
        ws, wp, v = ev.world_cmd(sv, a_s), ev.world_cmd(pv, a_p), np.asarray(raw["bar_vel"][:2], float)
        ph = 2 if scripted.switched_back else 1 if scripted.switched else 0
        T["log"].append([round(float(x), 3) for x in (
            info["time"], ph, *bar, float(ro.value(bar, 0)), float(np.hypot(*(bar - ro.scene.goal))), float(ro.clearance(bar)), float(v @ g), float(np.hypot(*v)),
            float(ws @ g), float(np.hypot(*ws)), float(wp @ g), float(np.hypot(*wp)), float(np.max(info["peak_wrench_norm"][:, 0])),
            float(r_hat[0]) if r_hat is not None else -1, *g, *ws, float(scripted.leading()))])

    def run_episode(scene, routes, seat, subject, **kw):
        if T["variant"] == "long":
            scene = dataclasses.replace(scene, time_limit_s=90.0)
        return run(scene, routes, seat, subject, **kw)

    ev._Metrics.update, ev.run_episode = update, run_episode


def job(j):
    T.update(variant=j["variant"], n=0, log=[], seed=1000 * j["i"] + 10 * j["seat"] + v4.TASKS.index(j["task"]))
    S = v4._S["v3"]._S
    if j["name"] not in S:
        S[j["name"]] = Subject(j["name"], j["spec"])
    r = v4.do_job({k: v for k, v in j.items() if k != "variant"})
    keep = ("name", "task", "i", "seat", "outcome", "time", "forced", "t_sw1", "t_sw2", "first", "contacts")
    return {k: r.get(k) for k in keep} | {"variant": j["variant"], "log": T["log"]}


if __name__ == "__main__":
    k, m = map(int, sys.argv[2].split("/"))
    J = [x | {"variant": v} for x in v4.v3_jobs(["F>L>F"], sys.argv[5:], 1) for v in sys.argv[4].split(",")]
    J.sort(key=lambda j: (j["task"], j["i"]))
    J = J[k::m]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn"), initializer=init) as ex:
        E = list(ex.map(job, J, chunksize=2))
    (HERE / f"{sys.argv[3]}_{k}.json").write_text(json.dumps(E))
    print(len(E), "episodes", round(time.time() - t0), "s")
