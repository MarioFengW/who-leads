"""Diagnosis of the scorecard's `follower>leader` row (user questions, Dec 21; report-only).

Two questions, answered on the scorecard's own episodes (key 1, tier train, geo leaders, seed 7):
A. Why does the bar drop within 1 s of a takeover? Same switch times as the scorecard, with
   one thing changed at the switch (counterfactuals; none is a rule or a training change):
     reg      as registered
     delayc   the partner's following share changes only when its delayed wish arrives
     vinit    the partner's smoothed intent starts from the bar's velocity, not from rest
     smooth   delayc + vinit ("bumpless" takeover)
     stop     partner stays passive (never leads) but its following share drops to 0.1 for 1 s:
              a real sudden brake, for comparison
     norev    learner: no command against the bar's motion for 1 s after the switch
     reflex   learner: replaced by the pure compliance script for 1 s after the switch
              (privileged: bound on what a perfect reaction to the switch could save)
B. What if the switch happens at a fixed share of the route instead of a time?
     f25 / f50 / f75   switch when that share of the shortest route is done, registered takeover
     s25 / s50 / s75   the same with the smooth takeover
   Run B only on references and on arms that are not candidates, so that no candidate's
   resistance under a proposed test is seen before the test is registered.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "Q_scorecard"))
import calib  # noqa: E402

TASKS = ("T1", "T4", "T8")
FRAC = {"25": 0.25, "50": 0.5, "75": 0.75}
MODE = {"m": "reg"}
REC: dict = {}
PRE_S, POST_S = 0.4, 1.0


def _init():
    calib._init()
    import who_leads.rolecarry.evaluation as ev
    from who_leads.rolecarry.agents import ComplianceAgent
    from who_leads.rolecarry.partners import PASSIVE

    base = ev.EvalRolePartner

    class P(base):
        def setup(self, *a, **k):
            super().setup(*a, **k)
            self.m = MODE["m"]
            self.frac = FRAC.get(self.m[1:])
            self.cbuf = []
            if self.frac is not None:
                self.t_switch = math.inf
            if self.m == "stop":
                self.fam_b = PASSIVE

        def _timed_switches(self):
            bar = self._last_bar_xy
            left = self.routes.value(bar, 0) / self.routes.start_cost
            if self.frac is not None and not self.switched and left <= 1.0 - self.frac:
                self.t_switch = self.t
            was = self.switched
            super()._timed_switches()
            if self.switched and not was:
                REC.update(t_sw=self.t, left=left, d_sw=math.dist(bar, self.routes.scene.goal))
                if self.m in ("vinit", "smooth") or self.m[0] == "s" and self.frac:
                    self.driver.v = self.bar_frac.copy()

        def follow_share(self):
            c = super().follow_share()
            if self.m == "stop" and self.switched and self.t - self.t_switch < 1.0:
                return 0.1
            self.cbuf = [c] + self.cbuf[: self.delay]
            if self.m in ("delayc", "smooth") or self.m[0] == "s" and self.frac:
                return self.cbuf[-1]
            return c

        def act(self, view):
            self.bar_frac = np.asarray(view.bar_lin_vel[:2], float) / self.params.max_speed
            return super().act(view)

    ev.EvalRolePartner = P
    subj0 = calib._subject
    om = calib._S["om"]

    class Wrap:
        def __init__(self, a):
            self.a, self.c = a, ComplianceAgent()
            if not hasattr(a, "role"):
                self.role = lambda: None

        def __getattr__(self, k):
            return getattr(self.a, k)

        def reset(self, scene):
            self.a.reset(scene)
            self.c.reset(scene)

        def act(self, view):
            act, ref = self.a.act(view), self.c.act(view)
            p = om.HOLDER["partner"]
            if p.switched and p.t - p.t_switch < POST_S:
                if p.m == "reflex":
                    return ref
                if p.m == "norev":
                    x, y = view.bar_mat[:2, 0], view.bar_mat[:2, 1]
                    v = np.asarray(view.bar_lin_vel[:2], float)
                    n = float(np.hypot(*v))
                    w = float(act[0]) * x + float(act[1]) * y
                    if n > 0.02 and w @ v < 0:
                        w = w - (w @ v) / n**2 * v
                        return np.array((w @ x, w @ y, act[2]))
            return act

    calib._subject = lambda n, s: Wrap(subj0(n, s))
    orig = ev._Metrics.update

    def update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat):
        orig(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat)
        if scripted is None:
            return
        v = np.asarray(sv.bar_lin_vel[:2], float)
        n = max(float(np.hypot(*v)), 1e-9)
        ws, wp = ev.world_cmd(sv, a_s), ev.world_cmd(pv, a_p)
        f = float(max(np.linalg.norm(info["wrench"][i, :3]) for i in (0, 1)))
        self.hist = [
            *getattr(self, "hist", []),
            (scripted.t, n, float(ws @ v) / n, float(wp @ v) / n, f),
        ]
        REC["hist"] = self.hist
        lead = scripted.leading() and float(np.hypot(*scripted.plan_dir)) > 0.5
        if lead and 1.0 < scripted.lead_t <= 3.0:
            near = math.dist(raw["bar_pos"][:2], self.routes.scene.goal) < 0.3
            REC["near"] = REC.get("near", 0) + near

    ev._Metrics.update = update


def _job(job):
    MODE["m"] = job["mode"]
    REC.clear()
    out = calib._job(job)
    h = REC.pop("hist", [])
    t = REC.get("t_sw")
    REC["trace"] = [
        [round(float(x), 3) for x in (r[0] - t, *r[1:])]
        for r in h
        if t is not None and -PRE_S <= r[0] - t <= POST_S
    ]
    keep = ("name", "row", "task", "i", "seat", "outcome", "time", "res", "cnt")
    return {k: out[k] for k in keep} | {"mode": job["mode"]} | dict(REC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", nargs="+", required=True)  # NAME=ckpt or NAME=geo etc.
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--row", default="follower>leader")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [
        dict(name=s.split("=")[0], spec=s.split("=")[1], row=a.row, task=t, i=i,
             seat=seat, n=16, rng_seed=7 + 1000 * k + i, mode=m)
        for s in a.subject for m in a.modes for k, t in enumerate(TASKS)
        for i in range(a.n) for seat in (0, 1)
    ]  # fmt: skip
    print(len(jobs), "episodes", flush=True)
    ctx = mp.get_context("spawn")
    with (
        ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init) as ex,
        open(a.out, "w") as f,
    ):
        for e in ex.map(_job, jobs, chunksize=2):
            f.write(json.dumps(e, default=float) + "\n")
    print("DONE")


if __name__ == "__main__":
    main()
