"""Scratch diagnostic (not in repo): does the LEAD branch's straight-to-goal final stretch
(j < 0, ignores the route field and obstacle slow-down) explain the leader's own collisions?
Patch: on the final stretch, steer down field 0 with slow_near_obstacles, as geo does; straight
to the goal only within GOAL_SLOW."""
import json, math, sys, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
sys.path.insert(0, "/tmp2/b13902044/rpl/who-leads/scripts/rolecarry")
sys.path.insert(0, "/tmp2/b13902044/rpl/who-leads/src")
import numpy as np
import diagnose as D

def patch():
    import who_leads.rolecarry.partners as P
    orig = P.RolePartner.intent
    def intent(self, view, bar_xy, bar_v):
        u, turn, pressing = orig(self, view, bar_xy, bar_v)
        if (self.mode == P.LEAD and self.tracker.current < 0 and not self.drifting
                and not self.silent and self.noise_left <= 0 and float(np.hypot(*u)) > 0):
            dist = math.dist(bar_xy, self.routes.scene.goal)
            if dist >= P.GOAL_SLOW:
                d = self.routes.direction(bar_xy, 0)
                u = self._quant(d) * P.slow_near_obstacles(self.routes, bar_xy) * self.gain
        return u, turn, pressing
    P.RolePartner.intent = intent

def job(j):
    if j.pop("patched"):
        patch()
    return D.run_chunk(j)

if __name__ == "__main__":
    mode, subj, out = sys.argv[1], sys.argv[2], sys.argv[3]
    jobs = []
    for c in range(0, 96, 12):
        jobs.append(dict(subject=subj, pool="leaders", dead=0.0, soft=False, stochastic=False,
                         style={}, align_gain=None, no_quant=False, route_p=None, partner_kw={},
                         n=12, seed=7 * 1000 + c, patched=(mode == "patched")))
    with ProcessPoolExecutor(2, mp_context=mp.get_context("forkserver")) as ex:
        eps = [e for ch in ex.map(job, jobs) for e in ch]
    r = D.summarize(eps)
    print(mode, subj, json.dumps(r))
    json.dump(r, open(out, "w"), indent=1)
