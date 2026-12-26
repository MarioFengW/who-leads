"""Scratch bisection (not in repo): replace the LEAD wish of RolePartner by geo's controller, then
put back one difference at a time. Flags (comma list in argv[1]): side = decision-side fields (else
field 0 on decisions too), quant = 8-key wish, noalign = no lengthwise turn (geo: 0.5), c = family
following share (else 0), gain = family speed (else 1). The final stretch is geo's in every cell."""
import json, math, sys, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "/tmp2/b13902044/rpl/who-leads/scripts/rolecarry")
sys.path.insert(0, "/tmp2/b13902044/rpl/who-leads/src")
import numpy as np
import diagnose as D

def patch(flags):
    import who_leads.rolecarry.partners as P
    orig_intent, orig_share = P.RolePartner.intent, P.RolePartner.follow_share
    def intent(self, view, bar_xy, bar_v):
        u, turn, pressing = orig_intent(self, view, bar_xy, bar_v)
        if (self.mode == P.LEAD and not self.drifting and not self.silent
                and self.noise_left <= 0 and pressing and float(np.hypot(*u)) > 0):
            j = self.tracker.current
            fid = self.routes.field_id(j if (self.has_intent and "side" in flags) else -1, self.side)
            d = self.routes.direction(bar_xy, fid)
            axis_d = d
            dist = math.dist(bar_xy, self.routes.scene.goal)
            v = d * P.slow_near_obstacles(self.routes, bar_xy)
            if dist < P.GOAL_SLOW:
                v = (np.asarray(self.routes.scene.goal) - bar_xy) / max(dist, 1e-9)
            if "quant" in flags:
                v = self._quant(v) * float(np.hypot(*v))
            v = v * min(1.0, dist / P.GOAL_SLOW) * (dist >= P.GOAL_HOLD)
            g = self.gain if "gain" in flags else 1.0
            u = v * g
            if "noalign" in flags:
                turn = 0.0
            else:
                axis = view.bar_mat[:2, 0]
                err = P._wrap(2 * (math.atan2(axis_d[1], axis_d[0]) - math.atan2(axis[1], axis[0]))) / 2
                turn = float(np.clip(0.5 * err, -P.ALIGN_MAX, P.ALIGN_MAX)) * max(g, 0.3)
        return u, turn, pressing
    def follow_share(self):
        if self.mode == P.LEAD and "c" not in flags:
            return 0.0
        return orig_share(self)
    P.RolePartner.intent = intent
    P.RolePartner.follow_share = follow_share

def job(j):
    patch(j.pop("flags"))
    return D.run_chunk(j)

if __name__ == "__main__":
    flags, subj, out = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
    ov = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {}; kw = ov.pop("partner_kw", {})
    jobs = [{**dict(subject=subj, pool="leaders", dead=0.0, soft=False, stochastic=False, style={},
                 align_gain=None, no_quant=False, route_p=None, partner_kw=kw, n=12,
                 seed=7 * 1000 + c, flags=flags), **ov} for c in range(0, 96, 12)]
    with ProcessPoolExecutor(2, mp_context=mp.get_context("forkserver")) as ex:
        eps = [e for ch in ex.map(job, jobs) for e in ch]
    r = D.summarize(eps)
    print(sys.argv[1], subj, sys.argv[4] if len(sys.argv) > 4 else "", json.dumps({k: r[k] for k in r if k != "success_by_task"}))
    json.dump(r, open(out, "w"), indent=1)
