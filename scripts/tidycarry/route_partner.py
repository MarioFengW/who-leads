"""The scripted practice partner `route` (train_ppo --scripted route[:WEIGHT]): a leader that knows
the way. Each trip it plans a route for the bar from the obstacles sensed so far (next_ref.Pilot,
4 m from either base) and drives its own seat along it (next_teach.teacher_actions), giving way to
the force it feels by its compliance: the leader of next_lead.py, in a training lane. The learner
is told nothing about it.

It is a `firm` partner (partners.py) with a route: reset() makes firm's draws from the lane's
partner stream, so the compliance is uniform in [0, 0.3] per trip, and a trip where no route is
found at the start is played as that firm partner.

It is not in partners.STYLES: that tuple fixes the layout of --critic-lane's inputs (which is
therefore refused with this partner).
"""

from __future__ import annotations

import numpy as np

from who_leads.envs.tidycarry.partners import Scripted

STYLE = "route"
MARGINS = [0.25, 0.15, 0.10, 0.05]
KNOWN_RANGE = 4.0  # m, the robots' own sensing range


class RoutePartner(Scripted):
    def __init__(self, seat: int = 1):
        super().__init__("firm", seat)
        self.pilot, self.no_route = None, False

    def reset(self, env, seat: int, rng: np.random.Generator) -> None:
        from next_ref import Pilot  # here: next_ref imports train_ppo, which imports lanes

        super().reset(env, seat, rng)
        self.info["style"] = STYLE
        self.no_route = False
        self.pilot = Pilot(env.scene, env.params, MARGINS, KNOWN_RANGE, v_max=0.42, wait=0.25,
                           replan_lag=None, follow={"look": 0.5, "dv": 5})

    def act(self, env) -> np.ndarray:
        """Call once per decision (the route follower moves on with every call)."""
        from next_teach import teacher_actions

        if not self.no_route:
            tw = self.pilot.twist(env)
            self.no_route = self.pilot.plans == 1 and self.pilot.stuck == 1
            if not self.no_route:
                return teacher_actions(env, tw, self.compliance)[self.seat]
            self.info["no_route"] = True
        return super().act(env)
