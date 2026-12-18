"""Baseline agents with the same interface as RoleCarryAgent (reset(scene), act(view) -> action),
both driven through the same Driver as the scripted partners (driver.py):

- RouteAgent ("geo" in 2D): carries the bar down the shortest route field and turns it lengthwise;
  it ignores the partner completely (following share c = 0: a stubborn reference). It reads the
  route map, i.e. it knows the map like the scripted partners; it is a reference point for the
  metrics, not a candidate.
- ComplianceAgent ("script" in 2D): no intent of its own; follows the bar's motion and gives way to
  its pull (c = 1). The ceiling for "follow", the floor for "lead".
"""

from __future__ import annotations

import math

import numpy as np

from who_leads.envs.tidycarry.obs import RobotView
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene
from who_leads.rolecarry.bank import RouteCache
from who_leads.rolecarry.driver import Driver
from who_leads.rolecarry.partners import (
    ALIGN_MAX,
    GOAL_HOLD,
    GOAL_SLOW,
    _wrap,
    slow_near_obstacles,
)

ROUTE_ALIGN_GAIN = (
    0.5  # RouteAgent turns the bar lengthwise along its route (both seats do the same)
)


class RouteAgent:
    def __init__(
        self,
        params: Params | None = None,
        cache: RouteCache | None = None,
        speed: float = 1.0,
        follow: float = 0.0,
    ):
        self.params = params or Params()
        self.cache = cache or RouteCache(self.params)
        self.speed, self.follow = speed, follow
        self.driver = Driver(self.params)

    def reset(self, scene: Scene) -> None:
        self.routes = self.cache.get(scene)
        self.driver.reset()

    def act(self, view: RobotView) -> np.ndarray:
        bar = np.asarray(view.bar_pos[:2], float)
        d = self.routes.direction(bar, 0) * slow_near_obstacles(self.routes, bar)
        axis = view.bar_mat[:2, 0]
        dist = math.dist(bar, self.routes.scene.goal)
        axis_d = d
        if dist < GOAL_SLOW:  # slow down straight into the goal and hold the bar still there
            d = (np.asarray(self.routes.scene.goal) - bar) / max(dist, 1e-9)
        v = d * self.speed * min(1.0, dist / GOAL_SLOW) * (dist >= GOAL_HOLD)
        err = _wrap(2 * (math.atan2(axis_d[1], axis_d[0]) - math.atan2(axis[1], axis[0]))) / 2
        return self.driver.step(
            view, v, float(np.clip(ROUTE_ALIGN_GAIN * err, -ALIGN_MAX, ALIGN_MAX)), self.follow
        )


class ComplianceAgent:
    def __init__(self, params: Params | None = None):
        self.params = params or Params()
        self.driver = Driver(self.params)

    def reset(self, scene: Scene) -> None:
        self.driver.reset()

    def act(self, view: RobotView) -> np.ndarray:
        bv, bw = self.driver.bar_motion(view)
        return self.driver.step(view, bv, bw, 1.0)
