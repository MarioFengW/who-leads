"""Baseline agents with the same interface as RoleCarryAgent (reset(scene), act(view) -> action),
both driven through the same Driver as the scripted partners (driver.py):

- RouteAgent ("geo" in 2D): carries the bar down the shortest route field and turns it lengthwise;
  it ignores the partner completely (following share c = 0: a stubborn reference). It reads the
  route map, i.e. it knows the map like the scripted partners; it is a reference point for the
  metrics, not a candidate.
- ComplianceAgent ("script" in 2D): no intent of its own; follows the bar's motion and gives way to
  its pull (c = 1). The ceiling for "follow", the floor for "lead".
- AssistAgent ("assist", PLAN Dec 20 16:35 and 16:50): no intent of its own either, but it adds
  effort along the bar's recent motion (full speed in the direction of the bar's velocity average
  once the bar moves; following share c), slowed near obstacles with the drivers' mapping (0.4 at
  contact, 1 from CLEAR_FULL) applied to its own base's clearance from the 16 rays the learner gets
  with --feat-rays. It uses only what the learner can know (bar motion, own obstacle slots), no
  route map. A measuring stick for weak and tapping leaders: never a training partner or teacher.
"""

from __future__ import annotations

import math

import numpy as np

from who_leads.envs.tidycarry.obs import RobotView
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene
from who_leads.rolecarry.bank import RouteCache
from who_leads.rolecarry.driver import Driver
from who_leads.rolecarry.features import FeatureBuilder, FeatureConfig
from who_leads.rolecarry.partners import (
    ALIGN_MAX,
    CLEAR_FULL,
    GOAL_HOLD,
    GOAL_SLOW,
    MOVING_SPEED,
    VEL_TAU,
    _unit,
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


class AssistAgent:
    def __init__(
        self, params: Params | None = None, cache: RouteCache | None = None, c: float = 0.3
    ):
        del cache  # same constructor as RouteAgent; no route map is read
        self.params = params or Params()
        self.c = c
        self.driver = Driver(self.params)
        self.features = FeatureBuilder(self.params, FeatureConfig(rays=16))
        self._a = 1.0 - math.exp(-self.params.decision_dt / VEL_TAU)

    def reset(self, scene: Scene) -> None:
        self.features.reset(scene)
        self.driver.reset()
        self.vel_ema = np.zeros(2)

    def clearance(self, view: RobotView) -> float:
        """Own base's clearance (m) from the learner's ray features (capped at ray_max)."""
        cfg = self.features.config
        return float(self.features.observe(view)[-cfg.rays :].min()) * cfg.ray_max

    def act(self, view: RobotView) -> np.ndarray:
        self.vel_ema += self._a * (np.asarray(view.bar_lin_vel[:2], float) - self.vel_ema)
        slow = float(np.clip(0.4 + 0.6 * self.clearance(view) / CLEAR_FULL, 0.4, 1.0))
        bv, bw = self.driver.bar_motion(view)
        if float(np.hypot(*self.vel_ema)) > MOVING_SPEED:
            wish = _unit(self.vel_ema) * slow
            return self.driver.step(view, wish, bw, self.c)
        return self.driver.step(view, bv, bw, 1.0)
