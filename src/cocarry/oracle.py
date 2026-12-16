"""Privileged Task 1 Oracle and the certified scripted Strangers.

All three follow the same bypass route plan. Each end computes its action only
from shared Bar-level quantities in its own latest frame (Bar pose recovered
from the wall half-planes, goal, Pillar slot). Two route-following actors on
the same route therefore send matched Bar-center twists from either end.
"""

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from cocarry.env import (
    ARENA_X_BOUNDS,
    ARENA_Y_BOUNDS,
    GOAL_RADIUS,
    POSITION_SCALE,
    SPEED_SCALE,
    YAW_RATE_SCALE,
    CarryingEnv,
    Observation,
)

Route = Literal["north", "south"]

# Lateral distance from the Pillar center to the Bar center on a bypass lane.
LANE_OFFSET = 1.15
# The lane is held from this far before to this far after the Pillar center.
_LANE_HOLD = 0.65
_LANE_RAMP = 1.0
_CRUISE_SPEED = 0.38
_GOAL_GAIN = 0.9
_LATERAL_GAIN = 1.5
_YAW_GAIN = 2.0


def _smoothstep(u: float) -> tuple[float, float]:
    """Return the 0..1 ramp and its derivative with respect to u."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u), 6 * u * (1 - u)


class RouteFollower:
    """Carry the Bar past the Pillar on a fixed side, then settle in the goal.

    `lateral_bias` shifts the held lane toward the Pillar by that many meters.
    """

    def __init__(self, route: Route, *, lateral_bias: float = 0.0) -> None:
        if route not in ("north", "south"):
            raise ValueError("route must be 'north' or 'south'")
        self.route: Route = route
        self.lateral_bias = lateral_bias

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float64]:
        frame = np.asarray(obs_4frame, dtype=np.float64)[-1]
        # The west wall normal (1, 0) appears in Bar axes as (cos yaw, -sin yaw).
        yaw = float(np.arctan2(-frame[37], frame[36]))
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array(((c, -s), (s, c)))
        center = np.array(
            (
                frame[38] * POSITION_SCALE + ARENA_X_BOUNDS[0],
                frame[44] * POSITION_SCALE + ARENA_Y_BOUNDS[0],
            )
        )
        goal = center + rotation @ (frame[32:34] * POSITION_SCALE)
        pillar = center + rotation @ (frame[50:52] * POSITION_SCALE)

        side = 1.0 if self.route == "north" else -1.0
        lane = pillar[1] + side * (LANE_OFFSET - self.lateral_bias)
        hold_start, hold_end = pillar[0] - _LANE_HOLD, pillar[0] + _LANE_HOLD
        if center[0] < pillar[0]:
            blend, slope = _smoothstep((center[0] - hold_start + _LANE_RAMP) / _LANE_RAMP)
            start_y = goal[1]
            y_ref = start_y + (lane - start_y) * blend
            dy_dx = (lane - start_y) * slope / _LANE_RAMP
        else:
            # Finish merging before entering the goal disk, including the nearer goal.
            ramp = min(_LANE_RAMP, goal[0] - hold_end - GOAL_RADIUS)
            blend, slope = _smoothstep((center[0] - hold_end) / ramp)
            y_ref = lane + (goal[1] - lane) * blend
            dy_dx = (goal[1] - lane) * slope / ramp

        vx = float(np.clip(_GOAL_GAIN * (goal[0] - center[0]), -_CRUISE_SPEED, _CRUISE_SPEED))
        vy = dy_dx * vx + _LATERAL_GAIN * (y_ref - center[1])
        velocity_bar = rotation.T @ np.array((vx, vy))
        action = np.array(
            (
                velocity_bar[0] / SPEED_SCALE,
                velocity_bar[1] / SPEED_SCALE,
                -_YAW_GAIN * yaw / YAW_RATE_SCALE,
            )
        )
        return np.clip(action, -1.0, 1.0)


class Oracle(RouteFollower):
    """Privileged Task 1 Oracle: both ends are told the same route in advance."""


class AlwaysNorth(RouteFollower):
    """Scripted Stranger that always bypasses the Pillar on the north (+y) side."""

    def __init__(self) -> None:
        super().__init__("north")


class AlwaysSouth(RouteFollower):
    """Scripted Stranger that always bypasses the Pillar on the south (-y) side."""

    def __init__(self) -> None:
        super().__init__("south")


def oracle_warm_starts(
    env: CarryingEnv,
    route: Route,
    *,
    pillar_offset: float,
    progress: Sequence[float],
    seed: int = 0,
    bar_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> list[dict[str, Any]]:
    """Return settled `env.reset` options along one Oracle rollout.

    Each progress fraction in (0, 1) marks the first Step at which the Bar
    center reaches that fraction of the start-to-goal x distance. The returned
    options place the Bar at that pose at rest with static gravity preload, so
    callers can pass them as `reset_options` to `run_match`. The rollout uses
    the supplied starting pose and leaves `env` mid-episode or terminated.
    """
    targets = sorted(progress)
    if not targets or targets[0] <= 0 or targets[-1] >= 1:
        raise ValueError("progress fractions must lie strictly between 0 and 1")
    actors = (Oracle(route), Oracle(route))
    obs = env.reset(seed, pillar_offset=pillar_offset, bar_pose=bar_pose)
    start_x = env.telemetry().bar_pose[0]
    span = env.goal_center[0] - start_x
    starts: list[dict[str, Any]] = []
    outcome = None
    while outcome is None and len(starts) < len(targets):
        obs, outcome, info = env.step([actor.act(obs[i]) for i, actor in enumerate(actors)])
        while (
            len(starts) < len(targets) and info.bar_pose[0] >= start_x + targets[len(starts)] * span
        ):
            starts.append(
                {
                    "pillar_offset": pillar_offset,
                    "bar_pose": tuple(float(v) for v in info.bar_pose),
                    "planar_velocity": (0.0, 0.0, 0.0),
                }
            )
    if len(starts) < len(targets):
        raise RuntimeError(f"Oracle rollout ended as {outcome} before reaching all progress marks")
    return starts
