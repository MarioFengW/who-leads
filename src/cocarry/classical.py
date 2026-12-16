"""Observation-only Classical (K) Actor for the Task 1 Pillar."""

import numpy as np
from numpy.typing import NDArray

from cocarry.env import (
    DETACH_FORCE,
    DETACH_MOMENT,
    POSITION_SCALE,
    SPEED_SCALE,
    YAW_RATE_SCALE,
    Observation,
)
from cocarry.oracle import Route, RouteFollower

# The centered Pillar remains centered despite float32 observation roundoff.
_TIE_ATOL_M = 1e-6
# Fixed admittance in physical units, set to the inverse nominal servo gains.
_LINEAR_ADMITTANCE = 1 / 200  # (m/s)/N
_YAW_ADMITTANCE = 1 / 6  # (rad/s)/(N m)
_MAX_LINEAR_CORRECTION = 0.12  # m/s
_MAX_YAW_CORRECTION = 0.24  # rad/s


class Classical:
    """Follow the shorter bypass with own-wrist admittance and load braking.

    The tie at the centered Pillar is resolved once per Actor seed. The latest
    observation and that fixed tie-break determine every action, so a branched
    rollout can reuse the Actor without carrying controller state across Steps.
    """

    def __init__(self) -> None:
        self._routes = {side: RouteFollower(side) for side in ("north", "south")}
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._tie_route: Route = "north" if np.random.default_rng(seed).integers(2) else "south"

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float64]:
        return self._drive(obs_4frame, self._preferred_route(obs_4frame[-1]), deterministic)

    def _preferred_route(self, frame: NDArray) -> Route:
        # The west wall normal encodes (cos(yaw), -sin(yaw)) in Bar axes.
        pillar_from_goal = frame[50:52].astype(np.float64) - frame[32:34]
        offset = POSITION_SCALE * (
            -frame[37] * pillar_from_goal[0] + frame[36] * pillar_from_goal[1]
        )
        if abs(offset) > _TIE_ATOL_M:
            return "south" if offset > 0 else "north"
        return self._tie_route

    def _drive(
        self, obs_4frame: Observation, route: Route, deterministic: bool
    ) -> NDArray[np.float64]:
        frame = obs_4frame[-1]
        # Observation wrench components are already fractions of the Detach limits.
        force = frame[23:26]
        moment = frame[26:29]
        load = max(np.linalg.norm(force), np.linalg.norm(moment))
        cruise = np.clip(2 * (1 - load), 0, 1)
        action = cruise * self._routes[route].act(obs_4frame, deterministic)

        # Follow the Bar's pull at our own wrist. Keep the correction active even
        # as the load governor slows the nominal path tracker.
        linear = _LINEAR_ADMITTANCE * DETACH_FORCE * force[:2]
        linear_norm = np.linalg.norm(linear)
        if linear_norm > _MAX_LINEAR_CORRECTION:
            linear *= _MAX_LINEAR_CORRECTION / linear_norm
        yaw = _YAW_ADMITTANCE * DETACH_MOMENT * moment[2]
        action[:2] += linear / SPEED_SCALE
        action[2] += np.clip(yaw, -_MAX_YAW_CORRECTION, _MAX_YAW_CORRECTION) / YAW_RATE_SCALE
        return np.clip(action, -1, 1)


_OTHER: dict[Route, Route] = {"north": "south", "south": "north"}
_YIELD_SIGNALS = ("force", "velocity", "force_df", "vel_accel", "sham")


class ClassicalYield(Classical):
    """K plus a hand-coded yield rule: give way if the partner opposes our route.

    Each Step it compares the commands for its current route and the other route
    and checks partner opposition along `other - mine` while the Bar remains
    west of the Pillar in arena x. Supports five signal modes (`force`,
    `velocity`, `force_df`, `vel_accel`, `sham`), randomized waits, and
    refractory multi-retry switching. It keeps state across Steps, unlike K, so
    reset() must start every episode.
    """

    def __init__(
        self,
        *,
        threshold: tuple[float, float] = (0.4, 1.2),
        leak: float = 0.8,
        max_wait: int = 0,
        max_switches: int = 1,
        signal: str = "force",
        refractory: tuple[int, int] = (12, 30),
        pillar_margin: float = 0.20,
    ) -> None:
        if signal not in _YIELD_SIGNALS:
            raise ValueError(f"unknown yield signal {signal!r}")
        self._signal = signal
        self._threshold_range = threshold
        self._leak = leak
        self._max_wait = max_wait
        self._max_switches = max_switches
        self._refractory = refractory
        self._pillar_margin = pillar_margin
        super().__init__()

    def reset(self, seed: int) -> None:
        super().reset(seed)
        rng = np.random.default_rng([seed, 1])
        self._threshold = float(rng.uniform(*self._threshold_range))
        self._rng = rng
        self._evidence = 0.0
        self._route: Route | None = None
        self.initial_route: Route | None = None
        self._switches = 0
        self._wait: int | None = None
        self._cooldown = 0
        self._sham_step = int(rng.integers(12, 36))
        self.yield_step: int | None = None
        self.yield_steps: list[int] = []
        self._step = 0

    def _world_pillar_dx(self, frame: NDArray[np.float64]) -> float:
        yaw = float(np.arctan2(-frame[37], frame[36]))
        c, s = np.cos(yaw), np.sin(yaw)
        return float(POSITION_SCALE * (c * frame[50] - s * frame[51]))

    def _switch_route(self, route: Route) -> Route:
        new_route = _OTHER[route]
        self._route = new_route
        self._switches += 1
        self._evidence = 0.0
        self._wait = None
        self.yield_steps.append(self._step)
        if self.yield_step is None:
            self.yield_step = self._step
        self._threshold = float(self._rng.uniform(*self._threshold_range))
        if self._max_switches > 1:
            low, high = self._refractory
            self._cooldown = int(self._rng.integers(low, high + 1)) if high > low else int(low)
        return new_route

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float64]:
        self._step += 1
        frames = np.asarray(obs_4frame, dtype=np.float64)
        frame = frames[-1]
        route = self._route or self._preferred_route(frame)
        if self.initial_route is None:
            self.initial_route = route
        if self._cooldown > 0:
            self._cooldown -= 1
        elif (
            self._switches < self._max_switches
            and frame[48] > 0.5
            and self._world_pillar_dx(frame) > self._pillar_margin
        ):
            route = self._maybe_yield(frames, obs_4frame, route, deterministic)
        return self._drive(obs_4frame, route, deterministic)

    def _maybe_yield(
        self,
        frames: NDArray[np.float64],
        obs_4frame: Observation,
        route: Route,
        deterministic: bool,
    ) -> Route:
        if self._signal == "sham":
            if self._step >= self._sham_step:
                return self._switch_route(route)
            return route

        frame = frames[-1]
        first = frames[0]
        mine = self._routes[route].act(obs_4frame, deterministic)[:2]
        other = self._routes[_OTHER[route]].act(obs_4frame, deterministic)[:2]
        direction = other - mine
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-6:
            self._evidence *= self._leak
            return route
        u = direction / norm

        if self._signal in ("force", "velocity"):
            evidence = frame[23:25] if self._signal == "force" else frame[11:13] - frame[4:6]
            pull = float(evidence @ u)
            self._evidence = self._leak * self._evidence + max(pull, 0.0)
        elif self._signal == "force_df":
            f_now = float(frame[23:25] @ u)
            df = float((frame[23:25] - first[23:25]) @ u)
            if df < -0.025:
                self._evidence *= 0.4
                self._wait = None
                return route
            if (f_now > 0.12 and df >= -0.005) or (f_now > 0.55 and df >= -0.01):
                self._evidence = self._leak * self._evidence + max(f_now, 0.0)
            else:
                self._evidence *= self._leak
        elif self._signal == "vel_accel":
            vp_now = float(frame[11:13] @ u)
            dv_p = float((frame[11:13] - first[11:13]) @ u)
            f_now = float(frame[23:25] @ u)
            df = float((frame[23:25] - first[23:25]) @ u)
            if f_now > 0.85 and vp_now > 0.05 and df >= -0.005:
                return self._switch_route(route)
            if vp_now < -0.05 or (dv_p < -0.06 and df < 0.05):
                self._evidence = 0.0
                self._wait = None
                return route
            opp = max(vp_now - 0.10, 0.0)
            if f_now > 0.35 and vp_now > -0.05 and df >= -0.015:
                opp += 0.8 * (f_now - 0.30)
            self._evidence = self._leak * self._evidence + opp

        if self._wait is None and self._evidence > self._threshold:
            self._wait = int(self._rng.integers(0, self._max_wait + 1))
        if self._wait is not None:
            if self._evidence < 0.5 * self._threshold:
                self._wait = None
            elif self._wait <= 0:
                return self._switch_route(route)
            else:
                self._wait -= 1
        return route
