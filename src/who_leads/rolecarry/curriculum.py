"""Reverse start curriculum for training (Florensa et al. 2017, "Reverse Curriculum Generation").

Long routes (7-17 m) and a policy that has never reached the goal give PPO no success signal (batch
1 and the Dec 19 `D_*` runs). Training episodes may therefore start part of the way along the route:
the bar is placed where the shortest route field (field 0) leaves only a share of the route to go,
at a pose where the pair touches nothing. As a worker's learner succeeds from there, the start moves
back toward the scene's real start. Only the *training* start distribution changes; the env, its
rules, the observation and the reward are the same, and evaluation always starts at the scene's own
start. The start is computed from the route map (map knowledge the scripted partners already use),
not from anyone's actions.

    `skip` = share of the route length already done at the start (0 = the scene's own start).

`uniform=(lo, hi)` turns the schedule into a fixed start distribution instead: the scene's own
start with probability `p_normal`, otherwise skip ~ U(lo, hi), so training sees the whole route
(passing obstacles mid-route, not only the first stretch and the finish). It never changes.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, pair_hits
from who_leads.rolecarry.routes import RouteMap

STEP_M = 0.05  # march step along field 0 (m)


@dataclass
class StartCurriculum:
    """Per-worker schedule. Every episode starts at the scene's own start with probability
    `p_normal`; otherwise at the worker's current skip level. After every `window` curriculum
    episodes the level drops by `step` if their success rate is at least `up` (never rises).
    With `uniform=(lo, hi)` the skip is drawn from U(lo, hi) instead and nothing changes."""

    skip0: float = 0.8
    p_normal: float = 0.25
    step: float = 0.1
    up: float = 0.5
    window: int = 20
    min_left_m: float = 1.5  # at least this much route (m) is left to go
    uniform: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.uniform is not None:
            lo, hi = (float(x) for x in self.uniform)
            if not 0.0 <= lo <= hi < 1.0:
                raise ValueError(f"uniform must satisfy 0 <= lo <= hi < 1, got {self.uniform}")
            self.uniform = (lo, hi)
            self.skip0 = hi
        self.level = float(self.skip0)
        self.recent: deque[bool] = deque(maxlen=self.window)

    def draw(self, rng: np.random.Generator) -> float:
        if self.uniform is not None:
            return 0.0 if rng.random() < self.p_normal else float(rng.uniform(*self.uniform))
        if self.level <= 0 or rng.random() < self.p_normal:
            return 0.0
        return self.level

    def record(self, skip: float, success: bool) -> None:
        if skip <= 0 or self.uniform is not None:
            return
        self.recent.append(bool(success))
        if len(self.recent) == self.window:
            if np.mean(self.recent) >= self.up:
                self.level = max(0.0, round(self.level - self.step, 6))
            self.recent.clear()

    def state(self) -> dict:
        """The schedule's progress, saved in checkpoints so a resumed run keeps its level."""
        return {"level": self.level, "recent": list(self.recent)}

    def load_state(self, state: dict) -> None:
        self.level = float(state["level"])
        self.recent = deque((bool(x) for x in state["recent"]), maxlen=self.window)


def _heading(d: np.ndarray) -> float:
    return math.atan2(float(d[1]), float(d[0]))


def advanced_start(
    scene: Scene,
    routes: RouteMap,
    skip: float,
    params: Params | None = None,
    min_left_m: float = 1.5,
) -> tuple[Scene, float]:
    """The scene with its start moved `skip` of the way down field 0 (at most to `min_left_m` of
    route from the goal), and the skip actually used. The bar keeps its yaw relative to the route's
    direction; if the pair would touch something there, the lengthwise and crosswise yaws are tried,
    then points further back. Falls back to the scene itself (skip 0)."""
    if skip <= 0:
        return scene, 0.0
    p = params or Params()
    start = np.asarray(scene.start_center, float)
    total = routes.value(start, 0)
    if not math.isfinite(total) or total <= min_left_m:
        return scene, 0.0
    target = max(total * (1.0 - skip), min_left_m)
    th0 = _heading(routes.direction(start, 0))
    path = [start]
    x = start.copy()
    for _ in range(int(3 * total / STEP_M) + 10):
        if routes.value(x, 0) <= target:
            break
        x = x + STEP_M * routes.direction(x, 0)
        path.append(x.copy())
    shapes = scene.walls + scene.obstacles
    for k in range(len(path) - 1, 0, -6):  # from the target point back toward the start
        c = path[k]
        th = _heading(routes.direction(c, 0))
        for yaw in (scene.start_yaw + th - th0, th, th + math.pi / 2):
            if not pair_hits(scene, c, yaw, shapes, params=p):
                done = 1.0 - routes.value(c, 0) / total
                return replace(
                    scene,
                    start_center=(float(c[0]), float(c[1])),
                    start_yaw=float(math.atan2(math.sin(yaw), math.cos(yaw))),
                ), done
    return scene, 0.0
