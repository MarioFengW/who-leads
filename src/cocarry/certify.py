"""Certify the Task 1 Oracle and scripted Strangers through `run_match`.

Every cell plays `trials_per_offset` seeded, jittered starts at each of the five
Pillar offsets, alternating which end the first Actor occupies. Pass rates
count all started matches in the denominator.
"""

import json
import math
import multiprocessing
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cocarry.env import MOVER_RADIUS, PILLAR_OFFSETS, CarryingEnv
from cocarry.eval import run_match
from cocarry.oracle import AlwaysNorth, AlwaysSouth, Oracle, Route
from cocarry.policies import Actor

PASS_RATE = 0.95
DEFLECTION = 0.05
# Safe start jitter shared with the Coverage arm: planar pose, yaw and shared speed.
JITTER_POSITION = 0.04
JITTER_YAW = math.radians(4.0)
JITTER_SPEED = 0.08
PRE_PILLAR_X = 0.55


def task1_start(
    seed: int | np.random.Generator,
    pillar_offset: float | None,
    *,
    nominal_bar_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pre_pillar: bool = False,
) -> dict[str, Any]:
    """Sample jitter around a Task 1 pose or the centered pre-Pillar start."""
    rng = np.random.default_rng(seed)
    if pre_pillar:
        if pillar_offset is None:
            pillar_offset = float(rng.choice(PILLAR_OFFSETS))
        x, y, yaw = PRE_PILLAR_X, pillar_offset, 0.0
    else:
        x, y, yaw = nominal_bar_pose
    dx, dy = rng.uniform(-JITTER_POSITION, JITTER_POSITION, 2)
    dyaw = rng.uniform(-JITTER_YAW, JITTER_YAW)
    speed, heading = rng.uniform(0.0, JITTER_SPEED), rng.uniform(-math.pi, math.pi)
    return {
        "pillar_offset": pillar_offset,
        "bar_pose": (x + float(dx), y + float(dy), yaw + float(dyaw)),
        "planar_velocity": (speed * math.cos(heading), speed * math.sin(heading), 0.0),
    }


class _ClearanceProbe:
    """Forward the environment calls `run_match` makes, recording Mover-Pillar clearance."""

    def __init__(self, env: CarryingEnv) -> None:
        self._env = env
        self.min_clearance = math.inf

    @property
    def obstacles(self):
        return self._env.obstacles

    def telemetry(self):
        return self._env.telemetry()

    def reset(self, *args, **kwargs):
        self.min_clearance = math.inf
        return self._env.reset(*args, **kwargs)

    def step(self, actions):
        result = self._env.step(actions)
        pillar = self._env.obstacles[0]
        gaps = np.hypot(*(result[2].mover_poses[:, :2] - pillar.center).T)
        self.min_clearance = min(
            self.min_clearance, float(gaps.min()) - MOVER_RADIUS - pillar.radius
        )
        return result


def _cell(
    actors: Callable[[], tuple[Actor, Actor]],
    seed: int,
    trials_per_offset: int,
    route: Route,
    deflection: float = 0.0,
    *,
    pre_pillar: bool = False,
    short_goal: bool = False,
) -> dict[str, Any]:
    probe = _ClearanceProbe(CarryingEnv(short_goal=short_goal))
    outcomes: Counter[str] = Counter()
    per_offset: dict[str, Counter[str]] = {}
    sides: Counter[str] = Counter()
    on_route = 0
    min_clearance = math.inf
    toward_pillar = -1.0 if route == "north" else 1.0
    for index, offset in enumerate(PILLAR_OFFSETS):
        cell = per_offset.setdefault(str(offset), Counter())
        for trial in range(trials_per_offset):
            match_seed = seed * 1_000_003 + index * 1_000 + trial
            options = task1_start(match_seed, offset, pre_pillar=pre_pillar)
            if deflection:
                # Matched lateral wrist deflection: both grasps sit closer to the Pillar.
                options["mover_offsets"] = ((0.0, toward_pillar * deflection),) * 2
            actor_a, actor_b = actors()
            match = run_match(
                probe, actor_a, actor_b, seed=match_seed, swapped=bool(trial % 2),
                reset_options=options,
            )  # fmt: skip
            outcomes[match.outcome] += 1
            cell[match.outcome] += 1
            sides[str(match.route_side)] += 1
            on_route += match.outcome == "success" and match.route_side == route
            min_clearance = min(min_clearance, probe.min_clearance)
    trials = sum(outcomes.values())
    return {
        "route": route,
        "trials": trials,
        "successes": outcomes["success"],
        "collision_free": trials - outcomes["collision"],
        "route_matches": sides[route],
        "successes_on_route": on_route,
        "outcomes": dict(outcomes),
        "route_sides": dict(sides),
        "per_offset": {offset: dict(counts) for offset, counts in per_offset.items()},
        "min_clearance_m": min_clearance,
    }


def _oracle_pair(route: Route, bias: float = 0.0) -> tuple[Actor, Actor]:
    return Oracle(route, lateral_bias=bias), Oracle(route, lateral_bias=bias)


def _always_north_pair() -> tuple[Actor, Actor]:
    return AlwaysNorth(), Oracle("north")


def _always_south_pair() -> tuple[Actor, Actor]:
    return AlwaysSouth(), Oracle("south")


def _run(job: tuple) -> dict[str, Any]:
    name, route, seed, trials, pre_pillar, short_goal = job
    task = {"pre_pillar": pre_pillar, "short_goal": short_goal}
    if name == "oracle":
        return _cell(lambda: _oracle_pair(route), seed, trials, route, **task)
    if name == "deflection":
        # The forced deflection persists: the pair tracks a lane 5 cm closer to the Pillar.
        return _cell(lambda: _oracle_pair(route, DEFLECTION), seed, trials, route, DEFLECTION, **task)
    pair = _always_north_pair if route == "north" else _always_south_pair
    return _cell(pair, seed, trials, route, **task)


def certify_scripted(
    *,
    seed: int = 0,
    trials_per_offset: int = 20,
    workers: int = 6,
    pre_pillar: bool = False,
    short_goal: bool = False,
) -> dict[str, Any]:
    """Run the Oracle, deflected-Oracle and scripted-Stranger cells and score them.

    Oracle and Stranger cells pass at `>= 95%` intact successes on the intended
    route side. The deflection cell passes at `>= 95%` collision-free matches.
    """
    jobs = [
        (name, route, seed, trials_per_offset, pre_pillar, short_goal)
        for name in ("oracle", "deflection", "stranger")
        for route in ("north", "south")
    ]
    if workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), mp_context=context) as pool:
            cells = list(pool.map(_run, jobs))
    else:
        cells = [_run(job) for job in jobs]

    report: dict[str, Any] = {
        "seed": seed,
        "trials_per_offset": trials_per_offset,
        "pillar_offsets": list(PILLAR_OFFSETS),
        "task1": {"pre_pillar": pre_pillar, "short_goal": short_goal},
        "oracle": {},
        "deflection": {"deflection_m": DEFLECTION},
        "strangers": {},
    }
    for (name, route, *_), cell in zip(jobs, cells, strict=True):
        cell["target"] = PASS_RATE
        if name == "deflection":
            cell["passed"] = cell["collision_free"] >= PASS_RATE * cell["trials"]
            report["deflection"][route] = cell
            continue
        cell["passed"] = cell["successes_on_route"] >= PASS_RATE * cell["trials"]
        if name == "oracle":
            report["oracle"][route] = cell
        else:
            cell["peer"] = f"oracle_{route}"
            report["strangers"][f"always_{route}"] = cell
    report["passed"] = all(
        cell["passed"]
        for section in ("oracle", "deflection", "strangers")
        for key, cell in report[section].items()
        if key != "deflection_m"
    )
    return report


def write_certification(path: str | Path, report: dict[str, Any]) -> Path:
    """Write a versioned certification JSON and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, **report}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path
