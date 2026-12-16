"""Carry a match through one complete episode with optional trajectory export."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cocarry.env import CarryingEnv, Outcome
from cocarry.export import trajectory_frame, write_trajectory
from cocarry.policies import Actor


@dataclass(frozen=True)
class MatchResult:
    outcome: Outcome
    steps: int
    pillar_offset: float | None
    swapped: bool
    trace_path: Path | None
    # Side of the Task 1 Pillar where the Bar center first reached its x position.
    route_side: Literal["north", "south"] | None = None


def run_match(
    env: CarryingEnv,
    actor_a: Actor,
    actor_b: Actor,
    *,
    seed: int | None = None,
    swapped: bool = False,
    deterministic: bool = True,
    reset_options: Mapping[str, Any] | None = None,
    trace_path: str | Path | None = None,
    trace_stride: int = 5,
) -> MatchResult:
    """Reset and play both actors, with A at minus_end unless swapped is true.

    The scene seed passes through to the environment. Actor seeds are derived
    from it and stay with their respective actors when swapping ends.
    `reset_options` passes keyword arguments to `env.reset`. Supply a trace
    path under `results/` to export the initial, subsampled and final frames.
    """
    if actor_a is actor_b:
        raise ValueError("each end requires its own Actor instance")
    if trace_stride < 1:
        raise ValueError("trace_stride must be positive")
    path = None if trace_path is None else Path(trace_path)
    obs = env.reset(seed, **(reset_options or {}))
    seeds = np.random.SeedSequence(seed).spawn(2)
    actor_a.reset(int(seeds[0].generate_state(1)[0]))
    actor_b.reset(int(seeds[1].generate_state(1)[0]))
    movers = (actor_b, actor_a) if swapped else (actor_a, actor_b)
    frames = [] if path is None else [trajectory_frame(env.telemetry())]

    pillar = env.obstacles[0] if env.telemetry().pillar_offset is not None else None
    route_side = None
    outcome = None
    while outcome is None:
        actions = [actor.act(obs[i], deterministic=deterministic) for i, actor in enumerate(movers)]
        obs, outcome, info = env.step(actions)
        if pillar is not None and route_side is None and info.bar_pose[0] >= pillar.center[0]:
            route_side = "north" if info.bar_pose[1] > pillar.center[1] else "south"
        if path is not None and (info.step_count % trace_stride == 0 or outcome is not None):
            frames.append(trajectory_frame(info))

    if path is not None:
        write_trajectory(
            path,
            frames,
            outcome=outcome,
            seed=seed,
            swapped=swapped,
            pillar_offset=info.pillar_offset,
            obstacles=env.obstacles,
            stride=trace_stride,
            goal_center=env.goal_center,
        )
    return MatchResult(outcome, info.step_count, info.pillar_offset, swapped, path, route_side)
