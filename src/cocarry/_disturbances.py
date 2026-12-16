"""Seeded, hidden training conditions shared by Coverage and Yield."""

from collections import Counter

import numpy as np
from numpy.typing import NDArray

from cocarry.certify import task1_start
from cocarry.env import CarryingEnv, Observation


class EpisodeDisturbances:
    def __init__(
        self, seed: np.random.SeedSequence, counts: Counter[str], *, hijack: bool = False
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.counts = counts
        self.hijack = hijack

    def reset(
        self, env: CarryingEnv, seed: int | None, options: dict, *, already_jittered: bool = False
    ) -> Observation:
        self.step_index = 0
        self.delay_mover = int(self.rng.integers(2))
        self.delay_steps = int(self.rng.integers(13))
        self.drag_mover = int(self.rng.integers(2))
        self.drag_step = self.delay_steps + int(self.rng.integers(50))
        self.drag_force = float(self.rng.uniform(4.0, 10.0) * self.rng.choice((-1, 1)))
        self.drag_steps = int(
            self.rng.integers(2, 7) if self.rng.integers(2) == 0 else self.rng.integers(10, 16)
        )
        if self.hijack:
            # Half the episodes: one Mover is driven sideways in arena y at 0.35 m/s
            # (0.15 m/s forward) for 0.5-1.0 s, starting before the Pillar.
            self.hijack_on = bool(self.rng.integers(2))
            self.hijack_mover = int(self.rng.integers(2))
            self.hijack_step = self.delay_steps + int(self.rng.integers(10, 200))
            self.hijack_steps = int(self.rng.integers(25, 51))
            self.hijack_sign = float(self.rng.choice((-1.0, 1.0)))

        if already_jittered:
            self.counts["jittered_starts"] += 1
            return env.reset(seed, **options)

        pose = options.get("bar_pose", (0.0, 0.0, 0.0))
        offset = options.get("pillar_offset")
        for _ in range(32):
            obs = env.reset(seed, **task1_start(self.rng, offset, nominal_bar_pose=pose))
            if not env.telemetry().contact_observed:
                self.counts["jittered_starts"] += 1
                return obs
        raise RuntimeError("no contact-free reset jitter found around the curriculum start")

    def before_step(self, env: CarryingEnv, actions: NDArray[np.float32]) -> NDArray[np.float32]:
        if self.step_index < self.delay_steps:
            actions = actions.copy()
            actions[self.delay_mover] = 0
            self.counts["delayed_steps"] += 1
        if self.hijack:
            start = self.hijack_step
            if self.hijack_on and start <= self.step_index < start + self.hijack_steps:
                yaw = float(env.telemetry().bar_pose[2])
                vx, vy = 0.15, 0.35 * self.hijack_sign  # arena axes, m/s
                actions = np.array(actions, copy=True)
                actions[self.hijack_mover] = (
                    (np.cos(yaw) * vx + np.sin(yaw) * vy) / 0.45,
                    (-np.sin(yaw) * vx + np.cos(yaw) * vy) / 0.45,
                    0.0,
                )
                self.counts["hijack_steps"] += 1
                if self.step_index == start:
                    self.counts["hijacks"] += 1
        elif self.step_index == self.drag_step:
            env.set_lateral_force(self.drag_mover, self.drag_force, self.drag_steps)
            kind = "short_drags" if self.drag_steps <= 6 else "sustained_drags"
            self.counts[kind] += 1
        self.step_index += 1
        return actions
