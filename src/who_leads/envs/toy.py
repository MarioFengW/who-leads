"""Point-mass carry: a reference ProbeableCarryEnv for tests, not the research env.

The shared object is a 3D point mass with linear damping. The focal agent's action
is directly a force. Two scripted focal agents show the two ends of the span:
- RigidFocal always pushes toward the goal (never yields);
- CompliantFocal blends the goal with the object's current motion (yields).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from who_leads.types import CarryState, StepRecord

GOAL_DIRECTION = np.array([1.0, 0.0, 0.0])


@dataclass(frozen=True)
class PointMassCarry:
    mass: float = 2.0
    damping: float = 1.0
    dt: float = 0.02
    start_noise: float = 0.01
    _state: CarryState | None = None

    def reset(self, seed: int) -> CarryState:
        rng = np.random.default_rng(seed)
        state = CarryState(
            step=0,
            object_position=rng.normal(0.0, self.start_noise, 3),
            object_velocity=np.zeros(3),
            observation=np.zeros(6),
        )
        object.__setattr__(self, "_state", state)
        return state

    def step(
        self, focal_action: np.ndarray, probe_force: np.ndarray
    ) -> tuple[CarryState, StepRecord, bool]:
        if self._state is None:
            raise RuntimeError("call reset() before step()")
        s = self._state
        forces = np.stack([np.asarray(focal_action, float), np.asarray(probe_force, float)])
        accel = (forces.sum(axis=0) - self.damping * s.object_velocity) / self.mass
        vel = s.object_velocity + accel * self.dt
        pos = s.object_position + vel * self.dt
        nxt = replace(
            s,
            step=s.step + 1,
            object_position=pos,
            object_velocity=vel,
            observation=np.concatenate([pos, vel]),
        )
        object.__setattr__(self, "_state", nxt)
        return nxt, StepRecord(forces=forces, object_velocity=vel, dt=self.dt), False


@dataclass(frozen=True)
class RigidFocal:
    push: float = 4.0

    def act(self, state: CarryState) -> np.ndarray:
        return self.push * GOAL_DIRECTION


@dataclass(frozen=True)
class CompliantFocal:
    push: float = 4.0
    compliance: float = 0.9  # weight on the object's motion vs the goal

    def act(self, state: CarryState) -> np.ndarray:
        speed = np.linalg.norm(state.object_velocity)
        motion = state.object_velocity / speed if speed > 1e-9 else GOAL_DIRECTION
        blend = (1 - self.compliance) * GOAL_DIRECTION + self.compliance * motion
        return self.push * blend / max(np.linalg.norm(blend), 1e-9)
