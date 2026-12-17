"""Records shared by every environment, probe and metric.

Agent index 0 is always the focal (learned) agent; index 1 is its partner.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FOCAL = 0
PARTNER = 1

Vec3 = NDArray[np.float64]


@dataclass(frozen=True)
class CarryState:
    """What a focal policy and a probe partner see at one step."""

    step: int
    object_position: Vec3
    object_velocity: Vec3
    observation: NDArray[np.float64]


@dataclass(frozen=True)
class StepRecord:
    """Forces each agent applied to the shared object during one step (world frame, N)."""

    forces: NDArray[np.float64]  # shape (2, 3): [focal, partner]
    object_velocity: Vec3  # shape (3,), after the step
    dt: float  # seconds this step actually lasted (shorter if the episode ended inside it)


@dataclass(frozen=True)
class Episode:
    forces: NDArray[np.float64]  # (T, 2, 3)
    object_velocity: NDArray[np.float64]  # (T, 3)
    dt: float  # nominal step length (the first step's)
    step_dt: NDArray[np.float64] | None = None  # (T,) actual length of each step; None = all dt

    def durations(self) -> NDArray[np.float64]:
        """(T,) seconds per step."""
        if self.step_dt is None:
            return np.full(len(self.forces), self.dt)
        return np.asarray(self.step_dt, dtype=float)

    @classmethod
    def from_records(cls, records: Sequence[StepRecord]) -> Episode:
        if not records:
            raise ValueError("an episode needs at least one step")
        return cls(
            forces=np.stack([r.forces for r in records]),
            object_velocity=np.stack([r.object_velocity for r in records]),
            dt=records[0].dt,
            step_dt=np.array([r.dt for r in records], dtype=float),
        )
