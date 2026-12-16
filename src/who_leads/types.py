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
    dt: float


@dataclass(frozen=True)
class Episode:
    forces: NDArray[np.float64]  # (T, 2, 3)
    object_velocity: NDArray[np.float64]  # (T, 3)
    dt: float

    @classmethod
    def from_records(cls, records: Sequence[StepRecord]) -> Episode:
        if not records:
            raise ValueError("an episode needs at least one step")
        return cls(
            forces=np.stack([r.forces for r in records]),
            object_velocity=np.stack([r.object_velocity for r in records]),
            dt=records[0].dt,
        )
