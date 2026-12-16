"""Scripted probe partners that either take the lead at an onset step or never do.

Both modes follow the object before onset (force along its velocity), so a paired
passive/assertive trial is identical up to onset. After onset:
- assertive: pushes with `lead_force` along `direction` (takes the lead);
- passive: keeps following, never initiates.
The probe outputs a force on the object; the environment applies it at the
partner's grasp (see docs/env-contract.md).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MODES = ("assertive", "passive")


@dataclass(frozen=True)
class ProbePartner:
    mode: str
    onset: int
    direction: tuple[float, float, float]
    lead_force: float = 5.0
    follow_gain: float = 0.5
    _unit: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        d = np.asarray(self.direction, dtype=float)
        norm = np.linalg.norm(d)
        if d.shape != (3,) or norm == 0:
            raise ValueError(f"direction must be a non-zero 3-vector, got {self.direction}")
        object.__setattr__(self, "_unit", d / norm)

    def force(self, step: int, object_velocity: np.ndarray) -> np.ndarray:
        if self.mode == "assertive" and step >= self.onset:
            return self.lead_force * self._unit
        return self.follow_gain * np.asarray(object_velocity, dtype=float)


def make_probe_pair(
    onset: int,
    direction: tuple[float, float, float],
    lead_force: float = 5.0,
    follow_gain: float = 0.5,
) -> tuple[ProbePartner, ProbePartner]:
    """(passive, assertive) probes that share onset, direction and gains."""
    common = dict(onset=onset, direction=direction, lead_force=lead_force, follow_gain=follow_gain)
    return ProbePartner(mode="passive", **common), ProbePartner(mode="assertive", **common)
