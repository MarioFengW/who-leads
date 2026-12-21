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


@dataclass(frozen=True)
class SwitchProbePartner:
    """Mid-episode direction-switching probe (tests partner change of mind).

    Follows object velocity before ``onset``, pushes along ``direction_first`` during
    ``[onset, switch_step)``, then switches to ``direction_second`` from ``switch_step`` on.
    """

    onset: int
    switch_step: int
    direction_first: tuple[float, float, float]
    direction_second: tuple[float, float, float]
    lead_force: float = 5.0
    follow_gain: float = 0.5
    _u1: np.ndarray = field(init=False, repr=False, compare=False)
    _u2: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.switch_step <= self.onset:
            raise ValueError(
                f"switch_step ({self.switch_step}) must be > onset ({self.onset})"
            )
        for attr, vec in (("_u1", self.direction_first), ("_u2", self.direction_second)):
            d = np.asarray(vec, dtype=float)
            norm = np.linalg.norm(d)
            if d.shape != (3,) or norm == 0:
                raise ValueError(f"direction must be a non-zero 3-vector, got {vec}")
            object.__setattr__(self, attr, d / norm)

    def force(self, step: int, object_velocity: np.ndarray) -> np.ndarray:
        if step < self.onset:
            return self.follow_gain * np.asarray(object_velocity, dtype=float)
        if step < self.switch_step:
            return self.lead_force * self._u1
        return self.lead_force * self._u2


def make_switch_probe_pair(
    onset: int,
    switch_step: int,
    direction_first: tuple[float, float, float],
    direction_second: tuple[float, float, float],
    lead_force: float = 5.0,
    follow_gain: float = 0.5,
) -> tuple[ProbePartner, SwitchProbePartner]:
    """(steady_assertive, switching_assertive) probes identical up to ``switch_step``."""
    steady = ProbePartner(
        mode="assertive",
        onset=onset,
        direction=direction_first,
        lead_force=lead_force,
        follow_gain=follow_gain,
    )
    switching = SwitchProbePartner(
        onset=onset,
        switch_step=switch_step,
        direction_first=direction_first,
        direction_second=direction_second,
        lead_force=lead_force,
        follow_gain=follow_gain,
    )
    return steady, switching
