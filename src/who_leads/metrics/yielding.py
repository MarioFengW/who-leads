"""Did the focal agent give way after the partner took the lead?

A yield is the first moment after the probe's onset at which the focal agent's force
stays aligned with the probe's direction for `hold_steps` steps, inside a window.
A trial counts only if the focal agent disagreed with that direction before onset.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class YieldCriterion:
    cos_threshold: float = 0.7  # about 45 degrees
    hold_steps: int = 5
    window_steps: int = 50
    min_force: float = 1e-6  # below this the agent applies no force: not aligned


def _alignment(forces: np.ndarray, direction: np.ndarray, min_force: float) -> np.ndarray:
    d = direction / np.linalg.norm(direction)
    norms = np.linalg.norm(forces, axis=1)
    cos = np.zeros(len(forces))
    moving = norms > min_force
    cos[moving] = forces[moving] @ d / norms[moving]
    return cos


def yield_latency(
    focal_forces: ArrayLike, direction: ArrayLike, onset: int, criterion: YieldCriterion
) -> int | None:
    """Steps from onset to the start of the first held alignment, or None if no yield."""
    f = np.asarray(focal_forces, dtype=float)
    end = min(len(f), onset + criterion.window_steps)
    aligned = _alignment(f[onset:end], np.asarray(direction, float), criterion.min_force)
    aligned = aligned >= criterion.cos_threshold
    run = 0
    for i, ok in enumerate(aligned):
        run = run + 1 if ok else 0
        if run == criterion.hold_steps:
            return i - criterion.hold_steps + 1
    return None


def is_conflict_trial(
    focal_forces: ArrayLike, direction: ArrayLike, onset: int, criterion: YieldCriterion
) -> bool:
    """True when, before onset, the focal agent was mostly not pushing along `direction`."""
    f = np.asarray(focal_forces, dtype=float)[:onset]
    if len(f) == 0:
        return False
    cos = _alignment(f, np.asarray(direction, float), criterion.min_force)
    return float(cos.mean()) < criterion.cos_threshold


def yield_rate(latencies: Sequence[int | None]) -> float:
    if not latencies:
        return float("nan")
    return sum(lat is not None for lat in latencies) / len(latencies)
