"""Heading authority: after onset, does the object go the focal agent's way or the probe's?

The focal heading g is the direction of its mean force before onset; d is the probe's
direction. For each moving step after onset, with v the object's unit velocity,

    a = clip((1 + cos(v, g) - cos(v, d)) / 2, 0, 1)

so a = 1 when the object keeps the focal heading, 0 when it follows the probe, and
0.5 for an even compromise (g orthogonal to d). The result is the mean over steps.
Effort share (effort.py) says who does the work; this says who decides where it goes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

MIN_SPEED = 1e-3  # m/s; slower steps carry no heading


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def heading_authority(
    focal_forces: ArrayLike,
    velocity: ArrayLike,
    direction: ArrayLike,
    onset: int,
    min_speed: float = MIN_SPEED,
) -> float:
    f = np.asarray(focal_forces, dtype=float)
    v = np.asarray(velocity, dtype=float)[onset:]
    mean_pre = f[:onset].mean(axis=0) if onset > 0 else np.zeros(f.shape[-1])
    if np.linalg.norm(mean_pre) == 0:
        raise ValueError("no focal heading: the focal agent applied no net force before onset")
    g, d = _unit(mean_pre), _unit(np.asarray(direction, dtype=float))
    speed = np.linalg.norm(v, axis=1)
    moving = speed > min_speed
    if not moving.any():
        return float("nan")
    v_hat = v[moving] / speed[moving, None]
    a = np.clip((1 + v_hat @ g - v_hat @ d) / 2, 0.0, 1.0)
    return float(a.mean())
