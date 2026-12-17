"""Effort share and conflict from the power each agent puts into the shared object.

Power p_i = f_i . v. Positive power is useful work, negative power is work against
the motion (conflict). In the spirit of the work-split measures of Mortl et al.
(IJRR 2012) and Noohi et al. (T-RO 2016); see docs/metrics.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class WorkSplit:
    useful: np.ndarray  # (2,) J of positive work per agent
    opposing: np.ndarray  # (2,) J of negative work per agent, as a positive number


def work_split(forces: ArrayLike, velocity: ArrayLike, dt: float | ArrayLike) -> WorkSplit:
    """dt: one step length, or (T,) lengths when steps differ (e.g. a shorter last step).
    Forces and velocity may have any number of axes k, as (T, 2, k) and (T, k)."""
    f = np.asarray(forces, dtype=float)
    v = np.asarray(velocity, dtype=float)
    if f.ndim != 3 or f.shape[1] != 2 or v.shape != (f.shape[0], f.shape[2]):
        raise ValueError(f"expected forces (T,2,k) and velocity (T,k), got {f.shape} {v.shape}")
    step = np.broadcast_to(np.asarray(dt, dtype=float), (f.shape[0],))[:, None]
    power = np.einsum("tai,ti->ta", f, v)
    return WorkSplit(
        useful=(np.clip(power, 0.0, None) * step).sum(axis=0),
        opposing=(np.clip(-power, 0.0, None) * step).sum(axis=0),
    )


def effort_share(split: WorkSplit, agent: int) -> float:
    """Fraction of the useful work done by `agent`; NaN when nobody moved the object."""
    total = float(split.useful.sum())
    return float(split.useful[agent]) / total if total > 0 else float("nan")


def conflict_ratio(split: WorkSplit) -> float:
    """Opposing work over all work, both agents together; NaN with no work at all."""
    total = float(split.useful.sum() + split.opposing.sum())
    return float(split.opposing.sum()) / total if total > 0 else float("nan")
