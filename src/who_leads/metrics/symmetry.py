"""Form 2 (symmetric convention) metrics: chosen side, agreement rate, time to agree.

Measures how a pair resolves a symmetric obstacle (for example passing left vs right of a
central post in ``TidyCarryEnv``):
- ``chosen_side``: signed side (+1 left, -1 right of the start->goal axis) where the bar
  centre passes the blocking obstacle, or ``None`` if it never clears the obstacle's
  longitudinal coordinate.
- ``time_to_agree``: first time (seconds) at which both agents' planar forces stay aligned
  (``cos(f0, f1) >= cos_threshold``) for ``hold_steps`` consecutive decisions.
- ``side_bias``: ``|2 * left_share - 1|`` in ``[0, 1]`` (0 = balanced, 1 = rigid side habit).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from who_leads.metrics.stats import bootstrap_ci


@dataclass(frozen=True)
class SymmetryEpisode:
    seed: int
    success: bool
    outcome: str
    chosen_side: int | None  # +1 left, -1 right, None if never passed obstacle
    agreed: bool
    time_to_agree_s: float | None


@dataclass(frozen=True)
class SymmetrySummary:
    n: int
    success_rate: tuple[float, float, float]  # (mean, lo, hi)
    agreement_rate: tuple[float, float, float]
    n_passed: int
    left_share: float  # share of +1 among passed episodes (NaN if n_passed == 0)
    side_bias: float  # |2 * left_share - 1| (NaN if n_passed == 0)
    median_time_to_agree_s: float | None


def chosen_side(
    bar_xy: ArrayLike,
    start_xy: ArrayLike,
    goal_xy: ArrayLike,
    obstacle_xy: ArrayLike,
    min_lateral: float = 0.05,
) -> int | None:
    """Return +1 (left) or -1 (right) of ``start -> goal`` when the bar passes ``obstacle_xy``.

    Returns ``None`` if the bar never crosses the obstacle's projection along ``start -> goal``
    or passes closer than ``min_lateral`` metres to the axis.
    """
    pts = np.asarray(bar_xy, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 2 or len(pts) == 0:
        raise ValueError(f"bar_xy must have shape (T, >=2), got {pts.shape}")
    s = np.asarray(start_xy, dtype=float)[:2]
    g = np.asarray(goal_xy, dtype=float)[:2]
    obs = np.asarray(obstacle_xy, dtype=float)[:2]

    axis = g - s
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        raise ValueError("start_xy and goal_xy must be distinct")
    u = axis / norm
    left = np.array([-u[1], u[0]], dtype=float)

    t_obs = float((obs - s) @ u)
    rel = pts[:, :2] - s
    t_bar = rel @ u
    crossed = np.flatnonzero(t_bar >= t_obs)
    if crossed.size == 0:
        return None
    idx = int(crossed[0])
    # Measure lateral offset relative to the obstacle itself along the perpendicular axis
    lat = float((pts[idx, :2] - obs) @ left)
    if abs(lat) < min_lateral:
        return None
    return 1 if lat > 0 else -1


def time_to_agree(
    forces: ArrayLike,
    dt: float | ArrayLike,
    cos_threshold: float = 0.7,
    hold_steps: int = 10,
    min_force: float = 0.5,
    axes: Sequence[int] | None = (0, 1),
) -> float | None:
    """Seconds until both agents push in the same direction for ``hold_steps`` steps.

    ``forces`` has shape ``(T, 2, D)``. Returns ``None`` if sustained alignment never occurs.
    """
    f = np.asarray(forces, dtype=float)
    if f.ndim != 3 or f.shape[1] != 2 or len(f) == 0:
        raise ValueError(f"forces must have shape (T, 2, D), got {f.shape}")
    if axes is not None:
        f = f[..., list(axes)]
    if hold_steps < 1:
        raise ValueError(f"hold_steps must be >= 1, got {hold_steps}")

    f0, f1 = f[:, 0], f[:, 1]
    n0 = np.linalg.norm(f0, axis=1)
    n1 = np.linalg.norm(f1, axis=1)
    active = (n0 >= min_force) & (n1 >= min_force)
    cos = np.full(len(f), -1.0, dtype=float)
    cos[active] = np.sum(f0[active] * f1[active], axis=1) / (n0[active] * n1[active])
    ok = cos >= cos_threshold

    dts = np.full(len(f), float(dt), dtype=float) if np.ndim(dt) == 0 else np.asarray(dt, float)
    if len(dts) != len(f):
        raise ValueError(f"dt length {len(dts)} != forces length {len(f)}")
    cum_t = np.concatenate(([0.0], np.cumsum(dts[:-1])))

    run = 0
    for i, aligned in enumerate(ok):
        run = run + 1 if aligned else 0
        if run == hold_steps:
            return float(cum_t[i - hold_steps + 1])
    return None


def summarize_symmetry(
    episodes: Sequence[SymmetryEpisode], n_boot: int = 10_000, seed: int = 0
) -> SymmetrySummary:
    """Aggregate Form 2 symmetry metrics with 95% percentile bootstrap CIs."""
    if not episodes:
        raise ValueError("no episodes")
    succ = [float(e.success) for e in episodes]
    agreed = [float(e.agreed) for e in episodes]
    sides = [e.chosen_side for e in episodes if e.chosen_side is not None]
    times = [e.time_to_agree_s for e in episodes if e.time_to_agree_s is not None]
    if sides:
        left_share = sum(s > 0 for s in sides) / len(sides)
        bias = abs(2.0 * left_share - 1.0)
    else:
        left_share = float("nan")
        bias = float("nan")
    return SymmetrySummary(
        n=len(episodes),
        success_rate=bootstrap_ci(succ, n_boot=n_boot, seed=seed),
        agreement_rate=bootstrap_ci(agreed, n_boot=n_boot, seed=seed),
        n_passed=len(sides),
        left_share=float(left_share),
        side_bias=float(bias),
        median_time_to_agree_s=float(np.median(times)) if times else None,
    )
