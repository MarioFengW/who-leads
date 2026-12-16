"""Percentile bootstrap intervals, plain and paired (same seeds in both arms)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _percentile_ci(
    x: np.ndarray, n_boot: int, seed: int, alpha: float
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)


def bootstrap_ci(
    values: ArrayLike, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, low, high) of the mean."""
    x = np.asarray(values, dtype=float)
    if x.size == 0:
        raise ValueError("no values")
    return _percentile_ci(x, n_boot, seed, alpha)


def paired_bootstrap_ci(
    a: ArrayLike, b: ArrayLike, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean of b - a, low, high), resampling pairs together."""
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape or xa.size == 0:
        raise ValueError(f"paired arms need equal, non-empty lengths: {xa.shape} {xb.shape}")
    return _percentile_ci(xb - xa, n_boot, seed, alpha)
