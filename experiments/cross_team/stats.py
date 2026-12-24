"""Bootstrap over scenes and Ryan seeds, for success rates and paired differences."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

N_BOOT = 10_000


def grid(rows: list[dict], n_scenes: int) -> np.ndarray:
    """Success by (Ryan seed, scene), averaged over Lucas policies and seat orders."""
    seeds = sorted({r["ryan"] for r in rows})
    total = np.zeros((len(seeds), n_scenes))
    count = np.zeros_like(total)
    for r in rows:
        k = seeds.index(r["ryan"])
        total[k, r["scene"]] += r["success"]
        count[k, r["scene"]] += 1
    if (count == 0).any() or len(set(count.flat)) != 1:
        raise ValueError("every seed needs the same number of trips on every scene")
    return total / count


def interval(cells: np.ndarray, seed: int = 0, n_boot: int = N_BOOT) -> tuple[float, float, float]:
    """Mean and 95% interval of a (seed, scene) table, resampling both axes."""
    rng = np.random.default_rng(seed)
    ks, ns = cells.shape
    i = rng.integers(0, ks, (n_boot, ks))
    j = rng.integers(0, ns, (n_boot, ns))
    means = np.array([cells[np.ix_(a, b)].mean() for a, b in zip(i, j, strict=True)])
    lo, hi = np.percentile(means, (2.5, 97.5))
    return float(cells.mean()), float(lo), float(hi)


def scene_interval(
    rows: list[dict], stat: Callable[[list[dict]], float], seed: int = 0, n_boot: int = 2_000
) -> tuple[float, float, float]:
    """Interval of any statistic, resampling whole scenes. Undefined draws are skipped."""
    by_scene: dict[int, list[dict]] = {}
    for r in rows:
        by_scene.setdefault(r["scene"], []).append(r)
    scenes = sorted(by_scene)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(scenes, len(scenes))
        draws.append(stat([r for s in pick for r in by_scene[s]]))
    good = np.array([d for d in draws if np.isfinite(d)])
    lo, hi = np.percentile(good, (2.5, 97.5))
    return float(stat(rows)), float(lo), float(hi)
