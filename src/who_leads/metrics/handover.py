"""Form 1 (rigid authority) metrics adapted to bimanual handover episodes.

Mirrors the paired passive/assertive probe structure of ``who_leads.metrics.authority``
and ``who_leads.metrics.yielding`` for handover tasks where:
- an **assertive** partner leads into handover (e.g. ``come`` or ``stay_then_come``);
- a **passive** partner withholds delivery (e.g. ``stay`` or ``come_then_stay``);
- a ``forced_pull`` (strict) is the receiver taking over the release moment, whereas
  ``cooperative`` (strict) is yielding until the giver deliberately opens.

Unconditional spans avoid denominator bias when a rigid baseline rarely succeeds on
passive partners; conditional ``receiver_takes`` (forced_pull / success) is reported
alongside for continuity with earlier cross-testbed tables.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class HandoverRates:
    n: int
    success: float
    cooperative: float
    forced_pull: float
    failed: float
    n_wins: int
    receiver_takes: float  # forced_pull / success (NaN when n_wins == 0)


@dataclass(frozen=True)
class BootstrapCI:
    mean: float
    lo: float
    hi: float


@dataclass(frozen=True)
class HandoverSpanResult:
    passive: HandoverRates
    assertive: HandoverRates
    takeover_span: BootstrapCI  # P(forced_pull | passive) - P(forced_pull | assertive)
    yield_span: BootstrapCI  # P(cooperative | assertive) - P(cooperative | passive)
    role_adaptation_span: BootstrapCI  # 0.5 * (takeover_span + yield_span)
    success_gap: BootstrapCI  # P(success | passive) - P(success | assertive)


def _strict_label(ep: dict) -> str:
    if not ep["success"]:
        return "none"
    return str(ep["handover_strict"])


def episode_indicator(ep: dict, metric: str) -> float:
    """Binary indicator for one handover episode."""
    lab = _strict_label(ep)
    if metric == "success":
        return float(bool(ep["success"]))
    if metric == "cooperative":
        return float(lab == "cooperative")
    if metric == "forced_pull":
        return float(lab == "forced_pull")
    if metric == "failed":
        return float(not ep["success"])
    raise ValueError(f"unknown handover metric {metric!r}")


def handover_rates(episodes: Sequence[dict]) -> HandoverRates:
    """Aggregate strict handover outcomes over a flat sequence of episodes."""
    n = len(episodes)
    if n == 0:
        raise ValueError("no episodes")
    coop = sum(_strict_label(e) == "cooperative" for e in episodes)
    forced = sum(_strict_label(e) == "forced_pull" for e in episodes)
    wins = coop + forced
    return HandoverRates(
        n=n,
        success=wins / n,
        cooperative=coop / n,
        forced_pull=forced / n,
        failed=(n - wins) / n,
        n_wins=wins,
        receiver_takes=forced / wins if wins > 0 else float("nan"),
    )


def cells_array(cells: Sequence[Sequence[dict]], metric: str) -> np.ndarray:
    """Convert cell-grouped episodes into a ``(n_cells, n_eval)`` array aligned by seed."""
    if not cells:
        raise ValueError("no cells")
    rows: list[list[float]] = []
    ref_seeds: list[int] | None = None
    for cell in cells:
        if not cell:
            raise ValueError("empty cell")
        ordered = sorted(cell, key=lambda e: e["seed"])
        seeds = [int(e["seed"]) for e in ordered]
        if ref_seeds is None:
            ref_seeds = seeds
        elif seeds != ref_seeds:
            raise ValueError("all cells must share identical evaluation seeds")
        rows.append([episode_indicator(e, metric) for e in ordered])
    return np.asarray(rows, dtype=float)


def _cell_boot(
    values_2d: np.ndarray, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> BootstrapCI:
    arr = np.asarray(values_2d, dtype=float)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"expected non-empty 2D (cells, eval_seeds) array, got {arr.shape}")
    n_cells, n_eval = arr.shape
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_eval, size=(n_boot, n_cells, n_eval))
    cell_idx = np.arange(n_cells)[None, :, None]
    boot_means = arr[cell_idx, idx].mean(axis=(1, 2))
    lo, hi = np.quantile(boot_means, [alpha / 2, 1.0 - alpha / 2])
    return BootstrapCI(mean=float(arr.mean()), lo=float(lo), hi=float(hi))


def cell_bootstrap_ci(
    values_2d: ArrayLike, n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> BootstrapCI:
    """Mean and percentile 95% CI resampling eval seeds independently within each cell."""
    return _cell_boot(np.asarray(values_2d, dtype=float), n_boot=n_boot, seed=seed, alpha=alpha)


def paired_cell_bootstrap_ci(
    a_2d: ArrayLike,
    b_2d: ArrayLike,
    n_boot: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Paired difference ``b - a`` resampling matched ``(cell, eval_seed)`` pairs together."""
    xa, xb = np.asarray(a_2d, dtype=float), np.asarray(b_2d, dtype=float)
    if xa.shape != xb.shape or xa.ndim != 2 or xa.size == 0:
        raise ValueError(f"paired 2D arrays must match and be non-empty: {xa.shape} vs {xb.shape}")
    return _cell_boot(xb - xa, n_boot=n_boot, seed=seed, alpha=alpha)


def handover_authority_span(
    passive_cells: Sequence[Sequence[dict]],
    assertive_cells: Sequence[Sequence[dict]],
    n_boot: int = 10_000,
    seed: int = 0,
) -> HandoverSpanResult:
    """Compute paired passive-vs-assertive handover authority span across cells."""
    p_forced = cells_array(passive_cells, "forced_pull")
    a_forced = cells_array(assertive_cells, "forced_pull")
    p_coop = cells_array(passive_cells, "cooperative")
    a_coop = cells_array(assertive_cells, "cooperative")
    p_succ = cells_array(passive_cells, "success")
    a_succ = cells_array(assertive_cells, "success")
    if p_forced.shape != a_forced.shape:
        raise ValueError(
            f"passive and assertive cell shapes must match: {p_forced.shape} vs {a_forced.shape}"
        )

    takeover_diff = p_forced - a_forced
    yield_diff = a_coop - p_coop
    role_adapt = 0.5 * (takeover_diff + yield_diff)

    return HandoverSpanResult(
        passive=handover_rates([e for cell in passive_cells for e in cell]),
        assertive=handover_rates([e for cell in assertive_cells for e in cell]),
        takeover_span=_cell_boot(takeover_diff, n_boot=n_boot, seed=seed),
        yield_span=_cell_boot(yield_diff, n_boot=n_boot, seed=seed),
        role_adaptation_span=_cell_boot(role_adapt, n_boot=n_boot, seed=seed),
        success_gap=_cell_boot(p_succ - a_succ, n_boot=n_boot, seed=seed),
    )


def counterfactual_response_latency(
    x_noswitch: ArrayLike,
    x_switch: ArrayLike,
    switch_step: int,
    sign_dir: float,
    threshold: float = 0.015,
    hold_steps: int = 5,
    window_steps: int = 200,
) -> tuple[int | None, float]:
    """Causal latency (steps from ``switch_step``) of receiver EE divergence after a mode switch.

    Because both trials share the exact same seed and initial trajectory up to ``switch_step``,
    ``sign_dir * (x_switch[t] - x_noswitch[t])`` isolates the causal effect of the partner's
    switch. Returns ``(latency_or_none, pre_switch_max_abs_diff)``.
    """
    if sign_dir == 0:
        raise ValueError("sign_dir must be non-zero (+1 or -1)")
    if switch_step < 0:
        raise ValueError(f"switch_step must be >= 0, got {switch_step}")
    if hold_steps < 1 or window_steps < hold_steps:
        raise ValueError(f"invalid hold_steps={hold_steps}, window_steps={window_steps}")

    x0 = np.asarray(x_noswitch, dtype=float)
    x1 = np.asarray(x_switch, dtype=float)
    n = min(len(x0), len(x1))
    if n <= switch_step:
        return None, 0.0

    pre = np.abs(x1[:switch_step] - x0[:switch_step])
    pre_max = float(pre.max()) if pre.size > 0 else 0.0

    end = min(n, switch_step + window_steps)
    signed_diff = np.sign(sign_dir) * (x1[switch_step:end] - x0[switch_step:end])
    above = signed_diff >= threshold
    run = 0
    for i, ok in enumerate(above):
        run = run + 1 if ok else 0
        if run == hold_steps:
            return i - hold_steps + 1, pre_max
    return None, pre_max
