"""Tests for Form 1 handover authority span and counterfactual switch latency."""

import numpy as np
import pytest

from who_leads.metrics.handover import (
    cell_bootstrap_ci,
    cells_array,
    counterfactual_response_latency,
    handover_authority_span,
    handover_rates,
    paired_cell_bootstrap_ci,
)


def _cell(labels: list[str], start_seed: int = 3000) -> list[dict]:
    rows = []
    for i, lab in enumerate(labels):
        rows.append(
            {
                "seed": start_seed + i,
                "success": lab in ("cooperative", "forced_pull"),
                "handover_strict": lab,
            }
        )
    return rows


def test_handover_rates_basic():
    eps = _cell(["cooperative", "cooperative", "forced_pull", "none"])
    r = handover_rates(eps)
    assert r.n == 4
    assert r.success == pytest.approx(0.75)
    assert r.cooperative == pytest.approx(0.50)
    assert r.forced_pull == pytest.approx(0.25)
    assert r.failed == pytest.approx(0.25)
    assert r.n_wins == 3
    assert r.receiver_takes == pytest.approx(1.0 / 3.0)


def test_handover_rates_zero_wins_is_nan():
    r = handover_rates(_cell(["none", "none"]))
    assert r.n_wins == 0
    assert np.isnan(r.receiver_takes)


def test_ideal_adaptive_policy_has_unit_spans():
    passive = [_cell(["forced_pull"] * 20), _cell(["forced_pull"] * 20)]
    assertive = [_cell(["cooperative"] * 20), _cell(["cooperative"] * 20)]
    res = handover_authority_span(passive, assertive, n_boot=1000, seed=0)
    assert res.takeover_span.mean == pytest.approx(1.0)
    assert res.yield_span.mean == pytest.approx(1.0)
    assert res.role_adaptation_span.mean == pytest.approx(1.0)
    assert res.passive.receiver_takes == pytest.approx(1.0)
    assert res.assertive.receiver_takes == pytest.approx(0.0)


def test_rigid_dominant_policy_has_zero_span():
    passive = [_cell(["forced_pull"] * 20)]
    assertive = [_cell(["forced_pull"] * 20)]
    res = handover_authority_span(passive, assertive, n_boot=1000, seed=0)
    assert res.takeover_span.mean == pytest.approx(0.0)
    assert res.yield_span.mean == pytest.approx(0.0)
    assert res.role_adaptation_span.mean == pytest.approx(0.0)


def test_rigid_passive_failing_policy_has_zero_takeover_span():
    passive = [_cell(["none"] * 20)]
    assertive = [_cell(["cooperative"] * 10 + ["none"] * 10)]
    res = handover_authority_span(passive, assertive, n_boot=1000, seed=0)
    assert res.takeover_span.mean == pytest.approx(0.0)
    assert res.yield_span.mean == pytest.approx(0.5)
    assert res.role_adaptation_span.mean == pytest.approx(0.25)


def test_cells_array_requires_matching_seeds():
    c1 = _cell(["cooperative", "none"], start_seed=10)
    c2 = _cell(["cooperative", "none"], start_seed=11)
    with pytest.raises(ValueError):
        cells_array([c1, c2], "success")


def test_paired_cell_bootstrap_detects_shift():
    rng = np.random.default_rng(7)
    a = rng.normal(0.2, 0.1, size=(3, 50))
    b = a + 0.35 + rng.normal(0.0, 0.02, size=(3, 50))
    ci = paired_cell_bootstrap_ci(a, b, n_boot=2000, seed=0)
    assert ci.mean == pytest.approx(0.35, abs=0.02)
    assert ci.lo > 0.3
    assert cell_bootstrap_ci(a, n_boot=500, seed=1) == cell_bootstrap_ci(a, n_boot=500, seed=1)


def test_counterfactual_response_latency_detects_sustained_shift():
    x0 = np.zeros(120)
    x1 = np.zeros(120)
    # Brief 2-step glitch at step 55 (should be ignored for hold_steps=5)
    x1[55:57] = 0.03
    # Sustained +2.5 cm shift starting at step 70 (20 steps after switch_step=50)
    x1[70:] = 0.025
    lat, pre_max = counterfactual_response_latency(
        x0, x1, switch_step=50, sign_dir=+1.0, threshold=0.015, hold_steps=5, window_steps=100
    )
    assert pre_max == pytest.approx(0.0)
    assert lat == 20


def test_counterfactual_response_latency_respects_sign_and_window():
    x0 = np.zeros(120)
    x1 = np.zeros(120)
    x1[60:] = +0.04  # wrong direction when sign_dir == -1
    lat, _ = counterfactual_response_latency(
        x0, x1, switch_step=50, sign_dir=-1.0, threshold=0.015, hold_steps=5, window_steps=60
    )
    assert lat is None

    # Correct direction but after window_steps
    x2 = np.zeros(160)
    x2[120:] = -0.04
    lat2, _ = counterfactual_response_latency(
        np.zeros(160),
        x2,
        switch_step=50,
        sign_dir=-1.0,
        threshold=0.015,
        hold_steps=5,
        window_steps=50,
    )
    assert lat2 is None
