import numpy as np
import pytest

from who_leads.metrics.yielding import (
    YieldCriterion,
    is_conflict_trial,
    yield_latency,
    yield_rate,
)

X = np.array([1.0, 0, 0])
Y = np.array([0, 1.0, 0])


def _turning_forces(turn_at, steps=60):
    forces = np.tile(X, (steps, 1))
    forces[turn_at:] = Y
    return forces


def test_focal_that_turns_yields_with_latency():
    crit = YieldCriterion(cos_threshold=0.7, hold_steps=3, window_steps=30)
    latency = yield_latency(_turning_forces(25), direction=Y, onset=20, criterion=crit)
    assert latency == 5


def test_focal_that_never_turns_does_not_yield():
    crit = YieldCriterion(hold_steps=3, window_steps=30)
    forces = np.tile(X, (60, 1))
    assert yield_latency(forces, direction=Y, onset=20, criterion=crit) is None


def test_turn_after_window_does_not_count():
    crit = YieldCriterion(hold_steps=3, window_steps=10)
    assert yield_latency(_turning_forces(45), direction=Y, onset=20, criterion=crit) is None


def test_brief_alignment_shorter_than_hold_does_not_count():
    crit = YieldCriterion(hold_steps=5, window_steps=30)
    forces = np.tile(X, (60, 1))
    forces[25:27] = Y
    assert yield_latency(forces, direction=Y, onset=20, criterion=crit) is None


def test_zero_force_is_not_alignment():
    crit = YieldCriterion(hold_steps=3, window_steps=30)
    forces = np.zeros((60, 3))
    assert yield_latency(forces, direction=Y, onset=20, criterion=crit) is None


def test_conflict_trial_requires_pre_onset_disagreement():
    crit = YieldCriterion()
    assert is_conflict_trial(np.tile(X, (60, 1)), direction=Y, onset=20, criterion=crit)
    assert not is_conflict_trial(np.tile(Y, (60, 1)), direction=Y, onset=20, criterion=crit)


def test_yield_rate_counts_non_none():
    assert yield_rate([3, None, 7, None]) == pytest.approx(0.5)
    assert np.isnan(yield_rate([]))
