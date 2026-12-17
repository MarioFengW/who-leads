"""Integration: probes on the toy env separate a rigid from a compliant focal agent."""

import numpy as np
import pytest

from who_leads.envs.toy import CompliantFocal, PointMassCarry, RigidFocal
from who_leads.metrics.authority import authority_span, evaluate_probe_pair
from who_leads.metrics.yielding import YieldCriterion
from who_leads.probes.partner import make_probe_pair
from who_leads.probes.run import run_probe_trial

STEPS = 200
CRIT = YieldCriterion(cos_threshold=0.7, hold_steps=5, window_steps=100)


def _pair(focal):
    passive, assertive = make_probe_pair(onset=50, direction=(0.0, 1.0, 0.0), lead_force=6.0)
    ep_p = run_probe_trial(PointMassCarry(), focal, passive, steps=STEPS, seed=0)
    ep_a = run_probe_trial(PointMassCarry(), focal, assertive, steps=STEPS, seed=0)
    return evaluate_probe_pair(ep_p, ep_a, assertive, CRIT)


def test_span_definition():
    assert authority_span(0.9, 0.3) == pytest.approx(0.6)


def test_episode_shapes():
    passive, _ = make_probe_pair(onset=50, direction=(0.0, 1.0, 0.0))
    ep = run_probe_trial(PointMassCarry(), RigidFocal(), passive, steps=STEPS, seed=0)
    assert ep.forces.shape == (STEPS, 2, 3)
    assert ep.object_velocity.shape == (STEPS, 3)


def test_rigid_focal_does_not_yield_and_ends_in_a_force_compromise():
    result = _pair(RigidFocal())
    assert result.conflict
    assert result.yield_latency is None
    assert result.authority_passive == pytest.approx(1.0, abs=0.01)
    assert 0.4 < result.authority_assertive < 0.6  # coupled object: neither wins outright


def test_compliant_focal_yields_and_has_larger_span():
    rigid = _pair(RigidFocal())
    compliant = _pair(CompliantFocal())
    assert compliant.yield_latency is not None
    assert compliant.authority_assertive < rigid.authority_assertive
    assert compliant.span > rigid.span
    assert not np.isnan(compliant.share_passive)


def test_axes_none_keeps_full_3d_scoring():
    passive, assertive = make_probe_pair(onset=50, direction=(0.0, 1.0, 0.0), lead_force=6.0)
    ep_p = run_probe_trial(PointMassCarry(), RigidFocal(), passive, steps=STEPS, seed=0)
    ep_a = run_probe_trial(PointMassCarry(), RigidFocal(), assertive, steps=STEPS, seed=0)
    full = evaluate_probe_pair(ep_p, ep_a, assertive, CRIT)
    assert evaluate_probe_pair(ep_p, ep_a, assertive, CRIT, axes=(0, 1, 2)) == full
    # the toy's motion is planar (z = start noise only), so the floor plane scores the same
    planar = evaluate_probe_pair(ep_p, ep_a, assertive, CRIT, axes=(0, 1))
    assert planar.conflict == full.conflict
    assert planar.span == pytest.approx(full.span, abs=1e-3)


def test_direction_without_component_on_axes_raises():
    passive, assertive = make_probe_pair(onset=50, direction=(0.0, 0.0, 1.0))
    ep = run_probe_trial(PointMassCarry(), RigidFocal(), passive, steps=60, seed=0)
    with pytest.raises(ValueError):
        evaluate_probe_pair(ep, ep, assertive, CRIT, axes=(0, 1))


def test_episode_durations_default_to_dt():
    passive, _ = make_probe_pair(onset=5, direction=(0.0, 1.0, 0.0))
    ep = run_probe_trial(PointMassCarry(), RigidFocal(), passive, steps=10, seed=0)
    np.testing.assert_allclose(ep.durations(), 0.02)
