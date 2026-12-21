"""Unit tests for Form 2 symmetry metrics and mid-episode SwitchProbePartner."""

import numpy as np
import pytest

from who_leads.envs.toy import CompliantFocal, PointMassCarry, RigidFocal
from who_leads.metrics.authority import evaluate_switch_probe
from who_leads.metrics.symmetry import (
    SymmetryEpisode,
    chosen_side,
    summarize_symmetry,
    time_to_agree,
)
from who_leads.metrics.yielding import YieldCriterion
from who_leads.probes.partner import make_switch_probe_pair
from who_leads.probes.run import run_probe_trial


def test_chosen_side_left_right_and_unpassed():
    start, goal, obs = (0.0, 0.0), (10.0, 0.0), (5.0, 0.0)
    left_path = np.column_stack([np.linspace(0, 10, 21), np.sin(np.linspace(0, np.pi, 21))])
    right_path = np.column_stack([np.linspace(0, 10, 21), -np.sin(np.linspace(0, np.pi, 21))])
    short_path = np.column_stack([np.linspace(0, 3, 10), np.ones(10)])

    assert chosen_side(left_path, start, goal, obs) == 1
    assert chosen_side(right_path, start, goal, obs) == -1
    assert chosen_side(short_path, start, goal, obs) is None


def test_time_to_agree_detects_sustained_alignment():
    forces = np.zeros((40, 2, 3))
    # Opposing for first 15 steps
    forces[:15, 0, 0] = 2.0
    forces[:15, 1, 0] = -2.0
    # Brief 3-step agreement at steps 15..17 (below hold_steps=5)
    forces[15:18, 0, 1] = 2.0
    forces[15:18, 1, 1] = 2.0
    # Opposing again 18..21
    forces[18:22, 0, 0] = 2.0
    forces[18:22, 1, 0] = -2.0
    # Sustained agreement from step 22 onward
    forces[22:, 0, 1] = 2.0
    forces[22:, 1, 1] = 2.0

    t = time_to_agree(forces, dt=0.04, cos_threshold=0.7, hold_steps=5, min_force=0.5)
    assert t == pytest.approx(22 * 0.04)


def test_summarize_symmetry_bias():
    eps = [
        SymmetryEpisode(i, True, "success", 1, True, 2.0) for i in range(8)
    ] + [
        SymmetryEpisode(10 + i, True, "success", -1, True, 4.0) for i in range(2)
    ]
    s = summarize_symmetry(eps, n_boot=1000, seed=0)
    assert s.n == 10
    assert s.n_passed == 10
    assert s.left_share == pytest.approx(0.8)
    assert s.side_bias == pytest.approx(0.6)
    assert s.median_time_to_agree_s == pytest.approx(2.0)


def test_switch_probe_separates_compliant_and_rigid():
    steady, switching = make_switch_probe_pair(
        onset=30,
        switch_step=120,
        direction_first=(0.0, 1.0, 0.0),
        direction_second=(0.0, -1.0, 0.0),
        lead_force=6.0,
    )
    crit = YieldCriterion(cos_threshold=0.7, hold_steps=5, window_steps=180)

    ep_rigid = run_probe_trial(PointMassCarry(), RigidFocal(), switching, steps=340, seed=0)
    res_r = evaluate_switch_probe(ep_rigid, switching, crit)
    assert res_r.yield_latency_first is None
    assert res_r.yield_latency_second is None

    ep_comp = run_probe_trial(PointMassCarry(), CompliantFocal(), switching, steps=340, seed=0)
    res_c = evaluate_switch_probe(ep_comp, switching, crit)
    assert res_c.yield_latency_first is not None
    assert res_c.yield_latency_second is not None

    # Steady and switching probes must be identical before switch_step
    ep_steady = run_probe_trial(PointMassCarry(), CompliantFocal(), steady, steps=340, seed=0)
    np.testing.assert_allclose(ep_steady.forces[:120], ep_comp.forces[:120])
