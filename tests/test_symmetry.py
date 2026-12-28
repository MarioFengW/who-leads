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


def test_rolecarry_mirror_view_matches_mirrored_env():
    from who_leads.envs.tidycarry.env import TidyCarryEnv
    from who_leads.envs.tidycarry.mirror import mirror_action, mirror_scene
    from who_leads.envs.tidycarry.obs import robot_view
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.scene import scene_from_seed
    from who_leads.probes.rolecarry_adapter import (
        RoleCarryFeatureBuilder,
        RoleCarryFeatureConfig,
        mirror_robot_view,
    )

    params = Params(wrist_noise_force=0.0, wrist_noise_moment=0.0)
    sc = scene_from_seed("T1", 7)
    sc_m = mirror_scene(sc)
    env = TidyCarryEnv("T1", params)
    env_m = TidyCarryEnv("T1", params)
    env.reset(scene=sc)
    env_m.reset(scene=sc_m)

    cfg = RoleCarryFeatureConfig(history=4, stride=2, rays=16)
    fb_direct = RoleCarryFeatureBuilder(params, cfg)
    fb_mirrored = RoleCarryFeatureBuilder(params, cfg)
    fb_direct.reset(sc_m)
    fb_mirrored.reset(sc_m)

    acts = np.array([[0.5, 0.3, -0.2], [0.4, -0.25, 0.15]], dtype=float)
    acts_m = np.stack([mirror_action(acts[0]), mirror_action(acts[1])], axis=0)
    h = float(sc.arena[1])

    for _ in range(10):
        v_from_m = robot_view(env_m.raw_state(), 0)
        v_reflected = mirror_robot_view(robot_view(env.raw_state(), 0), h)
        obs_direct = fb_direct.observe(v_from_m)
        obs_reflected = fb_mirrored.observe(v_reflected)
        np.testing.assert_allclose(obs_reflected, obs_direct, atol=1e-4)
        env.step(acts)
        env_m.step(acts_m)


def test_rolecarry_adapter_synthetic_checkpoint_on_probe(tmp_path):
    torch = pytest.importorskip("torch")
    from who_leads.envs.tidycarry.probe import ProbeTidyCarry
    from who_leads.probes.partner import make_probe_pair
    from who_leads.probes.rolecarry_adapter import (
        ROLECARRY_FORMAT,
        RoleCarryActor,
        RoleCarryFeatureConfig,
        RoleCarryFocalPolicy,
    )

    fc = RoleCarryFeatureConfig(history=10, stride=3, rays=16)
    actor = RoleCarryActor(obs_dim=fc.obs_dim, act_dim=3, hidden=32, aux_dim=1)
    ckpt = tmp_path / "dummy.pt"
    torch.save(
        {
            "format": ROLECARRY_FORMAT,
            "actor": {
                "state_dict": actor.state_dict(),
                "obs_dim": actor.obs_dim,
                "act_dim": actor.act_dim,
                "hidden": actor.hidden,
                "aux_dim": actor.aux_dim,
            },
            "features": fc.to_dict(),
            "action_repeat": 3,
        },
        ckpt,
    )

    probe_env = ProbeTidyCarry(task="T1")
    focal = RoleCarryFocalPolicy(ckpt, [probe_env.env], device="cpu")
    passive, _ = make_probe_pair(onset=5, direction=(0.0, 1.0, 0.0), lead_force=1.0)
    ep = run_probe_trial(probe_env, focal, passive, steps=15, seed=0)
    assert ep.forces.shape[0] > 0
    assert len(focal.role_trace) >= 1
    assert all(0.0 <= r <= 1.0 for r in focal.role_trace)
