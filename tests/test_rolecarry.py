"""rolecarry (uuuu9923): route fields, fairness of the observation, partners, episodes, banks,
checkpoints, and a tiny end-to-end run of the trainer. Needs the `rolecarry` extra (torch,
scipy)."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

from who_leads.envs.tidycarry import Params, TidyCarryEnv, scene_from_seed  # noqa: E402
from who_leads.envs.tidycarry.obs import robot_view  # noqa: E402
from who_leads.rolecarry.agents import ComplianceAgent, RouteAgent  # noqa: E402
from who_leads.rolecarry.bank import RouteCache, SceneBank, build  # noqa: E402
from who_leads.rolecarry.evaluation import follow_pair_outcome, run_episode, scenario  # noqa: E402
from who_leads.rolecarry.features import FeatureBuilder, FeatureConfig  # noqa: E402
from who_leads.rolecarry.partners import PRIV_DIM, RolePartner  # noqa: E402
from who_leads.rolecarry.routes import DecisionTracker, build_routes  # noqa: E402
from who_leads.rolecarry.runner import CarryEpisode, g_dim  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def t4():
    for seed in range(1, 40):  # an eval-layout T4 scene with at least one real decision
        sc = scene_from_seed("T4", seed, layout="eval")
        rm = build_routes(sc)
        if rm.n_decisions:
            return sc, rm
    pytest.fail("no T4 scene with a decision")


def test_routes_shortest_field(t4):
    sc, rm = t4
    assert rm.solvable
    assert rm.value(sc.start_center) == pytest.approx(rm.start_cost, abs=0.3)
    assert rm.value(sc.goal) < 0.3
    assert float(rm.direction(sc.start_center) @ rm.u) > 0  # heads roughly toward the goal
    # the shortest route is a little longer than the straight line, like the spec's route check
    assert rm.start_cost >= math.dist(sc.start_center, sc.goal) - 0.3
    assert rm.clearance(sc.start_center) >= 0


@pytest.mark.parametrize("side", [-1.0, 1.0])
def test_routes_virtual_wall_forces_the_side(t4, side):
    """Walking down decision 0's field for `side` passes that obstacle on that side."""
    _, rm = t4
    tr = DecisionTracker(rm)
    p = np.asarray(rm.scene.start_center, float)
    fid = rm.field_id(0, side)
    for _ in range(4000):
        tr.update(p)
        if tr.sides[0] != 0:
            break
        p = p + 0.02 * rm.direction(p, fid)
    assert tr.sides[0] == side


def test_features_hold_no_partner_information():
    sc = scene_from_seed("T1", 5, layout="eval")
    env = TidyCarryEnv("T1")
    env.reset(scene=sc)
    for _ in range(5):
        env.step(np.random.default_rng(0).uniform(-0.2, 0.2, (2, 3)))
    raw = env.raw_state()
    fb1, fb2 = FeatureBuilder(), FeatureBuilder()
    fb1.reset(sc)
    fb2.reset(sc)
    o1 = fb1.observe(robot_view(raw, 0))
    other = dict(raw)
    other["robot_pose"] = raw["robot_pose"].copy()
    other["robot_vel"] = raw["robot_vel"].copy()
    other["wrench_sensed"] = raw["wrench_sensed"].copy()
    other["robot_pose"][1] += (1.0, -2.0, 0.7)  # change only the partner (robot 1)
    other["robot_vel"][1] += (0.3, 0.1, 0.5)
    other["wrench_sensed"][1] += 5.0
    o2 = fb2.observe(robot_view(other, 0))
    assert o1.shape == (FeatureConfig().obs_dim,)
    np.testing.assert_array_equal(o1, o2)


def test_partner_episode_shapes_and_labels(t4):
    sc, rm = t4
    ep = CarryEpisode(RolePartner(np.random.default_rng(3)))
    obs = ep.reset(sc, rm, seat=1)
    assert obs.shape == (ep.obs_dim,) and ep.g().shape == (g_dim(ep.obs_dim),)
    comply = ComplianceAgent()
    comply.reset(sc)
    for _ in range(300):
        obs, r, term, trunc, info = ep.step(comply.act(ep.view))
        assert np.isfinite(obs).all() and math.isfinite(r)
        assert ep.partner.priv(np.eye(2)).shape == (PRIV_DIM,)
        a, e = ep.role_target()
        assert 0 <= a <= 1 and 0 <= e <= 1
        assert np.all(np.abs(info["partner_world_cmd"]) <= 1 + 1e-6)
        if term or trunc:
            break
    s = ep.episode_summary(info)
    assert s["decisions_passed"] <= s["n_decisions"]


def test_route_agents_carry_together():
    """Two route followers in a scene with a post reach the goal (the scripted driver keeps the
    bar)."""
    cache = RouteCache()
    sc = scene_from_seed("T1", 1_000_100_003, layout="eval")
    out = run_episode(
        sc, cache.get(sc), 0, RouteAgent(cache=cache), partner_agent=RouteAgent(cache=cache)
    )
    assert out["outcome"] == "success", out["outcome"]


def test_eval_partner_switches(t4):
    sc, rm = t4
    out = run_episode(sc, rm, 0, ComplianceAgent(), role=scenario("passive>leader"), rng_seed=1)
    assert out["outcome"] in ("success", "detach", "collision", "timeout", "drop")
    assert "partner_yields" in out


@pytest.mark.parametrize("pool", ["axis", "binary", "quad"])
def test_partner_pools(pool, t4):
    """Pool shares; binary leaders always at full strength; axis leaders of varied strength."""
    from who_leads.rolecarry.partners import LEADER, PASSIVE, STEER

    sc, rm = t4
    fams, gains = [], []
    for k in range(300):
        p = RolePartner(np.random.default_rng(k), pool=pool)
        p.reset(rm, DecisionTracker(rm), 1)
        p.cur_j = 0
        p._set_role()
        fams.append(p.fam)
        if p.fam in (LEADER, STEER):
            gains.append(p.gain if p.tap == 0 else p.tap)
    fams = np.array(fams)
    if pool == "binary":
        assert not (fams == STEER).any() and np.allclose(gains, 1.0)
    if pool == "axis":
        assert 0.15 < (fams == STEER).mean() < 0.35 and min(gains) < 0.5
    assert 0.1 < (fams == PASSIVE).mean() < 0.45
    assert ((fams == LEADER) | (fams == STEER)).mean() > 0.3


@pytest.mark.parametrize("pool", ["passive", "leaders"])
def test_diagnostic_pools(pool, t4):
    """Diagnostic pools: always passive (no takeover), or always a leader of axis strength."""
    from who_leads.rolecarry.partners import INF, LEADER, PASSIVE, STEER

    sc, rm = t4
    for k in range(100):
        p = RolePartner(np.random.default_rng(k), pool=pool)
        p.reset(rm, DecisionTracker(rm), 1)
        p.cur_j = 0
        p._set_role()
        if pool == "passive":
            assert p.fam == PASSIVE and p.takeover_t == INF
        else:
            assert p.fam in (LEADER, STEER)


def test_follow_pair_outcome():
    assert follow_pair_outcome([-1.0], [1.0], 0, -1.0) == "follow"
    assert follow_pair_outcome([1.0], [1.0], 0, -1.0) == "ignore"
    assert follow_pair_outcome([1.0], [-1.0], 0, -1.0) == "anti"
    assert follow_pair_outcome([0.0], [1.0], 0, -1.0) == "stuck"


def test_bank_roundtrip(tmp_path):
    folder = build("T1", 2, tmp_path, seed0=10, workers=2, verbose=False)
    bank = SceneBank(folder)
    assert len(bank) == 2
    for i in range(2):
        a, b = bank.routes(i), build_routes(bank.scenes[i])
        assert a.decisions == b.decisions
        for p in (bank.scenes[i].start_center, bank.scenes[i].goal, (7.0, 5.0)):
            assert a.value(p) == pytest.approx(b.value(p), abs=0.01)
            assert a.clearance(p) == pytest.approx(b.clearance(p), abs=0.01)


def test_checkpoint_roundtrip(tmp_path):
    import torch

    from who_leads.rolecarry.policy import Actor, RoleCarryAgent, save_checkpoint

    fc = FeatureConfig()
    actor = Actor(fc.obs_dim, aux_dim=2)
    save_checkpoint(tmp_path / "a.pt", actor, fc, iteration=0)
    agent = RoleCarryAgent.load(tmp_path / "a.pt")
    sc = scene_from_seed("T1", 2, layout="eval")
    env = TidyCarryEnv("T1")
    env.reset(scene=sc)
    agent.reset(sc)
    a = agent.act(robot_view(env.raw_state(), 1))
    with torch.no_grad():
        ref = actor.mu(torch.as_tensor(agent.last_obs).unsqueeze(0))[0].numpy().clip(-1, 1)
    np.testing.assert_allclose(a, ref, atol=1e-6)
    assert agent.role().shape == (2,)


def test_trainer_runs_end_to_end(tmp_path):
    """Two PPO iterations on 1 worker x 2 envs (a smoke test of the pipeline, not a training
    run)."""
    build("T1", 2, tmp_path / "banks", seed0=20, workers=2, verbose=False)
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "rolecarry" / "train.py"),
        "--name",
        "smoke",
        "--out",
        str(tmp_path / "runs"),
        "--bank-root",
        str(tmp_path / "banks"),
        "--bank-n",
        "2",
        "--bank-seed0",
        "20",
        "--tasks",
        "T1:1",
        "--workers",
        "1",
        "--envs-per-worker",
        "2",
        "--seg",
        "8",
        "--total-steps",
        "32",
        "--minibatches",
        "2",
        "--epochs",
        "1",
        "--ckpt-every",
        "1",
        "--pool",
        "binary",
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    run = tmp_path / "runs" / "smoke"
    assert (run / "final.pt").exists() and (run / "ckpt_0001.pt").exists()
    lines = (run / "log.csv").read_text().strip().splitlines()
    assert len(lines) == 3  # header + 2 iterations
    from who_leads.rolecarry.policy import RoleCarryAgent

    agent = RoleCarryAgent.load(run / "final.pt")
    cache = RouteCache()
    sc = scene_from_seed("T1", 1_000_100_001, layout="eval")
    res = run_episode(sc, cache.get(sc), 1, agent, role=scenario("leader_eff"))
    assert res["outcome"] in ("success", "detach", "collision", "timeout", "drop")
    assert Params().decision_dt == pytest.approx(0.04)
