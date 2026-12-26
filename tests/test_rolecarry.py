"""rolecarry (uuuu9923): route fields, fairness of the observation, partners, episodes, banks,
checkpoints, and a tiny end-to-end run of the trainer. Needs the `rolecarry` extra (torch,
scipy)."""

from __future__ import annotations

import math
import subprocess
import sys
from collections import deque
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


@pytest.mark.parametrize("ctl", ["v7", "geo"])
def test_leader_ctl(ctl, t4):
    """leader_ctl: "v7" leaders wish one of 8 key directions; "geo" leaders wish the route
    direction itself (continuous). Both lead along the same intent field."""
    from who_leads.rolecarry.partners import GOAL_SLOW, KEY_DIRS, LEAD

    sc, rm = t4
    params = Params()
    seen = 0
    for k in range(6):
        partner = RolePartner(
            np.random.default_rng(k),
            params,
            pool="leaders",
            p_mind=0.0,
            style={"noise_rate": 0.0, "delay": (0.0, 0.0)},
            leader_ctl=ctl,
        )
        wishes = []
        orig = partner._styled

        def grab(u, turn, pressing, bar_xy, _orig=orig, _p=partner, _w=wishes):
            if _p.mode == LEAD and pressing and not _p.drifting and _p.tap == 0:
                d = _p.routes.direction(bar_xy, _p.shaping_fid)
                far = math.dist(bar_xy, _p.routes.scene.goal) > GOAL_SLOW
                _w.append((np.asarray(u, float).copy(), np.asarray(d, float), far))
            return _orig(u, turn, pressing, bar_xy)

        partner._styled = grab
        ep = CarryEpisode(partner, params)
        ep.reset(sc, rm, 0)
        learner = ComplianceAgent(params)
        learner.reset(sc)
        for _ in range(150):
            _, _, term, trunc, _ = ep.step(learner.act(ep.view))
            if term or trunc:
                break
        for u, d, far in wishes:
            n = float(np.hypot(*u))
            if n < 1e-6 or not far or float(np.hypot(*d)) < 1e-6:
                continue
            un = u / n
            if ctl == "v7":
                assert np.max(KEY_DIRS @ un) > 1 - 1e-6
            else:
                assert float(un @ (d / np.hypot(*d))) > 1 - 1e-6
            seen += 1
    assert seen > 50
    with pytest.raises(ValueError):
        RolePartner(np.random.default_rng(0), leader_ctl="keys")


def test_val2_offset_fades_near_obstacles(t4):
    """Tier val2: the +-35 degree wish offset of val in the open, none at the edge of the free
    cells; tier val keeps the full offset everywhere."""
    from who_leads.rolecarry.partners import EvalRolePartner, slow_near_obstacles

    sc, rm = t4
    open_pt = edge_pt = None
    for x in np.linspace(0.5, 13.5, 120):
        for y in np.linspace(0.5, 9.5, 80):
            p = np.array((x, y))
            if not np.isfinite(rm.value(p, 0)):
                continue
            s = slow_near_obstacles(rm, p)
            if s >= 1.0 and open_pt is None:
                open_pt = p
            if s <= 0.4 + 1e-9 and edge_pt is None:
                edge_pt = p
    assert open_pt is not None and edge_pt is not None
    u = np.array((1.0, 0.0))
    for tier in ("val", "val2"):
        ep = EvalRolePartner(np.random.default_rng(3), tier=tier)
        ep.reset(rm, DecisionTracker(rm), 1)
        ep.setup(0, 0)
        ep.cont_dir = False
        for pt, full in ((open_pt, True), (edge_pt, tier == "val")):
            out, _, _ = ep._styled(u.copy(), 0.0, True, pt)
            ang = abs(math.degrees(math.atan2(out[1], out[0])))
            assert ang == pytest.approx(35.0 if full else 0.0, abs=1e-6)


def test_assist_agent_adds_effort(t4):
    """AssistAgent goes with a still bar and pushes along a moving one."""
    from who_leads.rolecarry.agents import AssistAgent

    sc, rm = t4
    env = TidyCarryEnv(sc.task, Params())
    env.reset(scene=sc)
    view = robot_view(env.raw_state(), 0)
    ag = AssistAgent(c=0.3)
    ag.reset(sc)
    a0 = ag.act(view)
    assert np.allclose(a0[:2], 0.0, atol=0.05)
    assert not hasattr(ag, "routes")  # no route map: only what the learner can know
    assert 0.0 <= ag.clearance(view) <= ag.features.config.ray_max
    for _ in range(40):  # the bar keeps moving along +x (world); the view itself is static
        ag.vel_ema = np.array((0.3, 0.0))
        a = ag.act(view)
    x = np.asarray(view.bar_mat[:2, 0], float)
    x /= np.hypot(*x)
    y = np.array((-x[1], x[0]))
    world = a[0] * x + a[1] * y
    assert world[0] > 0.2 and abs(world[1]) < 0.1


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
    x = torch.as_tensor(agent.last_obs).unsqueeze(0)
    np.testing.assert_allclose(a, actor.expected_action(x)[0].numpy(), atol=1e-6)
    assert agent.role().shape == (2,)
    raw = RoleCarryAgent.load(tmp_path / "a.pt", raw_mean=True)  # the old clip(mu)
    raw.reset(sc)
    a = raw.act(robot_view(env.raw_state(), 1))
    with torch.no_grad():
        np.testing.assert_allclose(a, actor.mu(x)[0].numpy().clip(-1, 1), atol=1e-6)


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


def test_advanced_start(t4):
    """The reverse-curriculum start lies further down field 0, in a pose that touches nothing, and
    an env episode starts there."""
    from who_leads.envs.tidycarry.scene import pair_hits
    from who_leads.rolecarry.curriculum import advanced_start

    sc, rm = t4
    total = rm.value(sc.start_center, 0)
    assert advanced_start(sc, rm, 0.0) == (sc, 0.0)
    for skip in (0.3, 0.8):
        s2, done = advanced_start(sc, rm, skip)
        assert 0.0 < done <= skip + 0.05
        assert rm.value(s2.start_center, 0) < total
        assert rm.value(s2.start_center, 0) >= 1.5 - 0.1
        assert not pair_hits(s2, s2.start_center, s2.start_yaw, s2.walls + s2.obstacles)
        assert (s2.goal, s2.obstacles) == (sc.goal, sc.obstacles)
        ep = CarryEpisode(RolePartner(np.random.default_rng(0), pool="passive"))
        ep.reset(s2, rm, 0)
        _, _, term, _, info = ep.step(np.zeros(3))
        assert not term, info["outcome"]


def test_start_curriculum_schedule():
    from who_leads.rolecarry.curriculum import StartCurriculum

    c = StartCurriculum(skip0=0.5, p_normal=0.0, step=0.25, up=0.5, window=4)
    rng = np.random.default_rng(0)
    assert c.draw(rng) == 0.5
    for ok in (True, True, False, False):  # 0.5 >= up: one step down
        c.record(0.5, ok)
    assert c.level == pytest.approx(0.25)
    for _ in range(4):
        c.record(0.0, False)  # normal starts do not count
    for _ in range(4):
        c.record(0.25, False)  # failures never raise the level
    assert c.level == pytest.approx(0.25)
    for _ in range(4):
        c.record(0.25, True)
    assert c.level == 0.0 and c.draw(rng) == 0.0
    c2 = StartCurriculum(skip0=0.5, p_normal=0.0, step=0.25, up=0.5, window=4)
    c.level, c.recent = 0.3, deque([True, False], maxlen=4)
    c2.load_state(c.state())
    assert c2.level == 0.3 and list(c2.recent) == [True, False] and c2.recent.maxlen == 4


def test_start_curriculum_uniform():
    from who_leads.rolecarry.curriculum import StartCurriculum

    c = StartCurriculum(p_normal=0.5, uniform=[0.1, 0.6])
    rng = np.random.default_rng(1)
    d = np.array([c.draw(rng) for _ in range(4000)])
    assert abs(np.mean(d == 0.0) - 0.5) < 0.03
    assert d[d > 0].min() >= 0.1 and d[d > 0].max() <= 0.6
    assert abs(d[d > 0].mean() - 0.35) < 0.02
    for _ in range(100):
        c.record(0.3, True)  # a fixed distribution: no level change
    assert c.level == 0.6 and c.uniform == (0.1, 0.6)
    with pytest.raises(ValueError):
        StartCurriculum(uniform=(0.5, 1.0))


def test_agent_action_repeat(tmp_path):
    """A checkpoint trained with action repeat k holds each action for k decisions in evaluation,
    while it still builds its observation every decision."""
    from who_leads.rolecarry.policy import Actor, RoleCarryAgent, save_checkpoint

    fc = FeatureConfig()
    save_checkpoint(tmp_path / "a.pt", Actor(fc.obs_dim, aux_dim=1), fc, action_repeat=3)
    agent = RoleCarryAgent.load(tmp_path / "a.pt", deterministic=False)
    assert agent.action_repeat == 3
    sc = scene_from_seed("T1", 2, layout="eval")
    env = TidyCarryEnv("T1")
    env.reset(scene=sc)
    agent.reset(sc)
    acts = []
    for _ in range(7):
        acts.append(agent.act(robot_view(env.raw_state(), 1)).copy())
        env.step(np.stack([np.zeros(3), acts[-1]]))
    assert all(np.array_equal(acts[0], a) for a in acts[1:3])
    assert all(np.array_equal(acts[3], a) for a in acts[4:6])
    assert not np.array_equal(acts[0], acts[3])


def test_trainer_action_repeat_and_curriculum(tmp_path):
    """Smoke test: action repeat 3, the reverse start curriculum, the critic's goal terms and the
    hold shaping through train.py."""
    build("T1", 2, tmp_path / "banks", seed0=20, workers=2, verbose=False)
    cmd = [
        sys.executable,
        str(REPO / "scripts" / "rolecarry" / "train.py"),
        *("--name smoke --bank-n 2 --bank-seed0 20 --tasks T1:1 --workers 1").split(),
        *("--envs-per-worker 2 --seg 8 --total-steps 96 --minibatches 2 --epochs 1").split(),
        *("--pool passive --action-repeat 3 --critic-goal --r-hold-potential 1").split(),
        "--out",
        str(tmp_path / "runs"),
        "--bank-root",
        str(tmp_path / "banks"),
        "--start-curriculum",
        '{"skip0": 0.8, "p_normal": 0.0}',
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    run = tmp_path / "runs" / "smoke"
    import csv

    rows = list(csv.DictReader(open(run / "log.csv")))
    assert len(rows) == 2 and int(rows[-1]["env_steps"]) == 96  # 2 x 8 x 2 actions x 3
    import torch

    ck = torch.load(run / "final.pt", weights_only=False)
    assert ck["action_repeat"] == 3 and ck["reward"]["hold_potential"] == 1.0
    assert ck["critic"]["v.0.weight"].shape[1] == g_dim(FeatureConfig().obs_dim, True)
    assert len(ck["curriculum"]) == 1 and ck["curriculum"][0]["level"] == 0.8
    # a resume restores the worker levels saved in the checkpoint
    ck["curriculum"][0]["level"] = 0.5
    torch.save(ck, run / "edited.pt")
    cmd[cmd.index("96")] = "144"
    out = subprocess.run(
        [*cmd, "--resume", str(run / "edited.pt")], capture_output=True, text=True, timeout=600
    )
    assert out.returncode == 0, out.stderr[-2000:]
    rows = list(csv.DictReader(open(run / "log.csv")))
    assert int(rows[-1]["env_steps"]) == 144
    assert torch.load(run / "final.pt", weights_only=False)["curriculum"][0]["level"] == 0.5
    # --init starts a new run from that checkpoint; --std-anneal caps the std down to TO
    cmd[cmd.index("smoke")] = "smoke_init"
    cmd[cmd.index("144")] = "96"
    cmd[cmd.index("--start-curriculum") + 1] = '{"p_normal": 0.5, "uniform": [0.05, 0.8]}'
    out = subprocess.run(
        [
            *cmd,
            *("--init", str(run / "final.pt"), "--std-anneal", "0.5,0.2"),
            *("--feat-rays", "8", "--r-proximity-per-s", "0.5"),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    ck2 = torch.load(tmp_path / "runs" / "smoke_init" / "final.pt", weights_only=False)
    assert ck2["env_steps"] == 96 and ck2["iteration"] == 2
    # the 8 ray inputs were inserted after the old observation in both first layers
    assert ck2["actor"]["obs_dim"] == ck["actor"]["obs_dim"] + 8
    assert ck2["critic"]["v.0.weight"].shape[1] == ck["critic"]["v.0.weight"].shape[1] + 8
    assert ck2["actor"]["state_dict"]["log_std"].exp().max().item() <= 0.2 + 1e-5
    rows = list(csv.DictReader(open(tmp_path / "runs" / "smoke_init" / "log.csv")))
    assert {"collision_full", "detach_full", "timeout_full"} <= set(rows[0])


def test_expected_action():
    """Deterministic acting = E[clip(a)] under the policy's Gaussian, not clip(mu)."""
    import torch

    from who_leads.rolecarry.policy import Actor

    actor = Actor(4)
    with torch.no_grad():
        actor.mu[-1].weight.zero_()
        actor.mu[-1].bias.copy_(torch.tensor([-0.9, 0.0, 2.0]))
        actor.log_std.copy_(torch.log(torch.tensor([0.5, 0.5, 0.5])))
    obs = torch.zeros(1, 4)
    e = actor.expected_action(obs)[0]
    torch.manual_seed(0)
    mc = actor.dist(obs.expand(200000, 4)).sample().clamp(-1, 1).mean(0)
    assert torch.allclose(e, mc, atol=0.01)
    assert -0.9 < e[0].item() < -0.6 and abs(e[1].item()) < 1e-6 and 0.9 < e[2].item() < 1.0
    with torch.no_grad():
        actor.log_std.fill_(np.log(1e-3))
    assert torch.allclose(actor.expected_action(obs)[0], torch.tensor([-0.9, 0.0, 1.0]), atol=1e-4)


def test_slot_rays_match_ray_marching():
    """The range sensor recoded from the obstacle slots equals marching along each ray through the
    true scene (when the first hit is within the slots' 4 m range)."""
    from who_leads.envs.tidycarry.obs import ObsSpace, RobotView, observe_views
    from who_leads.envs.tidycarry.scene import sample_scene
    from who_leads.rolecarry.features import slot_rays

    p = Params()
    rng = np.random.default_rng(0)
    n, errs = 16, []
    for trial in range(6):
        sc = sample_scene(("T4", "T8")[trial % 2], rng, p)
        sp = ObsSpace.from_scene(sc)
        for _ in range(3):
            xy, yaw = rng.uniform((1, 1), (13, 9)), rng.uniform(-np.pi, np.pi)
            v = RobotView(
                pose=np.array((*xy, yaw)),
                vel=np.zeros(3),
                wrench=np.zeros(6),
                bar_pos=np.array((*xy, 0.6)),
                bar_mat=np.eye(3),
                bar_lin_vel=np.zeros(3),
                bar_ang_vel=np.zeros(3),
                goal=np.asarray(sc.goal),
            )
            base = observe_views([v], sp, p)[0]
            rays = slot_rays(base, n, 2.0, p) * 2.0
            s = np.linspace(0, 4.5, 4501)
            for j in range(n):
                th = 2 * np.pi * j / n
                inside = sp.distances(xy[0] + 1j * xy[1] + s * np.exp(1j * (th + yaw))).min(1) <= 0
                if inside.any() and s[np.argmax(inside)] > 3.9:
                    continue
                u = np.array((np.cos(th), np.sin(th)))
                with np.errstate(divide="ignore"):
                    edge = min(p.base_length / 2 / abs(u[0]), p.base_width / 2 / abs(u[1]))
                ref = 2.0 if not inside.any() else float(np.clip(s[np.argmax(inside)] - edge, 0, 2))
                errs.append(abs(ref - rays[j]))
    assert len(errs) > 100 and max(errs) < 2e-3


def test_proximity_cost(t4):
    """The proximity cost is 0 in the open and charges up to proximity_per_s dt per decision."""
    from who_leads.rolecarry.runner import RewardConfig, pair_clearance

    sc, rm = t4
    rows = {}
    for w in (0.0, 2.0):
        ep = CarryEpisode(
            RolePartner(np.random.default_rng(3), pool="passive"),
            reward=RewardConfig(proximity_per_s=w, proximity_margin=5.0),
        )
        ep.reset(sc, rm, seat=0)
        rows[w] = [ep.step(np.zeros(3))[1] for _ in range(3)]
        clr = pair_clearance(ep.env.raw_state(), ep.space, ep.params) if w else None
    diff = np.array(rows[2.0]) - np.array(rows[0.0])
    assert 0 < clr < 5.0
    assert diff[-1] == pytest.approx(-2.0 * 0.04 * (1 - clr / 5.0), rel=0.05)


def test_critic_goal_terms(t4):
    sc, rm = t4
    ep = CarryEpisode(RolePartner(np.random.default_rng(3), pool="passive"), critic_goal=True)
    ep.reset(sc, rm, seat=0)
    g = ep.g()
    assert g.shape == (g_dim(ep.obs_dim, True),)
    assert g_dim(ep.obs_dim, True) == g_dim(ep.obs_dim) + 4
    dist = math.dist(sc.start_center, sc.goal)
    assert g[-2] == pytest.approx(min(dist, 1.0), abs=0.05) and g[-1] == 0.0


def test_hold_potential_telescopes(t4):
    """Bar placed on the goal, both robots still: the hold fills up to success; the hold shaping
    pays 1/50 per held decision and takes it all back on the terminal decision."""
    import dataclasses

    sc, rm = t4
    on_goal = dataclasses.replace(sc, start_center=tuple(sc.goal))
    rows = {}
    for w in (0.0, 1.0):
        from who_leads.rolecarry.runner import RewardConfig

        ep = CarryEpisode(
            RolePartner(np.random.default_rng(3), pool="passive"),
            reward=RewardConfig(hold_potential=w),
            critic_goal=True,
        )
        ep.reset(on_goal, rm, seat=0)
        rs, gs = [], []
        while True:
            _, r, term, trunc, info = ep.step(np.zeros(3))
            rs.append(r)
            gs.append(ep.g()[-1])
            if term or trunc:
                break
        assert info["outcome"] == "success"
        rows[w] = (np.array(rs), gs)
    diff = rows[1.0][0] - rows[0.0][0]
    assert diff.sum() == pytest.approx(0.0, abs=1e-6)
    assert diff.max() == pytest.approx(0.04 / 2.0, abs=1e-6)
    assert diff[-1] < -0.9
    assert max(rows[1.0][1]) > 0.9


def _rollout(t4, cfg, pool, n=120, drive=False, scene=None):
    from who_leads.rolecarry.runner import own_frame

    sc, rm = t4
    ep = CarryEpisode(RolePartner(np.random.default_rng(3), pool=pool), reward=cfg)
    ep.reset(scene or sc, rm, seat=0)
    out = []
    for _ in range(n):
        a = np.zeros(3)
        if drive:  # command the bar along the progress field's direction at full speed
            bar = np.asarray(ep.env.raw_state()["bar_pos"][:2], float)
            g = rm.direction(bar, ep.partner.shaping_fid)
            a[:2] = own_frame(ep.view) @ g
        _, r, term, trunc, info = ep.step(a)
        out.append((r, info["partner_leading"]))
        if term or trunc:
            break
    return out, ep


def test_role_idle_reward(t4):
    """Role idle (PLAN Dec 21 00:20): free for 1 s without a leading partner, then up to
    role_idle_per_s dt relu(0.75 s - a . g); 0 while the learner drives along the field, 0 while the
    partner leads, 0 near the goal; off by default."""
    from who_leads.rolecarry.runner import RewardConfig

    on = RewardConfig(role_idle_per_s=1.0)
    off, _ = _rollout(t4, RewardConfig(), "passive")
    idle, ep = _rollout(t4, on, "passive")
    diff = np.array([a[0] for a in idle]) - np.array([b[0] for b in off])
    assert not any(lead for _, lead in idle)
    assert np.allclose(diff[:24], 0.0)  # first second free
    from who_leads.rolecarry.partners import slow_near_obstacles

    bar = np.asarray(ep.env.raw_state()["bar_pos"][:2], float)
    want = -1.0 * 0.04 * 0.75 * slow_near_obstacles(ep.routes, bar)
    assert diff[-1] == pytest.approx(want, rel=1e-3)  # full ramp after 3 s, learner still
    assert (diff[80:] < 0).all()
    assert (
        ep.episode_summary(
            {
                "outcome": "timeout",
                "time": 1.0,
                "touch_count": 0,
                "collision_count": 0,
                "contact_time": 0.0,
            }
        )["role_idle"]
        > 0
    )
    drv_off, _ = _rollout(t4, RewardConfig(), "passive", drive=True)
    drv_on, _ = _rollout(t4, on, "passive", drive=True)
    m = min(len(drv_off), len(drv_on))
    assert np.allclose([a[0] for a in drv_on[:m]], [b[0] for b in drv_off[:m]])
    lead_off, _ = _rollout(t4, RewardConfig(), "leaders")
    lead_on, _ = _rollout(t4, on, "leaders")
    for (r1, l1), (r0, _) in zip(lead_on, lead_off, strict=True):
        if l1:
            assert r1 == pytest.approx(r0)
    import dataclasses

    sc, _ = t4
    near = dataclasses.replace(sc, start_center=tuple(sc.goal))
    g_off, _ = _rollout(t4, RewardConfig(), "passive", n=40, scene=near)
    g_on, _ = _rollout(t4, on, "passive", n=40, scene=near)
    assert np.allclose([a[0] for a in g_on], [b[0] for b in g_off])


def test_role_idle_final(t4):
    """role_idle_final = 1 (PLAN Dec 21 04:40): within GOAL_SLOW of the goal the target is the
    scripted leader's final stretch (straight at the goal, 0.75 d / GOAL_SLOW); off within
    GOAL_HOLD; the default (0) keeps the 1 m cut-off."""
    import dataclasses

    from who_leads.rolecarry.partners import GOAL_SLOW
    from who_leads.rolecarry.runner import RewardConfig

    sc, _ = t4
    near = dataclasses.replace(sc, start_center=(sc.goal[0] - 0.6, sc.goal[1]))
    off, _ = _rollout(t4, RewardConfig(), "passive", n=100, scene=near)
    cut, _ = _rollout(t4, RewardConfig(role_idle_per_s=1.0), "passive", n=100, scene=near)
    fin, ep = _rollout(
        t4, RewardConfig(role_idle_per_s=1.0, role_idle_final=1.0), "passive", n=100, scene=near
    )
    assert np.allclose([a[0] for a in cut], [b[0] for b in off])  # default: off inside 1 m
    diff = np.array([a[0] for a in fin]) - np.array([b[0] for b in off])
    assert np.allclose(diff[:24], 0.0)  # first second free
    d = float(np.hypot(*(np.asarray(ep.env.raw_state()["bar_pos"][:2]) - np.asarray(sc.goal))))
    assert 0.3 < d < GOAL_SLOW
    assert diff[-1] == pytest.approx(-0.04 * 0.75 * d / GOAL_SLOW, rel=1e-2)
    at = dataclasses.replace(sc, start_center=tuple(sc.goal))
    a_off, _ = _rollout(t4, RewardConfig(), "passive", n=40, scene=at)
    a_fin, _ = _rollout(
        t4, RewardConfig(role_idle_per_s=1.0, role_idle_final=1.0), "passive", n=40, scene=at
    )
    assert np.allclose([a[0] for a in a_fin], [b[0] for b in a_off])  # off within GOAL_HOLD


def test_p_takeover(t4):
    """--p-takeover 0: passive partners never take over; the role draws are unchanged."""
    from who_leads.rolecarry.partners import INF, PASSIVE

    sc, rm = t4
    finite = {0.5: 0, 0.0: 0}
    fams = {0.5: [], 0.0: []}
    for pt in (0.5, 0.0):
        for k in range(200):
            p = RolePartner(np.random.default_rng(k), pool="axis", p_takeover=pt)
            p.reset(rm, DecisionTracker(rm), 1)
            p.cur_j = 0
            p._set_role()
            fams[pt].append(p.fam)
            finite[pt] += p.fam == PASSIVE and p.takeover_t < INF
    assert fams[0.5] == fams[0.0]
    assert finite[0.0] == 0 and finite[0.5] > 10


def test_phase3_partner_flags_and_final_scale(t4):
    """Phase-3 flags (PLAN Dec 21 17:31): defaults match legacy bit-for-bit; p_orient turns in open
    space; smooth_switch applies vinit+delayc and post-drag passive; p_drag_takeover draws
    continuous off-forward drag; role_idle_final scales the final-stretch penalty linearly."""
    import dataclasses

    from who_leads.rolecarry.partners import DRAG, LEADER, PASSIVE, _unit
    from who_leads.rolecarry.runner import RewardConfig

    sc, rm = t4
    # 1. Legacy defaults: bit-for-bit identical trajectories
    ep_a = CarryEpisode(RolePartner(np.random.default_rng(11), pool="axis", leader_ctl="geo"))
    ep_b = CarryEpisode(
        RolePartner(
            np.random.default_rng(11),
            pool="axis",
            leader_ctl="geo",
            p_orient=0.0,
            smooth_switch=False,
            p_drag_takeover=0.0,
        )
    )
    o_a, o_b = ep_a.reset(sc, rm, seat=0), ep_b.reset(sc, rm, seat=0)
    assert np.array_equal(o_a, o_b)
    for _ in range(30):
        ra = ep_a.step(np.zeros(3))
        rb = ep_b.step(np.zeros(3))
        assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]

    # 2. p_orient = 1.0 produces non-zero turn in open space (and 0 at walls)
    from who_leads.envs.tidycarry.scene import sample_scene
    from who_leads.rolecarry.routes import build_routes

    sc_open = sample_scene("T1", np.random.default_rng(1), Params())
    rm_open = build_routes(sc_open, Params())
    sc_mid = dataclasses.replace(sc_open, start_center=(7.0, 5.0))
    turns = []
    for seat in (0, 1):
        p_or = RolePartner(
            np.random.default_rng(7),
            pool="leaders",
            leader_ctl="geo",
            p_orient=1.0,
            style=dict(delay=(0.0, 0.0), noise_rate=0.0),
        )
        ep_or = CarryEpisode(p_or)
        ep_or.reset(sc_mid, rm_open, seat=seat)
        for _ in range(20):
            ep_or.step(np.zeros(3))
            turns.append(abs(float(p_or.last_cmd[2])))
    assert max(turns) > 0.05

    # 3. smooth_switch: bumpless vinit on switch + silent post-drag returns c = 0.90
    p_sw = RolePartner(
        np.random.default_rng(5), pool="axis", leader_ctl="geo", smooth_switch=True
    )
    p_sw.reset(rm, DecisionTracker(rm), 1)
    p_sw.cur_j = 0
    p_sw.t = 5.0
    p_sw._bar_frac = np.array([0.4, -0.2])
    p_sw._bar_turn = 0.15
    p_sw._set_role(LEADER)
    assert np.allclose(p_sw.driver.v, [0.4, -0.2]) and p_sw.driver.turn == pytest.approx(0.15)
    p_sw.silent = True
    p_sw.delay = 0
    p_sw._cbuf.clear()
    assert p_sw.follow_share() == pytest.approx(0.90)

    # 4. p_drag_takeover = 1.0 on mid-episode PASSIVE -> LEADER draws off-forward drag (>= 45 deg)
    p_dr = RolePartner(
        np.random.default_rng(9),
        pool="axis",
        leader_ctl="geo",
        smooth_switch=True,
        p_drag_takeover=1.0,
    )
    p_dr.reset(rm, DecisionTracker(rm), 1)
    p_dr.cur_j = 0
    p_dr._set_role(PASSIVE)
    p_dr.t = 8.0
    p_dr._set_role(LEADER)
    assert p_dr.route == DRAG and 4.0 <= p_dr.drift_len <= 12.0
    fwd = _unit(np.asarray(rm.direction(p_dr._last_bar_xy, 0), float))
    cos_a = float(np.dot(_unit(p_dr.drift_dir), fwd))
    assert cos_a <= math.cos(math.pi / 4.0) + 1e-6

    # 5. role_idle_final = 0.35 scales final-stretch penalty by 0.35 relative to 1.0
    near = dataclasses.replace(sc, start_center=(sc.goal[0] - 0.6, sc.goal[1]))
    off, _ = _rollout(t4, RewardConfig(), "passive", n=100, scene=near)
    fin1, _ = _rollout(
        t4, RewardConfig(role_idle_per_s=1.0, role_idle_final=1.0), "passive", n=100, scene=near
    )
    fin35, _ = _rollout(
        t4, RewardConfig(role_idle_per_s=1.0, role_idle_final=0.35), "passive", n=100, scene=near
    )
    d1 = fin1[-1][0] - off[-1][0]
    d35 = fin35[-1][0] - off[-1][0]
    assert d1 < 0 and d35 == pytest.approx(0.35 * d1, rel=1e-4)


def test_strain_margin_reward(t4):
    """High-force wrist margin (PLAN Dec 21 23:05): 0 below start * detach_force, quadratic above,
    off by default (bit-for-bit identical when strain_margin_per_s = 0)."""
    from who_leads.rolecarry.runner import RewardConfig

    sc, rm = t4
    # At rest (both still), |F_3d| ~ 9.4 N < 0.65 * 22 = 14.3 N -> zero penalty
    ep0 = CarryEpisode(RolePartner(np.random.default_rng(4), pool="passive"), reward=RewardConfig())
    ep1 = CarryEpisode(
        RolePartner(np.random.default_rng(4), pool="passive"),
        reward=RewardConfig(strain_margin_per_s=1.0, strain_margin_start=0.65),
    )
    ep0.reset(sc, rm, seat=0)
    ep1.reset(sc, rm, seat=0)
    for _ in range(10):
        _, r0, _, _, _ = ep0.step(np.zeros(3))
        _, r1, _, _, _ = ep1.step(np.zeros(3))
        assert r1 == pytest.approx(r0, abs=1e-9)

    # With aggressive pull against passive partner, |F_3d| crosses 0.65 * 22 N -> negative diff
    ep_a = CarryEpisode(
        RolePartner(np.random.default_rng(4), pool="passive"), reward=RewardConfig()
    )
    ep_b = CarryEpisode(
        RolePartner(np.random.default_rng(4), pool="passive"),
        reward=RewardConfig(strain_margin_per_s=1.0, strain_margin_start=0.65),
    )
    ep_a.reset(sc, rm, seat=0)
    ep_b.reset(sc, rm, seat=0)
    diffs = []
    for _ in range(40):
        _, ra, ta, _, info_a = ep_a.step(np.array([-1.0, 0.0, 0.0]))
        _, rb, tb, _, info_b = ep_b.step(np.array([-1.0, 0.0, 0.0]))
        f3 = float(info_b["peak_wrench_norm"][0, 0])
        u = max(0.0, (f3 / ep_b.params.detach_force - 0.65) / 0.35)
        assert (rb - ra) == pytest.approx(-1.0 * 0.04 * u * u, abs=1e-7)
        diffs.append(rb - ra)
        if ta or tb:
            break
    assert min(diffs) < -1e-4


def test_drag_pay_reward(t4):
    """P5F (PLAN Dec 22): while the partner drags, progress is paid along its direction; everything
    else, and the default, is unchanged."""
    from who_leads.rolecarry import partners as P
    from who_leads.rolecarry.runner import RewardConfig

    sc, rm = t4

    def run(pay, drag):
        par = RolePartner(
            np.random.default_rng(4), pool="leaders", leader_ctl="geo", smooth_switch=True
        )
        ep = CarryEpisode(par, reward=RewardConfig(drag_pay=pay))
        ep.reset(sc, rm, seat=0)
        par.single = True
        par._new_decision(ep.tracker.current)
        par._set_role(P.LEADER)
        back = -np.asarray(rm.direction(np.asarray(sc.start_center, float), 0), float)
        if drag:  # straight back for 1.4 s, then passive (an obstacle is behind)
            par.route, par.drift_t0, par.drift_len = P.DRAG, 0.0, 1.4
            par.drift_dir, par.drift_silent = back, True
        else:
            par.route, par.drift_t0 = P.EFFICIENT, math.inf
        out = []
        for _ in range(45):
            x0 = np.asarray(ep.view.bar_pos[:2], float).copy()
            v = np.asarray(ep.view.bar_lin_vel[:2], float) / ep.params.max_speed
            x, y = ep.view.bar_mat[:2, 0], ep.view.bar_mat[:2, 1]
            _, r, te, tr, info = ep.step(np.array([v @ x, v @ y, 0.0]))  # goes with the bar
            step = np.asarray(ep.view.bar_pos[:2], float) - x0
            out.append((r, par.drifting, float(step @ info["plan_dir"])))
            if te or tr:
                break
        return out

    # default: identical with and without the flag when nobody drags
    assert [a[0] for a in run(0.0, False)] == [a[0] for a in run(1.0, False)]
    off, on = run(0.0, True), run(1.0, True)
    assert len(off) == len(on) == 45 and off[0][1] and not off[-1][1]
    gain = [b[0] - a[0] for a, b in zip(off, on, strict=True)]
    dragged = [a[1] for a in on]
    assert all(g == 0.0 for g, d in zip(gain, dragged, strict=True) if not d)  # no jump afterwards
    moved = sum(a[2] for a in on if a[1])
    assert moved > 0.05  # the pair did go back
    assert sum(gain) > 1.5 * moved / 3.6  # paid instead of charged: about 2 x


def test_drag_stop(t4):
    """P5G (PLAN Dec 23): a drag ends near an obstacle only if it leads closer; the default is
    unchanged."""
    from who_leads.rolecarry import partners as P

    sc, rm = t4
    start = np.asarray(sc.start_center, float)
    # a direction from the start along which the clearance falls below 0.30 m
    dirs = [np.array((math.cos(a), math.sin(a))) for a in np.linspace(0, 2 * math.pi, 16, False)]
    reach = [
        next((s for s in np.arange(0.1, 3.0, 0.05) if rm.clearance(start + s * d) < 0.30), 9.0)
        for d in dirs
    ]
    d, s = dirs[int(np.argmin(reach))], float(min(reach))
    assert s < 3.0
    near = start + (s + 0.02) * d

    def length(stop, xy, way):
        par = RolePartner(np.random.default_rng(4), leader_ctl="geo", drag_stop=stop)
        ep = CarryEpisode(par)
        ep.reset(sc, rm, seat=0)
        par.t, par.route, par.drift_t0, par.drift_len = 2.0, P.DRAG, 1.0, 9.0
        par.drift_dir = way
        par._stop_drag(xy) if stop > 0 else None
        return par.drift_len

    assert rm.clearance(near + 0.1 * d) < rm.clearance(near) < 0.30
    assert length(0.30, near, d) == pytest.approx(1.0)  # leads closer: ends now
    assert length(0.30, near, -d) == 9.0  # leads away: goes on
    if rm.clearance(start) >= 0.30:
        assert length(0.30, start, d) == 9.0  # still far: goes on

    def play(**kw):
        par = RolePartner(np.random.default_rng(4), leader_ctl="geo", smooth_switch=True, **kw)
        ep = CarryEpisode(par)
        ep.reset(sc, rm, seat=0)
        out = []
        for _ in range(100):
            _, r, te, tr, _ = ep.step(np.zeros(3))
            out.append(r)
            if te or tr:
                break
        return out

    assert play() == play(drag_stop=0.0)


def test_final_pay_reward(t4):
    """P5H (PLAN Dec 23): the last metre pays more while the partner does not lead, for the bar's
    movement only; out and back sums to zero; the default is unchanged."""
    from who_leads.rolecarry.curriculum import advanced_start
    from who_leads.rolecarry.runner import RewardConfig

    sc, rm = t4
    near, _ = advanced_start(sc, rm, 0.99, min_left_m=0.8)
    goal = np.asarray(near.goal, float)

    def run(pay, leads, there_and_back=False, scene=near):
        par = RolePartner(np.random.default_rng(4), pool="passive", leader_ctl="geo")
        ep = CarryEpisode(par, reward=RewardConfig(final_pay=pay))
        ep.reset(scene, rm, seat=0)
        if leads is not None:
            par.leading = lambda: leads(par.t)
        out = []
        for k in range(60):
            bar = np.asarray(ep.view.bar_pos[:2], float)
            w = 0.5 * (goal - bar) / max(float(np.hypot(*(goal - bar))), 1e-9)
            w = -w if there_and_back and k >= 30 else w
            x, y = ep.view.bar_mat[:2, 0], ep.view.bar_mat[:2, 1]
            _, r, te, tr, _ = ep.step(np.array([w @ x, w @ y, 0.0]))
            out.append((r, math.dist(ep.view.bar_pos[:2], goal), par.leading()))
            if te or tr:
                break
        return math.dist(near.start_center, goal), out

    phi = lambda d: max(0.0, 1.0 - d)  # noqa: E731
    for back in (False, True):
        d0, off = run(0.0, None, back)
        _, on = run(1.0, None, back)
        assert d0 < 1.0 and [a[1] for a in off] == [a[1] for a in on]  # same motion
        gain = sum(b[0] - a[0] for a, b in zip(off, on, strict=True))
        assert gain == pytest.approx(phi(on[-1][1]) - phi(d0), abs=1e-9)  # telescopes: no farming
    assert min(a[1] for a in on) < d0 - 0.05  # the bar did move
    # while the partner leads nothing is paid, and nothing is caught up when it stops
    _, off = run(0.0, lambda t: t < 1.0)
    _, on = run(1.0, lambda t: t < 1.0)
    d = [d0] + [a[1] for a in on]
    for k, (a, b) in enumerate(zip(off, on, strict=True)):
        want = 0.0 if b[2] else phi(d[k + 1]) - phi(d[k])
        assert b[0] - a[0] == pytest.approx(want, abs=1e-9)
    assert any(a[2] for a in on) and not on[-1][2]
    # farther than 1 m from the goal: identical
    _, off = run(0.0, None, scene=sc)
    _, on = run(1.0, None, scene=sc)
    assert min(a[1] for a in on) > 1.0 and [a[0] for a in off] == [a[0] for a in on]
