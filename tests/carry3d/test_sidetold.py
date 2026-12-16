"""Side-told One-Post (sb3_pair --side-told, cocarry.sidetold, scripts/carry3d/sidetold_eval.py).

z reaches only the told Mover; z flips sign under the mirror maps; wrong-side detection on hand-made scenes;
route shaping follows side z; the pinned normalizer; runs without the flag are unchanged; the gate evaluator
(onepost_eval) and the side-told evaluator run a side-told model."""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

import sb3_pair  # noqa: E402
from cocarry import onepost as op  # noqa: E402
from cocarry import sidetold as st  # noqa: E402
from cocarry.doorway import _MIRROR_INDEX, _MIRROR_SIGN, mirror_doorway_observation  # noqa: E402
from cocarry.env import FRAME_SIZE  # noqa: E402
from stable_baselines3.common.running_mean_std import RunningMeanStd  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

SG = (0.0, 0.0, 4.0, 0.0, 2.0, 0.1, 0.3)  # BLOCKED: post just left of the start->goal line
TRAIN = dict(task="onepost", route_progress=True, trip_progress=True, route_margin=0.7, blocked_share=1.0)


def side_values(obs):
    return np.asarray(obs)[:, st.side_index(obs.shape[1])]


@pytest.mark.parametrize("told", [(True, False), (False, True), (True, True), (False, False)])
@pytest.mark.parametrize("z", [1.0, -1.0])
def test_z_reaches_only_the_told_mover_in_every_frame(told, z):
    env = sb3_pair.PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=SG, side_told=(z, *told))
    obs, _ = env.reset()
    rng = np.random.default_rng(0)
    for _ in range(6):
        v = side_values(obs)
        for i in range(2):
            assert np.all(v[i] == (z if told[i] else 0.0)), (i, v)
        frames = obs.reshape(2, -1, FRAME_SIZE)
        assert np.all(frames[..., 93:102][..., [0, 1, 2, 4, 5, 6, 7, 8]] == 0)  # only the y entry of slot 5
        obs, *_ = env.step(rng.uniform(-0.3, 0.3, (2, 3)).astype(np.float32))


def test_training_draw_tells_one_or_both_in_blocked_scenes_only():
    env = sb3_pair.PairEnv(2, 4.8, 0.25, 1.0, task="onepost", side_told_frac=0.5, blocked_share=0.5)
    seen = {"none": 0, "one": 0, "both": 0, "clear_told": 0}
    zs = []
    for _ in range(200):
        obs = env._obs(env.lane.reset(env.width), fresh=True)
        v = side_values(obs)
        mask = env.side_mask
        for i in range(2):
            assert np.all(v[i] == (env.side_z if mask[i] else 0.0))
        if env.scene.label == "CLEAR":
            seen["clear_told"] += any(mask)
            assert env.lane.route_side is None
            continue
        n = sum(mask)
        seen[("none", "one", "both")[n]] += 1
        if n:
            zs.append(env.side_z)
            np.testing.assert_allclose(env.lane.route_side, st.barrier_direction(env.scene, env.side_z))
        else:
            assert env.side_z == 0 and env.lane.route_side is None
    assert seen["clear_told"] == 0
    blocked = seen["none"] + seen["one"] + seen["both"]
    assert 0.3 < (seen["one"] + seen["both"]) / blocked < 0.7
    assert 0.1 < seen["both"] / (seen["one"] + seen["both"]) < 0.45
    assert 0.3 < np.mean(np.asarray(zs) > 0) < 0.7


def test_scene_draws_do_not_depend_on_the_flag():
    plain = sb3_pair.PairEnv(5, 4.8, 0.25, 1.0, task="onepost", blocked_share=0.75)
    told = sb3_pair.PairEnv(5, 4.8, 0.25, 1.0, task="onepost", blocked_share=0.75, side_told_frac=1.0)
    for _ in range(30):
        a, b = plain.lane.reset(plain.width), told.lane.reset(told.width)
        assert plain.scene == told.scene
        assert plain.scene_yaw == told.scene_yaw
        mask = np.ones(np.asarray(a.obs).shape, bool)
        mask[:, :, st.SIDE_INDEX] = False  # only the side input may differ
        np.testing.assert_array_equal(np.asarray(a.obs)[mask], np.asarray(b.obs)[mask])


def test_z_flips_sign_under_the_mirror_maps():
    import sb3_mirror_aug
    import sb3_symmetric as sym

    assert _MIRROR_INDEX[st.SIDE_INDEX] == st.SIDE_INDEX and _MIRROR_SIGN[st.SIDE_INDEX] == -1
    for z in (1.0, -1.0):
        env = sb3_pair.PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=SG,
                               side_told=(z, True, False))
        obs, _ = env.reset()
        m = mirror_doorway_observation(obs[0].reshape(-1, FRAME_SIZE)).ravel()
        assert np.all(m[st.side_index(m.size)] == -z)
        assert np.all(sym.mirror_obs(obs[:1])[0][st.side_index(m.size)] == -z)
        idx, sign = sb3_mirror_aug.obs_mirror(obs.shape[1])
        assert np.all((obs[0][idx] * sign)[st.side_index(m.size)] == -z)
    # the world mirror (y -> -y) turns a pass on the left of the post into a pass on the right
    sc = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.1), 0.3, "BLOCKED")
    sc_m = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, -0.1), 0.3, "BLOCKED")
    path = np.array([[0, 0], [1.0, 0.6], [2.0, 0.8], [3.0, 0.4], [4.0, 0.0]])
    assert op.passing_side(sc, path) == "left"
    assert op.passing_side(sc_m, path * (1, -1)) == "right"
    np.testing.assert_allclose(st.barrier_direction(sc, 1.0), [0, -1])  # told left: do not cross to the right


def test_symmetric_policy_is_equivariant_with_z():
    import sb3_symmetric as sym
    import torch as th
    from stable_baselines3 import PPO

    venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([lambda: sb3_pair.PairEnv(
        3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=SG, side_told=(1.0, True, False))])),
        gamma=0.998)
    sym.mirror_normalizer(venv)
    sb3_pair.set_side_told(venv, 0.5)
    rng = np.random.default_rng(0)
    venv.reset()
    raws = [venv.get_original_obs()]
    for _ in range(30):
        venv.step(rng.uniform(-1, 1, (2, 3)).astype(np.float32))
        raws.append(venv.get_original_obs())
    raw = np.concatenate(raws)
    model = PPO(sym.SymmetricActorCriticPolicy, venv, n_steps=16, batch_size=16, n_epochs=1,
                policy_kwargs={"net_arch": [64, 64]}, device="cpu", seed=0)
    g = th.Generator().manual_seed(1)
    with th.no_grad():
        for p in model.policy.parameters():
            p.add_(th.randn(p.shape, generator=g) * 0.3)
    venv.training = False
    n, nm = venv.normalize_obs(raw), venv.normalize_obs(sym.mirror_obs(raw))
    idx = st.side_index(raw.shape[1])
    assert np.allclose(n[0::2][:, idx], 1.0) and np.all(n[1::2][:, idx] == 0)  # told end 0 reads z, end 1 reads 0
    np.testing.assert_allclose(nm, sym.mirror_obs(n), atol=1e-5)
    with th.no_grad():
        mean = model.policy.get_distribution(th.as_tensor(n)).distribution.mean.numpy()
        mean_m = model.policy.get_distribution(th.as_tensor(nm)).distribution.mean.numpy()
    np.testing.assert_allclose(mean_m, mean * sym.ACTION_SIGN, atol=1e-5)
    # z matters: flipping only z (not the mirror) changes the told Mover's action
    flipped = n.copy()
    flipped[:, idx] *= -1
    with th.no_grad():
        mean_f = model.policy.get_distribution(th.as_tensor(flipped)).distribution.mean.numpy()
    assert np.abs(mean_f[0::2] - mean[0::2]).max() > 1e-4
    venv.close()


def test_pinned_normalizer_holds_the_side_slot_and_saves_plain():
    import sb3_symmetric as sym

    for mirror in (False, True):
        venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([lambda: sb3_pair.PairEnv(
            1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=SG)])))
        if mirror:
            sym.mirror_normalizer(venv)
        sb3_pair.set_side_told(venv, 0.25)
        idx = st.side_index(480)
        batch = np.random.default_rng(0).normal(size=(64, 480)).astype(np.float32)
        batch[:, idx] = np.where(np.arange(64)[:, None] % 3 == 0, 1.0, 0.0)  # lopsided: mostly untold, all left
        venv.obs_rms.update(batch)
        assert np.all(venv.obs_rms.mean[idx] == 0) and np.all(venv.obs_rms.var[idx] == 1)
        assert np.abs(venv.obs_rms.mean[:96]).max() > 0  # the other entries still learn
        x = np.zeros(480, np.float32)
        x[idx] = -1.0
        assert np.allclose(venv.normalize_obs(x)[idx], -1.0)
        loaded = pickle.loads(pickle.dumps(venv.obs_rms))
        assert type(loaded) is RunningMeanStd
        np.testing.assert_array_equal(loaded.mean, venv.obs_rms.mean)
        assert sb3_pair.vecnorm_side_told(venv) == 0.25
        venv.close()


def test_crossing_side_and_wrong_side_detection_on_hand_made_scenes():
    sc = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.1), 0.3, "BLOCKED")
    assert st.crossing_side(sc, (1.9, -0.6)) is None
    assert st.crossing_side(sc, (2.0, -0.6)) == "right"
    assert st.crossing_side(sc, (2.05, 0.6)) == "left"
    sc_diag = op.Scene((0.0, 0.0), (3.0, 3.0), (1.5, 1.5), 0.3, "BLOCKED")  # travel north-east: left = north-west
    assert st.crossing_side(sc_diag, (1.2, 1.9)) == "left"
    assert st.crossing_side(sc_diag, (1.9, 1.2)) == "right"

    env = sb3_pair.PairEnv(4, 4.8, 0.25, 1.0, side_told_frac=1.0, **TRAIN)
    info = object()

    def judge(z, xy, outcome=None, judged=False):
        env.scene, env.side_z, env.side_judged, env.last_bar_xy = sc, z, judged, np.asarray(xy, float)
        return env._judge_side(("obs", outcome, info))[1]

    assert judge(1.0, (1.5, -0.7)) is None  # before the post
    assert judge(1.0, (2.0, -0.7)) == "wrong_side" and env.side_cost > 0
    assert judge(-1.0, (2.0, -0.7)) is None and env.side_judged  # right side: judged, the episode goes on
    assert judge(1.0, (2.3, 0.7)) is None
    assert judge(1.0, (2.0, -0.7), judged=True) is None  # only the first crossing counts
    assert judge(1.0, (2.0, -0.7), outcome="collision") == "collision"
    assert judge(0.0, (2.0, -0.7)) is None  # not told


def _drive(env, side, max_steps=800):
    """Scripted carry of a training scene: sideways to `side` of the post, past it, then to the goal."""
    sc = env.scene
    s, g = np.asarray(sc.start), np.asarray(sc.goal)
    u = (g - s) / np.linalg.norm(g - s)
    n = np.array([-u[1], u[0]])
    pa, pl = op.line_frame(sc, np.asarray(sc.post)[None])
    lat_t = pl[0] + st.SIDES[side] * (sc.radius + 0.95)
    rewards = []
    for _ in range(max_steps):
        tel = env.lane.env.telemetry()
        xy, yaw = tel.bar_pose[:2], float(tel.bar_pose[2])
        a, l = (v[0] for v in op.line_frame(sc, xy[None]))
        if a < pa[0] + sc.radius + 0.6:
            tgt = s + min(a + 0.5, pa[0] + sc.radius + 0.8) * u + lat_t * n
            if abs(l - lat_t) > 0.15 and a < pa[0] - sc.radius - 0.5:
                tgt = s + a * u + lat_t * n
        else:
            tgt = g
        d = tgt - xy
        d = d / max(np.linalg.norm(d), 0.3) * min(1.0, np.linalg.norm(d) / 0.3)
        c, sn = np.cos(yaw), np.sin(yaw)
        act = np.clip([*(np.array(((c, -sn), (sn, c))).T @ d), -2.0 * yaw], -1, 1)
        _, r, term, trunc, info = env.step(np.stack([act, act]).astype(np.float32))
        rewards.append(r)
        if term or trunc:
            return info, rewards
    raise AssertionError("scripted carry did not end")


def test_wrong_side_ends_the_episode_with_the_time_cost_and_right_side_succeeds():
    for side, want in (("left", "success"), ("right", "wrong_side")):
        env = sb3_pair.PairEnv(3, 4.8, 0.25, 1.0, side_told_frac=1.0, **TRAIN)
        env.reset()
        assert env.side_z == 1.0 and sum(env.side_mask) == 1  # this seed's first scene: told LEFT, one Mover
        info, rewards = _drive(env, side)
        assert info["outcome"] == want and info["side_told"] == 1
        if want == "wrong_side":
            left = env.lane.env.max_decision_steps - len(rewards)
            # held potential (no shaping jump) + per-decision cost + the decisions left at the same cost
            assert rewards[-1] == pytest.approx(-st.TIME_COST * (left + 1), abs=0.03)
            assert sum(rewards) < -2


def test_route_shaping_follows_z():
    c, r = np.array([2.0, 0.1]), 1.0
    g = np.array([4.0, 0.0])
    left, right = np.array([0.0, -1.0]), np.array([0.0, 1.0])  # barriers: told left blocks the right side
    p = np.array([0.0, 0.0])
    d_left = st.route_distance_side(p, g, c, r, left)
    d_right = st.route_distance_side(p, g, c, r, right)
    assert d_left > d_right  # the post sits left of the line: the left route is longer
    assert min(d_left, d_right) == pytest.approx(op.route_distance(p, g, c, r))
    rng = np.random.default_rng(0)
    for _ in range(300):  # min over the two sides = the shortest route, inside the disk too
        q = rng.uniform((-1, -2.5), (5, 2.5))
        if abs(q[0] - c[0]) < 1e-3:
            continue
        assert min(st.route_distance_side(q, g, c, r, left), st.route_distance_side(q, g, c, r, right)) \
            == pytest.approx(op.route_distance(q, g, c, r), abs=1e-9)
    # continuous along a path that goes around on the told side, with its only jump on the barrier ray
    path = [np.array([x, 1.4 * np.sin(np.pi * x / 4)]) for x in np.linspace(0, 4, 400)]
    vals = [st.route_distance_side(q, g, c, r, left) for q in path]
    assert np.max(np.abs(np.diff(vals))) < 0.05
    below = [st.route_distance_side(np.array([2.0 - e, -1.5]), g, c, r, left) for e in (1e-4, -1e-4)]
    assert below[0] - below[1] > 3  # crossing to the far side on the wrong side: the jump
    # in the lane: the potential is computed with the side route
    env = sb3_pair.PairEnv(3, 4.8, 0.25, 1.0, side_told_frac=1.0, **TRAIN)
    env.reset()
    lane = env.lane
    xy = lane.env.telemetry().bar_pose[:2]
    post = lane.env.env.obstacles[2]
    want = st.route_distance_side(xy, lane.env.goal_center, post.center, post.radius + 0.7,
                                  st.barrier_direction(env.scene, env.side_z))
    assert lane._route_length(xy) == pytest.approx(want)
    assert lane.trip_scale == pytest.approx(max(want, 0.25))
    lane.route_side = None
    assert lane._route_length(xy) == pytest.approx(op.route_distance(xy, lane.env.goal_center, post.center,
                                                                     post.radius + 0.7))


def test_no_flag_runs_are_unchanged():
    env = sb3_pair.PairEnv(1, 4.8, 0.25, 1.0, task="onepost", blocked_share=1.0, route_progress=True)
    assert not env.side_on and env.lane.route_side is None and env.frame_history is None
    obs, _ = env.reset()
    assert np.all(side_values(obs) == 0)
    _, _, _, _, info = env.step(np.zeros((2, 3), np.float32))
    assert info == {}
    from cocarry.doorway_train import doorway_reward

    z3 = np.zeros(2)
    args = (z3, z3, np.zeros((2, 3)), np.zeros((2, 3)))
    assert doorway_reward(0.2, 0.3, None, *args) == pytest.approx(2 * 0.1 - 0.005)
    assert doorway_reward(0.2, 0.9, "wrong_side", *args) == pytest.approx(-0.005)  # held potential
    log = sb3_pair.OutcomeLog(Path("/nonexistent"))
    assert not log.side_told


def ns(**kw):
    base = dict(side_told=0.5, task="onepost", no_post=False, near_goal_frac=0.0, near_post_frac=0.0,
                post_ladder=False, fail_replay=0.0, pass_bonus=0.0, no_obs_norm=False, init_from=None)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("kw", [{"task": "corridor"}, {"no_post": True}, {"near_goal_frac": 0.2},
                                {"near_post_frac": 0.2}, {"post_ladder": True}, {"fail_replay": 0.2},
                                {"pass_bonus": 1.0}, {"no_obs_norm": True}, {"side_told": 0.0},
                                {"side_told": 1.5}])
def test_cli_refuses_incompatible_flags(kw):
    with pytest.raises(SystemExit):
        sb3_pair.check_side_told_args(ns(**kw))
    sb3_pair.check_side_told_args(ns())
    sb3_pair.check_side_told_args(ns(side_told=None))
    with pytest.raises(ValueError):
        sb3_pair.PairEnv(1, 4.8, 0.25, 1.0, task="onepost", side_told_frac=0.5, near_goal_frac=0.2)
    with pytest.raises(ValueError):
        sb3_pair.PairEnv(1, 4.8, 0.25, 1.0, task="onepost", start_goal=SG, side_told_frac=0.5)


@pytest.fixture(scope="module")
def side_told_run(tmp_path_factory):
    from stable_baselines3 import PPO

    out = tmp_path_factory.mktemp("sidetold")
    venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([lambda: sb3_pair.PairEnv(
        3, 4.8, 0.25, 1.0, side_told_frac=1.0, **TRAIN)])), gamma=0.998)
    sb3_pair.set_side_told(venv, 1.0)
    model = PPO("MlpPolicy", venv, n_steps=32, batch_size=32, n_epochs=1, device="cpu", seed=0)
    model.learn(64)
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    venv.close()
    return out


def test_gate_and_side_told_evaluators_run_a_side_told_model(side_told_run, tmp_path):
    import onepost_eval as oe
    import sidetold_eval as se_

    oe._init({"A": str(side_told_run)})
    sc = op.eval_scenes(2)[0]
    r = oe.run_one(("AA", "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 1, 0))
    assert r["decisions"] >= 1 and isinstance(r["outcome"], str)
    se_._init(str(side_told_run))
    jobs = se_.build_jobs(1, se_.SIDETOLD_EVAL_KEY)
    assert len(jobs) == 7 and {(j[0], j[1]) for j in jobs} == set(se_.CONDITIONS)
    rows = [se_.run_one(jobs[0])]
    assert rows[0]["cond"] == "end0" and rows[0]["z"] == "left"
    s = se_.summarize(rows)
    assert s["end0 left"]["n"] == 1 and s["one ALL"]["n"] == 1
    with pytest.raises(ValueError):
        se_.check_key(20261777)


def test_init_from_a_side_told_model_needs_the_flag(side_told_run):
    with pytest.raises(SystemExit):
        sb3_pair.check_side_told_args(ns(side_told=None, init_from=side_told_run))
    sb3_pair.check_side_told_args(ns(init_from=side_told_run))
