"""sb3_pair --symmetric together with --post-goal-frame (Post Floor plan, stage 2).

The goal-line slot (onepost.GOAL_FRAME_SLOT, inputs 75:84 = obstacle slot 3) is
[1, goal_known, along, lateral, radius, 0, 0, 0, 0], computed from the frame's own goal (32:34) and post
(68:71). The y-mirror M (cocarry.doorway._MIRROR_INDEX / _MIRROR_SIGN, per 120-number frame) keeps slot 3
in place and flips the sign of its index 3 (lateral) and 8 (always 0 here). This file checks that this is
the right mirror for the slot, from the algebra up to a saved model:
1. algebra: the slot of a mirrored frame is the mirror of the slot, bit for bit (float64 math, float32
   output; reflection only negates operands, and IEEE rounding is sign-symmetric);
2. world: the real PairEnv in a y-mirrored One-Post scene (floor centred on y = 0, start yaw negated),
   driven with mirrored actions (twist (vx, -vy, -w), Bar ends exchanged), sees the mirror of the original
   inputs. Measured max difference over every decision, through collisions and resets: 0.0 (bit-exact on
   this MuJoCo build). Tolerance 1e-6 (a few float32 steps on numbers of size ~1): far below anything a
   policy could act on, while a wrong sign or index shows up as ~1e-2 or more (checked below);
3. policy: SymmetricActorCriticPolicy with random weights on such inputs: mean(M o) = M_a mean(o),
   V(M o) = V(o) to 1e-5;
4. normalizer: the mirror-consistent statistics stay consistent after updates with the slot present
   (lateral mean exactly 0), so norm(M o) = M norm(o);
5. guard lifted, CLI run trains, saves and loads through sb3_stranger_eval as a symmetric
   post-goal-frame model. (--lookahead stays refused; its slot is mirror-exact in the world test too.)
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as th

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

import sb3_pair  # noqa: E402
import sb3_pool  # noqa: E402
import sb3_stranger_eval as se  # noqa: E402
import sb3_symmetric as sym  # noqa: E402
from cocarry import doorway_train  # noqa: E402
from cocarry import onepost as op  # noqa: E402
from cocarry.doorway import _MIRROR_INDEX, _MIRROR_SIGN, HapticObsConfig, HiddenGoalDoorway  # noqa: E402
from cocarry.env import FRAME_SIZE, mirror_actions  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

SLOT = op.GOAL_FRAME_SLOT
LATERAL = SLOT.start + 3  # 78
ALONG = SLOT.start + 2
ACT_M = np.array((1.0, -1.0, -1.0), np.float32)
WORLD_TOL = 1e-6  # see module docstring (measured: 0.0)

# (start x, y, goal x, y, post x, y, radius) and their y-mirrors; BLOCKED-ish so the post is near the line
SCENES = [((0.0, 0.3, 4.0, -0.2, 2.0, 0.25, 0.4), 3),
          ((0.0, 0.0, 4.0, 0.0, 1.5, 0.1, 0.4), 5),
          ((0.5, -1.0, 4.5, 1.0, 2.5, 0.0, 0.3), 6)]


def mirror_scene(sc):
    sx, sy, gx, gy, px, py, r = sc
    return (sx, -sy, gx, -gy, px, -py, r)


def test_slot_mirror_table_is_lateral_and_index_8_only():
    assert np.array_equal(_MIRROR_INDEX[SLOT], np.arange(SLOT.start, SLOT.stop))
    assert _MIRROR_SIGN[SLOT].tolist() == [1, 1, 1, -1, 1, 1, 1, 1, -1]
    # the inputs the slot is computed from: goal x keeps, goal y flips, goal-known keeps; post x/y/radius
    assert np.array_equal(_MIRROR_INDEX[[32, 33, 35, 68, 69, 70]], [32, 33, 35, 68, 69, 70])
    assert _MIRROR_SIGN[[32, 33, 35, 68, 69, 70]].tolist() == [1, -1, 1, 1, -1, 1]


# --- 1. algebra ---------------------------------------------------------------------------------

def random_frames(n, seed=0):
    """Frames with realistic goal / post numbers (Bar frame, / POSITION_SCALE = 5) and noise elsewhere,
    plus edge cases: goal unknown (and its goal numbers zeroed, as the env does), goal at the Bar centre."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.5, (n, FRAME_SIZE)).astype(np.float32)
    f[:, 32:34] = rng.uniform(-1.6, 1.6, (n, 2))  # goal up to 8 m away
    f[:, 35] = rng.random(n) < 0.8
    f[f[:, 35] == 0, 32:34] = 0.0
    f[:, 68:70] = rng.uniform(-1.6, 1.6, (n, 2))  # post centre
    f[:, 70] = rng.uniform(0.03, 0.15, n)  # radius 0.15..0.75 m
    f[:5, 32:34] = 0.0  # goal at the Bar centre (direction undefined: x axis used)
    f[5:10, 33] = 0.0  # goal straight ahead: lateral of the post = its Bar-frame y
    f[10:15, 69] = 0.0  # post on the Bar's x axis
    return f


def with_slot(frames):
    out = frames.copy()
    out[:, SLOT] = op.post_goal_frame_slot(out)
    return out


def test_slot_of_mirrored_frame_is_mirror_of_slot_bit_exact():
    frames = random_frames(20_000)
    real = rollout(SCENES[0][0], SCENES[0][1], steps=40)[0].reshape(-1, FRAME_SIZE)  # env frames too
    frames = np.concatenate([frames, real])
    w = with_slot(frames)
    mw = sym.mirror_obs(w)
    got = op.post_goal_frame_slot(sym.mirror_obs(frames))
    assert np.array_equal(got, mw[:, SLOT])  # exact, not just to round-off
    assert np.array_equal(with_slot(sym.mirror_obs(frames)), mw)  # whole frames: slot-then-mirror = mirror-then-slot
    lat = w[:, LATERAL]
    assert (np.abs(lat) > 1e-3).mean() > 0.5  # the check is not on zeros
    assert np.array_equal(got[:, 3], -lat) and np.array_equal(got[:, 2], w[:, ALONG])


def test_pool_partner_frame_commutes_with_the_mirror():
    """sb3_pool.partner_frame (how a frozen post-goal-frame partner gets its slot) is mirror-equivariant."""
    agent = argparse.Namespace(post_goal_frame=True, lookahead=False)
    for f in random_frames(500, seed=1):
        np.testing.assert_array_equal(sb3_pool.partner_frame(agent, sym.mirror_obs(f)),
                                      sym.mirror_obs(sb3_pool.partner_frame(agent, f)))


# --- 2. world mirror ----------------------------------------------------------------------------

class _ZeroNoise(HiddenGoalDoorway):
    """The lane's env with no haptic noise (the noise draws are not mirrored, so they would break the pair)."""

    def __init__(self, **kw):
        super().__init__(haptic=HapticObsConfig(noise_std=0), **kw)


class _MirrorYaw(_ZeroNoise):
    """Start yaw negated: PairEnv draws it from its own stream, the scene tuple cannot carry it."""

    def reset(self, *a, **k):
        x, y, yaw = k["bar_pose"]
        return super().reset(*a, **{**k, "bar_pose": (x, y, -yaw)})


def feature_env(scene, seed, env_cls=_ZeroNoise, lookahead=False):
    """The real PairEnv (One-Post, post_goal_frame) with its physics lane built on `env_cls`."""
    orig = doorway_train.HiddenGoalDoorway
    doorway_train.HiddenGoalDoorway = env_cls
    try:
        env = sb3_pair.PairEnv(seed, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=scene,
                               post_goal_frame=True, lookahead=lookahead)
    finally:
        doorway_train.HiddenGoalDoorway = orig
    assert isinstance(env.lane.env, env_cls)
    return env


def world_pair(scene, seed, steps, lookahead=False, act_seed=0):
    """Run world A and its mirror B side by side. Returns per-decision (obs A, obs B), outcomes, rewards."""
    a = feature_env(scene, seed, lookahead=lookahead)
    b = feature_env(mirror_scene(scene), seed, _MirrorYaw, lookahead=lookahead)
    oa, ob = a.reset()[0], b.reset()[0]
    assert a.scene_yaw == b.scene_yaw and abs(a.scene_yaw) > 1e-4  # same draw; B negates it
    rng = np.random.default_rng(act_seed)
    obs_a, obs_b, outs, rew = [oa], [ob], [], []
    for _ in range(steps):
        act = (np.array((0.8, 0.0, 0.0)) + rng.uniform(-0.5, 0.5, (2, 3))).astype(np.float32)
        oa, ra, ta, tra, ia = a.step(act)
        ob, rb, tb, trb, ib = b.step(mirror_actions(act).astype(np.float32))
        obs_a.append(oa)
        obs_b.append(ob)
        outs.append(((ta, tra, ia.get("outcome")), (tb, trb, ib.get("outcome"))))
        rew.append((ra, rb))
    return np.stack(obs_a), np.stack(obs_b), outs, np.array(rew)


def mirror_world_obs(obs):
    """Mirror of a (..., 2, k*120) joint observation: each Mover's frames mirrored, Bar ends exchanged."""
    return sym.mirror_obs(obs)[..., ::-1, :]


@pytest.mark.parametrize("lookahead", [False, True], ids=["goalframe", "goalframe+lookahead"])
@pytest.mark.parametrize("scene,seed", SCENES)
def test_mirrored_world_sees_mirrored_inputs(scene, seed, lookahead):
    obs_a, obs_b, outs, rew = world_pair(scene, seed, steps=40 if not lookahead else 30, lookahead=lookahead)
    err = np.abs(mirror_world_obs(obs_a) - obs_b).max()
    print(f"world mirror max |M o_A - o_B| = {err:.3g} over {len(obs_a)} decisions (lookahead={lookahead})")
    assert err <= WORLD_TOL
    assert [x[0] for x in outs] == [x[1] for x in outs]  # same episode ends (and outcomes)
    assert np.abs(rew[:, 0] - rew[:, 1]).max() < 1e-6  # rewards: float64 sums, measured <= 1.2e-10
    assert np.abs(obs_a[-1] - obs_a[0]).max() > 0.1  # the Bar really moved
    # the goal-line slot: lateral flips sign (B's row j is A's row 1-j), along keeps; both are live numbers
    lat_a, lat_b = obs_a[..., LATERAL::FRAME_SIZE], obs_b[..., LATERAL::FRAME_SIZE]
    assert np.abs(lat_a).max() > 1e-2
    assert np.abs(lat_b[:, ::-1] + lat_a).max() <= WORLD_TOL
    assert np.abs(obs_b[..., ALONG::FRAME_SIZE][:, ::-1] - obs_a[..., ALONG::FRAME_SIZE]).max() <= WORLD_TOL
    assert np.all(obs_a[..., SLOT.start::FRAME_SIZE] == 1.0)  # computed in every frame


def test_world_check_catches_a_wrong_lateral_sign():
    """Negative control: a mirror table that kept the lateral sign would fail the world check by far."""
    obs_a, obs_b, _, _ = world_pair(SCENES[0][0], SCENES[0][1], steps=20)
    index, sign = sym.obs_mirror(obs_a.shape[-1])
    sign = sign.copy()
    sign[LATERAL::FRAME_SIZE] = 1.0
    wrong = (obs_a[..., index] * sign)[..., ::-1, :]
    assert np.abs(wrong - obs_b).max() > 1e-2


# --- 3./4. policy and normalizer ------------------------------------------------------------------

def rollout(scene, seed, steps=40, act_seed=0):
    """(obs A, obs B) joint observations of a mirrored world pair, as (N, 2, 480)."""
    obs_a, obs_b, _, _ = world_pair(scene, seed, steps, act_seed=act_seed)
    return obs_a, obs_b


def feature_venv(scene, seed):
    venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([lambda: sb3_pair.PairEnv(
        seed, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=scene, post_goal_frame=True)])),
        gamma=0.998)
    sb3_pair.set_obs_features(venv, True, False)
    sym.mirror_normalizer(venv)
    return venv


def update_stats(venv, steps, seed):
    rng = np.random.default_rng(seed)
    venv.reset()
    for _ in range(steps):
        venv.step((np.array((0.6, 0, 0)) + rng.uniform(-0.6, 0.6, (venv.num_envs, 3))).astype(np.float32))


def random_weights(model, seed):
    g = th.Generator().manual_seed(seed)
    with th.no_grad():
        for p in model.policy.parameters():
            p.add_(th.randn(p.shape, generator=g) * 0.3)


@pytest.fixture(scope="module")
def trained_venv():
    venv = feature_venv(SCENES[0][0], 11)
    venv.training = True
    update_stats(venv, 80, seed=2)
    venv.training = False
    yield venv
    venv.close()


def test_normalizer_stays_mirror_consistent_with_the_slot(trained_venv):
    rms = trained_venv.obs_rms
    assert isinstance(rms, sym.MirrorRunningMeanStd) and rms.count > 100
    idx, sign = sym.obs_mirror(rms.mean.shape[0])
    np.testing.assert_allclose(rms.mean, sign * rms.mean[idx], rtol=0, atol=1e-12)
    np.testing.assert_allclose(rms.var, rms.var[idx], rtol=0, atol=1e-12)
    lat = np.arange(LATERAL, rms.mean.shape[0], FRAME_SIZE)
    assert np.abs(rms.mean[lat]).max() < 1e-12 and rms.var[lat].min() > 1e-6  # seen, centred on 0
    np.testing.assert_allclose(rms.mean[SLOT.start::FRAME_SIZE], 1.0, atol=1e-5)  # flag column (prior count 1e-4)
    raw = np.concatenate([o.reshape(-1, o.shape[-1]) for o in rollout(*SCENES[1], steps=30)])
    n, nm = trained_venv.normalize_obs(raw), trained_venv.normalize_obs(sym.mirror_obs(raw))
    assert np.abs(nm - sym.mirror_obs(n)).max() < 1e-5


@pytest.mark.parametrize("scene,seed", SCENES[:2])
def test_policy_is_equivariant_on_real_slot_inputs(trained_venv, scene, seed):
    model = PPO(sym.SymmetricActorCriticPolicy, trained_venv, n_steps=16, batch_size=16, n_epochs=1,
                policy_kwargs={"net_arch": [256, 256]}, device="cpu", seed=0)
    random_weights(model, 3)
    obs_a, obs_b = rollout(scene, seed, steps=30)
    raw = obs_a.reshape(-1, obs_a.shape[-1])
    n = trained_venv.normalize_obs(raw)
    nm = trained_venv.normalize_obs(sym.mirror_obs(raw))
    assert np.abs(n[:, LATERAL::FRAME_SIZE]).max() > 0.1  # slot 3 is live in the inputs

    def mean_value(x):
        with th.no_grad():
            t = th.as_tensor(x)
            return (model.policy.get_distribution(t).distribution.mean.numpy(),
                    model.policy.predict_values(t).numpy())

    mean, v = mean_value(n)
    mean_m, v_m = mean_value(nm)
    assert np.abs(mean).max() > 1e-3
    assert np.abs(mean_m - mean * ACT_M).max() < 1e-5
    assert np.abs(v_m - v).max() < 1e-5
    # the mirrored world's own inputs (B, ends exchanged) give the mirrored actions of A
    raw_b = obs_b[:, ::-1].reshape(-1, obs_b.shape[-1])
    mean_b, v_b = mean_value(trained_venv.normalize_obs(raw_b))
    assert np.abs(mean_b - mean * ACT_M).max() < 1e-5 and np.abs(v_b - v).max() < 1e-5
    # slot 3 matters to this policy: changing only the lateral numbers moves the action
    bumped = n.copy()
    bumped[:, LATERAL::FRAME_SIZE] += 1.0
    assert np.abs(mean_value(bumped)[0] - mean).max() > 1e-3


# --- 5. guard, CLI run, save and load ---------------------------------------------------------------

def ns(**kw):
    base = dict(symmetric=True, recurrent=False, time_obs=False, refit_post_obs=None,
                reinit_post_weights=False, init_from=None, no_obs_norm=False, post_goal_frame=False,
                lookahead=False)
    base.update(kw)
    return argparse.Namespace(**base)


def test_guard_allows_goal_frame_and_still_refuses_lookahead():
    sb3_pair.check_symmetric_args(ns(post_goal_frame=True))
    with pytest.raises(SystemExit, match="--symmetric cannot be combined with --lookahead"):
        sb3_pair.check_symmetric_args(ns(post_goal_frame=True, lookahead=True))


@pytest.fixture(scope="module")
def cli_run(tmp_path_factory):
    run = tmp_path_factory.mktemp("symgf") / "run"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--in-process",
                        "--symmetric", "--post-goal-frame", "--task", "onepost", "--lanes", "2",
                        "--n-steps", "64", "--batch-size", "64", "--robot-steps", "512", "--seed", "3",
                        "--eval-scenes", "1", "--eval-modes", "both"],
                       cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    return run


def test_cli_run_saves_a_symmetric_goal_frame_model_that_loads(cli_run):
    assert sb3_pair.saved_symmetric(cli_run / "model.zip")
    agent = se.load(str(cli_run))
    assert isinstance(agent.model.policy, sym.SymmetricActorCriticPolicy)
    assert (agent.post_goal_frame, agent.lookahead) == (True, False)
    assert agent.venv.obs_rms.mean.shape == (4 * FRAME_SIZE,)
    idx, sign = sym.obs_mirror(4 * FRAME_SIZE)
    np.testing.assert_allclose(agent.venv.obs_rms.mean, sign * agent.venv.obs_rms.mean[idx], atol=1e-12)
    obs_a, obs_b = rollout(*SCENES[0], steps=20)
    rows = obs_a.reshape(-1, obs_a.shape[-1])
    got = np.stack([agent.act(r) for r in rows])
    np.testing.assert_allclose(np.stack([agent.act(r) for r in sym.mirror_obs(rows)]), got * ACT_M, atol=1e-5)
    rows_b = obs_b[:, ::-1].reshape(-1, obs_b.shape[-1])  # the mirrored world's own inputs
    np.testing.assert_allclose(np.stack([agent.act(r) for r in rows_b]), got * ACT_M, atol=1e-5)
    mirrored = se.load(str(cli_run) + "@mirror")  # @mirror of a symmetric policy is itself
    np.testing.assert_allclose(np.stack([mirrored.act(r) for r in rows]), got, atol=1e-5)
    plain = sb3_pair.PairEnv(0, 4.8, 0.25, 1.0, task="onepost").reset()[0][0]
    with pytest.raises(ValueError, match="post-goal-frame"):
        agent.act(plain)  # an input without the slot is refused


def test_cli_model_loads_in_a_fresh_process(cli_run):
    code = ("import sys; sys.path.insert(0, 'scripts/carry3d'); import numpy as np; "
            "assert 'sb3_symmetric' not in sys.modules; import sb3_stranger_eval as se; "
            f"a = se.load({str(cli_run)!r}); row = np.zeros(480, np.float32); row[75::120] = 1.0; "
            "print(type(a.model.policy).__name__, a.post_goal_frame, a.act(row).shape)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["SymmetricActorCriticPolicy", "True", "(3,)"]
