"""sb3_pair --symmetric on One-Post (sb3_symmetric.py copied unchanged from dev/openfloor 6c0f095).

Exactness on real One-Post observations: the policy's action for the mirrored observation equals the
mirrored action, through the mirror-consistent normalizer, on BLOCKED-left and BLOCKED-right scenes and
with a longer frame history; in a physically mirrored One-Post scene the symmetric pair drives the
mirrored world step for step. Guards: memory, time-left input, post refit/reinit, and init-kind mismatch.
M = the @mirror maps (cocarry.doorway.mirror_doorway_observation per frame; twist (vx, -vy, -w))."""
import argparse
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch as th

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

import sb3_pair  # noqa: E402
import sb3_stranger_eval as se  # noqa: E402
import sb3_symmetric as sym  # noqa: E402
from cocarry import onepost as op  # noqa: E402
from cocarry.doorway import HapticObsConfig, HiddenGoalDoorway, mirror_doorway_observation  # noqa: E402
from cocarry.env import FRAME_SIZE, mirror_actions  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

ACT_M = np.array((1.0, -1.0, -1.0), np.float32)
# BLOCKED scenes: post just off the start->goal line, to the left (+y) or to the right (-y)
LEFT = (0.0, 0.0, 4.0, 0.0, 2.0, 0.2, 0.3)
RIGHT = (0.0, 0.0, 4.0, 0.0, 2.0, -0.2, 0.3)


def at_mirror(obs):
    """Exactly what sb3_stranger_eval's Agent does for @mirror."""
    return np.stack([mirror_doorway_observation(r.reshape(-1, FRAME_SIZE)).ravel() for r in obs])


def onepost_venv(scene, seed=0, frame_history=None):
    venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([lambda: sb3_pair.PairEnv(
        seed, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=scene,
        frame_history=frame_history)])), gamma=0.998)
    sym.mirror_normalizer(venv)
    return venv


def roll(venv, steps=60, seed=0):
    rng = np.random.default_rng(seed)
    venv.reset()
    raws = [venv.get_original_obs()]
    for _ in range(steps):
        venv.step(rng.uniform(-1, 1, (venv.num_envs, 3)).astype(np.float32))
        raws.append(venv.get_original_obs())
    return np.concatenate(raws)


def random_weights(model, seed):
    g = th.Generator().manual_seed(seed)
    with th.no_grad():
        for p in model.policy.parameters():
            p.add_(th.randn(p.shape, generator=g) * 0.3)


@pytest.mark.parametrize("frame_history", [None, 6])
def test_exact_on_real_blocked_left_and_right_observations(frame_history):
    venvs = [onepost_venv(LEFT, 1, frame_history), onepost_venv(RIGHT, 2, frame_history)]
    raws = [roll(v, seed=i) for i, v in enumerate(venvs)]
    dim = raws[0].shape[1]
    assert dim == (frame_history or 4) * FRAME_SIZE
    post = sb3_pair.post_obs_index(dim)
    assert np.abs(raws[0][:, post]).max() > 0 and np.abs(raws[1][:, post]).max() > 0  # the post is in view
    venv = venvs[0]
    model = PPO(sym.SymmetricActorCriticPolicy, venv, n_steps=16, batch_size=16, n_epochs=1,
                policy_kwargs={"net_arch": [256, 256]}, device="cpu", seed=0)
    random_weights(model, 3)
    venv.training = False
    for raw in raws:  # both scene sides, through the real (mirror-consistent) normalizer
        n, nm = venv.normalize_obs(raw), venv.normalize_obs(at_mirror(raw))
        assert np.abs(nm - at_mirror(n)).max() < 1e-5
        with th.no_grad():
            mean = model.policy.get_distribution(th.as_tensor(n)).distribution.mean.numpy()
            mean_m = model.policy.get_distribution(th.as_tensor(nm)).distribution.mean.numpy()
            v = model.policy.predict_values(th.as_tensor(n)).numpy()
            v_m = model.policy.predict_values(th.as_tensor(nm)).numpy()
        assert np.abs(mean_m - mean * ACT_M).max() < 1e-5
        assert np.abs(v_m - v).max() < 1e-5
        assert np.abs(mean).max() > 1e-3
        a = model.predict(n, deterministic=True)[0]
        am = model.predict(nm, deterministic=True)[0]
        assert np.abs(am - a * ACT_M).max() < 1e-5
    for v in venvs:
        v.close()


def test_mirrored_scene_is_driven_mirrored_step_for_step():
    """Closed loop in a physically mirrored One-Post scene: both ends of world A act with the policy;
    world B (mirror of A) is driven by the same policy and must stay A's mirror (ends swapped)."""
    venv = onepost_venv(LEFT, 4)
    roll(venv, steps=30)
    venv.training = False
    model = PPO(sym.SymmetricActorCriticPolicy, venv, n_steps=16, batch_size=16, n_epochs=1,
                policy_kwargs={"net_arch": [256, 256]}, device="cpu", seed=0)
    random_weights(model, 5)
    cfg = HapticObsConfig(noise_std=0)
    a = HiddenGoalDoorway(haptic=cfg, post_radius=0.35, arena_bounds=op.ONEPOST_ARENA)
    b = HiddenGoalDoorway(haptic=cfg, post_radius=0.35, arena_bounds=op.ONEPOST_ARENA)
    common = dict(doorway_width=op.PARKED_DOORWAY_WIDTH, info_mode="both", goal_x=3.0, post_size=0.4)
    obs = a.reset(7, goal_y=0.3, bar_pose=(0.5, 0.1, 0.05), post_center=(1.8, 0.25), **common)
    ref = b.reset(7, goal_y=-0.3, bar_pose=(0.5, -0.1, -0.05), post_center=(1.8, -0.25), **common)

    def act(o):
        flat = np.asarray(o, np.float32).reshape(2, -1)
        return model.predict(venv.normalize_obs(flat), deterministic=True)[0]

    for _ in range(40):
        np.testing.assert_allclose(mirror_doorway_observation(obs)[::-1], ref, rtol=0, atol=1e-4)
        act_a, act_b = act(obs), act(ref)
        np.testing.assert_allclose(act_b, mirror_actions(act_a), atol=1e-4)
        obs, out, _ = a.step(act_a)
        ref, out_m, _ = b.step(act_b)
        assert out == out_m
        if out is not None:
            break
    venv.close()


def ns(**kw):
    base = dict(symmetric=True, recurrent=False, time_obs=False, refit_post_obs=None,
                reinit_post_weights=False, init_from=None, no_obs_norm=False)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.mark.parametrize("kw,word", [({"recurrent": True}, "--recurrent"), ({"time_obs": True}, "--time-obs"),
                                     ({"refit_post_obs": 1000}, "--refit-post-obs"),
                                     ({"reinit_post_weights": True}, "--reinit-post-weights"),
                                     ({"no_obs_norm": True}, "--no-obs-norm")])
def test_refuses_incompatible_flags(kw, word):
    with pytest.raises(SystemExit, match=f"--symmetric cannot be combined with {word}"):
        sb3_pair.check_symmetric_args(ns(**kw))
    sb3_pair.check_symmetric_args(ns())
    sb3_pair.check_symmetric_args(ns(symmetric=False, recurrent=True))


def test_cli_refuses_before_any_worker(tmp_path):
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(out), "--task", "onepost",
                        "--symmetric", "--time-obs"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--symmetric cannot be combined with --time-obs" in r.stderr
    assert not (out / "outcomes.jsonl").exists()


@pytest.fixture(scope="module")
def saved_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("symrun")
    venv = onepost_venv(LEFT, 8)
    model = PPO(sym.SymmetricActorCriticPolicy, venv, n_steps=16, batch_size=16, n_epochs=2,
                policy_kwargs={"net_arch": [256, 256]}, device="cpu", seed=0)
    model.learn(32)  # real One-Post rollouts, normalizer updates and gradient steps
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    venv.close()
    return out


def test_save_load_through_stranger_eval_keeps_symmetry(saved_run):
    assert sb3_pair.saved_symmetric(saved_run / "model.zip")
    agent = se.load(str(saved_run))
    assert isinstance(agent.model.policy, sym.SymmetricActorCriticPolicy)
    assert type(agent.venv.obs_rms).__name__ == "RunningMeanStd"  # plain file, any loader reads it
    venv = onepost_venv(RIGHT, 9)
    raw = roll(venv, steps=10)
    venv.close()
    got = np.stack([agent.act(r) for r in raw])
    np.testing.assert_allclose(np.stack([agent.act(r) for r in at_mirror(raw)]), got * ACT_M, atol=1e-5)
    mirrored = se.load(str(saved_run) + "@mirror")  # @mirror of a symmetric policy is itself
    np.testing.assert_allclose(np.stack([mirrored.act(r) for r in raw]), got, atol=1e-5)


def test_fresh_process_loads_through_stranger_eval(saved_run):
    code = ("import sys; sys.path.insert(0, 'scripts/carry3d'); import numpy as np; "
            "assert 'sb3_symmetric' not in sys.modules; import sb3_stranger_eval as se; "
            f"a = se.load({str(saved_run)!r}); "
            "print(type(a.model.policy).__name__, a.act(np.zeros(480, np.float32)).shape)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["SymmetricActorCriticPolicy", "(3,)"]


def test_init_from_kind_must_match(saved_run, tmp_path):
    with pytest.raises(SystemExit, match="add --symmetric"):
        sb3_pair.check_symmetric_args(ns(symmetric=False, init_from=saved_run))
    sb3_pair.check_symmetric_args(ns(init_from=saved_run))
    venv = VecNormalize(sb3_pair.RobotVecEnv(DummyVecEnv([lambda: sb3_pair.PairEnv(
        9, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=LEFT)])))
    PPO("MlpPolicy", venv, n_steps=16, batch_size=16, device="cpu").save(tmp_path / "model.zip")
    venv.close()
    with pytest.raises(SystemExit, match="drop --symmetric"):
        sb3_pair.check_symmetric_args(ns(init_from=tmp_path))
    sb3_pair.check_symmetric_args(ns(symmetric=False, init_from=tmp_path))  # ordinary warm start passes


def test_argument_errors_come_before_the_checkpoint_kind(tmp_path):
    """OP-28: a flag error is reported at parse time even when --init-from has no model.zip."""
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "o"),
                        "--task", "onepost", "--recurrent", "--init-from", str(tmp_path / "nothing"),
                        "--refit-post-obs", "1000"], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and "feed-forward" in r.stderr and "FileNotFoundError" not in r.stderr


def test_resumed_normalizer_stays_mirror_consistent(saved_run):
    venv = VecNormalize.load(str(saved_run / "vecnormalize.pkl"), sb3_pair.RobotVecEnv(DummyVecEnv(
        [lambda: sb3_pair.PairEnv(10, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=RIGHT)])))
    saved = venv.obs_rms.mean.copy(), venv.obs_rms.var.copy()
    sym.mirror_normalizer(venv)
    np.testing.assert_allclose(venv.obs_rms.mean, saved[0], atol=1e-12)
    np.testing.assert_allclose(venv.obs_rms.var, saved[1], atol=1e-12)
    venv.training = True
    roll(venv, steps=10, seed=3)
    idx, sign = sym.obs_mirror(venv.obs_rms.mean.shape[0])
    np.testing.assert_allclose(venv.obs_rms.mean, sign * venv.obs_rms.mean[idx], atol=1e-12)
    np.testing.assert_allclose(venv.obs_rms.var, venv.obs_rms.var[idx], atol=1e-12)
    venv.close()


def test_policy_space_is_whole_frames():
    space = gym.spaces.Box(-np.inf, np.inf, (4 * FRAME_SIZE + 1,), np.float32)
    act = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
    with pytest.raises(ValueError, match="whole"):
        sym.SymmetricActorCriticPolicy(space, act, lambda _: 3e-4)
