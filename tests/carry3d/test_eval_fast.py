"""Evaluator speed-ups must not change a single number: FastActor vs model.predict, bit for bit."""
import copy
import sys

import numpy as np
import pytest

sys.path.insert(0, "scripts/carry3d")


def _tiny(tmp_path, time_obs=False, frame_history=None):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_pair import PairEnv, RobotVecEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    venv = VecNormalize(RobotVecEnv(DummyVecEnv([lambda: PairEnv(
        3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, time_obs=time_obs,
        frame_history=frame_history)])))
    model = PPO("MlpPolicy", venv, n_steps=64, batch_size=64, n_epochs=2, device="cpu", seed=0)
    model.learn(64)
    model.save(tmp_path / "model.zip")
    venv.save(str(tmp_path / "vecnormalize.pkl"))
    return str(tmp_path)


def _rows(agent, n=300, seed=0):
    from cocarry.env import FRAME_SIZE

    dim = agent.frame_history * FRAME_SIZE + int(agent.time_obs)
    rng = np.random.default_rng(seed)
    # wide spread: some inputs hit the normalizer's clip and some actions hit the [-1, 1] action clip
    return (rng.standard_normal((n, dim)) * rng.choice([0.1, 1.0, 50.0], (n, 1))).astype(np.float32)


@pytest.mark.parametrize("time_obs,frames,mirror", [(False, None, False), (True, 8, True)])
def test_fast_actions_are_bitwise_the_predict_actions(tmp_path, time_obs, frames, mirror):
    import sb3_stranger_eval as se

    spec = _tiny(tmp_path, time_obs, frames) + ("@mirror" if mirror else "")
    slow, fast = se.load(spec), se.load(spec)
    assert se.enable_fast_act(fast) and slow.fast is None
    # make some actions leave [-1, 1] so the clip is exercised
    import torch
    for ag in (slow, fast):
        with torch.no_grad():
            ag.model.policy.action_net.weight.mul_(300.0)
    rows = _rows(slow)
    a_slow = np.stack([slow.act(r) for r in rows])
    a_fast = np.stack([fast.act(r) for r in rows])
    assert a_slow.dtype == a_fast.dtype and a_slow.shape == a_fast.shape
    assert np.array_equal(a_slow, a_fast)
    assert (np.abs(a_slow) == 1.0).any() and (np.abs(a_slow) < 1.0).any()
    for r in rows[:20]:  # the normalizer alone, too
        assert np.array_equal(slow.venv.normalize_obs(r), fast.fast.normalize(r))


def test_fast_actor_leaves_sampling_to_predict(tmp_path):
    import torch

    import onepost_eval as oe
    import sb3_stranger_eval as se

    spec = _tiny(tmp_path)
    slow, fast = se.load(spec), se.load(spec)
    se.enable_fast_act(fast)
    for ag in (slow, fast):
        oe.set_sampling(ag, 0.3)
    rows = _rows(slow, 50)
    torch.manual_seed(5)
    a_slow = np.stack([slow.act(r) for r in rows])
    torch.manual_seed(5)
    a_fast = np.stack([fast.act(r) for r in rows])
    assert np.array_equal(a_slow, a_fast)


def test_enable_fast_act_refuses_what_it_cannot_copy(tmp_path):
    import sb3_stranger_eval as se

    ag = se.load(_tiny(tmp_path))
    rec = copy.copy(ag)
    rec.recurrent = True
    assert not se.enable_fast_act(rec) and rec.fast is None
    assert not se.enable_fast_act(object())
    hooked = se.load(str(tmp_path))
    hooked.model.policy.action_net.register_forward_hook(lambda *a: None)
    assert not se.enable_fast_act(hooked) and hooked.fast is None
    # a loaded agent's training-side default is unchanged: no fast path unless an evaluator asks
    assert se.load(str(tmp_path)).fast is None
