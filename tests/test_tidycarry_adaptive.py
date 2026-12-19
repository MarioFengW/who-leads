"""Adaptive-robot pieces: long Reader, mirrored self-play seats, guess targets, the guess head."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs
from who_leads.envs.tidycarry.obs import OBS_DIM
from who_leads.envs.tidycarry.params import Params

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import train_ppo as tp  # noqa: E402


def _rows(rng, n=2):
    return rng.normal(size=(n, OBS_DIM)).astype(np.float32), rng.normal(size=(n, 3)).astype(
        np.float32)


def test_long_reader_windows():
    r = tp.Reader(2, long=3)
    assert r.dim == 5 * tp.TOUCH_DIM and tp.policy_obs_dim(2, 3) == OBS_DIM + 1 + r.dim
    rng = np.random.default_rng(0)
    pushed = []
    for _ in range(80):
        o, a = _rows(rng)
        a = np.clip(a, -1, 1)
        r.push(o, a)
        pushed.append(np.concatenate((o[:, tp.TOUCH], a), axis=1))
    newest = np.array(pushed[::-1])  # (80, 2, TOUCH_DIM), most recent first
    f = r.features().reshape(2, 5, tp.TOUCH_DIM)
    assert np.allclose(f[:, 0], newest[0:5].mean(0), atol=1e-6)  # short: last 0.2 s
    assert np.allclose(f[:, 1], newest[5:10].mean(0), atol=1e-6)
    assert np.allclose(f[:, 2], newest[0:25].mean(0), atol=1e-6)  # long: last 1 s
    assert np.allclose(f[:, 4], newest[50:75].mean(0), atol=1e-6)  # long: 2-3 s ago
    only_long = tp.Reader(0, long=2)
    assert only_long.features().shape == (2, 2 * tp.TOUCH_DIM)
    assert tp.make_reader({"reader": 0}) is None
    assert tp.make_reader({"reader": 5, "reader_long": 4}).dim == 9 * tp.TOUCH_DIM
    assert tp.make_reader(argparse.Namespace(reader=5)).dim == 5 * tp.TOUCH_DIM  # old configs


def test_mirrored_learner_input_matches_the_mirrored_world():
    """mirror_policy_obs of what a robot sees == what it sees when the whole history is mirrored."""
    rng = np.random.default_rng(1)
    plain, flipped = tp.Reader(3, long=2), tp.Reader(3, long=2)
    for _ in range(60):
        o, a = _rows(rng)
        plain.push(o, a)
        flipped.push(mirror_obs(o), mirror_action(a))
    base = np.concatenate((rng.normal(size=(2, OBS_DIM)), np.full((2, 1), 0.7)), 1).astype(
        np.float32)
    got = tp.mirror_policy_obs(plain.obs(base))
    want = flipped.obs(mirror_obs(base))
    assert np.allclose(got, want, atol=1e-6)
    assert np.allclose(tp.mirror_policy_obs(got), plain.obs(base), atol=1e-6)  # involution


def test_partner_action_in_my_frame_moves_the_bar_with_me():
    """If robot 1 executes my action turned into its frame, both push the bar the same way: the
    bar goes where I asked and the grip barely strains."""
    assert np.allclose(tp.partner_in_my_frame(np.array([0.5, -0.2, 0.3])), [-0.5, 0.2, 0.3])
    assert np.allclose(tp.partner_in_my_frame(np.array([0.5, -0.2, 0.3]), True), [-0.5, -0.2, -0.3])
    params = Params(wrist_noise_force=0.0, wrist_noise_moment=0.0)
    env = TidyCarryEnv("T1", params)
    obs, _ = env.reset(scene=tp.make_scene("empty-short", 3, params))
    mine = np.array([0.0, 0.6, 0.0], np.float32)  # sideways, to my left
    for _ in range(25):
        partner = mine * tp.PARTNER_FRAME  # the same push, in robot 1's frame (frame map is +-1)
        assert np.allclose(tp.partner_in_my_frame(partner), mine)
        obs, _, term, trunc, info = env.step(np.stack([mine, partner]))
        assert not term, info["outcome"]
    assert np.linalg.norm(obs[0, 20:23]) < 10.0  # wrist force (N): nobody fights


def test_window_targets():
    pytest.importorskip("stable_baselines3")
    from who_leads.envs.tidycarry.guess import window_targets

    acts = np.arange(6, dtype=np.float32).reshape(6, 1, 1).repeat(3, axis=2)  # value = step
    dones = np.zeros((6, 1), bool)
    dones[2] = True  # trip ends after step 2
    tgt, mask = window_targets(acts, dones, ahead=3)
    assert np.allclose(tgt[:, 0, 0], [1.0, 1.5, 2.0, 4.0, 4.5, 5.0])
    assert mask[:, 0].tolist() == [True, True, True, True, False, False]  # 4, 5: run past the end


def _parse(argv):
    cap = {}
    orig = argparse.ArgumentParser.parse_args

    def grab(self, *x, **k):
        cap["a"] = orig(self, ["--output-dir", "/unused", *argv])
        raise SystemExit

    argparse.ArgumentParser.parse_args = grab
    try:
        tp.main()
    except SystemExit:
        pass
    finally:
        argparse.ArgumentParser.parse_args = orig
    return cap["a"]


class _Conn:
    def __init__(self, actions):
        self.actions, self.sent, self.n = actions, [], 0

    def recv(self):
        self.n += 1
        if self.n == 1:
            return ("reset", None)
        if self.n - 2 >= len(self.actions):
            raise EOFError
        return ("step", self.actions[self.n - 2](self.sent[-1]))

    def send(self, x):
        self.sent.append(x)


def _lane(argv, actions):
    conn = _Conn(actions)
    with pytest.raises(EOFError):
        tp._worker_body(conn, 0, _parse(argv))
    return conn.sent


def test_self_mirror_seat_plays_in_the_mirrored_world():
    """With --self-mirror 1 one seat sees the mirrored world and its action is mirrored back:
    feeding it the mirrored actions reproduces the plain lane exactly (scene, physics, Reader,
    guess targets), with only that seat's view (and guess) mirrored."""
    rng = np.random.default_rng(5)
    plan = [rng.uniform(-1, 1, (2, 3)).astype(np.float32) for _ in range(40)]
    base = ["--scenes", "T1", "--reader", "2", "--reader-long", "1", "--lanes", "1"]
    plain = _lane(base, [lambda _, a=a: a for a in plan])
    flip_seat = {}

    def mirrored_step(a):
        def f(last):
            obs = last if isinstance(last, np.ndarray) else last[0]
            if "s" not in flip_seat:
                ref = plain[0]
                flip_seat["s"] = int(np.argmax([np.abs(obs[i] - ref[i]).max() for i in range(2)]))
            b = a.copy()
            b[flip_seat["s"]] = mirror_action(b[flip_seat["s"]])
            return b
        return f

    mirrored = _lane(base + ["--self-mirror", "1"], [mirrored_step(a) for a in plan])
    m = flip_seat["s"]
    for p, q in zip(plain, mirrored, strict=True):
        po, qo = (p, q) if isinstance(p, np.ndarray) else (p[0], q[0])
        assert np.allclose(qo[1 - m], po[1 - m], atol=1e-5)
        assert np.allclose(qo[m], tp.mirror_policy_obs(po[m]), atol=1e-5)
        if not isinstance(p, np.ndarray):
            assert p[1] == pytest.approx(q[1], abs=1e-6)  # same reward
            assert np.allclose(q[6][1 - m], p[6][1 - m], atol=1e-6)
            assert np.allclose(q[6][m], mirror_action(p[6][m]), atol=1e-6)


def test_self_play_guess_targets_are_the_other_seat():
    a = np.array([[0.2, -0.4, 0.6], [0.9, 0.1, -0.3]], np.float32)
    sent = _lane(["--scenes", "T1", "--lanes", "1"], [lambda _: a])
    g = sent[1][6]
    assert np.allclose(g[0], tp.partner_in_my_frame(a[1])) and np.allclose(
        g[1], tp.partner_in_my_frame(a[0]))


def test_bad_self_mirror_refused():
    with pytest.raises(SystemExit):
        tp.check_partner_args(argparse.Namespace(lanes=2, pool="", pool_lanes=0, scripted="",
                                                 scripted_lanes=0, pool_mirror=0.0,
                                                 self_mirror=1.5))


# --- the guess head (needs stable-baselines3) ---------------------------------------------------


def test_guess_head_learns_an_aligned_target(tmp_path):
    """The aux phase pairs each rollout row with the target logged at the step that row's action
    was taken: a target equal to the row's own observation is learnable (r2 near 1); an
    off-by-one would make it noise."""
    pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

    from who_leads.envs.tidycarry.guess import GuessPolicy, GuessPPO

    class Noise(gym.Env):
        observation_space = gym.spaces.Box(-1, 1, (4,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            self.t = 0
            return self.observation_space.sample(), {}

        def step(self, action):
            self.t += 1
            return self.observation_space.sample(), 0.0, self.t >= 50, False, {}

    class Log(VecEnvWrapper):
        def __init__(self, venv):
            super().__init__(venv)
            self.log = []

        def reset(self):
            self.last = self.venv.reset()
            return self.last

        def step_wait(self):
            obs, r, d, info = self.venv.step_wait()
            self.log.append((self.last[:, :3].copy(), d.copy()))
            self.last = obs
            return obs, r, d, info

    venv = Log(DummyVecEnv([Noise, Noise]))
    model = GuessPPO(GuessPolicy, venv, n_steps=256, batch_size=128, n_epochs=4,
                     guess_coef=1.0, guess_ahead=1, guess_epochs=30,
                     guess_log=lambda: venv.log[-256:], seed=0, verbose=0)
    model.learn(256 * 2 * 3)
    out = model.train_guess()
    assert out["guess/r2"] > 0.9, out
    model.save(tmp_path / "g.zip")
    back = PPO.load(tmp_path / "g.zip", device="cpu")
    assert isinstance(back.policy, GuessPolicy) and hasattr(back.policy, "guess_net")
    o = np.zeros((1, 4), np.float32)
    assert np.allclose(back.predict(o, deterministic=True)[0],
                       model.predict(o, deterministic=True)[0])
