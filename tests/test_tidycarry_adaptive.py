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


def _noise_venv(seed: int, log: bool = False):
    """Two envs of random observations whose Boxes are seeded (Env.reset does not seed them), so
    every run sees the same numbers. log=True also keeps, per step, each row's first 3
    observation values as the partner action (`.log`): a target the guess head can learn."""
    import gymnasium as gym
    from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

    class Noise(gym.Env):
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

        def __init__(self):
            self.observation_space = gym.spaces.Box(-1, 1, (4,), np.float32, seed=seed)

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

    venv = DummyVecEnv([Noise, Noise])
    return Log(venv) if log else venv


def test_guess_phase_keeps_the_policy_with_the_clone_term():
    """Without the clone term the guess phase moves the robot's actions (the Dec 19 collapse);
    with it the policy stays close (small KL) and the guess is still learned.
    Set up like a trained policy: action head at gain 1 and std 0.3 (SB3 starts at gain 0.01 and
    std 1, where the mean barely moves and the clone term barely pulls, so both drifts were noise
    of ~1e-4 and the ratio hovered near the bar), a learnable target, and the first guess phase
    (the head learns from scratch). Observation seeds 0-9: drift ratio 0.07-0.12 (free drift
    0.38-0.46), KL ratio 0.002-0.003."""
    pytest.importorskip("stable_baselines3")
    import torch as th

    from who_leads.envs.tidycarry.guess import GuessPolicy, GuessPPO

    out = {}
    for clone in (0.0, 1.0):
        venv = _noise_venv(0, log=True)
        model = GuessPPO(GuessPolicy, venv, n_steps=256, batch_size=128, n_epochs=1,
                         guess_coef=1.0, guess_ahead=1, guess_epochs=40, guess_clone=clone,
                         guess_log=None, seed=0, verbose=0)
        th.manual_seed(0)
        th.nn.init.orthogonal_(model.policy.action_net.weight, gain=1.0)
        with th.no_grad():
            model.policy.log_std.fill_(np.log(0.3))
        model.learn(256 * 2)  # one rollout and PPO update; no guess phase yet (no log)
        model.guess_log = lambda venv=venv: venv.log[-256:]
        x = th.as_tensor(model.rollout_buffer.observations.reshape(-1, 4))
        with th.no_grad():
            before = model.policy.get_distribution(x).distribution.mean.clone()
        res = model.train_guess()
        with th.no_grad():
            after = model.policy.get_distribution(x).distribution.mean
        out[clone] = (res["guess/kl"], float((after - before).abs().max()), res["guess/r2"])
    assert out[0.0][1] > 0.2, out  # without the clone term the actions do move
    assert out[1.0][0] < 0.1 * out[0.0][0], out
    assert out[1.0][1] < 0.3 * out[0.0][1], out
    assert out[1.0][2] > 0.9, out  # and the guess is still learned


def test_shuffle_targets_is_a_seeded_permutation():
    """The control's shuffle: the same rows in another order, the same order for the same seed,
    another for another seed or the next phase (the generator moves on), input left alone."""
    pytest.importorskip("stable_baselines3")
    from who_leads.envs.tidycarry.guess import shuffle_targets

    tgt = np.random.default_rng(0).normal(size=(200, 3)).astype(np.float32)
    keep = tgt.copy()
    rng = np.random.default_rng(7)
    first, second = shuffle_targets(tgt, rng), shuffle_targets(tgt, rng)
    assert np.array_equal(tgt, keep)
    for out in (first, second):
        assert out.shape == tgt.shape and out.dtype == tgt.dtype
        assert np.array_equal(np.unique(out, axis=0), np.unique(tgt, axis=0))  # same rows ...
        assert np.mean(np.all(out == tgt, axis=1)) < 0.05  # ... nearly all of them moved
    assert np.array_equal(shuffle_targets(tgt, np.random.default_rng(7)), first)
    assert not np.array_equal(shuffle_targets(tgt, np.random.default_rng(8)), first)
    assert not np.array_equal(second, first)


def test_shuffle_generator_is_its_own_stream():
    """The shuffle's generator shares no state with the lanes' generators (lanes.py: scenes
    [seed, lane], partners [seed, lane, 77]; a plain default_rng(seed) would equal lane 0's) for
    lanes 0-63, nor with default_rng(seed), and the same run seed gives the same shuffles."""
    pytest.importorskip("stable_baselines3")
    from who_leads.envs.tidycarry.guess import shuffle_rng, shuffle_targets

    def first(rng):
        return tuple(rng.integers(2**63, size=4))

    for seed in (0, 1, 3, 42, 50, 101):
        mine = first(shuffle_rng(seed))
        others = {first(np.random.default_rng(seed))}
        for lane in range(64):
            others.add(first(np.random.default_rng([seed, lane])))
            others.add(first(np.random.default_rng([seed, lane, 77])))
        # default_rng(seed) is lane 0's [seed, 0] (trailing zeros do not count): 128 streams
        assert len(others) == 2 * 64 and mine not in others, seed
        tgt = np.arange(300.0).reshape(100, 3)
        a, b = shuffle_rng(seed), shuffle_rng(seed)
        for _ in range(3):  # phase after phase
            assert np.array_equal(shuffle_targets(tgt, a), shuffle_targets(tgt, b))


def _guess_phase(seed: int, clone: float, shuffle: bool) -> dict:
    """The setup of the clone-term test above (gain-1 action head, std 0.3, learnable target, the
    first guess phase), with or without the shuffle. Also returns r2 against the true targets
    (with --guess-ahead 1 the target of a row is its own first 3 observation values) and the
    number of optimizer steps the phase took."""
    import torch as th

    from who_leads.envs.tidycarry.guess import GuessPolicy, GuessPPO

    venv = _noise_venv(seed, log=True)
    model = GuessPPO(GuessPolicy, venv, n_steps=256, batch_size=128, n_epochs=1,
                     guess_coef=1.0, guess_ahead=1, guess_epochs=40, guess_clone=clone,
                     guess_shuffle=shuffle, guess_log=None, seed=0, verbose=0)
    th.manual_seed(0)
    th.nn.init.orthogonal_(model.policy.action_net.weight, gain=1.0)
    with th.no_grad():
        model.policy.log_std.fill_(np.log(0.3))
    model.learn(256 * 2)  # one rollout and PPO update; no guess phase yet (no log)
    model.guess_log = lambda: venv.log[-256:]
    x = th.as_tensor(model.rollout_buffer.observations.reshape(-1, 4))
    with th.no_grad():
        before = model.policy.get_distribution(x).distribution.mean.clone()
    steps = 0
    step = model.policy.optimizer.step

    def counted(*a, **k):
        nonlocal steps
        steps += 1
        return step(*a, **k)

    model.policy.optimizer.step = counted
    res = model.train_guess()
    with th.no_grad():
        after = model.policy.get_distribution(x).distribution.mean
        true = x[:, :3]
        err = float(((model.policy.guess(x) - true) ** 2).sum(dim=1).mean())
    var = float(true.var(dim=0, unbiased=False).sum())
    return {"kl": res["guess/kl"], "drift": float((after - before).abs().max()),
            "r2": res["guess/r2"], "r2_true": 1.0 - err / var, "steps": steps,
            "shuffle": res["guess/shuffle"]}


def test_guess_shuffle_learns_nothing_about_the_partner():
    """With the targets shuffled the head learns nothing about the row it sees: r2 against the
    true targets near 0 (unshuffled it is above 0.9), in the same number of optimizer steps, and
    the clone term holds the policy by the same ratios as in the clone-term test. Observation
    seeds 0-9: r2 against the true targets -0.088 to 0.130 shuffled (a linear fit to noise on 512
    rows), 0.9975-0.9980 unshuffled; logged r2 (against the shuffled targets) 0.006-0.015; drift
    ratio 0.07-0.16, KL ratio 0.003-0.007. The shuffled phase moves the actions less when free
    (0.10-0.20, unshuffled 0.38-0.46), so that bar is lower here."""
    pytest.importorskip("stable_baselines3")
    plain = _guess_phase(0, 1.0, False)
    free, held = _guess_phase(0, 0.0, True), _guess_phase(0, 1.0, True)
    assert plain["r2_true"] > 0.9 and plain["shuffle"] == 0, plain
    for out in (free, held):
        assert abs(out["r2_true"]) < 0.2 and out["r2"] < 0.05 and out["shuffle"] == 1, out
        assert out["steps"] == plain["steps"] == 40 * 4, (out, plain)  # 512 rows / 128, 40 epochs
    assert free["drift"] > 0.05, free  # without the clone term the actions do move
    assert held["kl"] < 0.1 * free["kl"], (held, free)
    assert held["drift"] < 0.3 * free["drift"], (held, free)


def test_guess_shuffle_refused_without_the_guess_head():
    base = dict(lanes=2, pool="", pool_lanes=0, scripted="", scripted_lanes=0, pool_mirror=0.0,
                self_mirror=0.0, reader=0, reader_long=0, guess_ahead=25, guess_shuffle=True)
    with pytest.raises(SystemExit, match="guess-shuffle"):
        tp.check_partner_args(argparse.Namespace(**base, guess_coef=0.0))
    tp.check_partner_args(argparse.Namespace(**base, guess_coef=0.5))


# --- warm starts keep every trained input where it was -----------------------------------------


def _pre_activation(W, mean, var, x):
    return W @ ((x - mean) / np.sqrt(var + 1e-8))


@pytest.mark.parametrize("src,new", [((0, 1), (1, 1)), ((5, 0), (5, 5)), ((0, 0), (2, 3)),
                                     ((2, 1), (3, 2)), ((5, 5), (5, 5))])
def test_input_map_keeps_the_first_layer_output(src, new):
    """With the old columns moved by input_map and zero columns for new windows, the first layer
    sees exactly what it saw before, on the same touch history."""
    rng = np.random.default_rng(7)
    n_old = tp.policy_obs_dim(*src)
    W, mean, var = rng.normal(size=(8, n_old)), rng.normal(size=n_old), rng.uniform(.5, 2, n_old)
    imap = tp.input_map(src, new)
    n_new = tp.policy_obs_dim(*new)
    W2, mean2, var2 = np.zeros((8, n_new)), np.zeros(n_new), np.ones(n_new)
    W2[:, imap], mean2[imap], var2[imap] = W, mean, var
    r_old, r_new = tp.Reader(src[0], long=src[1]), tp.Reader(new[0], long=new[1])
    base = np.concatenate((rng.normal(size=(2, OBS_DIM)), np.full((2, 1), .3)), 1)
    for _ in range(150):
        o, a = _rows(rng)
        r_old.push(o, a)
        r_new.push(o, a)
    assert np.allclose(_pre_activation(W, mean, var, r_old.obs(base)[0]),
                       _pre_activation(W2, mean2, var2, r_new.obs(base)[0]), atol=1e-9)
    if src[0] == new[0] or src[1] == 0:  # long windows appended (or none): old columns stay put
        assert np.array_equal(imap, np.arange(n_old))


@pytest.mark.parametrize("src,new", [((2, 0), (1, 0)), ((0, 2), (2, 0)), ((1, 1), (2, 0))])
def test_input_map_refuses_dropping_or_relabelling_windows(src, new):
    with pytest.raises(SystemExit, match="Reader layout"):
        tp.input_map(src, new)


@pytest.mark.parametrize("bad", [dict(guess_ahead=0), dict(guess_ahead=-3),
                                 dict(guess_coef=-0.5), dict(guess_coef=float("nan")),
                                 dict(guess_coef=float("inf")), dict(reader=-1),
                                 dict(reader_long=-2)])
def test_bad_adaptive_settings_refused(bad):
    a = argparse.Namespace(lanes=2, pool="", pool_lanes=0, scripted="", scripted_lanes=0,
                           pool_mirror=0.0, self_mirror=0.0, reader=0, reader_long=0,
                           guess_coef=0.0, guess_ahead=25)
    vars(a).update(bad)
    with pytest.raises(SystemExit):
        tp.check_partner_args(a)


def test_window_targets_refuses_empty_window():
    pytest.importorskip("stable_baselines3")
    from who_leads.envs.tidycarry.guess import window_targets

    with pytest.raises(ValueError):
        window_targets(np.zeros((4, 1, 3)), np.zeros((4, 1), bool), 0)


def _train_source(out: Path, extra: list[str]) -> Path:
    import subprocess

    subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out), "--lanes",
                    "1", "--scenes", "empty-short", "--n-steps", "64", "--batch-size", "128",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "256", "--seed", "1",
                    "--torch-threads", "1", *extra], check=True, capture_output=True)
    return out / "model.zip"


def _copy_without_cmd(model: Path, dest: Path) -> Path:
    import shutil

    dest.mkdir()
    for name in ("model.zip", "vecnormalize.pkl"):
        shutil.copy(model.parent / name, dest / name)
    return dest / "model.zip"


def _acts_like(source: Path, src_layout: tuple[int, int], argv: list[str]) -> None:
    """Warm-start a fresh model from `source` with `argv`; it must pick the source's action on
    the same touch history."""
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from who_leads.envs.tidycarry.guess import GuessPolicy

    a = _parse(["--init-from", str(source), *argv])
    warm = tp.warm_start_normalizer(a)
    n_new = tp.policy_obs_dim(a.reader, a.reader_long)

    class Box(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (n_new,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    kw = dict(policy_kwargs={"net_arch": [256, 256]}, seed=3, device="cpu")
    model = PPO(GuessPolicy if a.guess_coef else "MlpPolicy", DummyVecEnv([Box]), **kw)
    tp.warm_start_policy(model, a, warm)
    old_model, old_norm, _ = tp.load_partner(str(source))
    old_reader = tp.Reader(src_layout[0], long=src_layout[1])
    new_reader = tp.make_reader(a) or tp.Reader(0)
    rng = np.random.default_rng(2)
    for _ in range(60):
        o, act = _rows(rng)
        old_reader.push(o, act)
        new_reader.push(o, act)
    base = np.concatenate((rng.normal(size=(2, OBS_DIM)), np.full((2, 1), .5)), 1).astype(
        np.float32)
    a_old = old_model.predict(old_norm.normalize_obs(old_reader.obs(base)[:1]),
                              deterministic=True)[0]
    a_new = model.predict(warm["norm"].normalize_obs(new_reader.obs(base)[:1]),
                          deterministic=True)[0]
    assert np.allclose(a_old, a_new, atol=1e-6), (a_old, a_new)


@pytest.mark.parametrize("src,new", [((0, 1), ["--reader", "1", "--reader-long", "1",
                                               "--guess-coef", "0.5"]),
                                     ((2, 0), ["--reader", "2", "--reader-long", "2"])])
def test_warm_start_acts_exactly_like_the_source(tmp_path, src, new):
    """A real checkpoint warm-started into a wider Reader layout (and a guess head) picks the same
    deterministic action on the same touch history."""
    pytest.importorskip("stable_baselines3")
    model = _train_source(tmp_path / "src", ["--reader", str(src[0]), "--reader-long", str(src[1])])
    _acts_like(model, src, new)


def test_warm_start_keeps_the_saved_normalizer(tmp_path, monkeypatch):
    """A continuation must see its inputs scaled as in training: the saved sample counts stay
    (a cap of 1e4 let the first rollouts overwrite the statistics and a frozen 16M policy fell
    from ~40% to ~5% success). --warm-norm-count N caps them only when asked; bad N is refused."""
    import pickle

    pytest.importorskip("stable_baselines3")
    model = _train_source(tmp_path / "src", ["--reader", "1"])
    with open(model.parent / "vecnormalize.pkl", "rb") as f:
        saved = pickle.load(f)
    load = pickle.load

    def big_counts(f):  # a long run: counts far above the old 1e4 cap
        norm = load(f)
        norm.obs_rms.count, norm.ret_rms.count = 2.5e7, 1.6e7
        return norm

    monkeypatch.setattr(pickle, "load", big_counts)
    warm = tp.warm_start_normalizer(_parse(["--init-from", str(model), "--reader", "1"]))
    assert warm["norm"].obs_rms.count == 2.5e7 and warm["norm"].ret_rms.count == 1.6e7
    assert np.array_equal(warm["norm"].obs_rms.mean, saved.obs_rms.mean)
    capped = tp.warm_start_normalizer(_parse(["--init-from", str(model), "--reader", "1",
                                              "--warm-norm-count", "1e4"]))
    assert capped["norm"].obs_rms.count == 1e4 and capped["norm"].ret_rms.count == 1e4
    for bad in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit, match="warm-norm-count"):
            tp.check_adaptive_args(_parse(["--warm-norm-count", bad]))


def test_copied_checkpoint_needs_its_layout(tmp_path):
    """Without cmd.txt the width cannot tell short windows from long ones: a Reader source needs
    --init-layout (checked against cmd.txt when there is one); a base-only copy needs nothing."""
    pytest.importorskip("stable_baselines3")
    model = _train_source(tmp_path / "src", ["--reader-long", "1"])
    copy = _copy_without_cmd(model, tmp_path / "copy")
    with pytest.raises(SystemExit, match="init-layout"):
        tp.warm_start_normalizer(_parse(["--init-from", str(copy), "--reader", "1"]))
    _acts_like(copy, (0, 1), ["--init-layout", "0,1", "--reader", "1", "--reader-long", "1"])
    with pytest.raises(SystemExit, match="disagrees"):
        tp.warm_start_normalizer(_parse(["--init-from", str(model), "--init-layout", "1,0",
                                         "--reader", "1"]))
    plain = _copy_without_cmd(_train_source(tmp_path / "plain", []), tmp_path / "plain_copy")
    _acts_like(plain, (0, 0), ["--reader", "1", "--reader-long", "1"])


@pytest.mark.parametrize("where", ["model.zip", "checkpoints/model_256_steps.zip"])
def test_training_into_the_source_folder_is_refused(tmp_path, where):
    """--output-dir equal to the warm start's (or a pool partner's) run folder is refused before
    anything is written: the source model, normalizer and cmd.txt stay intact and its lineage
    still resolves."""
    pytest.importorskip("stable_baselines3")
    import subprocess

    import lineage as lin

    run = tmp_path / "src"
    _train_source(run, ["--reader-long", "1", "--checkpoint-every", "256"])
    before = {f: f.read_bytes() for f in run.rglob("*") if f.is_file()}
    src = run / where
    assert src.exists()
    for extra in (["--init-from", str(src)], ["--pool", f"x={src}", "--pool-lanes", "1"]):
        r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir",
                            str(tmp_path / "src"), "--lanes", "2", "--reader", "1",
                            "--reader-long", "1", "--robot-steps", "128", *extra],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "run folder" in r.stderr, r.stderr[-500:]
    after = {f: f.read_bytes() for f in run.rglob("*") if f.is_file()}
    assert after == before
    lin.lineage.cache_clear()
    assert lin.lineage(str(run / "model.zip"))["root"] == "s1/L1"
    tp.check_output_dir(_parse(["--init-from", str(src)]))  # elsewhere: fine


@pytest.mark.parametrize("where", ["model.zip", "checkpoints/model_256_steps.zip"])
def test_training_into_a_symlinked_source_folder_is_refused(tmp_path, where):
    """An export folder of file symlinks back to the source run: training into the source folder
    from the export (warm start or pool partner) is refused; the originals stay byte-identical."""
    pytest.importorskip("stable_baselines3")
    import subprocess

    run = tmp_path / "src"
    _train_source(run, ["--checkpoint-every", "256"])
    before = {f: f.read_bytes() for f in run.rglob("*") if f.is_file()}
    export = tmp_path / "export"
    (export / "checkpoints").mkdir(parents=True)
    names = [where, where.replace("model", "vecnormalize").replace(".zip", ".pkl"), "cmd.txt"]
    for name in names:
        (export / name).symlink_to(run / name)
    for extra in (["--init-from", str(export / where)],
                  ["--pool", f"x={export / where}", "--pool-lanes", "1"]):
        r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(run),
                            "--lanes", "2", "--reader", "1", "--robot-steps", "128", *extra],
                           capture_output=True, text=True)
        assert r.returncode != 0 and "run folder" in r.stderr, r.stderr[-500:]
    assert {f: f.read_bytes() for f in run.rglob("*") if f.is_file()} == before


# --- exploration noise: logged, set and bounded; the mean action never moves ---------------------


def test_guess_shuffle_run_is_repeatable_and_logged(tmp_path):
    """A short run with --guess-shuffle finishes and marks its guess rows guess/shuffle = 1; the
    same command twice gives the same outcomes, progress.csv (bar the clock) and weights."""
    pytest.importorskip("stable_baselines3")
    import csv
    import json

    import torch as th
    from stable_baselines3 import PPO

    flags = ["--guess-coef", "0.5", "--guess-ahead", "5", "--guess-shuffle", "--robot-steps",
             "384", "--log-every", "64"]
    runs = [_train_source(tmp_path / name, flags).parent for name in ("a", "b")]
    clock = {"time/fps", "time/time_elapsed"}

    def rows(run):
        with open(run / "progress.csv") as f:
            prog = [{k: v for k, v in r.items() if k not in clock and not k.startswith("speed/")}
                    for r in csv.DictReader(f)]
        trips = [json.loads(x) for x in (run / "outcomes.jsonl").read_text().splitlines()]
        for t in trips:
            t.pop("elapsed_s")
        return prog, trips

    (prog, trips), (prog_b, trips_b) = rows(runs[0]), rows(runs[1])
    guessed = [r for r in prog if r.get("guess/loss")]
    assert guessed and all(r["guess/shuffle"] == "1" for r in guessed), prog
    assert prog == prog_b and trips == trips_b
    sa, sb = (PPO.load(str(r / "model.zip"), device="cpu").policy.state_dict() for r in runs)
    assert sa.keys() == sb.keys() and all(th.equal(sa[k], sb[k]) for k in sa)


def _stds(model: Path) -> np.ndarray:
    from stable_baselines3 import PPO

    return PPO.load(str(model), device="cpu").policy.log_std.detach().exp().numpy()


def _std_rows(run: Path) -> np.ndarray:
    import csv

    with open(run / "progress.csv") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r[f"train/std_{n}"]) for n in tp.ACTION_NAMES] for r in rows])


def test_progress_logs_the_noise_of_each_action(tmp_path):
    """Every progress.csv row, from the first, has the noise of forward, left and turn."""
    pytest.importorskip("stable_baselines3")
    model = _train_source(tmp_path / "src", [])
    stds = _std_rows(model.parent)
    assert len(stds) >= 2 and np.all(np.isfinite(stds)) and np.all(stds > 0), stds
    assert np.allclose(stds[0], 1.0)  # SB3 starts every action at log_std 0


def test_std_set_with_and_without_warm_start(tmp_path):
    """--std-set gives the noise asked for (standard deviations, not logs), on a fresh model and
    on a warm start (set after the warm start's weights are loaded). --lr 0 keeps it there."""
    pytest.importorskip("stable_baselines3")
    want = [0.2, 0.4, 0.1]
    flags = ["--std-set", "0.2,0.4,0.1", "--lr", "0"]
    fresh = _train_source(tmp_path / "fresh", flags)
    warm = _train_source(tmp_path / "warm", ["--init-from", str(fresh), "--std-set", "1,2,3",
                                             "--lr", "0"])
    warm2 = _train_source(tmp_path / "warm2", ["--init-from", str(warm), *flags])
    assert np.allclose(_stds(fresh), want, rtol=1e-6)
    assert np.allclose(_stds(warm), [1, 2, 3], rtol=1e-6)
    assert np.allclose(_stds(warm2), want, rtol=1e-6)
    assert np.allclose(_std_rows(warm2.parent), want, rtol=1e-6)  # what the lanes acted with


def test_std_max_bounds_the_noise_through_updates_and_guess_phases(tmp_path):
    """--std-max 0.5 from a noise above the cap (--std-set 1,2,1), with a strong entropy bonus
    that pushes the noise up every update: the lanes never act with more than 0.5, and the saved
    model ends at or below it, also with the guess phase on."""
    pytest.importorskip("stable_baselines3")
    run = tmp_path / "cap"
    model = _train_source(run, ["--std-set", "1.0,2.0,1.0", "--std-max", "0.5",
                                "--ent-coef", "1.0", "--lr", "1e-3", "--guess-coef", "0.5",
                                "--robot-steps", "384"])
    rows = _std_rows(run)
    assert len(rows) >= 3, rows  # three rollouts: rows 2 and 3 follow a PPO update + guess phase
    assert np.all(rows <= 0.5 + 1e-6), rows
    assert np.all(_stds(model) <= 0.5 + 1e-6), _stds(model)


def test_std_flags_leave_the_mean_action_alone(tmp_path):
    """The same warm start with and without --std-set / --std-max picks identical deterministic
    actions on a fixed batch of inputs; only the noise differs."""
    pytest.importorskip("stable_baselines3")
    import gymnasium as gym
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    source = _train_source(tmp_path / "src", [])
    n = tp.policy_obs_dim(0, 0)

    class Box(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    x = np.random.default_rng(4).normal(size=(32, n)).astype(np.float32)
    acts, noise, params = [], [], []
    for extra in ([], ["--std-set", "0.2,3.0,0.1", "--std-max", "0.5"]):
        a = _parse(["--init-from", str(source), *extra])
        model = PPO("MlpPolicy", DummyVecEnv([Box]), policy_kwargs={"net_arch": [256, 256]},
                    seed=3, device="cpu")
        tp.warm_start_policy(model, a, tp.warm_start_normalizer(a))
        tp.apply_std_args(model, a)
        with torch.no_grad():
            mean = model.policy.get_distribution(torch.as_tensor(x)).distribution.mean.numpy()
        acts.append((model.predict(x, deterministic=True)[0], mean))
        noise.append(model.policy.log_std.detach().exp().numpy())
        params.append({k: v.clone() for k, v in model.policy.state_dict().items()})
    assert np.array_equal(acts[0][0], acts[1][0]) and np.array_equal(acts[0][1], acts[1][1])
    assert np.allclose(noise[1], [0.2, 0.5, 0.1], rtol=1e-6) and not np.allclose(noise[0], noise[1])
    assert params[0].keys() == params[1].keys()
    for k in params[0]:  # every weight but the noise is bit-identical
        assert k == "log_std" or torch.equal(params[0][k], params[1][k]), k


@pytest.mark.parametrize("bad", [["--std-set", "0.2,0.4"], ["--std-set", "0.2,0.4,0.1,0.1"],
                                 ["--std-set", "0.2,0,0.1"], ["--std-set", "0.2,-1,0.1"],
                                 ["--std-set", "a,b,c"], ["--std-set", "0.2,nan,0.1"],
                                 ["--std-max", "0"], ["--std-max", "-0.5"], ["--std-max", "nan"],
                                 ["--std-max", "inf"], ["--std-set", "1e-50,1e40,1"],
                                 ["--std-set", "0.2,101,0.1"], ["--std-set", "0.2,0.4,9e-4"],
                                 ["--std-max", "1e-100"], ["--std-max", "9e-4"],
                                 ["--std-max", "101"]])
def test_bad_std_flags_refused(bad):
    with pytest.raises(SystemExit, match=bad[0].lstrip("-")) as err:
        tp.check_adaptive_args(_parse(bad))
    assert "[0.001, 100]" in str(err.value)  # the message states the range


def test_std_range_ends_accepted():
    a = _parse(["--std-set", "0.001,100,1", "--std-max", "100"])
    tp.check_adaptive_args(a)
    assert tp.std_args(a) == ([0.001, 100.0, 1.0], 100.0)


def test_std_max_bounds_plain_ppo(tmp_path):
    """No guess head: the clamp at the end of each update alone keeps the noise under the cap,
    against an entropy bonus that pushes it up every update."""
    pytest.importorskip("stable_baselines3")
    run = tmp_path / "cap"
    model = _train_source(run, ["--std-set", "1.0,2.0,1.0", "--std-max", "0.5",
                                "--ent-coef", "1.0", "--lr", "1e-3", "--robot-steps", "384"])
    rows = _std_rows(run)
    assert len(rows) >= 3 and np.all(rows <= 0.5 + 1e-6), rows
    assert np.all(_stds(model) <= 0.5 + 1e-6), _stds(model)


def test_guess_phase_reference_is_inside_the_cap():
    """The PPO update pushes the noise above the cap (strong entropy bonus); the guess phase
    must still take its reference (the policy its clone term holds) with every std <= the cap."""
    pytest.importorskip("stable_baselines3")
    import torch

    from who_leads.envs.tidycarry.guess import GuessPolicy, GuessPPO

    class Probe(GuessPPO):  # the std the guess phase starts from
        def train_guess(self):
            self.seen = self.policy.log_std.detach().exp().numpy().copy()
            return super().train_guess()

    rng = np.random.default_rng(1)
    log = [(rng.uniform(-1, 1, (2, 3)).astype(np.float32), np.zeros(2, bool)) for _ in range(64)]
    seen = {}
    for cap in (None, 0.5):
        algo = Probe if cap is None else tp.std_bounded(Probe, cap)
        model = algo(GuessPolicy, _noise_venv(0), n_steps=64, batch_size=64,
                     n_epochs=2, learning_rate=1e-2, ent_coef=1.0, guess_coef=1.0,
                     guess_ahead=1, guess_epochs=2, guess_log=lambda: log, seed=0, verbose=0)
        with torch.no_grad():
            model.policy.log_std.fill_(np.log(0.5))  # at the cap before the update
        model.learn(64 * 2)  # one rollout, one update, one guess phase
        seen[cap] = model.seen
    assert np.all(seen[None] > 0.5 + 1e-4), seen  # the update did push the noise over the cap
    assert np.all(seen[0.5] <= 0.5 + 1e-6), seen
