"""--guess-feed (guess.GuessFeedPolicy): the guess head's output, detached, as extra inputs of the
actor's last layer."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("stable_baselines3")
import torch as th  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from who_leads.envs.tidycarry.guess import GuessFeedPolicy, GuessPolicy  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import train_ppo as tp  # noqa: E402

DIM = tp.policy_obs_dim(0)


class Box(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (DIM,), np.float32)
    action_space = gym.spaces.Box(-1, 1, (3,), np.float32)


def _model(policy, seed=3, net=(32, 32)):
    return PPO(policy, DummyVecEnv([Box]), seed=seed, device="cpu",
               policy_kwargs={"net_arch": list(net)})


def _obs(n=64, seed=0):
    return th.as_tensor(np.random.default_rng(seed).normal(size=(n, DIM)).astype(np.float32))


def _dist(model, obs):
    with th.no_grad():
        d = model.policy.get_distribution(obs).distribution
    return d.mean, d.stddev


def _train(out: Path, extra: list[str]) -> Path:
    subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out), "--lanes",
                    "1", "--scenes", "empty-short", "--n-steps", "64", "--batch-size", "128",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "256", "--seed", "1",
                    "--torch-threads", "1", "--workers", "1", *extra],
                   check=True, capture_output=True)
    return out / "model.zip"


def test_fresh_feed_policy_has_the_plain_initial_weights_and_actions():
    """The feed is built without a random draw: every other weight is what GuessPolicy gets with
    the same seed, the feed is zero, and the action distribution is the same, bit for bit."""
    plain, feed = _model(GuessPolicy), _model(GuessFeedPolicy)
    sp, sf = plain.policy.state_dict(), feed.policy.state_dict()
    assert set(sf) - set(sp) == {"guess_feed_net.weight"}
    assert all(th.equal(sp[k], sf[k]) for k in sp)
    assert th.equal(sf["guess_feed_net.weight"], th.zeros(3, 3))
    obs = _obs()
    for x, y in zip(_dist(plain, obs), _dist(feed, obs), strict=True):
        assert th.equal(x, y)


def test_the_feed_moves_the_action_by_its_weights_times_the_guess():
    feed = _model(GuessFeedPolicy)
    obs = _obs()
    before, std = _dist(feed, obs)
    w = th.as_tensor(np.random.default_rng(1).normal(size=(3, 3)).astype(np.float32))
    with th.no_grad():
        feed.policy.guess_feed_net.weight.copy_(w)
        guess = feed.policy.guess(obs)
    after, std2 = _dist(feed, obs)
    assert th.allclose(after - before, guess @ w.T, atol=1e-6) and th.equal(std, std2)
    act = feed.predict(obs.numpy(), deterministic=True)[0]
    assert np.allclose(act, np.clip(after.numpy(), -1, 1), atol=1e-6)


def test_the_policy_loss_does_not_reach_the_guess_head():
    """Gradients of the action distribution reach the feed weights and the actor, never the guess
    head (its output is detached); the critic is the plain one."""
    feed = _model(GuessFeedPolicy)
    with th.no_grad():
        feed.policy.guess_feed_net.weight.fill_(0.5)
    obs = _obs()
    acts = th.as_tensor(np.random.default_rng(2).uniform(-1, 1, (len(obs), 3)).astype(np.float32))
    values, logp, _ = feed.policy.evaluate_actions(obs, acts)
    feed.policy.zero_grad()
    (logp.mean() + values.mean()).backward()
    assert all(p.grad is None or not p.grad.any() for p in feed.policy.guess_net.parameters())
    assert feed.policy.guess_feed_net.weight.grad.abs().sum() > 0
    assert feed.policy.action_net.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("src_flags", [[], ["--guess-coef", "0.5", "--guess-ahead", "5"]])
def test_warm_start_into_the_feed_acts_exactly_like_the_parent(tmp_path, src_flags):
    """A model without the feed (plain, or with a guess head) warm-started with --guess-feed: the
    feed starts at zero and the first action distribution is the parent's, bit for bit."""
    src = _train(tmp_path / "src", src_flags)
    a = tp_args(["--init-from", str(src), "--guess-coef", "0.5", "--guess-feed",
                 "--net", "256,256"])
    warm = tp.warm_start_normalizer(a)
    child = _model(GuessFeedPolicy, seed=7, net=(256, 256))
    tp.warm_start_policy(child, a, warm)
    parent = PPO.load(str(src), device="cpu")
    obs = _obs(seed=4)
    assert th.equal(child.policy.guess_feed_net.weight, th.zeros(3, 3))
    for x, y in zip(_dist(parent, obs), _dist(child, obs), strict=True):
        assert th.equal(x, y)


def tp_args(argv):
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


def test_feed_is_refused_without_the_guess_head():
    with pytest.raises(SystemExit, match="guess-feed"):
        tp.check_adaptive_args(tp_args(["--guess-feed"]))
    tp.check_adaptive_args(tp_args(["--guess-feed", "--guess-coef", "0.5"]))


@pytest.fixture(scope="module")
def fed(tmp_path_factory):
    """A short --guess-feed run, its feed weights moved by training."""
    d = tmp_path_factory.mktemp("runs")
    return _train(d / "fed", ["--guess-coef", "0.5", "--guess-ahead", "5", "--guess-feed"])


def test_feed_run_saves_loads_and_continues(fed, tmp_path):
    """cmd.txt records the option; the saved model loads as GuessFeedPolicy with its trained feed
    and acts as saved; a warm start with --guess-feed continues it exactly; one without is refused
    (dropping the feed would change how it acts)."""
    cfg = json.loads((fed.parent / "cmd.txt").read_text().split("\n", 1)[1])
    assert cfg["guess_feed"] is True
    m = PPO.load(str(fed), device="cpu")
    assert type(m.policy) is GuessFeedPolicy and m.policy.guess_feed_net.weight.abs().sum() > 0
    a = tp_args(["--init-from", str(fed), "--guess-coef", "0.5", "--guess-feed"])
    child = _model(GuessFeedPolicy, seed=9, net=(256, 256))
    tp.warm_start_policy(child, a, tp.warm_start_normalizer(a))
    obs = _obs(seed=5)
    for x, y in zip(_dist(m, obs), _dist(child, obs), strict=True):
        assert th.equal(x, y)
    a = tp_args(["--init-from", str(fed), "--guess-coef", "0.5"])
    with pytest.raises(SystemExit, match="guess-feed"):
        tp.warm_start_policy(_model(GuessPolicy, net=(256, 256)), a, tp.warm_start_normalizer(a))


def test_a_pool_partner_with_the_feed_acts_through_predict(fed):
    """The fast frozen-partner path knows only the plain layers: a feed model keeps SB3's predict,
    so it acts with its feed."""
    model, norm, _ = tp.load_partner(str(fed))
    fp = tp.FrozenPartner(model, norm)
    assert not fp.direct
    row = np.random.default_rng(3).normal(size=(1, DIM)).astype(np.float32)
    assert np.array_equal(fp.act(row), model.predict(norm.normalize_obs(row),
                                                     deterministic=True)[0])


def test_cross_eval_plays_a_feed_model(fed, tmp_path):
    out = tmp_path / "ce.json"
    subprocess.run([sys.executable, str(Path(tp.__file__).with_name("cross_eval.py")), str(out),
                    "--kind", "empty-short", "--n", "2", "--focus", "f", f"f={fed}",
                    f"fm=mirror:{fed}", "e=script:easy"], check=True, capture_output=True)
    j = json.loads(out.read_text())
    assert {(p["a"], p["b"]) for p in j["pairs"]} >= {("f", "f"), ("f", "e"), ("e", "f"),
                                                       ("f", "fm")}
    assert all(p["n"] == 2 for p in j["pairs"])
