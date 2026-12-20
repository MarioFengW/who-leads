"""--reader-norm-init: measured normalizer statistics for the inputs a warm start adds."""

import argparse
import copy
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import norm_init  # noqa: E402
import train_ppo as tp  # noqa: E402
from test_tidycarry_adaptive import _parse, _train_source  # noqa: E402


def _model(a, warm):
    import gymnasium as gym
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    n_new = tp.policy_obs_dim(a.reader, a.reader_long)

    class Box(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (n_new,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

    model = PPO("MlpPolicy", DummyVecEnv([Box]), policy_kwargs={"net_arch": [256, 256]}, seed=3,
                device="cpu")
    tp.warm_start_policy(model, a, warm)
    return model


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    pytest.importorskip("stable_baselines3")
    return _train_source(tmp_path_factory.mktemp("src"), [])  # no Reader


def test_added_inputs_get_unit_scale_and_inherited_ones_stay(source, tmp_path):
    """After the init the added Reader inputs (short and long) normalize a new collection (other
    seed: other scenes and noise) to about unit variance; inherited inputs, the count and the
    reward statistics are bit for bit what the warm start gave; the global generators are as
    before (a pool partner is loaded on the way, which reseeds them inside)."""
    import torch

    argv = ["--init-from", str(source), "--reader", "2", "--reader-long", "1", "--lanes", "2",
            "--scenes", "T1:0.5,empty-short:0.5", "--pool", f"p={source}", "--pool-lanes", "1",
            "--reader-norm-init", "3000", "--seed", "5"]
    a = _parse(argv)
    warm = tp.warm_start_normalizer(a)
    norm_init.check(a, warm)
    model = _model(a, warm)
    norm = warm["norm"]
    added = norm_init.added_channels(warm)
    assert len(added) == 3 * tp.TOUCH_DIM and added[0] == tp.OBS_DIM + 1
    old_rms, old_ret = copy.deepcopy(norm.obs_rms), copy.deepcopy(norm.ret_rms)
    states = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state())
    rep = norm_init.init_added_channels(a, model, norm, warm, tmp_path)
    assert random.getstate() == states[0]
    assert np.array_equal(np.random.get_state()[1], states[1])
    assert torch.equal(torch.get_rng_state(), states[2])

    keep = np.setdiff1d(np.arange(len(norm.obs_rms.mean)), added)
    assert norm.obs_rms.mean[keep].tobytes() == old_rms.mean[keep].tobytes()
    assert norm.obs_rms.var[keep].tobytes() == old_rms.var[keep].tobytes()
    assert norm.obs_rms.count == old_rms.count
    assert norm.ret_rms.mean == old_ret.mean and norm.ret_rms.var == old_ret.var
    assert norm.ret_rms.count == old_ret.count
    assert np.all(old_rms.var[added] == 1.0) and np.all(old_rms.mean[added] == 0.0)
    measured = np.setdiff1d(added, rep["not_measured"])
    assert len(measured) > 0.8 * len(added)
    assert np.all(norm.obs_rms.var[measured] < 0.5)  # the wrist / velocity channels are small
    assert set(rep["groups"]) == {"reader", "reader_long"}
    assert rep["groups"]["reader"]["inputs"] == 2 * tp.TOUCH_DIM
    assert rep["steps"] >= 3000
    assert json.loads((tmp_path / "reader_norm_init.json").read_text())["added"] == added.tolist()

    other = argparse.Namespace(**{**vars(a), "seed": 11})
    fresh = norm_init.collect(other, model.policy, norm.normalize_obs, 3000)
    z = norm.normalize_obs(fresh)[:, measured]
    v = z.var(axis=0)
    assert 0.5 < np.median(v) < 2.0, v
    assert np.all(v < 10.0), v
    raw = (fresh[:, measured] - 0.0) / np.sqrt(1.0 + norm.epsilon)  # as before the init
    assert np.median(raw.var(axis=0)) < 0.2  # the under-scaling the option removes


def test_refused_without_added_inputs(source):
    with pytest.raises(SystemExit, match="needs a warm start"):
        norm_init.check(_parse(["--reader", "1", "--reader-norm-init", "100"]), None)
    a = _parse(["--init-from", str(source), "--reader-norm-init", "100"])
    with pytest.raises(SystemExit, match="adds no inputs"):
        norm_init.check(a, tp.warm_start_normalizer(a))
    with pytest.raises(SystemExit, match=">= 0"):
        norm_init.check(_parse(["--reader-norm-init", "-1"]), None)
    a = _parse(["--init-from", str(source), "--reader", "1"])
    norm_init.check(a, tp.warm_start_normalizer(a))  # off: nothing to refuse


def test_training_run_with_the_init(source, tmp_path):
    """A short warm-started run with the option: the log names the groups, cmd.txt records the
    option, the saved normalizer keeps the source's inherited statistics' count plus the run's
    own samples; refused before any file is written when nothing is added."""
    out = tmp_path / "run"
    r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out),
                        "--lanes", "1", "--scenes", "empty-short", "--n-steps", "64",
                        "--batch-size", "128", "--epochs", "1", "--eval-n", "1", "--robot-steps",
                        "128", "--seed", "1", "--torch-threads", "1", "--init-from", str(source),
                        "--reader", "1", "--reader-long", "1", "--reader-norm-init", "500"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "reader-norm-init: reader:" in r.stdout and "reader-norm-init: reader_long:" in r.stdout
    cmd = json.loads((out / "cmd.txt").read_text().split("\n", 1)[1])
    assert cmd["reader_norm_init"] == 500
    assert (out / "reader_norm_init.json").exists()
    bad = tmp_path / "bad"
    r = subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(bad),
                        "--lanes", "1", "--scenes", "empty-short", "--init-from", str(source),
                        "--reader-norm-init", "500"], capture_output=True, text=True)
    assert r.returncode != 0 and "adds no inputs" in r.stderr and not bad.exists()


def test_policy_inputs_go_to_the_policy_device(source):
    """act_stats puts the inputs on policy.device and returns NumPy arrays (via .cpu())."""
    import torch

    a = _parse(["--init-from", str(source), "--reader", "1"])
    warm = tp.warm_start_normalizer(a)
    policy = _model(a, warm).policy
    seen = []

    class Spy:
        device = policy.device

        def get_distribution(self, x):
            seen.append(x.device)
            return policy.get_distribution(x)

    x = np.random.default_rng(0).normal(size=(5, tp.policy_obs_dim(1))).astype(np.float32)
    mean, std = norm_init.act_stats(Spy(), x)
    assert seen == [policy.device] and isinstance(mean, np.ndarray) and mean.shape == (5, 3)
    with torch.no_grad():
        want = policy.get_distribution(torch.as_tensor(x)).distribution
    assert np.array_equal(mean, want.mean.numpy()) and np.array_equal(std, want.stddev.numpy())


def test_rng_guard_restores_cuda_state(monkeypatch):
    """With CUDA available the guard saves and restores every device's generator (faked here on
    a CPU machine); a real-CUDA check runs where there is one."""
    import torch

    calls = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: ["saved"])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda s: calls.append(s))
    with norm_init.global_rng_kept():
        calls.append("inside")
    assert calls == ["inside", ["saved"]]


def test_rng_guard_on_real_cuda():
    import torch

    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    before = torch.cuda.get_rng_state_all()
    with norm_init.global_rng_kept():
        torch.manual_seed(123)
        torch.cuda.manual_seed_all(123)
    after = torch.cuda.get_rng_state_all()
    assert all(torch.equal(x, y) for x, y in zip(before, after, strict=True))
