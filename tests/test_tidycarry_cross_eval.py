"""cross_eval.py: the scene key (--key) and the phase of every failed trip (AUDIT-SPEC E1)."""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from who_leads.envs.tidycarry.params import Params

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import analyze_run as ar  # noqa: E402
import cross_eval as ce  # noqa: E402
import lineage as lin  # noqa: E402
import train_ppo as tp  # noqa: E402

# --- the phase rule --------------------------------------------------------------------------


def row(outcome, time, entered_goal=False):
    return {"outcome": outcome, "time": time, "entered_goal": entered_goal}


@pytest.mark.parametrize("outcome", ["detach", "drop", "collision"])
@pytest.mark.parametrize("entered", [False, True])
def test_grip_loss_or_collision_in_the_first_seconds_is_launch(outcome, entered):
    assert ar.phase(row(outcome, 1.5, entered)) == "launch"
    assert ar.phase(row(outcome, ar.LAUNCH_S, entered)) == "launch"  # the boundary is launch


@pytest.mark.parametrize("outcome", ["detach", "drop", "collision"])
def test_later_grip_loss_or_collision_is_pass_or_settle(outcome):
    assert ar.phase(row(outcome, 4.02)) == "pass"
    assert ar.phase(row(outcome, 12.0, True)) == "settle"


def test_timeout_is_never_launch():
    assert ar.phase(row("timeout", 2.0)) == "pass"
    assert ar.phase(row("timeout", 2.0, True)) == "settle"
    assert ar.phase(row("timeout", 30.0)) == "pass"
    assert ar.phase(row("timeout", 30.0, True)) == "settle"


def test_success_has_no_phase():
    assert ar.phase(row("success", 2.0, True)) is None
    assert ar.phase(row("success", 20.0, True)) is None


def test_launch_limit_is_four_seconds():
    assert ar.LAUNCH_S == 4.0
    assert ar.PHASES == ("launch", "pass", "settle")


# --- cross_eval end to end on an untrained tiny model ----------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """An untrained run folder (model.zip, vecnormalize.pkl, cmd.txt) with a small network."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    d = tmp_path_factory.mktemp("runs") / "tiny"
    d.mkdir()

    class Blank(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (tp.policy_obs_dim(0),), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

        def reset(self, seed=None, options=None):
            return np.zeros(self.observation_space.shape, np.float32), {}

        def step(self, a):
            return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}

    vn = VecNormalize(DummyVecEnv([Blank]))
    PPO("MlpPolicy", vn, seed=0, policy_kwargs={"net_arch": [8]}, device="cpu").save(
        str(d / "model.zip"))
    vn.save(str(d / "vecnormalize.pkl"))
    cfg = {"output_dir": str(d), "seed": 0, "net": "8", "reader": 0, "init_from": "", "pool": ""}
    (d / "cmd.txt").write_text("tiny\n" + json.dumps(cfg))
    lin.lineage.cache_clear()
    yield str(d / "model.zip")
    lin.lineage.cache_clear()


def cross_eval(monkeypatch, out: Path, *argv) -> dict:
    monkeypatch.setattr(sys, "argv", ["cross_eval.py", str(out), *argv])
    ce.main()
    return json.loads(out.read_text())


def test_scene_labels():
    assert ce.scene_label(tp.EVAL_KEY) == "test"
    assert ce.scene_label(tp.SELECT_KEY) == "picking"
    assert ce.scene_label(3) == "other"


def test_key_picks_the_scenes_and_is_named_in_the_output(tiny, tmp_path, monkeypatch):
    n = 2
    seeds, labels = {}, {}
    for key in (None, tp.SELECT_KEY, 3):
        argv = ["--n", str(n), f"t={tiny}"] + ([] if key is None else ["--key", str(key)])
        j = cross_eval(monkeypatch, tmp_path / f"{key}.json", *argv)
        seeds[key] = [t["seed"] for t in j["trips"]]
        labels[key] = (j["key"], j["scene_set"])
    # the default: the same test scenes as before --key existed (eval_scenes without a key)
    assert seeds[None] == [s.seed for s in tp.eval_scenes("T1", n, Params(), scenes="spec")]
    assert labels[None] == (tp.EVAL_KEY, "test")
    assert labels[tp.SELECT_KEY] == (tp.SELECT_KEY, "picking")
    assert labels[3] == (3, "other")
    assert len({tuple(s) for s in seeds.values()}) == 3  # three keys, three scene sets
    assert seeds[tp.SELECT_KEY] == [s.seed for s in tp.eval_scenes("T1", n, Params(),
                                                                   tp.SELECT_KEY)]


def args(**kw):
    base = {"rules": "spec", "scenes": "spec", "n": 128, "kind": "T1", "key": tp.EVAL_KEY}
    return argparse.Namespace(**{**base, **kw})


def test_benchmark_only_on_the_test_key():
    assert ce.run_meta(args(), {})["benchmark"] is True
    assert ce.run_meta(args(n=512, kind="T8"), {})["benchmark"] is True
    for key in (tp.SELECT_KEY, 3, 0):
        assert ce.run_meta(args(key=key), {})["benchmark"] is False
        assert ce.run_meta(args(key=key, n=1000), {})["benchmark"] is False
    assert ce.run_meta(args(n=127), {})["benchmark"] is False
    assert ce.run_meta(args(rules="train"), {})["benchmark"] is False
    assert list(ce.run_meta(args(), {"t": None})) == ["rules", "scenes", "n", "benchmark",
                                                      "lineage"]


def test_key_stays_in_its_own_test_seeds():
    for key in (tp.EVAL_KEY, tp.SELECT_KEY, 0, 10_000):
        ce.check_key(args(key=key, n=100_000))
    with pytest.raises(SystemExit, match="keys must be >= 0"):
        ce.check_key(args(key=-1))
    with pytest.raises(SystemExit, match="next key"):
        ce.check_key(args(n=100_001))
    seeds = [s.seed for s in tp.eval_scenes("empty-short", 3, Params(), 0)]
    assert min(seeds) >= tp.TEST_SEED_BASE  # key 0, the lowest allowed, is still a test seed


def test_negative_key_is_refused_before_any_trip(tiny, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="keys must be >= 0"):
        cross_eval(monkeypatch, tmp_path / "neg.json", "--key=-1", "--kind", "empty-short",
                   f"t={tiny}")
    assert not (tmp_path / "neg.json").exists()


def test_historical_scenes_take_only_the_test_key(tiny, tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="historical"):
        cross_eval(monkeypatch, tmp_path / "h.json", "--scenes", "historical",
                   "--key", str(tp.SELECT_KEY), f"t={tiny}")
    assert not (tmp_path / "h.json").exists()


def test_phase_counts_match_the_trips(tiny, tmp_path, monkeypatch):
    j = cross_eval(monkeypatch, tmp_path / "out.json", "--n", "3", f"t={tiny}",
                   "firm=script:firm")
    assert len(j["pairs"]) == 3 and len(j["trips"]) == 9
    for t in j["trips"]:
        assert t["phase"] == ar.phase(t)
    for p in j["pairs"]:
        rs = [t for t in j["trips"] if (t["a"], t["b"]) == (p["a"], p["b"])]
        assert p["phases"] == {ph: sum(t["phase"] == ph for t in rs) for ph in ar.PHASES}
        assert sum(p["phases"].values()) == p["n"] - p["success"]
