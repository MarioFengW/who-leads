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
    base = {"rules": "spec", "scenes": "spec", "n": 128, "kind": "T1", "key": tp.EVAL_KEY,
            "scripted_pairs": False}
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
    # --scripted-pairs is never a benchmark, whatever the key, n and task
    for kw in ({}, {"n": 512, "kind": "T8"}, {"kind": "T4", "n": 1000}, {"key": tp.SELECT_KEY}):
        assert ce.run_meta(args(scripted_pairs=True, **kw), {})["benchmark"] is False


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



# --- pairs of two scripted partners (--scripted-pairs, the scripted ceiling) -----------------


def order(j):
    return [(p["a"], p["b"]) for p in j["pairs"]]


def by_pair(j):
    out = {}
    for t in j["trips"]:
        out.setdefault((t["a"], t["b"]), []).append(t)
    return out


@pytest.fixture(scope="module")
def tiny_train(tiny, tmp_path_factory):
    """The tiny run with a pre-v3 cmd.txt (twist_mode, contact_ends), so --rules train can load
    its rules."""
    import shutil

    d = tmp_path_factory.mktemp("runs") / "tiny_train"
    shutil.copytree(Path(tiny).parent, d)
    cfg = json.loads((d / "cmd.txt").read_text().split("\n", 1)[1])
    cfg.update(output_dir=str(d), twist_mode="free_yaw", contact_ends=False)
    (d / "cmd.txt").write_text("tiny\n" + json.dumps(cfg))
    lin.lineage.cache_clear()
    return str(d / "model.zip")


@pytest.mark.parametrize("rules", ["spec", "train"])
def test_without_the_flag_scripted_pairs_stay_skipped_under_focus(tiny_train, tmp_path,
                                                                  monkeypatch, rules):
    # the calls that worked at 3fba34d: a model with scripted partners, --focus on a script
    j = cross_eval(monkeypatch, tmp_path / "a.json", "--n", "1", "--rules", rules, "--focus",
                   "firm", f"t={tiny_train}", "firm=script:firm", "easy=script:easy")
    assert order(j) == [("t", "firm"), ("firm", "t")]
    assert not {"scripted_pairs", "scripted_pair_seat1_stream"} & set(j["meta"])
    with pytest.raises(SystemExit, match="at least one trained model"):
        cross_eval(monkeypatch, tmp_path / "b.json", "--focus", "firm", "firm=script:firm",
                   "easy=script:easy")


def test_with_the_flag_a_scripted_pair_is_played_with_independent_seats(tiny, tmp_path,
                                                                        monkeypatch):
    n = 4
    j = cross_eval(monkeypatch, tmp_path / "s.json", "--n", str(n), "--key", str(tp.SELECT_KEY),
                   "--scripted-pairs", "--focus", "firm,t", f"t={tiny}", "firm=script:firm",
                   "easy=script:easy")
    assert order(j) == [("t", "t"), ("t", "firm"), ("t", "easy"), ("firm", "t"),
                        ("firm", "firm"), ("firm", "easy"), ("easy", "t"), ("easy", "firm")]
    tr = by_pair(j)
    for i in range(n):
        # a model + scripted pair: the script draws from the standard stream in either seat
        assert tr[("t", "firm")][i]["seat1"] == tr[("firm", "t")][i]["seat0"]
        assert tr[("t", "easy")][i]["seat1"] == tr[("easy", "t")][i]["seat0"]
        # two scripts: seat 0 keeps the standard stream, seat 1 draws from its own
        assert tr[("firm", "easy")][i]["seat0"] == tr[("firm", "t")][i]["seat0"]
        assert tr[("easy", "firm")][i]["seat0"] == tr[("easy", "t")][i]["seat0"]
        assert tr[("firm", "easy")][i]["seed"] == tr[("t", "firm")][i]["seed"]
    # seat 1 is not a copy of seat 0's draws: the two personalities are independent
    for pair in (("firm", "easy"), ("easy", "firm"), ("firm", "firm")):
        assert any(t["seat0"]["speed"] != t["seat1"]["speed"] for t in tr[pair])
    assert [t["seat1"] for t in tr[("firm", "easy")]] != [t["seat1"] for t in tr[("t", "easy")]]
    # the same fields as any other pair; relation is what two scripted partners always get
    cell = {(p["a"], p["b"]): p for p in j["pairs"]}
    assert cell[("firm", "easy")].keys() == cell[("t", "firm")].keys()
    assert cell[("firm", "easy")]["relation"] == "scripted"
    assert sum(cell[("firm", "easy")]["phases"].values()) == n - cell[("firm", "easy")]["success"]
    model_keys = set(tr[("t", "firm")][0]) - {"seat1"}
    for t in tr[("firm", "easy")]:
        assert set(t) - {"seat0", "seat1"} == model_keys
        assert t["phase"] == ar.phase(t)


def test_the_flag_alone_plays_a_scripted_only_set(tmp_path, monkeypatch):
    j = cross_eval(monkeypatch, tmp_path / "c.json", "--n", "1", "--key", str(tp.SELECT_KEY),
                   "--scripted-pairs", "--focus", "firm", "firm=script:firm", "easy=script:easy")
    assert order(j) == [("firm", "firm"), ("firm", "easy"), ("easy", "firm")]
    assert j["scene_set"] == "picking"
    # recorded only with the flag (without it OUT.json is byte for byte what it was)
    assert j["meta"]["scripted_pairs"] is True
    assert j["meta"]["scripted_pair_seat1_stream"] == "default_rng([1234, 1])"


def fake_play(job) -> list[dict]:
    """play() without the simulator: every trip a success, so a full-size call is quick."""
    (na, _), (nb, _), kind, n, *_ = job
    return [{"a": na, "b": nb, "kind": kind, "i": i, "outcome": "success", "time": 1.0,
             "touch_count": 0, "contact_time": 0.0, "scenario": "s", "phase": None}
            for i in range(n)]


def test_scripted_pairs_on_the_test_key_are_never_a_benchmark(tiny, tmp_path, monkeypatch):
    """The spec test call (default key, spec rules, n 128, T1) is a benchmark; the same call with
    --scripted-pairs, or a scripted-only set with it, is not. Nothing else in meta changes."""
    monkeypatch.setattr(ce, "play", fake_play)
    models = ["--focus", "firm", f"t={tiny}", "firm=script:firm", "easy=script:easy"]
    plain = cross_eval(monkeypatch, tmp_path / "p.json", *models)
    assert plain["key"] == tp.EVAL_KEY and plain["meta"]["n"] == 128
    assert plain["meta"]["benchmark"] is True  # unchanged from before
    assert not {"scripted_pairs", "scripted_pair_seat1_stream"} & set(plain["meta"])
    flag = cross_eval(monkeypatch, tmp_path / "f.json", "--scripted-pairs", *models)
    assert flag["key"] == tp.EVAL_KEY and flag["scene_set"] == "test"
    assert flag["meta"]["benchmark"] is False
    extra = {"scripted_pairs": True, "scripted_pair_seat1_stream": "default_rng([1234, 1])"}
    assert flag["meta"] == {**plain["meta"], "benchmark": False, **extra}
    only = cross_eval(monkeypatch, tmp_path / "o.json", "--scripted-pairs", "--kind", "T8",
                      "--n", "512", "--focus", "firm", "firm=script:firm", "easy=script:easy")
    assert only["key"] == tp.EVAL_KEY and only["meta"]["benchmark"] is False


@pytest.mark.parametrize("argv, msg", [
    (["--rules", "train", "--focus", "firm"], "--rules spec only"),
    (["--focus", "t"], "needs --focus naming a scripted partner"),
    ([], "needs --focus naming a scripted partner"),
])
def test_the_flag_is_refused_at_start_where_it_cannot_apply(tiny, tmp_path, monkeypatch, argv,
                                                           msg):
    with pytest.raises(SystemExit, match=msg):
        cross_eval(monkeypatch, tmp_path / "e.json", "--scripted-pairs", *argv, f"t={tiny}",
                   "firm=script:firm", "easy=script:easy")
    assert not (tmp_path / "e.json").exists()
    # and play() itself refuses a scripted pair under train rules with a message
    job = (("firm", "script:firm"), ("easy", "script:easy"), "T1", 1, "train", "spec",
           tp.SELECT_KEY)
    with pytest.raises(SystemExit, match="both scripted"):
        ce.play(job)
