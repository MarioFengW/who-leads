"""cross_eval diagnostics: the touch knockout (--knockout touch), arrival and stop times
(goal_entry_s, end_s) and an evaluation-only trip limit (--time-limit); their pass-through in
val_suite and their refusal in val_eval."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tidycarry"))
import cross_eval as ce  # noqa: E402
import lineage as lin  # noqa: E402
import train_ppo as tp  # noqa: E402
import val_eval as ve  # noqa: E402
import val_suite as vs  # noqa: E402

BASE_COMMIT = "3e7b67b"  # cross_eval.py before these options

NO_READER = list(range(20, 26))
READER5 = NO_READER + [94 + 18 * k + j for k in range(5) for j in range(9, 15)]
READER5_LONG5 = NO_READER + [94 + 18 * k + j for k in range(10) for j in range(9, 15)]


def test_knockout_channels_per_layout():
    assert ce.knockout_channels({}) == NO_READER == [20, 21, 22, 23, 24, 25]
    assert ce.knockout_channels({"reader": 5}) == READER5
    assert READER5[6:12] == [103, 104, 105, 106, 107, 108] and READER5[-6:] == list(range(175, 181))
    assert ce.knockout_channels({"reader": 5, "reader_long": 5}) == READER5_LONG5
    assert READER5_LONG5[-6:] == list(range(265, 271))
    # the channels are the wrist force and torque in the base observation and in every window
    for cfg in ({}, {"reader": 5}, {"reader": 5, "reader_long": 5},
                {"reader": 2, "reader_long": 3}):
        idx = ce.knockout_channels(cfg)
        r = tp.make_reader(cfg)
        assert max(idx) < tp.policy_obs_dim(int(cfg.get("reader", 0)),
                                            int(cfg.get("reader_long", 0)))
        if r:  # a touch row with only its wrench nonzero lands exactly on the window channels
            r.reset()
            o = np.zeros((2, tp.OBS_DIM), np.float32)
            o[:, 20:26] = 1.0
            r.push(o, np.zeros((2, 3)))
            r.push(o, np.zeros((2, 3)))  # also fill the second short window
            row = r.obs(np.concatenate((o, np.zeros((2, 1), np.float32)), axis=1))[0]
            hit = set(np.flatnonzero(row).tolist())
            assert hit <= set(idx) and set(range(20, 26)) <= hit


def make_run(root: Path, name: str, reader=0, reader_long=0, seed=0) -> str:
    """An untrained run folder with a small network and a normalizer whose mean and variance are
    not 0 and 1, so normalized 0 is not raw 0."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    d = root / "runs" / "who-leads" / name
    d.mkdir(parents=True)
    dim = tp.policy_obs_dim(reader, reader_long)

    class Blank(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)
        action_space = gym.spaces.Box(-1, 1, (3,), np.float32)

        def reset(self, seed=None, options=None):
            return np.zeros(dim, np.float32), {}

        def step(self, a):
            return np.zeros(dim, np.float32), 0.0, True, False, {}

    vn = VecNormalize(DummyVecEnv([Blank]))
    rng = np.random.default_rng(seed)
    vn.obs_rms.mean = rng.normal(0.0, 0.3, dim)
    vn.obs_rms.var = rng.uniform(0.5, 2.0, dim)
    PPO("MlpPolicy", vn, seed=seed, policy_kwargs={"net_arch": [8]}, device="cpu").save(
        str(d / "model.zip"))
    vn.save(str(d / "vecnormalize.pkl"))
    cfg = {"output_dir": str(d), "seed": seed, "net": "8", "reader": reader,
           "reader_long": reader_long, "init_from": "", "pool": ""}
    (d / "cmd.txt").write_text("tiny\n" + json.dumps(cfg))
    return str(d / "model.zip")


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("diag")
    lin.lineage.cache_clear()
    out = {"plain": make_run(root, "plain", seed=0),
           "reader": make_run(root, "reader", 5, 5, seed=1),
           "other": make_run(root, "other", seed=2)}
    yield out
    lin.lineage.cache_clear()


def seen(seat) -> list:
    """Record every normalized input the seat's policy gets."""
    got = []
    predict = seat.model.predict

    def spy(x, deterministic=True):
        got.append(np.array(x, copy=True))
        return predict(x, deterministic=deterministic)

    seat.model.predict = spy
    return got


@pytest.mark.parametrize("which, idx", [("plain", NO_READER), ("reader", READER5_LONG5)])
@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("seat_no", [0, 1])
def test_knockout_sets_exactly_the_touch_channels_to_the_normalizer_mean(runs, which, idx,
                                                                        mirrored, seat_no):
    rng = np.random.default_rng(5)
    seats = {k: ce.ModelSeat(runs[which], mirrored, knockout=k) for k in ("none", "touch")}
    inputs = {k: seen(s) for k, s in seats.items()}
    for s in seats.values():
        s.reset(None, seat_no, None)
    for _ in range(30):  # fill the Reader windows with the same random history in both
        o = rng.normal(0, 1, (2, tp.OBS_DIM + 1)).astype(np.float32)
        acts = [s.act(None, o) for s in seats.values()]
        env_obs = rng.normal(0, 1, (2, tp.OBS_DIM)).astype(np.float32)
        act = rng.normal(0, 1, (2, 3))
        for s in seats.values():
            s.push(env_obs, act)
    assert acts[0].shape == (3,)
    plain, knocked = np.concatenate(inputs["none"]), np.concatenate(inputs["touch"])
    other = np.setdiff1d(np.arange(plain.shape[1]), idx)
    assert seats["touch"].knock == idx
    assert np.array_equal(knocked[:, other], plain[:, other])  # every other channel unchanged
    assert np.all(knocked[:, idx] == 0.0) and np.all(plain[:, idx] != 0.0)
    # normalized 0 is the raw running mean: the input the policy gets is that of a raw row with
    # the running mean on those channels
    norm = seats["touch"].norm
    mean = norm.obs_rms.mean
    raw = np.full((1, plain.shape[1]), 0.0)
    raw[0, idx] = mean[idx]
    assert np.allclose(norm.normalize_obs(raw)[0, idx], 0.0, atol=1e-6)
    assert not np.allclose(mean[idx], 0.0)  # so the knockout is not raw zero


def test_knockout_is_refused_for_a_script_and_an_unknown_kind(runs):
    with pytest.raises(ValueError):
        ce.make_seat("script:firm", "touch")
    with pytest.raises(ValueError):
        ce.ModelSeat(runs["plain"], False, knockout="vision")


def first_inputs(monkeypatch, job):
    """Run play(job) in this process; {model path: inputs of the first decision of trip 0}."""
    calls = []
    real = ce.ModelSeat.__init__

    def init(self, path, mirrored, knockout="none"):
        real(self, path, mirrored, knockout)
        got = seen(self)
        calls.append((path, got))

    monkeypatch.setattr(ce.ModelSeat, "__init__", init)
    rows = ce.play(job)
    monkeypatch.setattr(ce.ModelSeat, "__init__", real)
    return rows, calls


def test_knockout_hits_the_focus_seat_only_in_play(runs, monkeypatch):
    t, u = runs["plain"], runs["other"]
    job = (("t", t), ("u", u), "T1", 1, "spec", "spec", tp.SELECT_KEY)
    _, plain = first_inputs(monkeypatch, job)
    _, knock = first_inputs(monkeypatch, (*job, {"knock": ["touch", "none"], "time_limit": None}))
    assert [p for p, _ in knock] == [t, u]
    (_, t_plain), (_, u_plain) = plain
    (_, t_knock), (_, u_knock) = knock
    # the focus robot: touch channels at normalized 0 at every decision, the rest of its first
    # input as without the knockout (same state)
    assert all(np.all(x[0, NO_READER] == 0.0) for x in t_knock)
    other = np.setdiff1d(np.arange(t_plain[0].shape[1]), NO_READER)
    assert np.array_equal(t_knock[0][:, other], t_plain[0][:, other])
    assert not np.all(t_plain[0][0, NO_READER] == 0.0)
    # the partner: its first input is unchanged, and its touch channels are never knocked out
    assert np.array_equal(u_knock[0], u_plain[0])
    assert not any(np.all(x[0, NO_READER] == 0.0) for x in u_knock)


def cross_eval(monkeypatch, out: Path, *argv) -> dict:
    monkeypatch.setattr(sys, "argv", ["cross_eval.py", str(out), *argv])
    ce.main()
    return json.loads(out.read_text())


def fake_play(job):
    (na, _), (nb, _), kind, n, *_ = job
    return [{"a": na, "b": nb, "kind": kind, "i": i, "outcome": "success", "time": 1.0,
             "touch_count": 0, "contact_time": 0.0, "scenario": "s", "phase": None,
             "job_options": list(job[7:])} for i in range(n)]


def test_knockout_and_time_limit_in_meta_and_the_jobs(runs, tmp_path, monkeypatch):
    monkeypatch.setattr(ce, "play", fake_play)
    models = [f"t={runs['reader']}", f"m=mirror:{runs['reader']}", f"u={runs['plain']}",
              "firm=script:firm"]
    plain = cross_eval(monkeypatch, tmp_path / "p.json", "--focus", "t", *models)
    assert plain["meta"]["benchmark"] is True
    assert not {"knockout", "time_limit", "time_left_input"} & set(plain["meta"])
    assert all(r["job_options"] == [] for r in plain["trips"])  # the 7-item job of before
    j = cross_eval(monkeypatch, tmp_path / "k.json", "--focus", "t", "--knockout", "touch",
                   *models)
    assert j["meta"]["benchmark"] is False
    assert j["meta"]["knockout"] == {"kind": "touch", "focus": ["t"],
                                     "channels": {"t": READER5_LONG5}, "value": ce.KNOCKOUT_VALUE}
    assert {k: v for k, v in j["meta"].items() if k != "knockout"} == \
        {**plain["meta"], "benchmark": False}
    knock = {(r["a"], r["b"]): r["job_options"][0]["knock"] for r in j["trips"] if r["i"] == 0}
    assert knock == {("t", "t"): ["touch", "touch"], ("t", "m"): ["touch", "none"],
                     ("t", "u"): ["touch", "none"], ("t", "firm"): ["touch", "none"],
                     ("m", "t"): ["none", "touch"], ("u", "t"): ["none", "touch"],
                     ("firm", "t"): ["none", "touch"]}
    tl = cross_eval(monkeypatch, tmp_path / "l.json", "--focus", "t", "--time-limit", "90",
                    *models)
    assert tl["meta"]["benchmark"] is False and tl["meta"]["time_limit"] == 90.0
    assert tl["meta"]["time_left_input"]
    assert all(r["job_options"] == [{"knock": ["none", "none"], "time_limit": 90.0}]
               for r in tl["trips"])


@pytest.mark.parametrize("argv, msg", [
    (["--knockout", "touch"], "needs --focus"),
    (["--knockout", "touch", "--focus", "firm"], "is scripted"),
    (["--time-limit", "0"], "positive"),
    (["--time-limit", "-5"], "positive"),
    (["--time-limit", "nan"], "positive"),
])
def test_bad_options_are_refused_before_any_trip(runs, tmp_path, monkeypatch, argv, msg):
    monkeypatch.setattr(ce, "play", fake_play)
    with pytest.raises(SystemExit, match=msg):
        cross_eval(monkeypatch, tmp_path / "e.json", *argv, f"t={runs['plain']}",
                   "firm=script:firm")
    assert not (tmp_path / "e.json").exists()


def test_run_meta_benchmark_with_the_options():
    import argparse

    base = {"rules": "spec", "scenes": "spec", "n": 128, "kind": "T1", "key": tp.EVAL_KEY,
            "scripted_pairs": False}
    assert ce.run_meta(argparse.Namespace(**base), {})["benchmark"] is True
    for kw in ({"knockout": "touch"}, {"time_limit": 45.0}, {"time_limit": 90.0}):
        assert ce.run_meta(argparse.Namespace(**base, **kw), {})["benchmark"] is False
    assert ce.run_meta(argparse.Namespace(**base, knockout="none", time_limit=None),
                       {})["benchmark"] is True


# --- arrival and stop --------------------------------------------------------------------------


def test_arrival_from_the_frames():
    def frame(t, x):
        return {"t": t, "bar": {"pos": [x, 0.0, 0.5]}}

    env = SimpleNamespace(scene=SimpleNamespace(goal=(10.0, 0.0)),
                          params=SimpleNamespace(success_radius=0.25), time=7.0000004,
                          frames=[frame(0.0, 0.0), frame(0.02, 9.7), frame(0.04, 9.75),
                                  frame(0.06, 9.9), frame(0.08, 9.0)])
    assert ce.arrival(env) == {"goal_entry_s": 0.04, "end_s": 7.0}  # radius inclusive
    env.frames = env.frames[:2]
    assert ce.arrival(env)["goal_entry_s"] is None


def test_policy_obs_keeps_the_time_left_of_the_scene():
    env = SimpleNamespace(time=9.0, scene=SimpleNamespace(time_limit_s=90.0))
    obs = np.zeros((2, tp.OBS_DIM), np.float32)
    assert np.array_equal(ce.policy_obs(env, obs, None), tp._obs(env, obs))
    assert np.allclose(ce.policy_obs(env, obs, 45.0)[:, -1], 1 - 9 / 45)
    env.time = 60.0
    assert np.all(ce.policy_obs(env, obs, 45.0)[:, -1] == 0.0)


def test_goal_entry_and_end_of_real_trips(tmp_path, monkeypatch):
    j = cross_eval(monkeypatch, tmp_path / "s.json", "--n", "3", "--key", str(tp.SELECT_KEY),
                   "--scripted-pairs", "--focus", "firm", "firm=script:firm",
                   "easy=script:easy")
    hold = tp.Params().success_hold
    assert any(t["outcome"] == "success" for t in j["trips"])
    for t in j["trips"]:
        assert (t["goal_entry_s"] is None) == (not t["entered_goal"])
        assert round(t["end_s"], 2) == t["time"]
        if t["goal_entry_s"] is not None:
            assert 0 <= t["goal_entry_s"] <= t["end_s"]
        if t["outcome"] == "success":
            assert t["goal_entry_s"] <= t["end_s"] - hold + 1e-6


def test_time_limit_ends_trips_and_leaves_shorter_ones_alone(runs, tmp_path, monkeypatch):
    args = ["--n", "2", "--key", str(tp.SELECT_KEY), "--focus", "firm", "--scripted-pairs",
            "firm=script:firm", "easy=script:easy", f"t={runs['plain']}"]
    plain = cross_eval(monkeypatch, tmp_path / "p.json", *args)
    short = cross_eval(monkeypatch, tmp_path / "s.json", "--time-limit", "3", *args)
    long = cross_eval(monkeypatch, tmp_path / "l.json", "--time-limit", "50", *args)
    assert short["meta"]["time_limit"] == 3.0 and long["meta"]["time_limit"] == 50.0
    dt = tp.Params().decision_dt
    for p, s, lg in zip(plain["trips"], short["trips"], long["trips"], strict=True):
        assert (p["a"], p["b"], p["i"]) == (s["a"], s["b"], s["i"]) == (lg["a"], lg["b"], lg["i"])
        assert s["end_s"] <= 3.0 + dt
        if p["end_s"] < 3.0 - 1e-6:  # ended before the short limit: the same trip
            assert s == p
        else:
            assert s["outcome"] in ("timeout", p["outcome"]) and s["end_s"] >= min(p["end_s"],
                                                                                   3.0) - 1e-6
        if p["outcome"] != "timeout":  # ended before 45 s: the same trip with a 50 s limit
            assert lg == p
        else:
            assert lg["end_s"] > p["end_s"]
    assert any(t["outcome"] == "timeout" and abs(t["end_s"] - 3.0) < 1e-6
               for t in short["trips"])


# --- the defaults are what they were -----------------------------------------------------------


def test_default_output_is_the_one_before_these_options_apart_from_the_new_trip_fields(
        runs, tmp_path, monkeypatch):
    """The cross_eval.py of BASE_COMMIT, run on the same call: the same meta, pairs and trips;
    only goal_entry_s and end_s are added to every trip."""
    try:
        old_src = subprocess.run(["git", "-C", str(ROOT), "show",
                                  f"{BASE_COMMIT}:scripts/tidycarry/cross_eval.py"],
                                 capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"git or commit {BASE_COMMIT} not available")
    f = tmp_path / "cross_eval_base.py"
    f.write_text(old_src)
    spec = importlib.util.spec_from_file_location("cross_eval_base", f)
    old = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "cross_eval_base", old)
    spec.loader.exec_module(old)
    argv = ["--n", "2", f"t={runs['reader']}", f"u={runs['plain']}", "firm=script:firm",
            f"m=mirror:{runs['reader']}"]
    monkeypatch.setattr(sys, "argv", ["cross_eval.py", str(tmp_path / "old.json"), *argv])
    old.main()
    before = json.loads((tmp_path / "old.json").read_text())
    now = cross_eval(monkeypatch, tmp_path / "new.json", *argv)
    assert now["meta"] == before["meta"] and now["pairs"] == before["pairs"]
    assert (now["key"], now["scene_set"]) == (before["key"], before["scene_set"])
    assert len(now["trips"]) == len(before["trips"])
    for a, b in zip(now["trips"], before["trips"], strict=True):
        assert {k: v for k, v in a.items() if k not in ("goal_entry_s", "end_s")} == b
        assert set(a) - set(b) == {"goal_entry_s", "end_s"}


# --- val_suite pass-through and val_eval's refusal ---------------------------------------------


def test_val_suite_passes_the_options_only_when_set():
    specs = {"x": "/R/x/model.zip"}
    base = vs.cross_eval_cmd("OUT", specs, "x", 4, "T1", 2)
    assert base == [sys.executable, str(vs.CROSS_EVAL), "--kind=T1", "--n=4", "--jobs=2",
                    f"--key={tp.SELECT_KEY}", "--focus=x", "--", "OUT", "x=/R/x/model.zip"]
    assert vs.cross_eval_cmd("OUT", specs, "x", 4, "T1", 2, "none", None) == base
    cmd = vs.cross_eval_cmd("OUT", specs, "x", 4, "T1", 2, "touch", 90.0)
    assert cmd == [*base[:7], "--knockout=touch", "--time-limit=90.0", *base[7:]]


def test_val_suite_records_the_options(tmp_path, monkeypatch):
    import test_tidycarry_val_suite as tvs

    lin.lineage.cache_clear()
    tree = {"X": tvs._run(tmp_path, "X", seed=1), "P": tvs._run(tmp_path, "P", seed=11),
            "S": tvs._run(tmp_path, "S", seed=5)}
    succ = {"x": (1,), "x-mirror": (1, 1), **{k: (1, 1) for k in tvs.SCRIPTED_REL},
            "p": (1, 1), "s": (1, 1)}
    rel = {"x": "same root", "x-mirror": "same root", **tvs.SCRIPTED_REL, "p": "strangers",
           "s": "strangers"}
    result = tvs.stub_result("x", succ, rel)
    argv = [f"x={tree['X']}", "--pool", f"p={tree['P']}", "--stranger", f"s={tree['S']}",
            "--n", "4"]
    j, child = tvs.run_stubbed(tmp_path, monkeypatch, argv, result)
    assert "--knockout=touch" not in child and not {"knockout", "time_limit"} & set(j)
    knock = {"kind": "touch", "focus": ["x"], "channels": {"x": NO_READER}, "value": "v"}
    result["meta"].update(knockout=knock, time_limit=60.0)
    j, child = tvs.run_stubbed(tmp_path, monkeypatch,
                               [*argv, "--knockout", "touch", "--time-limit", "60"], result)
    assert child[5:7] == ["--knockout=touch", "--time-limit=60.0"] and child[7] == "--"
    assert j["knockout"] == knock and j["time_limit"] == 60.0
    assert j["lineage"]["stranger_val_root"] == {"s": False}
    with pytest.raises(SystemExit, match="positive"):
        vs.main([str(tmp_path / "bad.json"), *argv, "--time-limit", "0"])
    lin.lineage.cache_clear()


def test_val_eval_never_takes_a_diagnostic_result(tmp_path):
    import test_tidycarry_val_eval as tve

    doc = tve.suite_doc(tve.BASE, n=2, model="/R/A/model.zip", runs=tmp_path)
    assert ve.matches(doc, tve.SET, tmp_path, "/R/A/model.zip")
    for extra in ({"knockout": {"kind": "touch"}}, {"time_limit": 60.0},
                  {"cross_eval": {"meta": {"knockout": {"kind": "touch"}}}},
                  {"cross_eval": {"meta": {"time_limit": 90.0}}}):
        assert not ve.matches({**doc, **extra}, tve.SET, tmp_path, "/R/A/model.zip")
    assert ve.matches({**doc, "cross_eval": {"meta": {"n": 2}}}, tve.SET, tmp_path,
                      "/R/A/model.zip")
