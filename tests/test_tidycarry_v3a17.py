"""Build v3a17 (crasni/adaptive ddcbba1 + speed-route + playbook items B1-B6, C1, C2):

1. flag-off identity: a short train_ppo run of v3a17 with every new flag off saves the files of the
   same run on crasni/adaptive (ddcbba1, unpacked with git archive), with and without the speed
   flags (--native-step auto --prefetch-models --fast-collect --pin-lanes all);
2. each playbook hook gives the same saved files with and without the speed flags (the fast paths
   reproduce the old ones, or fall back to them);
3. the same, trip by trip: each hook's per-trip records (twin, goal_shift, post_shift, brake, ...)
   from the lanes, with and without the native step and the prefetched models;
4. the reward terms that short runs of an untrained robot never trigger (Brake, GoalDamp) give the
   same values per decision in the Python loop, the native loop and on a prebuilt model.

"The same saved files": model.zip's policy weights, vecnormalize.pkl's statistics, every row of
outcomes.jsonl (the trip counts and means of each --log-every) and progress.csv (but the
wall-clock and speed/ columns; v3a17 also logs critic/ev_*, B2, which the base does not)."""

from __future__ import annotations

import csv
import io
import json
import os
import pickle
import subprocess
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch as th

ROOT = Path(__file__).resolve().parents[1]
BASE = "ddcbba1"  # crasni/adaptive, the build v3a17 starts from
SPEED = ["--native-step", "auto", "--prefetch-models", "--fast-collect", "--pin-lanes", "all"]
COMMON = ["--lanes", "2", "--n-steps", "64", "--batch-size", "64", "--epochs", "1", "--net",
          "32,32", "--scenes", "T1:1,empty-short:1", "--robot-steps", "2048", "--log-every",
          "256", "--eval-n", "0", "--workers", "2", "--reader", "1", "--seed", "2"]


def _run(root: Path, out: Path, extra: list[str]) -> subprocess.CompletedProcess:
    r = subprocess.run([sys.executable, str(root / "scripts/tidycarry/train_ppo.py"), *COMMON,
                        "--output-dir", str(out), *extra], capture_output=True, text=True,
                       timeout=600, cwd=root)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return r


def _rows(d: Path) -> list[dict]:
    return [{k: v for k, v in row.items()
             if not k.startswith("speed/") and k not in ("time/fps", "time/time_elapsed")}
            for row in csv.DictReader(open(d / "progress.csv"))]


def _trips(d: Path) -> list[dict]:
    return [{k: v for k, v in json.loads(x).items() if k != "elapsed_s"}
            for x in open(d / "outcomes.jsonl")]


def _weights(d: Path) -> dict:
    import zipfile

    with zipfile.ZipFile(d / "model.zip") as z:
        return th.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)


def _norm(d: Path) -> dict:
    with open(d / "vecnormalize.pkl", "rb") as f:
        v = pickle.load(f)
    out = {}
    for name in ("obs_rms", "ret_rms"):
        rms = getattr(v, name, None)
        if rms is not None:
            out[name] = (rms.mean, rms.var, rms.count)
    return out


def _same(a: Path, b: Path) -> None:
    ra, rb = _rows(a), _rows(b)
    assert len(ra) == len(rb) and ra
    for x, y in zip(ra, rb, strict=True):
        common = x.keys() & y.keys()
        assert {k: x[k] for k in common} == {k: y[k] for k in common}
    assert _trips(a) == _trips(b) and _trips(a)
    wa, wb = _weights(a), _weights(b)
    assert wa.keys() == wb.keys() and all(th.equal(wa[k], wb[k]) for k in wa)
    na, nb = _norm(a), _norm(b)
    assert na.keys() == nb.keys()
    for k in na:
        for p, q in zip(na[k], nb[k], strict=True):
            assert np.array_equal(p, q), k


@pytest.fixture(scope="module")
def base_root(tmp_path_factory) -> Path:
    """crasni/adaptive as it was (git archive: no worktree, nothing left in the repository)."""
    try:
        data = subprocess.run(["git", "archive", BASE], cwd=ROOT, capture_output=True,
                              check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"commit {BASE} not available")
    root = tmp_path_factory.mktemp("adaptive")
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(root, filter="data")
    return root


@pytest.fixture(scope="module")
def base_run(base_root, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("runs") / "adaptive"
    _run(base_root, out, [])
    return out


@pytest.mark.parametrize("speed", [False, True], ids=["plain", "speed"])
def test_flag_off_is_adaptive(base_run, tmp_path, speed):
    out = tmp_path / "v3a17"
    _run(ROOT, out, SPEED if speed else [])
    _same(base_run, out)
    new = _rows(out)[0].keys() - _rows(base_run)[0].keys()
    assert all(k.startswith("critic/ev") for k in new), new
    assert _trips(out)[0].keys() == _trips(base_run)[0].keys()


# each hook alone, as the run manager would launch it (small weights; the numbers do not matter)
HOOKS = {
    "brake": ["--r-brake", "0.05"],
    "axial-damp": ["--r-axial", "0.1", "--r-goal-damp", "0.1"],
    "goal-approach": ["--scenes", "goal-approach:1,T1:1"],
    "route-margin": ["--route-margin", "0.15"],
    "twins": ["--sight-twins", "0.5"],
    "twins-plain": ["--sight-twins", "0.5", "--sight-twins-mode", "plain"],
    "deform": ["--lanes", "3", "--scripted", "deform", "--scripted-lanes", "1"],
    "critic-lane": ["--critic-lane"],
    "teacher-input": ["--teacher-input"],
}


FALLS_BACK = {"critic-lane"}  # the teacher is a plain policy on a wider input


@pytest.mark.parametrize("hook", list(HOOKS))
def test_hook_same_with_speed_flags(tmp_path, hook):
    a, b = tmp_path / "plain", tmp_path / "speed"
    _run(ROOT, a, HOOKS[hook])
    r = _run(ROOT, b, HOOKS[hook] + SPEED)
    _same(a, b)
    if "native step: unavailable" in r.stdout:
        pytest.skip("no C loop on this host")
    if len(os.sched_getaffinity(0)) > 3:  # 2 workers and the trainer, each on a core
        assert "fast lanes: pinned" in r.stdout, r.stdout[-1500:]
    # the lane-critic policies (B2, C2 student) collect with SB3's own loop (fast_collect.why_not)
    assert ("using Stable-Baselines3" in r.stdout) == (hook in FALLS_BACK), r.stdout[-1500:]


def test_pool_edit_and_student_same_with_speed_flags(tmp_path):
    """The hooks that need a saved model: B1's pool edit (a pool partner) and C2's student (a
    teacher)."""
    teacher = tmp_path / "teacher"
    _run(ROOT, teacher, ["--teacher-input"])
    partner = tmp_path / "partner"
    _run(ROOT, partner, [])
    for name, extra in (
            ("pool", ["--lanes", "3", "--pool", f"p={partner / 'model.zip'}", "--pool-lanes", "1",
                      "--pool-goal-shift", "0.1,0.3", "--pool-post-shift", "0.2,0.4",
                      "--allow-heldout"]),
            ("student", ["--teacher", str(teacher / "model.zip"), "--teacher-coef", "0.5",
                         "--teacher-warmup", "0"])):
        a, b = tmp_path / f"{name}-plain", tmp_path / f"{name}-speed"
        _run(ROOT, a, extra)
        r = _run(ROOT, b, extra + SPEED)
        _same(a, b)
        assert ("using Stable-Baselines3" in r.stdout) == (name == "student")


# ---- 3. trip records, in process ----
sys.path.insert(0, str(ROOT / "scripts" / "tidycarry"))


def _parse(argv: list[str]):
    import argparse

    import train_ppo as tp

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


def _need_native() -> None:
    from who_leads.envs.tidycarry import native

    try:
        native.load()
    except native.NativeUnavailable:
        pytest.skip("no C loop on this host")


def _episodes(argv: list[str], decisions: int = 300) -> tuple[list[dict], float]:
    import train_ppo as tp

    a = _parse(argv)
    tp.check_native_step(a)
    venv = tp.make_vec_env(a)
    try:
        venv.reset()
        rng = np.random.default_rng(7)
        obs_sum = 0.0
        for _ in range(decisions):
            venv.step_async(rng.uniform(-1, 1, (venv.num_envs, 3)).astype(np.float32))
            obs, rew, done, _ = venv.step_wait()
            obs_sum += float(np.abs(obs).sum()) + float(np.abs(rew).sum())
        eps = [{k: v for k, v in ep.items() if k != "elapsed_s"} for ep in venv.episodes]
    finally:
        venv.close()
    return eps, obs_sum


TRIP_HOOKS = {  # hook -> (flags, a key some trip record must carry)
    "brake": (["--r-brake", "1.0"], "brake"),
    "axial-damp": (["--r-axial", "1.0", "--r-goal-damp", "1.0"], "goal_damp"),
    "goal-approach": (["--scenes", "goal-approach:1"], None),
    "twins": (["--sight-twins", "0.7"], "twin"),
    "twins-plain": (["--sight-twins", "0.7", "--sight-twins-mode", "plain"], "twin"),
    "deform": (["--scripted", "deform", "--scripted-lanes", "2"], None),
    "critic-lane": (["--critic-lane"], None),
    "teacher-input": (["--teacher-input"], None),
}
LANES = ["--lanes", "3", "--n-steps", "50", "--scenes", "T1:1,empty-short:1", "--workers", "2",
         "--prefetch", "2", "--seed", "3"]


@pytest.mark.parametrize("hook", list(TRIP_HOOKS))
def test_trip_records_same_with_native_and_prefetched_models(hook):
    _need_native()
    flags, key = TRIP_HOOKS[hook]
    plain = _episodes(LANES + flags)
    fast = _episodes(LANES + flags + ["--native-step", "auto", "--prefetch-models"])
    assert plain == fast
    eps = plain[0]
    assert len(eps) >= 6
    if key is not None:
        assert any(key in ep for ep in eps), (hook, eps[0].keys())
    if hook == "goal-approach":
        assert all(ep["kind"] == "goal-approach" for ep in eps)


def test_pool_edit_trip_records_same_with_native_and_prefetched_models(tmp_path):
    _need_native()
    partner = tmp_path / "partner"
    _run(ROOT, partner, [])
    flags = ["--pool", f"p={partner / 'model.zip'}", "--pool-lanes", "2", "--pool-goal-shift",
             "0.1,0.3", "--pool-post-shift", "0.2,0.4", "--allow-heldout"]
    plain = _episodes(LANES + flags)
    assert plain == _episodes(LANES + flags + ["--native-step", "auto", "--prefetch-models"])
    edited = [ep for ep in plain[0] if ep.get("goal_shift") is not None]
    assert edited and any(ep.get("post_shift") is not None for ep in plain[0])


# ---- 4. Brake and GoalDamp per decision: Python loop, native loop, prebuilt model ----


def _drive(kind: str, seed: int, native: bool, prebuilt: bool):
    import argparse

    from reward import Brake, GoalDamp
    from scenes import make_scene

    from who_leads.envs.tidycarry.env import TidyCarryEnv
    from who_leads.envs.tidycarry.params import Params
    from who_leads.envs.tidycarry.partners import Scripted

    a = argparse.Namespace(r_brake=1.0, r_goal_damp=1.0, goal_damp_radius=0.35)
    p = Params()
    env = TidyCarryEnv("T1", p)
    if native:
        env.use_native()
    sc = make_scene(kind, seed, p)
    built = env.prebuild(sc) if prebuilt else None
    env.reset(scene=sc, built=built) if built else env.reset(scene=sc)
    rng = np.random.default_rng(seed)
    drivers = [Scripted("deform"), Scripted("deform")]
    for i, d in enumerate(drivers):
        d.reset(env, i, rng)
    brake, damp = Brake(a, p), GoalDamp(a)
    brake.reset(env)
    damp.reset()
    out = []
    for _ in range(600):
        act = np.stack([d.act(env) for d in drivers]).astype(np.float32)
        obs, _, term, trunc, info = env.step(act)
        out.append((obs.tobytes(), brake(env, info["events"]), damp(info, 1.0),
                    repr(info["events"])))
        if term or trunc:
            break
    return out, brake.total, brake.contact_speed, damp.total, info["outcome"]


def test_brake_and_goal_damp_same_in_the_native_loop():
    _need_native()
    brakes, damps = [], []
    for kind in ("T1", "goal-approach"):
        for seed in range(4):
            runs = [_drive(kind, seed, n, b) for n, b in ((False, False), (True, False),
                                                          (True, True))]
            assert runs[1] == runs[0] and runs[2] == runs[0], (kind, seed)
            brakes.append(runs[0][1])
            damps.append(runs[0][3])
    assert min(brakes) < 0 and min(damps) < 0  # both terms fire on some of these trips


def _lane_trips(argv: list[str], trips: int = 8) -> tuple[list[dict], float]:
    """A self-play Lane (train_ppo's own wiring of the reward terms) driven on both seats by the
    deform scripted partner, which reaches goals and meets posts; prefetched models built as the
    fast lanes do in their spare moments."""
    import train_ppo as tp

    from who_leads.envs.tidycarry.partners import Scripted

    a = _parse(argv)
    tp.check_native_step(a)
    lane = tp.Lane(a, 0, tp.lane_partners(a, 0, None))
    lane.reset()
    rng = np.random.default_rng(5)
    drivers = [Scripted("deform"), Scripted("deform")]
    for i, d in enumerate(drivers):
        d.reset(lane.env, i, rng)
    eps, total = [], 0.0
    while len(eps) < trips:
        while lane.prefetch(0, True):
            pass
        out = lane.step(np.stack([d.act(lane.env) for d in drivers]).astype(np.float32))
        total += float(np.sum(out[1]))
        if out[4] is not None:
            eps.append({k: v for k, v in out[4].items() if k != "elapsed_s"})
            for i, d in enumerate(drivers):
                d.reset(lane.env, i, rng)
    return eps, total


def test_reward_terms_through_the_lane_same_in_the_native_loop():
    _need_native()
    argv = ["--lanes", "1", "--scenes", "T1:1,goal-approach:1", "--prefetch", "2", "--seed", "3",
            "--r-brake", "1.0", "--r-goal-damp", "1.0", "--r-axial", "1.0"]
    plain = _lane_trips(argv)
    assert plain == _lane_trips(argv + ["--native-step", "auto", "--prefetch-models"])
    eps = plain[0]
    assert any(ep["brake"] < 0 for ep in eps) and any(ep["goal_damp"] < 0 for ep in eps)
    assert any(ep["kind"] == "goal-approach" for ep in eps)
