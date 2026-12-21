"""Build v3a17 (crasni/adaptive ddcbba1 + speed-route + playbook items B1-B6, C1, C2):

1. flag-off identity: a short train_ppo run of v3a17 with every new flag off saves the files of the
   same run on crasni/adaptive (ddcbba1, unpacked with git archive), with and without the speed
   flags (--native-step auto --prefetch-models --fast-collect);
2. each playbook hook gives the same saved files with and without the speed flags (the fast paths
   reproduce the old ones, or fall back to them).

"The same saved files": model.zip's policy weights, vecnormalize.pkl's statistics, every trip of
outcomes.jsonl and every progress.csv row (but the wall-clock and speed/ columns)."""

from __future__ import annotations

import csv
import io
import json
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
SPEED = ["--native-step", "auto", "--prefetch-models", "--fast-collect"]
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
    trips = _trips(out)
    assert not any(k in t for t in trips for k in ("brake_mean", "twin", "goal_shift"))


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
    assert "native step: on" in r.stdout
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
