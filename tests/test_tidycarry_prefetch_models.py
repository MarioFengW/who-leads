"""train_ppo --prefetch-models (T148 speed-route, Part B): the MuJoCo model of a coming trip is
compiled in a worker's pause instead of at the trip's first step. The model is the same either
way, so nothing a lane sends may change: these tests compare, bit for bit, an env reset with and
without a model built ahead, a Lane with and without the flag, and the fast vec env with the flag
against the pipe vec env without it. They also check that models built ahead are really used and
that one compiled for other physics is not."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import scene_from_seed

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
sys.path.insert(0, str(Path(__file__).parent))
import train_ppo as tp  # noqa: E402
from test_tidycarry_speed import (  # noqa: E402
    ADAPTIVE,
    EVERYTHING,
    _actions,
    _parse,
    _same,
    _vec_stream,
    short_trips,  # noqa: F401  (a fixture)
)


def _trip(env, scene, built, acts):
    out = [env.reset(scene=scene, built=built) if built else env.reset(scene=scene)]
    for x in acts:
        out.append(env.step(x))
        if out[-1][2] or out[-1][3]:
            break
    return out


@pytest.mark.parametrize("task,seed", [("T1", 3), ("T4", 5), ("T8", 11)])
def test_reset_with_a_model_built_ahead_is_the_same_trip(task, seed):
    p = Params()
    scene = scene_from_seed(task, seed, p)
    other = scene_from_seed(task, seed + 1, p)  # the trip before: another model
    acts = [np.asarray(x, np.float64) for x in _actions(2, 150, seed)]
    plain, ahead = TidyCarryEnv(task, p), TidyCarryEnv(task, p)
    for env in (plain, ahead):
        env.reset(scene=other)
        env.step(acts[0])
    built = ahead.prebuild(scene)
    a, b = _trip(plain, scene, None, acts), _trip(ahead, scene, built, acts)
    assert ahead.model is built[1] and ahead.data is built[2]
    assert len(a) == len(b) > 20
    for t, (x, y) in enumerate(zip(a, b, strict=True)):
        assert _same(x, y), f"step {t}"
    assert plain.data.qpos.tobytes() == ahead.data.qpos.tobytes()
    assert plain.data.qvel.tobytes() == ahead.data.qvel.tobytes()


def test_a_model_built_for_other_physics_is_not_used():
    p = Params()
    scene = scene_from_seed("T4", 2, p)
    env = TidyCarryEnv("T4", p)
    built = env.prebuild(scene)
    env.params = dataclasses.replace(p, bar_mass=p.bar_mass * 2)  # part of the model
    env.reset(scene=scene, built=built)
    assert env.model is not built[1]
    assert float(env.model.body("bar").mass[0]) != float(built[1].body("bar").mass[0])
    # a change the model does not contain (sensor noise) keeps the model built ahead
    env2 = TidyCarryEnv("T4", p)
    built2 = env2.prebuild(scene)
    env2.params = dataclasses.replace(p, wrist_noise_force=p.wrist_noise_force + 1.0)
    env2.reset(scene=scene, built=built2)
    assert env2.model is built2[1]
    # the same obstacles as the trip before: the env keeps its model, the spare one is dropped
    again = env2.prebuild(scene)
    env2.reset(scene=scene, built=again)
    assert env2.model is built2[1]


def _lane_stream(a, lane: int, acts, ahead: int, heavy: bool):
    ln = tp.Lane(a, lane, tp.lane_partners(a, lane, None), ahead)
    used = []
    real = ln.env.reset

    def reset(*x, built=None, **k):
        out = real(*x, built=built, **k) if built else real(*x, **k)
        used.append(built is not None and ln.env.model is built[1])
        return out

    ln.env.reset = reset
    got = [ln.reset()]
    for t, x in enumerate(acts):
        if t % 3 == 0:  # some spare moments, as between decisions; every other one a pause
            for depth in range(ahead):
                ln.prefetch(depth, heavy and t % 2 == 0)
        got.append(ln.step(x))
    return got, used, ln


@pytest.mark.parametrize("argv,ahead", [(ADAPTIVE, 2), (EVERYTHING, 3),
                                        (EVERYTHING + ["--route-margin", "0.2"], 3)])
def test_lane_with_models_built_ahead_sends_the_same(short_trips, argv, ahead):  # noqa: F811
    off = _parse(argv + ["--lanes", "8"])
    on = _parse(argv + ["--lanes", "8", "--prefetch-models"])
    assert on.prefetch_models and not off.prefetch_models
    lane = 3
    acts = _actions(2, 420, seed=lane)
    old, used_old, _ = _lane_stream(off, lane, acts, ahead, heavy=True)
    new, used_new, ln = _lane_stream(on, lane, acts, ahead, heavy=True)
    assert len(old) == len(new) == 421
    for t, (x, y) in enumerate(zip(old, new, strict=True)):
        assert _same(x, y), f"step {t}"
    trips = [x[4] for x in old[1:] if x[4]]
    assert len(trips) >= 8
    assert not any(used_old) and sum(used_new) >= 4  # models built ahead were really used
    assert len(ln.models) <= ahead  # models of trips no longer coming are dropped


def test_lane_without_a_pause_builds_nothing_ahead(short_trips):  # noqa: F811
    """Short slices only (the worker is busy): no model is compiled between two steps."""
    on = _parse(ADAPTIVE + ["--lanes", "8", "--prefetch-models"])
    acts = _actions(2, 200, seed=1)
    _, used, ln = _lane_stream(on, 3, acts, 2, heavy=False)
    assert not any(used) and not ln.models


def test_fast_vec_env_with_models_built_ahead_gives_the_pipe_stream(short_trips):  # noqa: F811
    pytest.importorskip("stable_baselines3")
    base = EVERYTHING + ["--lanes", "5", "--n-steps", "50"]
    a = _parse(base + ["--vec-env", "pipe"])
    actions = _actions(tp.transitions_per_step(a), 260, seed=9)
    old, old_trips = _vec_stream(a, actions)
    assert len(old_trips) >= 20
    for how in (["--workers", "2", "--prefetch-models"],
                ["--workers", "5", "--prefetch-models", "--spin-ms", "0", "--prefetch", "1"],
                ["--workers", "3", "--prefetch-models", "--native-step", "auto",
                 "--route-margin", "0"]):
        new, new_trips = _vec_stream(_parse(base + how), actions)
        for t, (x, y) in enumerate(zip(old, new, strict=True)):
            assert _same(x, y), f"{how}: step {t}"
        assert _same(old_trips, new_trips), how
