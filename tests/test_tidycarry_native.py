"""--native-step (envs/tidycarry/native.py, tidystep.c): the env's substep loop in C gives every
number the Python loop gives, to the last bit, and the flag off changes nothing.

- Whole trips, a Python env and a C env side by side on the same scenes and actions: every
  observation, info entry, outcome, event list, replay frame, qpos / qvel / applied force and the
  servo's internal state after every decision, for Params variants (also changed mid-episode, as
  Lane._set_noise and --sight do), with drivers that make every outcome and every detach reason
  happen. WHO_LEADS_SLOW=1 runs many more scenes.
- One C env over many scenes (model rebuilt and reused), a substep_hook (probe.py: Python loop),
  the C copies of math.hypot and of the squares, the build cache, the fallback when the library
  cannot be built or fails its check, and whole lanes (train_ppo.Lane, both vec envs).
- Seeded bugs: mutated copies of tidystep.c must be refused at load or caught by the trips.

Every build goes into a pytest temp dir ($WHO_LEADS_NATIVE_DIR), never into ~/.cache.
WHO_LEADS_NATIVE_SOURCE=<file.c> runs the whole file against another copy of tidystep.c (used to
check that the tests catch seeded bugs)."""

import argparse
import collections
import ctypes
import dataclasses
import math
import os
import random
import stat
import struct
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest
import test_tidycarry_speed as sp
from test_tidycarry_speed import short_trips  # noqa: F401  (fixture)

from who_leads.envs.tidycarry import native
from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.probe import ProbeTidyCarry
from who_leads.envs.tidycarry.scene import Scene, scene_from_seed

tp = sp.tp  # scripts/tidycarry/train_ppo.py (test_tidycarry_speed puts that folder on sys.path)
lanes = sys.modules["lanes"]  # scripts/tidycarry/lanes.py, imported by train_ppo

SLOW = os.environ.get("WHO_LEADS_SLOW") == "1"
ROOT = Path(__file__).parents[1]
NATIVE_MODULE = "who_leads.envs.tidycarry.native"


@pytest.fixture(scope="module", autouse=True)
def _native_dir(tmp_path_factory):
    """All builds of this file in a temp dir; a fresh load for the module."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WHO_LEADS_NATIVE_DIR", str(tmp_path_factory.mktemp("native")))
        src = os.environ.get("WHO_LEADS_NATIVE_SOURCE")
        if src:
            mp.setattr(native, "SOURCE", Path(src))
        mp.setattr(native, "_LIB", None)
        mp.setattr(native, "_WHY", "")
        yield


@pytest.fixture
def lib():
    try:
        return native.load()
    except native.NativeUnavailable as why:
        pytest.skip(f"the C loop cannot be built or loaded here: {why}")


@pytest.fixture
def fresh(monkeypatch, tmp_path):
    """An empty native dir and no library loaded yet (restored after the test)."""
    folder = tmp_path / "native"
    folder.mkdir()
    monkeypatch.setenv("WHO_LEADS_NATIVE_DIR", str(folder))
    monkeypatch.setattr(native, "_LIB", None)
    monkeypatch.setattr(native, "_WHY", "")
    return folder


# -------------------------------------------------------------------------------------------------
# comparing two envs
# -------------------------------------------------------------------------------------------------

STATE = ("decisions", "physics_steps", "substeps", "step_dt", "bump_decisions", "touch_count",
         "collision_count", "_closed_contact_time", "_in_goal_s", "_touched", "outcome",
         "_commands", "_targets", "_above", "_norms", "_contacts", "_step_events", "time")
DATA = ("qpos", "qvel", "qacc", "qacc_warmstart", "qfrc_applied", "xfrc_applied", "sensordata",
        "act", "ctrl", "eq_active")


def _bits(x):
    """A float's bits; np.float64 and float alike (see same_env)."""
    return float(x).hex() if isinstance(x, (float, np.floating)) else x


def same_env(py: TidyCarryEnv, nat: TidyCarryEnv, where: str) -> None:
    """Everything the env holds, bit for bit (types included, but for one thing: the Python loop
    leaves np.float64 in `_commands` (targets come from qpos), the C loop Python floats; the same
    IEEE doubles, and they never reach an output)."""
    for k in STATE:
        a, b = getattr(py, k), getattr(nat, k)
        if k == "_commands":
            a, b = ([[_bits(v) for v in row] for row in x] for x in (a, b))
        assert sp._same(a, b), f"{where}: env.{k}"
    for k in DATA:
        a, b = getattr(py.data, k), getattr(nat.data, k)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes(), f"{where}: data.{k}"
    assert repr(py.data.time) == repr(nat.data.time), f"{where}: data.time"
    assert py.data.ncon == nat.data.ncon, f"{where}: data.ncon"
    assert py._qvel_pre.tobytes() == nat._qvel_pre.tobytes(), f"{where}: _qvel_pre"
    assert py._noise.tobytes() == nat._noise.tobytes(), f"{where}: _noise"
    assert py._noise_rng.bit_generator.state == nat._noise_rng.bit_generator.state, where
    assert py.params == nat.params, where
    assert len(py.frames) == len(nat.frames), f"{where}: frame count"


def same_reset(a, b, where: str) -> None:
    (oa, ia), (ob, ib) = a, b
    assert oa.dtype == ob.dtype and oa.tobytes() == ob.tobytes(), f"{where}: obs"
    same_info(ia, ib, where)


def same_step(a, b, where: str) -> None:
    oa, ra, ta, ua, ia = a
    ob, rb, tb, ub, ib = b
    assert oa.dtype == ob.dtype and oa.shape == ob.shape and oa.tobytes() == ob.tobytes(), \
        f"{where}: obs"
    assert sp._same(ra, rb) and sp._same(ta, tb) and sp._same(ua, ub), f"{where}: r / ends"
    same_info(ia, ib, where)


def same_info(ia: dict, ib: dict, where: str) -> None:
    assert list(ia) == list(ib), f"{where}: info keys"
    for k in ia:
        if k == "scene":
            assert ia[k] == ib[k], f"{where}: info[scene]"
            continue
        assert sp._same(ia[k], ib[k]), f"{where}: info[{k!r}] {ia[k]!r} != {ib[k]!r}"


def same_frames(py: TidyCarryEnv, nat: TidyCarryEnv, start: int, where: str) -> None:
    for k in range(start, len(py.frames)):
        assert sp._same(py.frames[k], nat.frames[k]), f"{where}: frame {k}"


# -------------------------------------------------------------------------------------------------
# drivers: actions from the Python env's state (both envs get the same array)
# -------------------------------------------------------------------------------------------------


def _bar_xy(env):
    return env.data.qpos[env._bar_q], env.data.qpos[env._bar_q + 1]


def _toward(env, ang: float, v: float) -> np.ndarray:
    """Both robots ask for bar velocity v (x max_speed) in world direction `ang` (each in its own
    bar frame: robot 1's is turned by pi)."""
    th = env.bar_yaw()
    return np.array([[v * math.cos(ang - th), v * math.sin(ang - th), 0.0],
                     [v * math.cos(ang - th - math.pi), v * math.sin(ang - th - math.pi), 0.0]])


def _nearest_thing(env) -> float:
    """World direction from the bar centre to the nearest obstacle centre or outer wall."""
    bx, by = _bar_xy(env)
    best = (math.inf, 0.0)
    for s in env.scene.obstacles:
        d = math.hypot(s.center[0] - bx, s.center[1] - by)
        best = min(best, (d, math.atan2(s.center[1] - by, s.center[0] - bx)))
    w, h = env.scene.arena
    for d, ang in ((bx, math.pi), (w - bx, 0.0), (by, -math.pi / 2), (h - by, math.pi / 2)):
        best = min(best, (d, ang))
    return best[1]


def make_driver(name: str):
    """A fresh driver: callable(env, t, rng) -> (2, 3) actions."""
    st: dict = {}
    fixed = {"pull": [[-1.0, 0, 0], [-1.0, 0, 0]],  # apart along the bar: detach by force
             "squeeze": [[1.0, 0, 0], [1.0, 0, 0]],  # together: detach by force
             "shear": [[0, 1.0, 0], [0, 1.0, 0]],  # opposite sideways: moment / arm limit
             "twist": [[0, 0, 1.0], [0, 0, -1.0]],  # opposite turns: moment / arm limit
             "spin": [[0, 0, 1.0], [0, 0, 1.0]]}  # turn together: into things, moment (stiff)

    def drive(env, t, rng):
        if name == "goal":  # smooth goal seeking, slowing down near the goal: success
            bx, by = _bar_xy(env)
            gx, gy = env.scene.goal
            d = math.hypot(gx - bx, gy - by)
            if d < 0.08:
                return np.zeros((2, 3))
            return _toward(env, math.atan2(gy - by, gx - bx), min(1.0, 0.8 * d))
        if name == "random":  # random pushes held for 5 decisions
            if t % 5 == 0:
                st["a"] = rng.uniform(-1, 1, (2, 3))
            return st["a"]
        if name == "jitter":  # a new random action every decision, past the [-1, 1] clip
            return rng.uniform(-1.3, 1.3, (2, 3))
        if t < 5:
            return np.zeros((2, 3))
        if name in fixed:
            return np.array(fixed[name])
        if name == "ram":  # full speed into the nearest thing: collision by speed
            st.setdefault("ang", _nearest_thing(env))
            return _toward(env, st["ang"], 1.0)
        if name.startswith("creep"):  # slowly into it, then keep pushing: touch, then duration
            st.setdefault("ang", _nearest_thing(env))
            return _toward(env, st["ang"], float(name[5:]))
        raise KeyError(name)

    return drive


DRIVERS = ("goal", "random", "jitter", "pull", "squeeze", "shear", "twist", "spin", "ram",
           "creep0.2", "creep0.1")

# -------------------------------------------------------------------------------------------------
# 1. whole trips
# -------------------------------------------------------------------------------------------------

SEEN = {"outcomes": collections.Counter(), "reasons": collections.Counter(),
        "contacts": collections.Counter(), "decisions": 0, "cases": set()}


def _ramp(t: int) -> dict:  # like Lane._set_noise: a new Params object every decision
    frac = min(1.0, t / 30)
    return {"wrist_noise_force": frac * 0.5, "wrist_noise_moment": frac * 0.05}


VARIANTS = {
    # name: (Params, {decision of the episode: changes to env.params at that decision} or callable)
    "default": (Params(), None),
    "no_contact_end": (Params(contact_ends_episode=False), None),
    "rigid": (Params(twist_mode="rigid"), None),
    "stiff": (Params(twist_mode="stiff"), None),
    "no_yaw_limit": (Params(yaw_limit=None), None),
    "push_cap_374": (Params(push_cap=374.0), None),
    "no_wrist_noise": (Params(wrist_noise_force=0.0, wrist_noise_moment=0.0), None),
    "noise_ramp": (Params(wrist_noise_force=0.0, wrist_noise_moment=0.0), _ramp),
    "push_cap_mid": (Params(), {8: {"push_cap": 374.0}, 30: {"push_cap": 30.0},
                                60: {"push_cap": 65.0}}),
    "detach_mid": (Params(contact_ends_episode=False),
                   {10: {"detach_force": 35.0}, 25: {"detach_force": 14.0, "detach_moment": 2.5},
                    45: {"yaw_limit": None, "detach_force": 22.0},
                    70: {"yaw_limit": 1.2, "detach_time": 0.01}}),
    "servo_mid": (Params(twist_mode="stiff"),
                  {6: {"twist_mode": "rigid"}, 20: {"servo_gain": 600.0, "yaw_gain": 60.0},
                   40: {"max_accel": 1.5, "max_yaw_accel": 3.0, "yaw_torque_cap": 20.0},
                   65: {"twist_mode": "stiff", "servo_gain": 1150.0}}),
    # bounds of 0: the bases cannot turn; the clamps' tie rule decides the sign of zero torques
    "zero_yaw_caps": (Params(yaw_torque_cap=0.0, max_yaw_accel=0.0), None),
}


def _changed(params: Params, change, t: int) -> Params | None:
    if change is None:
        return None
    if callable(change):
        return dataclasses.replace(params, **change(t))
    if t in change:
        return dataclasses.replace(params, **change[t])
    return None


def run_trips(params: Params, change, plan, cap: int = 3000, record: bool = True,
              stats: dict | None = None) -> int:
    """Python env and C env over `plan` [(scene, driver name, rng seed)], compared after the
    reset and every decision. Returns the number of decisions compared."""
    py = TidyCarryEnv("T1", params, record=record)
    nat = TidyCarryEnv("T1", params, record=record)
    nat.use_native()
    assert nat._native is not None and py._native is None
    n = 0
    for e, (scene, name, seed) in enumerate(plan):
        py.params = nat.params = params  # every trip starts from the variant's own params
        where = f"trip {e} ({scene.task} seed {scene.seed}, {name})"
        same_reset(py.reset(scene=scene), nat.reset(scene=scene), where)
        same_env(py, nat, where)
        same_frames(py, nat, 0, where)
        drive, rng = make_driver(name), np.random.default_rng(seed)
        for t in range(cap):
            for env in (py, nat):  # each env gets its own new Params object
                p = _changed(env.params, change, t)
                if p is not None:
                    env.params = p
            act = drive(py, t, rng)
            before = len(py.frames)
            a = py.step(act)
            b = nat.step(act.copy())
            n += 1
            at = f"{where}, decision {t + 1}"
            same_step(a, b, at)
            same_env(py, nat, at)
            same_frames(py, nat, before, at)
            if stats is not None:
                for fr in py.frames[before:]:
                    for ev in fr["events"]:
                        if ev["type"] == "detach":
                            stats["reasons"][ev["reason"]] += 1
                        elif ev["type"] == "collision":
                            stats["contacts"]["collision_" + ("speed" if "v_n" in ev
                                                              else "duration")] += 1
                        else:
                            stats["contacts"][ev["type"]] += 1
            if a[2] or a[3]:
                break
        if stats is not None:
            stats["outcomes"][py.outcome] += 1
    return n


def _plan(params: Params, seeds) -> list:
    plan = []
    for task in ("T1", "T4", "T8"):
        for seed in seeds:
            base = scene_from_seed(task, seed, params)
            for k, name in enumerate(DRIVERS):
                limit = 25.0 if name == "goal" else 6.0  # short trips: timeouts too
                plan.append((dataclasses.replace(base, time_limit_s=limit), name, 1000 * seed + k))
    return plan


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_trips_are_identical(lib, variant):
    """Python loop and C loop, whole trips: every number after every decision. Default: 2 seeds
    per task (about 3,000 decisions per variant); WHO_LEADS_SLOW=1: 8 seeds."""
    params, change = VARIANTS[variant]
    seeds = range(8) if SLOW else (0, 1)
    stats = {"outcomes": collections.Counter(), "reasons": collections.Counter(),
             "contacts": collections.Counter()}
    n = run_trips(params, change, _plan(params, seeds), stats=stats)
    for k in ("outcomes", "reasons", "contacts"):
        SEEN[k].update(stats[k])
    SEEN["decisions"] += n
    SEEN["cases"].add(variant)
    assert len(stats["outcomes"]) >= 3, stats  # every variant ends trips in several ways
    assert stats["reasons"] and stats["contacts"], stats


def test_trips_covered_every_outcome():
    """Over all variants above: every outcome (but drop, see the next test), every detach reason,
    touches and both kinds of collision happened, on at least 15,000 compared decisions."""
    if SEEN["cases"] != set(VARIANTS):
        pytest.skip("needs every case of test_trips_are_identical in this run")
    print(f"\ncompared decisions: {SEEN['decisions']}; outcomes {dict(SEEN['outcomes'])}; "
          f"detach reasons {dict(SEEN['reasons'])}; contacts {dict(SEEN['contacts'])}")
    assert SEEN["decisions"] >= 15_000
    assert {"success", "timeout", "detach", "collision"} <= set(SEEN["outcomes"])
    assert {"force", "moment", "arm_limit"} <= set(SEEN["reasons"])
    assert {"touch", "collision_speed", "collision_duration"} <= set(SEEN["contacts"])


def test_drop_is_identical(lib):
    """A drop (bar on the floor) does not happen in the trips above: both grips are switched off
    by hand, the bar falls, and the floor contact is handled on the Python side of the C loop."""
    py, nat = TidyCarryEnv("T1", record=True), TidyCarryEnv("T1", record=True)
    nat.use_native()
    scene = scene_from_seed("T1", 3)
    same_reset(py.reset(scene=scene), nat.reset(scene=scene), "reset")
    for env in (py, nat):
        for name in ("robot0_grip", "robot1_grip"):
            env.data.eq_active[env.model.equality(name).id] = 0
    for t in range(200):
        a, b = py.step(np.zeros((2, 3))), nat.step(np.zeros((2, 3)))
        same_step(a, b, f"decision {t}")
        same_env(py, nat, f"decision {t}")
        same_frames(py, nat, 0, f"decision {t}")
        if a[2] or a[3]:
            break
    assert py.outcome == "drop" and "drop" in a[4]["events"]


# -------------------------------------------------------------------------------------------------
# 2. one env, many scenes
# -------------------------------------------------------------------------------------------------

OPEN = Scene("T1", None, (14.0, 10.0), (), (), (7.0, 5.0), 0.0, (1.5, 1.5), 6.0)


def test_one_env_many_scenes(lib):
    """One C env reset on scene after scene (a new model, the same scene twice, the same walls
    with another start: the model kept) stays identical to one Python env doing the same. Its C
    handle is made again exactly when the model is. The C loop may also be switched on in the
    middle of a trip."""
    T4 = scene_from_seed("T4", 2)
    scenes = [scene_from_seed("T1", 1), T4, T4, dataclasses.replace(T4, start_yaw=T4.start_yaw
                                                                     + 0.3, seed=None),
              scene_from_seed("T8", 3), OPEN, scene_from_seed("T1", 1), scene_from_seed("T8", 4),
              scene_from_seed("T8", 4)]
    # seed: the scene without a seed draws its sensor noise from the env's own generator
    py, nat = TidyCarryEnv("T1", seed=5, record=True), TidyCarryEnv("T1", seed=5, record=True)
    late = TidyCarryEnv("T1", seed=5, record=True)  # switches to C in the middle of every trip
    nat.use_native()
    models, steppers = [], []
    for e, scene in enumerate(scenes):
        scene = dataclasses.replace(scene, time_limit_s=4.0)
        r = py.reset(scene=scene)
        same_reset(r, nat.reset(scene=scene), f"scene {e}")
        same_reset(r, late.reset(scene=scene), f"scene {e} (late)")
        late._native = None
        models.append(nat.model)
        drive, rng = make_driver(("random", "goal", "twist", "creep0.1")[e % 4]), \
            np.random.default_rng(e)
        for t in range(100):
            if t == 17:
                late.use_native()
            act = drive(py, t, rng)
            a = py.step(act)
            same_step(a, nat.step(act), f"scene {e}, decision {t}")
            same_step(a, late.step(act), f"scene {e}, decision {t} (late)")
            same_env(py, nat, f"scene {e}, decision {t}")
            same_env(py, late, f"scene {e}, decision {t} (late)")
            same_frames(py, nat, 0, f"scene {e}")
            if t == 0:
                steppers.append(nat._stepper)
            if a[2] or a[3]:
                break
    # model rebuilt -> a new C handle; the same arena, walls and obstacles -> the same of both
    for k in range(1, len(scenes)):
        kept = models[k] is models[k - 1]
        assert (steppers[k] is steppers[k - 1]) == kept, k
    assert [models[k] is models[k - 1] for k in range(1, len(scenes))] == \
        [False, True, True, False, False, False, False, True]


# -------------------------------------------------------------------------------------------------
# 3. a substep_hook runs the Python loop
# -------------------------------------------------------------------------------------------------


def test_substep_hook_uses_the_python_loop(lib, monkeypatch):
    calls = {"native": 0}
    real = TidyCarryEnv._physics_step_native

    def counting(self, peak):
        calls["native"] += 1
        return real(self, peak)

    monkeypatch.setattr(TidyCarryEnv, "_physics_step_native", counting)
    py, nat = ProbeTidyCarry("T1"), ProbeTidyCarry("T1")
    nat.env.use_native()
    for seed in (1, 6):
        sa, sb = py.reset(seed), nat.reset(seed)
        assert sp._same(dataclasses.astuple(sa), dataclasses.astuple(sb))
        rng = np.random.default_rng(seed)
        for t in range(150):
            focal = rng.uniform(-1, 1, 3)
            force = rng.normal(0, 1.0, 3) * (1, 1, 0)
            a, b = py.step(focal, force), nat.step(focal, force)
            assert sp._same(dataclasses.astuple(a[0]), dataclasses.astuple(b[0])), t
            assert sp._same(dataclasses.astuple(a[1]), dataclasses.astuple(b[1])), t
            assert a[2] == b[2]
            same_env(py.env, nat.env, f"probe seed {seed}, step {t}")
            if a[2]:
                break
    assert calls["native"] == 0 and nat.env._stepper is None
    nat.env.substep_hook = None  # without the hook the C loop runs again
    nat.env.reset(seed=1)
    nat.env.step(np.zeros((2, 3)))
    assert calls["native"] == 2


# -------------------------------------------------------------------------------------------------
# 4. the C copies of math.hypot and of the squares
# -------------------------------------------------------------------------------------------------

TINY = 5e-324
DBL_MIN = sys.float_info.min
DBL_MAX = sys.float_info.max


def _edge_pairs() -> list[tuple[float, float]]:
    mags = [0.0, -0.0, TINY, -TINY, 3 * TINY, DBL_MIN / 2, DBL_MIN, -DBL_MIN, DBL_MIN * 1.5,
            1e-300, 1e-160, 1.4916681462400413e-154, 1e-17, 1.0, -1.0, 3.0, 4.0, 0.1, 1e17,
            1.3407807929942596e154, 1.3407807929942597e154, -1.3407807929942597e154, 1e200,
            1e300, 1e308, DBL_MAX / 2, DBL_MAX, -DBL_MAX, math.inf, -math.inf, math.nan]
    pairs = [(x, y) for x in mags for y in mags]
    x = 0.7
    for e in range(-1074, 1024, 7):  # equal arguments, opposite signs, neighbours, all scales
        v = math.ldexp(x, e)
        pairs += [(v, v), (v, -v), (v, math.nextafter(v, math.inf)), (-v, v * 0.5)]
    for e in range(0, 1100, 13):  # tiny / huge ratios
        pairs += [(1.0, math.ldexp(1.0, -e)), (math.ldexp(1.25, -e), 3.0)]
    return pairs


def _random_double(rng: random.Random) -> float:
    while True:  # any finite double, every binary order of magnitude equally likely
        x = struct.unpack("<d", struct.pack("<Q", rng.getrandbits(64)))[0]
        if math.isfinite(x):
            return x


def test_hypot_and_norm_are_pythons(lib):
    rng = random.Random(7)
    hyp, norm = lib.lib.py_hypot2, lib.lib.py_norm3
    pairs = _edge_pairs()
    for i in range(300_000):
        kind = i % 3
        if kind == 0:
            x, y = _random_double(rng), _random_double(rng)
        else:  # alike magnitudes (the usual case), with some ratios
            scale = math.ldexp(1.0, rng.randint(-1074, 1023))
            x = rng.uniform(-1, 1) * scale
            y = x * rng.uniform(-1, 1) * math.ldexp(1.0, rng.choice((0, 0, -1, 1, -26, 26, -52)))
        pairs.append((x, y))
    n_norm = 0
    for k, (x, y) in enumerate(pairs):
        want = math.hypot(x, y)
        assert hyp(x, y).hex() == want.hex(), (x, y)
        z = pairs[k - 1][0] if k % 2 else y * 0.5
        try:
            want = math.sqrt(x ** 2 + y ** 2 + z ** 2)
        except OverflowError:  # Python refuses x ** 2 there
            continue
        except ValueError:  # sqrt(nan) on some platforms
            continue
        got = norm(x, y, z)
        assert got.hex() == want.hex() or (math.isnan(got) and math.isnan(want)), (x, y, z)
        n_norm += 1
    assert len(pairs) > 300_000 and n_norm > 150_000


# -------------------------------------------------------------------------------------------------
# 5. fallback and refusal
# -------------------------------------------------------------------------------------------------


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# -------------------------------------------------------------------------------------------------
# what the Python loop raises, the C loop hands back
# -------------------------------------------------------------------------------------------------


def _raw_run(lib, model, data, n: int = 5) -> int:
    """`tidy_run` on any model with 6 dofs and 6 sensor values (no servo force, no limits)."""
    const = native.Const()
    const.limit_f = const.limit_m = 1e300
    const.need = 10**6
    for i in range(6):
        const.base_v[i] = i
    const.sensor[0], const.sensor[1], const.sensor[2], const.sensor[3] = 0, 3, 0, 3
    state, ints = np.zeros(20), np.zeros(6, np.dtype(ctypes.c_long))
    qvel_pre = np.zeros(model.nv)
    return lib.run(lib.step, model._address, data._address, ctypes.addressof(const),
                   state.ctypes.data, ints.ctypes.data, qvel_pre.ctypes.data, n, 0, lib.error_slot)


CLOCKS = "<sensor>" + "<clock/>" * 6 + "</sensor>"


def test_a_mujoco_error_comes_back_as_fatal_error(lib, tmp_path, monkeypatch):
    """A MuJoCo error inside mj_step (here: the data's memory runs out) must not end the process:
    Python's mj_step raises mujoco.FatalError, the C loop returns a code that raises the same."""
    monkeypatch.chdir(tmp_path)
    boxes = "".join(f'<body pos="{i * 0.05} 0 {0.1 + i * 0.01}"><freejoint/>'
                    '<geom type="box" size=".1 .1 .1"/></body>' for i in range(20))
    xml = ('<mujoco><size memory="40K"/><worldbody><geom type="plane" size="5 5 .1"/>'
           f"{boxes}</worldbody>{CLOCKS}</mujoco>")
    model = mujoco.MjModel.from_xml_string(xml)
    with pytest.raises(mujoco.FatalError) as python_error:
        data = mujoco.MjData(model)
        for _ in range(5):
            mujoco.mj_step(model, data)
    slot = ctypes.c_void_p.from_address(lib.error_slot)
    before = slot.value
    code = _raw_run(lib, model, mujoco.MjData(model))
    assert code == native.MJ_ERROR and slot.value == before  # MuJoCo's handler is put back
    with pytest.raises(mujoco.FatalError) as c_error:
        lib.raise_for(code)
    assert str(c_error.value) == str(python_error.value) != ""
    # and a healthy model still steps afterwards, with the handler put back again
    ok = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody>{CLOCKS}'
        "</mujoco>")
    assert _raw_run(lib, ok, mujoco.MjData(ok)) == 5 and slot.value == before


def test_a_reading_too_large_to_square_comes_back_as_overflow(lib):
    """`x ** 2` of a wrist reading raises OverflowError in the Python loop when the square of a
    finite x is not finite; the C loop returns a code that raises the same. Huge readings whose
    squares are still finite, infinite ones and NaN raise nothing in either."""
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody><body><freejoint/><geom size=".1"/></body></worldbody>{CLOCKS}'
        "</mujoco>")
    for reading, raises in ((1e200, True), (1.4e154, True), (1.3e154, False), (1e152, False),
                            (math.inf, False), (math.nan, False)):
        data = mujoco.MjData(model)
        data.time = reading  # the clock sensors read it
        code = _raw_run(lib, model, data, 1)
        try:
            math.sqrt(reading ** 2 + reading ** 2 + reading ** 2)  # the Python loop's line
            python_raises = False
        except OverflowError:
            python_raises = True
        assert python_raises == raises and (code == native.OVERFLOW) == raises, reading
        assert raises or code == 1, reading
    with pytest.raises(OverflowError):
        lib.raise_for(native.OVERFLOW)


@pytest.fixture
def broken_cc(fresh, monkeypatch, tmp_path):
    """$CC is a compiler that fails (exit 1)."""
    monkeypatch.setenv("CC", str(_script(tmp_path / "cc-fails", "exit 1")))
    return fresh


def test_failing_compiler_falls_back(broken_cc, capsys):
    with pytest.raises(native.NativeUnavailable, match="failed"):
        native.load()
    with pytest.raises(native.NativeUnavailable, match="failed"):  # remembered
        native.load()
    assert list(broken_cc.iterdir()) == []  # no half-built library left behind
    env, ref = TidyCarryEnv("T1"), TidyCarryEnv("T1")
    assert lanes.use_native(env, "auto") is False and env._native is None
    with pytest.raises(native.NativeUnavailable):
        lanes.use_native(env, "require")
    with pytest.raises(native.NativeUnavailable):
        env.use_native()
    assert env._native is None
    scene = scene_from_seed("T4", 1)
    same_reset(ref.reset(scene=scene), env.reset(scene=scene), "reset")
    rng = np.random.default_rng(0)
    for t in range(60):  # the Python loop
        act = rng.uniform(-1, 1, (2, 3))
        a, b = ref.step(act), env.step(act)
        same_step(a, b, str(t))
        if a[2] or a[3]:
            break
    tp.check_native_step(argparse.Namespace(native_step="auto"))
    assert "native step: unavailable, using the Python loop" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--native-step require: the C loop is unavailable"):
        tp.check_native_step(argparse.Namespace(native_step="require"))
    tp.check_native_step(argparse.Namespace(native_step="off"))
    assert capsys.readouterr().out == ""


def test_lane_falls_back(broken_cc):
    a = sp._parse(["--lanes", "1", "--scenes", "T1", "--native-step", "auto"])
    lane = tp.Lane(a, 0)
    assert lane.env._native is None
    lane.reset()
    for _ in range(30):
        lane.step(np.zeros((2, 3), np.float32))
    a = sp._parse(["--lanes", "1", "--scenes", "T1", "--native-step", "require"])
    with pytest.raises(native.NativeUnavailable):
        tp.Lane(a, 0)


def test_no_compiler_at_all(fresh, monkeypatch, tmp_path):
    """$CC that does not exist falls through to cc, gcc, clang; with none of them on PATH the
    library is unavailable."""
    monkeypatch.setenv("CC", str(tmp_path / "no-such-cc"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(native.NativeUnavailable, match="no C compiler"):
        native.load()
    env = TidyCarryEnv("T1")
    assert lanes.use_native(env, "auto") is False


def test_missing_cc_falls_through_to_the_next_compiler(lib, fresh, monkeypatch, tmp_path):
    """Documents the rule of native._compiler: a $CC that does not exist is skipped (not an
    error) and cc is used."""
    monkeypatch.setenv("CC", str(tmp_path / "no-such-cc"))
    assert native.load().path.parent == fresh


def _mutated(tmp_path: Path, old: str, new: str, count: int = 1, base: Path | None = None) -> Path:
    """A copy of tidystep.c (or of `base`) in `tmp_path` with `old` replaced by `new`."""
    text = (base or native.SOURCE).read_text()
    assert text.count(old) == count, f"the C source changed: {old!r} found {text.count(old)}x"
    out = tmp_path / "tidystep.c"
    out.write_text(text.replace(old, new))
    return out


def test_wrong_arithmetic_is_refused(lib, fresh, monkeypatch, tmp_path):
    """A library whose hypot or squares differ from Python's is refused at load."""
    source = native.SOURCE
    monkeypatch.setattr(native, "SOURCE", _mutated(
        tmp_path, "h += x / (2.0 * h);\n    return h / scale;",
        "return sqrt(a * a + b * b);"))
    monkeypatch.setattr(native, "_LIB", None)
    with pytest.raises(native.NativeUnavailable, match="hypot"):
        native.load()
    env = TidyCarryEnv("T1")
    assert lanes.use_native(env, "auto") is False
    with pytest.raises(native.NativeUnavailable):
        env.use_native()
    (tmp_path / "n").mkdir()
    monkeypatch.setattr(native, "SOURCE", _mutated(
        tmp_path / "n", "return sqrt(pow(x, 2.0) + pow(y, 2.0) + pow(z, 2.0));",
        "return sqrt(pow(z, 2.0) + pow(y, 2.0) + pow(x, 2.0));", base=source))
    monkeypatch.setattr(native, "_LIB", None)
    with pytest.raises(native.NativeUnavailable, match="norm"):
        native.load()


def test_off_imports_and_builds_nothing(tmp_path):
    """--native-step off (the default): native.py is never imported, nothing is compiled."""
    marker = tmp_path / "compiled"
    cc = _script(tmp_path / "cc-spy", f"touch {marker}\nexit 1")
    (tmp_path / "native").mkdir()
    code = textwrap.dedent(f"""
        import sys
        import numpy as np
        sys.path.insert(0, {str(ROOT / 'tests')!r})
        import test_tidycarry_speed as sp
        import train_ppo as tp
        a = sp._parse(["--lanes", "2", "--scenes", "T1,T4"])
        assert a.native_step == "off"
        tp.check_native_step(a)
        lane = tp.Lane(a, 0)
        lane.reset()
        for _ in range(40):
            lane.step(np.zeros((2, 3), np.float32))
        assert {NATIVE_MODULE!r} not in sys.modules, "native imported"
        print("ok")
    """)
    env = dict(os.environ, CC=str(cc), WHO_LEADS_NATIVE_DIR=str(tmp_path / "native"),
               PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                       cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.strip() == "ok", r.stderr[-2000:]
    assert not marker.exists() and list((tmp_path / "native").iterdir()) == []


# -------------------------------------------------------------------------------------------------
# 6. build cache
# -------------------------------------------------------------------------------------------------


def test_second_build_does_not_compile(lib, fresh, monkeypatch):
    first = native.build()
    mtime = first.stat().st_mtime_ns
    compiles = []
    real = native.subprocess.run

    def spy(cmd, *a, **k):
        if "-shared" in cmd:
            compiles.append(cmd)
        return real(cmd, *a, **k)

    monkeypatch.setattr(native.subprocess, "run", spy)
    time.sleep(0.01)
    again = native.build()
    assert again == first and again.stat().st_mtime_ns == mtime and compiles == []
    assert [p.name for p in fresh.iterdir()] == [first.name]


def test_two_processes_build_at_once(lib, fresh, tmp_path):
    """Both start compiling into the same empty dir at the same moment (a slow compiler makes
    sure they overlap); both end with a working library, and one file is left."""
    real_cc = native._compiler()
    log = tmp_path / "compiles"
    cc = _script(tmp_path / "slow-cc", f'case "$*" in *-shared*) echo x >> {log}; sleep 1;; esac\n'
                                       f'exec {real_cc} "$@"')
    go = tmp_path / "go"
    code = textwrap.dedent(f"""
        import os, time
        from pathlib import Path
        while not Path({str(go)!r}).exists():
            time.sleep(0.005)
        from who_leads.envs.tidycarry import native
        lib = native.load()
        assert lib.lib.py_hypot2(3.0, 4.0) == 5.0
        print(lib.path)
    """)
    env = dict(os.environ, CC=str(cc), WHO_LEADS_NATIVE_DIR=str(fresh),
               PYTHONPATH=str(ROOT / "src"))
    procs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, env=env, cwd=tmp_path)
             for _ in range(2)]
    time.sleep(1.0)  # both are waiting at the start line
    go.touch()
    outs = [p.communicate(timeout=120) for p in procs]
    for p, (_, err) in zip(procs, outs, strict=True):
        assert p.returncode == 0, err[-2000:]
    paths = {out.strip() for out, _ in outs}
    assert len(paths) == 1 and log.read_text().count("x") == 2  # both compiled
    assert [p.name for p in fresh.iterdir()] == [Path(paths.pop()).name]


# -------------------------------------------------------------------------------------------------
# 7. lanes
# -------------------------------------------------------------------------------------------------


@pytest.fixture
def native_lanes(monkeypatch, lib):
    """Every Lane built with --native-step must really get the C loop (also in forked workers)."""
    real = lanes.use_native

    def must(env, mode):
        assert real(env, mode) is True, "the C loop did not switch on"
        return True

    monkeypatch.setattr(lanes, "use_native", must)


@pytest.mark.parametrize("argv,kind", [(sp.ADAPTIVE, "self"), (sp.EVERYTHING, "self"),
                                       (sp.ADAPTIVE, "scripted"), (sp.EVERYTHING, "scripted")])
def test_lane_streams_are_identical(short_trips, native_lanes, argv, kind):  # noqa: F811
    """Observations, rewards, ends, trip records, final observations and guess targets of one
    lane with --native-step auto equal those with it off (EVERYTHING replaces env.params every
    decision: --noise-ramp)."""
    extra = ["--scripted", "easy:2,firm:2,mild:1,changer:1,wrong:1", "--scripted-lanes", "8"]
    base = argv + ["--lanes", "8"] + (extra if kind == "scripted" else [])
    off, on = sp._parse(base), sp._parse(base + ["--native-step", "auto"])
    lane = 3
    assert tp.lane_kind(off, lane) == kind and on.native_step == "auto"
    a, b = (tp.Lane(x, lane, tp.lane_partners(x, lane, None), 2) for x in (off, on))
    assert a.env._native is None and b.env._native is not None
    acts = sp._actions(1 if kind == "scripted" else 2, 420, seed=lane)
    old, new = [a.reset()], [b.reset()]
    for x in acts:
        old.append(a.step(x))
        new.append(b.step(x))
        assert sp._same(old[-1], new[-1]), f"step {len(old) - 1}"
        same_env(a.env, b.env, f"step {len(old) - 1}")
    sp._check_lane(old, new, off, 420)


def test_both_vec_envs_agree_with_native(short_trips, native_lanes):  # noqa: F811
    """SB3's view (observations, rewards, dones, infos, guess log, trip list) from the pipe and the
    fast vec env with --native-step auto equals the fast vec env with it off."""
    pytest.importorskip("stable_baselines3")
    base = sp.ADAPTIVE + ["--lanes", "4", "--scripted", "easy:2,firm:1,wrong:1",
                          "--scripted-lanes", "2", "--n-steps", "50"]
    a = sp._parse(base)
    actions = sp._actions(tp.transitions_per_step(a), 200, seed=5)
    ref, ref_trips = sp._vec_stream(a, actions)
    assert len(ref_trips) >= 10
    for how in (["--vec-env", "pipe"], ["--workers", "2"], ["--workers", "1", "--prefetch", "0"]):
        got, trips = sp._vec_stream(sp._parse(base + how + ["--native-step", "auto"]), actions)
        for t, (x, y) in enumerate(zip(ref, got, strict=True)):
            assert sp._same(x, y), f"{how}: step {t}"
        assert sp._same(ref_trips, trips), how


# -------------------------------------------------------------------------------------------------
# 8. seeded bugs
# -------------------------------------------------------------------------------------------------

MUTATIONS = {
    # name: [(text in tidystep.c, replacement)], whether it depends on the C library
    "py_hypot2 is libm hypot": ([("    vec[0] = fabs(a);",
                                  "    return hypot(a, b);\n    vec[0] = fabs(a);")], True),
    "loop uses libm hypot": ([("double lin = py_hypot2(dx, dy)", "double lin = hypot(dx, dy)"),
                              ("nn = py_hypot2(ex, ey);", "nn = hypot(ex, ey);")], True),
    "x * x for pow(x, 2)": ([("return sqrt(pow(x, 2.0) + pow(y, 2.0) + pow(z, 2.0));",
                              "return sqrt(x * x + y * y + z * z);")], True),
    "clamp tie rule": ([("double t = v < hi ? v : hi;", "double t = v <= hi ? v : hi;"),
                        ("return t > lo ? t : lo;", "return t >= lo ? t : lo;")], False),
    "yaw ramp bounds swapped": ([("cmd[2] += py_clamp(-k->yaw_step, k->yaw_step, dw);",
                                  "cmd[2] += py_clamp(k->yaw_step, -k->yaw_step, dw);")], False),
    "torque bounds swapped": ([("py_clamp(-k->ycap, k->ycap,", "py_clamp(k->ycap, -k->ycap,")],
                              False),
    "grip counter not reset": ([("above[2 * i] + 1 : 0;", "above[2 * i] + 1 : above[2 * i];")],
                               False),
    "yaw ramp uses the rigid formula": ([("cmd[2] += py_clamp(-k->yaw_step, k->yaw_step, dw);",
                                          "cmd[2] += f * dw;")], False),
    "qvel_pre after the step": (
        [("        memcpy(qvel_pre, qvel, nv_bytes);\n        step(m, d);",
          "        step(m, d);\n        memcpy(qvel_pre, qvel, nv_bytes);")], False),
    "moment limit off by one": ([("above[2 * i + 1] >= k->need ? 2",
                                  "above[2 * i + 1] > k->need ? 2")], False),
    "force cap rounded otherwise": ([("ex = ex * k->cap / nn;", "ex = ex * (k->cap / nn);")],
                                    False),
}


@pytest.mark.skipif("WHO_LEADS_NATIVE_SOURCE" in os.environ, reason="mutates tidystep.c itself")
@pytest.mark.parametrize("name", list(MUTATIONS))
def test_seeded_bugs_are_caught(lib, fresh, monkeypatch, tmp_path, name):
    """A mutated copy of tidystep.c is refused at load or differs on the trips of a few variants
    (stops at the first difference). A mutation that only swaps in the C library's hypot or pow
    may change nothing on a host whose library agrees with CPython: skipped then. The clamp's tie
    rule only shows with bounds of 0 (zero_yaw_caps: the sign of a zero torque)."""
    subs, libc = MUTATIONS[name]
    source = native.SOURCE
    for k, (old, new) in enumerate(subs):
        (tmp_path / str(k)).mkdir()
        source = _mutated(tmp_path / str(k), old, new, base=source)
    monkeypatch.setattr(native, "SOURCE", source)
    try:
        native.load()
    except native.NativeUnavailable as why:
        assert "differs from Python" in str(why)
        return  # caught by the load check
    try:
        for variant in ("default", "stiff", "rigid", "zero_yaw_caps"):
            params, change = VARIANTS[variant]
            run_trips(params, change, _plan(params, (0, 1)), record=False)
    except AssertionError:
        return  # caught by the trips
    if libc:
        pytest.skip(f"{name}: this host's C library agrees with CPython on every number here")
    pytest.fail(f"seeded bug not caught: {name}")
