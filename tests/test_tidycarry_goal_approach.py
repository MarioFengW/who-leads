"""Scene kind goal-approach (scenes.py, who-leads PROPOSAL B4): start near the goal, already
moving; env.reset starts the bar, the bases and the servos at that velocity; the time input is
scaled by 45 s."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import scenes  # noqa: E402
import train_ppo as tp  # noqa: E402
from reward import ShapeSet  # noqa: E402
from test_tidycarry_speed import _parse  # noqa: E402

P = Params()
SEEDS = range(40)


@pytest.fixture(scope="module")
def drills():
    return [scenes.make_scene("goal-approach", s, P) for s in SEEDS]


def test_kind_is_known_and_plays_as_t1():
    assert "goal-approach" in scenes.SCENE_KINDS and scenes.task_of("goal-approach") == "T1"
    kinds, probs = scenes.parse_scenes("T1:0.35,T1e:0.35,empty-short:0.2,goal-approach:0.1")
    assert kinds[-1] == "goal-approach" and probs[-1] == pytest.approx(0.1)
    # the end-of-training evaluation plays plain T1 for it, never test-seed drills
    assert scenes.eval_kinds("T1:0.35,T1e:0.35,empty-short:0.2,goal-approach:0.1") == [
        "T1", "empty-short"]
    assert scenes.eval_kinds("goal-approach") == ["T1"]


def test_start_on_the_line_near_the_goal_moving_toward_it(drills):
    flips = 0
    for sc in drills:
        m = sc.meta
        base = scenes.scene_from_seed("T1", m["base_seed"], P, "eval")
        g, s0, c = (np.asarray(x, float) for x in (sc.goal, base.start_center, sc.start_center))
        assert sc.goal == base.goal and sc.obstacles == base.obstacles and sc.task == "T1"
        u = (s0 - g) / np.linalg.norm(s0 - g)
        dist = float(np.linalg.norm(c - g))
        assert 0.8 <= dist <= 1.6 and dist == pytest.approx(m["start_dist"], abs=1e-4)
        assert abs(u[0] * (c - g)[1] - u[1] * (c - g)[0]) < 1e-9 and (c - g) @ u > 0
        v = np.asarray(m["start_velocity"])
        assert 0.15 <= np.linalg.norm(v) <= 0.40
        assert v @ (g - c) / (np.linalg.norm(v) * dist) == pytest.approx(1.0)
        heading = math.atan2(-u[1], -u[0])
        off = (sc.start_yaw - heading + math.pi / 2) % math.pi - math.pi / 2  # bar axis mod pi
        assert abs(off) <= math.radians(20) + 1e-9
        flips += math.cos(sc.start_yaw - heading) < 0  # robot 0 in front
        assert sc.time_limit_s == 15.0 and m["time_scale_s"] == 45.0
        assert m["kind"] == "goal-approach"
    assert 5 < flips < len(drills) - 5
    assert drills[3] == scenes.make_scene("goal-approach", 3, P)  # fixed by the seed


def test_spawn_clears_posts_and_walls(drills, monkeypatch):
    for sc in drills:
        shapes = ShapeSet.of_scene(sc)
        c, y = np.asarray(sc.start_center), sc.start_yaw
        ends = [c + k * P.grasp_offset * np.array((math.cos(y), math.sin(y))) for k in (-1, 1)]
        d = min(shapes.distance(c, (P.bar_length / 2, P.bar_width / 2), y),
                *(shapes.distance(e, (P.base_length / 2, P.base_width / 2), y) for e in ends))
        assert d >= 0.2 - 1e-9 and d == pytest.approx(sc.meta["start_clear"], abs=1e-4)
    # a stricter check forces redraws (and the next derived T1e scene when one runs out)
    monkeypatch.setattr(scenes, "GA_CLEAR", 1.6)
    hard = [scenes.make_scene("goal-approach", s, P) for s in range(12)]
    assert all(h.meta["start_clear"] >= 1.6 for h in hard)
    assert any(h.meta["base_seed"] != h.seed for h in hard)


def test_reset_starts_moving_without_braking(drills):
    sc = drills[0]
    v = np.asarray(sc.meta["start_velocity"])
    env = TidyCarryEnv("T1", P)
    _, info = env.reset(scene=sc)
    raw = env.raw_state()
    assert np.allclose(raw["bar_vel"][:2], v) and np.allclose(raw["robot_vel"][:, :2], v)
    assert np.abs(info["wrench"][:, :2]).max() < 1.0
    assert env._commands == env._targets == [[v[0], v[1], 0.0]] * 2
    # both robots ask to keep going: forces stay small for the first decisions
    for _ in range(5):
        acts = []
        for i in range(2):
            th = env.bar_yaw() + (math.pi if i == 1 else 0.0)
            c, s = math.cos(th), math.sin(th)
            acts.append(((v[0] * c + v[1] * s) / P.max_speed, (-v[0] * s + v[1] * c) / P.max_speed,
                         0.0))
        _, _, _, _, info = env.step(np.array(acts))
        assert np.hypot(*info["wrench"][:, :2].T).max() < 1.0
    # a stop order: the servos ramp down from the start velocity (max_accel), gently
    env.reset(scene=sc)
    _, _, _, _, info = env.step(np.zeros((2, 3)))
    soft_f = np.hypot(*info["wrench"][:, :2].T).max()
    soft_v = np.linalg.norm(env.raw_state()["robot_vel"][:, :2], axis=1).min()
    # the same start with servos at rest (what reset did before): the bases brake at once and the
    # bar pushes on the wrists
    env.reset(scene=sc)
    env._commands = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    env._targets = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    _, _, _, _, info = env.step(np.zeros((2, 3)))
    hard_f = np.hypot(*info["wrench"][:, :2].T).max()
    hard_v = np.linalg.norm(env.raw_state()["robot_vel"][:, :2], axis=1).max()
    assert soft_f < 0.5 and hard_f > 1.0 and hard_f > 3 * soft_f
    assert soft_v > 0.1 and hard_v < soft_v - 0.02


def test_time_input_is_scaled_by_45_s(drills):
    env = TidyCarryEnv("T1", P)
    obs, _ = env.reset(scene=drills[1])
    assert tp._obs(env, obs)[:, -1] == pytest.approx(15.0 / 45.0)
    for _ in range(25):
        obs, *_ = env.step(np.zeros((2, 3)))
    assert tp._obs(env, obs)[:, -1] == pytest.approx((15.0 - env.time) / 45.0)
    # other kinds: exactly the old expression
    env.reset(scene=scenes.make_scene("T1e", 4, P))
    for _ in range(7):
        obs, *_ = env.step(np.zeros((2, 3)))
    assert tp._obs(env, obs)[0, -1] == np.float32(1.0 - env.time / 45.0)


def test_a_lane_plays_goal_approach_trips():
    a = _parse(["--scenes", "goal-approach:1,empty-short:1", "--lanes", "1", "--seed", "2"])
    lane = tp.Lane(a, 0, None)
    lane.reset()
    kinds, rng = [], np.random.default_rng(0)
    for _ in range(1500):
        *_, ep, _, _ = lane.step(rng.uniform(-0.3, 0.3, (2, 3)).astype(np.float32))
        if ep is not None:
            kinds.append(ep["kind"])
            if ep["kind"] == "goal-approach":
                assert ep["time"] <= 15.0 + 1e-6
    assert "goal-approach" in kinds
