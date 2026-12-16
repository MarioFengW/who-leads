"""Corridor task: scene generator promises, eval scenes, PairEnv wiring, option refusals."""

import sys

import numpy as np
import pytest

from cocarry import corridor as cor
from cocarry import onepost as op


def test_scenes_keep_their_promises():
    rng = np.random.default_rng(0)
    dirs, sides = [], []
    (x0, x1), (y0, y1) = cor.CORRIDOR_ARENA
    for _ in range(500):
        sc = cor.sample_scene(rng)
        dirs.append(sc.direction)
        sides.append(sc.offset_side)
        s, g, p = map(np.asarray, (sc.start, sc.goal, sc.post))
        assert sc.label == "BLOCKED"
        assert cor.POST_RADIUS[0] <= sc.radius <= cor.POST_RADIUS[1]
        assert cor.POST_X[0] <= p[0] <= cor.POST_X[1] and abs(p[1]) <= cor.POST_OFFSET
        west, east = (s, g) if sc.direction == "east" else (g, s)
        assert cor.WEST_ZONE[0] <= west[0] <= cor.WEST_ZONE[1] and cor.EAST_ZONE[0] <= east[0] <= cor.EAST_ZONE[1]
        along, lat = op.line_frame(sc, p[None])
        assert 0 < along[0] < sc.trip and abs(lat[0]) <= sc.radius
        # every side gap fits a lengthwise pair and not a broadside one
        for gap in sc.gaps:
            assert cor.LENGTHWISE_WIDTH + 0.2 < gap < cor.BROADSIDE_WIDTH - 0.3
        # the start fits a turned pair at any angle
        for c in (s, g):
            assert min(c[0] - x0, x1 - c[0], c[1] - y0, y1 - c[1]) > cor.BROADSIDE_WIDTH / 2 + 0.1
    assert 0.4 < dirs.count("east") / len(dirs) < 0.6
    assert 0.4 < sides.count("north") / len(sides) < 0.6


def test_forcing_direction_keeps_the_stream():
    a = cor.sample_scene(np.random.default_rng(5))
    b = cor.sample_scene(np.random.default_rng(5), a.direction, a.offset_side)
    assert a == b
    with pytest.raises(ValueError):
        cor.sample_scene(np.random.default_rng(5), "north")


def test_eval_scenes_balanced_and_stable():
    a, b = cor.eval_scenes(8), cor.eval_scenes(16)
    assert a == b[:8]
    assert [sc.direction for sc in a] == ["east", "west"] * 4
    assert [sc.offset_side for sc in a] == ["north", "north", "south", "south"] * 2
    assert cor.CORRIDOR_EVAL_KEY != op.ONEPOST_EVAL_KEY
    with pytest.raises(ValueError):
        cor.eval_scenes(6)


def test_passing_side_world():
    sc = cor.CorridorScene((0.0, 0.0), (4.0, 0.0), (2.0, 0.05), 0.3, "BLOCKED")
    path = np.array([[0, 0], [1, 0.5], [2, 0.8], [3, 0.4], [4, 0]])
    assert cor.passing_side_world(sc, path) == "north"
    back = cor.CorridorScene((4.0, 0.0), (0.0, 0.0), (2.0, 0.05), 0.3, "BLOCKED")
    assert cor.passing_side_world(back, path[::-1]) == "north"
    assert cor.passing_side_world(back, path[::-1] * [1, -1]) == "south"


def test_pair_env_builds_the_corridor():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv, corridor_eval_scenes

    env = PairEnv(3, 4.8, 0.25, 1.0, task="corridor", route_progress=True, trip_progress=True)
    obs, _ = env.reset()
    ce = env.lane.env.env
    assert ce.arena_bounds == cor.CORRIDOR_ARENA
    assert isinstance(env.scene, cor.CorridorScene)
    assert obs.shape == PairEnv(3, 4.8, 0.25, 1.0, task="onepost").reset()[0].shape
    np.testing.assert_allclose(ce.telemetry().bar_pose[:2], env.scene.start, atol=1e-6)
    for _ in range(3):
        _, _, term, trunc, _ = env.step(np.zeros((2, 3)))
        assert not (term or trunc)
    cells = corridor_eval_scenes(3)
    assert [len(v) for v in cells.values()] == [3, 3]
    with pytest.raises(ValueError):
        PairEnv(3, 4.8, 0.25, 1.0, task="corridor", near_goal_frac=0.2)


def test_corridor_refuses_open_floor_scene_options():
    import subprocess

    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent", "--task", "corridor"]
    for extra in (["--blocked-share", "0.5"], ["--near-goal-frac", "0.2"], ["--post-ladder"],
                  ["--fail-replay", "0.3"], ["--post-radius-max", "0.6"],
                  ["--near-post-frac", "0.3", "--near-post-fade", "1000"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stderr[-300:])
