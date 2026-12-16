"""Post Floor (src/cocarry/postfloor.py; plan docs/carry3d/runs/postfloor/PLAN.md): scene numbers, floor, PairEnv."""

import subprocess
import sys

import numpy as np
import pytest

from cocarry import onepost as op
from cocarry import postfloor as pf


def _scenes(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return [pf.sample_scene(rng) for _ in range(n)]


def test_scene_numbers_match_the_plan():
    (x0, x1), (y0, y1) = pf.POSTFLOOR_ARENA
    assert (x1 - x0, y1 - y0) == (10.0, 10.0) and y0 == -y1  # 10 x 10 m, centred on the mirror line y = 0
    scenes = _scenes()
    blocked = [sc.label == "BLOCKED" for sc in scenes]
    assert abs(np.mean(blocked) - 0.8) < 0.03
    for sc in scenes:
        s, g, c = (np.asarray(v) for v in (sc.start, sc.goal, sc.post))
        assert 3.0 <= sc.trip <= 7.0
        assert 0.4 <= sc.radius <= 0.8
        for p in (s, g):
            assert x0 + 1.0 <= p[0] <= x1 - 1.0 and y0 + 1.0 <= p[1] <= y1 - 1.0
        m = sc.radius + pf.POST_WALL_GAP
        assert x0 + m <= c[0] <= x1 - m and y0 + m <= c[1] <= y1 - m
        end = pf.post_end_distance(sc.radius)
        assert end >= 1.5
        assert np.linalg.norm(c - s) >= end - 1e-9 and np.linalg.norm(c - g) >= end - 1e-9
        along, lat = op.line_frame(sc, c[None])
        if sc.label == "BLOCKED":
            assert abs(lat[0]) <= sc.radius + 1e-9  # the straight line runs through the post
            assert end - 1e-9 <= along[0] <= sc.trip - end + 1e-9
        else:
            assert op.segment_distance(c, s, g) >= sc.radius + pf.CLEAR_EXTRA - 1e-9


def test_trips_use_the_whole_range_and_every_heading():
    scenes = _scenes()
    trips = np.array([sc.trip for sc in scenes])
    assert trips.min() < 3.3 and trips.max() > 6.7
    head = np.array([np.arctan2(sc.goal[1] - sc.start[1], sc.goal[0] - sc.start[0]) for sc in scenes])
    counts, _ = np.histogram(head, bins=8, range=(-np.pi, np.pi))
    assert counts.min() > 0.5 * counts.mean()


def test_blocked_share_argument_is_exact_per_label():
    rng = np.random.default_rng(1)
    assert all(pf.sample_scene(rng, blocked_frac=1.0).label == "BLOCKED" for _ in range(50))
    assert all(pf.sample_scene(rng, blocked_frac=0.0).label == "CLEAR" for _ in range(50))


def test_eval_scenes_are_fixed_and_split_by_share():
    a, b = pf.eval_scenes(20), pf.eval_scenes(20)
    assert a == b
    assert [sc.label for sc in a] == ["BLOCKED"] * 16 + ["CLEAR"] * 4
    assert pf.eval_scenes(20, key=pf.POSTFLOOR_EVAL_KEY + 1) != a
    assert [sc.label for sc in pf.eval_scenes(6, blocked_share=0.5)] == ["BLOCKED"] * 3 + ["CLEAR"] * 3


def test_pair_env_builds_the_post_floor():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv, postfloor_eval_scenes

    env = PairEnv(3, 4.8, 0.25, 1.0, task="postfloor", route_progress=True, trip_progress=True)
    obs, _ = env.reset()
    ce = env.lane.env.env
    assert ce.arena_bounds == pf.POSTFLOOR_ARENA
    assert env.lane.env.max_decision_steps == pf.MAX_DECISIONS == 1000
    assert obs.shape == PairEnv(3, 4.8, 0.25, 1.0, task="onepost").reset()[0].shape
    # the two legacy doorway boxes sit outside the y = +-5 walls; the post is this scene's
    boxes = ce.obstacles[:2]
    for box in boxes:
        assert abs(box.center[1]) - box.half_extents[1] >= 5.1
    post = ce.obstacles[2]
    np.testing.assert_allclose(post.center, env.scene.post, atol=1e-9)
    assert post.radius == pytest.approx(env.scene.radius)
    assert 0.4 <= env.scene.radius <= 0.8
    np.testing.assert_allclose(ce.telemetry().bar_pose[:2], env.scene.start, atol=1e-6)
    for _ in range(3):
        _, _, term, trunc, _ = env.step(np.zeros((2, 3)))
        assert not (term or trunc)
    cells = postfloor_eval_scenes(3)
    assert [len(v) for v in cells.values()] == [3, 3]


def test_pair_env_default_blocked_share_is_the_post_floor_share():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    env = PairEnv(5, 4.8, 0.25, 1.0, task="postfloor")
    assert env.current_blocked_share() == pf.BLOCKED_FRAC
    labels = []
    for _ in range(120):
        env.lane.env.reset()  # draws a new scene through the patched reset
        labels.append(env.scene.label == "BLOCKED")
    assert 0.65 < np.mean(labels) < 0.95


def test_cli_accepts_blocked_share_but_refuses_one_post_only_options():
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent", "--task", "postfloor"]
    for extra in (["--near-goal-frac", "0.2"], ["--post-ladder"], ["--fail-replay", "0.3"],
                  ["--post-radius-max", "0.6"], ["--near-post-frac", "0.3", "--near-post-fade", "1000"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stderr[-300:])
