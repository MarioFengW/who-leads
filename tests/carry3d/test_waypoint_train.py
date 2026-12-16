"""The private waypoint wired into training (sb3_pair --waypoint-bonus; cocarry.waypoint; plan stage 3)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "carry3d"))

from cocarry import waypoint as wp  # noqa: E402


def _env(seed=3, **kw):
    from sb3_pair import PairEnv

    return PairEnv(seed, 4.8, 0.25, 1.0, task="postfloor", route_progress=True, trip_progress=True,
                   post_goal_frame=True, **kw)


def test_scene_stream_is_unchanged_by_the_waypoint():
    plain, way = _env(), _env(waypoint_bonus=5.0)
    for _ in range(6):
        assert plain.scene == way.scene and plain.scene_yaw == way.scene_yaw
        plain.lane.env.reset(), way.lane.env.reset()


def test_holders_see_their_own_spot_and_others_see_zeros():
    env = _env(waypoint_bonus=5.0)
    seen = set()
    for _ in range(40):
        obs, _ = env.reset()
        env._next = None  # next reset() draws a new trip
        env._next = env._obs(env.lane.reset(env.width), fresh=True)
        obs = env._next
        draw = env.wp
        seen.add(draw.case)
        bar = env.lane.env.telemetry().bar_pose[:2]
        newest = obs.reshape(2, -1, 120)[:, -1]
        for end in range(2):
            want = wp.slot_values(bar, env.scene.goal, draw.spots[end])
            np.testing.assert_allclose(newest[end, wp.WAYPOINT_SLOT], want, atol=1e-6)
            assert (newest[end, 102] == 1.0) == draw.holders[end]
    assert seen == set(wp.CASES)


def test_bonus_is_private_and_paid_once():
    env = _env(seed=5, waypoint_bonus=5.0)
    env.reset()
    for _ in range(30):  # find a trip with exactly one holder
        if env.wp.case in ("end0", "end1"):
            break
        env._next = env._obs(env.lane.reset(env.width), fresh=True)
        env.reset()
    holder = int(env.wp.case[-1])
    env.wp_tracker.radius = 100.0  # every spot counts as passed: hit on the first decision
    for _ in range(4):  # a hit is recorded but not paid while the trip runs (paid at success only)
        _, _, _, _, info = env.step(np.zeros((2, 3), np.float32))
        assert "end_bonus" not in info
    assert env.wp_tracker.hit[holder] and not env.wp_tracker.hit[1 - holder]
    want = np.zeros(2)
    want[holder] = 5.0
    np.testing.assert_array_equal(env.wp_tracker.step(env.last_bar_xy, "success"), want)  # private, at success


def test_episode_end_reports_case_and_hits():
    env = _env(seed=7, waypoint_bonus=5.0)
    env.reset()
    case, info = env.wp.case, {}
    rng = np.random.default_rng(0)
    for t in range(600):  # held hard pushes end the trip (detach / collision), as in test_shm_vec_env
        if t % 20 == 0:
            held = rng.uniform(-1.3, 1.3, (2, 3)).astype(np.float32)
        _, _, term, trunc, info = env.step(held)
        if term or trunc:
            break
    assert "outcome" in info
    assert info["waypoint"]["case"] == case and len(info["waypoint"]["hit"]) == 2
    assert env.wp_last is None  # handed over once


def test_waypoint_refuses_side_told_and_corridor():
    from sb3_pair import PairEnv

    with pytest.raises(ValueError):
        PairEnv(1, 4.8, 0.25, 1.0, task="corridor", waypoint_bonus=5.0)
    with pytest.raises(ValueError):
        PairEnv(1, 4.8, 0.25, 1.0, task="onepost", waypoint_bonus=5.0, side_told_frac=0.5)


def test_partner_without_waypoint_never_sees_slot_6():
    from types import SimpleNamespace

    from sb3_pool import partner_frame

    frame = np.zeros(120, np.float32)
    frame[wp.WAYPOINT_SLOT] = wp.slot_values((0, 0), (3, 0), (1.5, 1.0))
    old = SimpleNamespace(post_goal_frame=False, lookahead=False, waypoint=False)
    new = SimpleNamespace(post_goal_frame=False, lookahead=False, waypoint=True)
    assert not partner_frame(old, frame)[wp.WAYPOINT_SLOT].any()
    np.testing.assert_array_equal(partner_frame(new, frame)[wp.WAYPOINT_SLOT], frame[wp.WAYPOINT_SLOT])
