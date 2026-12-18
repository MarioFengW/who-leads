"""Scene generators and the Scene JSON format."""

import json
import math

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import (
    MAZE_DOOR,
    TASKS,
    TEST_SEED_BASE,
    TRIP_RANGE,
    Scene,
    Shape,
    check_scene,
    in_the_way,
    maze_walls,
    pair_hits,
    point_distance,
    rect_hits,
    scene_from_seed,
    test_scenes,
)

# T1 seed 29 as generated at f76faf5 (before the swept-footprint label)
OLD_T1_SEED_29 = """{"task": "T1", "seed": 29, "arena": [14.0, 10.0], "walls": [],
 "obstacles": [{"type": "cylinder", "center": [3.476573494941731, 5.897629719101245],
                "radius": 0.6429385089762747}],
 "start": {"bar_center": [1.0416339918241428, 3.9373386350700033], "bar_yaw": 1.899128839417684},
 "goal": [5.2085945010550745, 4.3556443222554275], "time_limit_s": 45.0}"""

SPEC_EXAMPLE = """{
  "task": "T4",
  "seed": 12345,
  "arena": [14.0, 10.0],
  "walls": [{"type": "box", "center": [5.0, 3.0], "half": [0.05, 1.5], "yaw": 0.0}],
  "obstacles": [
    {"type": "cylinder", "center": [6.0, 4.5], "radius": 0.6},
    {"type": "box", "center": [9.0, 3.0], "half": [0.4, 0.8], "yaw": 0.3}
  ],
  "start": {"bar_center": [2.0, 5.0], "bar_yaw": 1.57},
  "goal": [8.5, 6.0],
  "time_limit_s": 45.0
}"""


@pytest.mark.parametrize("task", TASKS)
def test_300_scenes_are_valid(task):
    scenes = [scene_from_seed(task, s) for s in range(300)]
    for sc in scenes:
        assert check_scene(sc) == [], (sc.seed, check_scene(sc))
        trip = math.dist(sc.start_center, sc.goal)
        assert TRIP_RANGE[0] <= trip <= TRIP_RANGE[1]
        assert sc.time_limit_s == 45.0
        assert len(sc.obstacles) == {"T1": 1, "T4": 4, "T8": 8, "Maze": 0}[task]
    # the label is fixed by the seed: seed % 5 != 0 is in the way, so 240 of seeds 0-299
    assert [in_the_way(sc) for sc in scenes] == [s % 5 != 0 for s in range(300)]


def test_in_the_way_matches_the_corridor():
    base = dict(task="T1", seed=None, arena=(14.0, 10.0), walls=(), start_center=(3.0, 5.0),
                start_yaw=0.0, goal=(9.0, 5.0))
    on_line = Scene(obstacles=(Shape("cylinder", (6.0, 5.3), radius=0.4),), **base)
    off_line = Scene(obstacles=(Shape("cylinder", (6.0, 6.5), radius=0.4),), **base)
    assert in_the_way(on_line)
    assert not in_the_way(off_line)


def test_in_the_way_counts_the_pair_past_both_ends():
    """The swept area runs past the start and the goal by the pair's half length (1.07 m) plus
    the margin: an obstacle 1.0 m beyond the goal on the line blocks a lengthwise carry."""
    base = dict(task="T1", seed=None, arena=(14.0, 10.0), walls=(), start_center=(3.0, 5.0),
                start_yaw=0.0, goal=(9.0, 5.0))
    beyond_goal = Scene(obstacles=(Shape("cylinder", (10.3, 5.0), radius=0.3),), **base)
    behind_start = Scene(obstacles=(Shape("cylinder", (1.7, 5.0), radius=0.3),), **base)
    far_beyond = Scene(obstacles=(Shape("cylinder", (10.7, 5.0), radius=0.3),), **base)
    assert in_the_way(beyond_goal) and in_the_way(behind_start)
    assert not in_the_way(far_beyond)


def test_in_the_way_counts_the_outer_walls():
    """Review case: old T1 seed 29 was labelled clear, but carried lengthwise from its start the
    pair sticks out through the left outer wall."""
    sc = Scene.from_json(json.loads(OLD_T1_SEED_29))
    heading = math.atan2(sc.goal[1] - sc.start_center[1], sc.goal[0] - sc.start_center[0])
    assert pair_hits(sc, sc.start_center, heading, sc.all_walls(), margin=0.0)
    assert in_the_way(sc)
    no_post = Scene.from_json({**json.loads(OLD_T1_SEED_29), "obstacles": []})
    assert in_the_way(no_post)  # the outer wall alone is enough


def test_maze_has_a_2_5_m_door_in_every_interior_wall():
    walls = maze_walls()
    assert len(walls) == 3 * 4 + 2 * 5
    # wall pieces on the vertical line x = 3.5 leave a 2.5 m opening centred in each room wall
    x_line = sorted((w.center[1] - w.half[1], w.center[1] + w.half[1])
                    for w in walls if w.center[0] == 3.5 and w.half[0] < w.half[1])
    openings = [b[0] - a[1] for a, b in zip(x_line, x_line[1:], strict=False)]
    np.testing.assert_allclose(openings, MAZE_DOOR, atol=1e-9)
    centres = [(a[1] + b[0]) / 2 for a, b in zip(x_line, x_line[1:], strict=False)]
    np.testing.assert_allclose(centres, np.array([0.5, 1.5, 2.5]) * 10 / 3)


def test_geometry_helpers():
    box = Shape("box", (0.0, 0.0), half=(1.0, 0.5), yaw=math.pi / 2)
    assert point_distance((0.0, 2.0), box) == pytest.approx(1.0)
    assert point_distance((0.0, 0.0), box) == pytest.approx(-0.5)
    assert rect_hits((0.0, 1.4), (0.5, 0.5), 0.0, box)
    assert not rect_hits((0.0, 1.6), (0.5, 0.5), 0.0, box)
    disk = Shape("cylinder", (3.0, 0.0), radius=1.0)
    assert rect_hits((1.6, 0.0), (0.5, 0.5), 0.0, disk)
    assert not rect_hits((1.4, 0.0), (0.4, 0.5), 0.0, disk)


def test_start_pair_footprint():
    sc = scene_from_seed("T8", 3)
    along, across = Params().pair_half_extent
    assert (along, across) == pytest.approx((1.07, 0.25))
    assert not pair_hits(sc, sc.start_center, sc.start_yaw, sc.walls + sc.obstacles)


def test_json_round_trip(tmp_path):
    for task in TASKS:
        sc = scene_from_seed(task, 11)
        assert Scene.from_json(json.loads(json.dumps(sc.to_json()))) == sc
        sc.save(tmp_path / f"{task}.json")
        assert Scene.load(tmp_path / f"{task}.json") == sc


def test_spec_example_parses_and_writes_back():
    d = json.loads(SPEC_EXAMPLE)
    sc = Scene.from_json(d)
    assert sc.obstacles[1].yaw == 0.3 and sc.walls[0].half == (0.05, 1.5)
    assert sc.to_json() == d


@pytest.mark.parametrize("task", TASKS)
def test_fixed_test_set_is_80_percent_in_the_way(task):
    scenes = test_scenes(task)
    assert len(scenes) == 128 and sum(in_the_way(sc) for sc in scenes) == 102
    assert all(sc.seed >= TEST_SEED_BASE for sc in scenes)


def test_training_seeds_stay_below_the_test_seeds():
    env = TidyCarryEnv("T1", seed=0)
    for _ in range(20):
        env.reset()
        assert 0 <= env.scene.seed < TEST_SEED_BASE


def test_fixed_test_sets():
    a = test_scenes("T4", n=5)
    b = test_scenes("T4", n=5)
    assert a == b
    assert [s.seed for s in a] == [TEST_SEED_BASE + i for i in range(5)]
    assert test_scenes("T4", n=5, key=1) != a
    assert scene_from_seed("T4", 0) != scene_from_seed("T1", 0)


# --- spec v3: evaluation layout and route check -----------------------------------------------


def test_eval_layout_test_scenes():
    from who_leads.envs.tidycarry.scene import (
        EVAL_MIN_TRIP,
        check_scene,
        route_length,
        test_scenes,
    )

    scenes = test_scenes("T4", n=20)
    mirrored = 0
    for sc in scenes:
        assert sc.meta["layout"] == "eval" and check_scene(sc) == []
        assert math.dist(sc.start_center, sc.goal) >= EVAL_MIN_TRIP
        straight = math.dist(sc.start_center, sc.goal)
        assert sc.meta["geodesic_len_m"] == route_length(sc) >= straight - 0.3
        mirrored += sc.start_center[0] > 7
    assert 0 < mirrored < 20
    assert sum(sc.meta["line_blocked"] for sc in scenes) == 16  # seed % 5 != 0


def test_route_check_finds_a_closed_gap():
    from who_leads.envs.tidycarry.scene import Scene, Shape, route_length

    open_ = Scene("Maze", 0, (14.0, 10.0), (Shape("box", (7.0, 3.0), half=(0.1, 3.0)),), (),
                  (3.0, 5.0), 0.0, (11.0, 5.0))
    shut = Scene("Maze", 0, (14.0, 10.0), (Shape("box", (7.0, 5.0), half=(0.1, 5.0)),), (),
                 (3.0, 5.0), 0.0, (11.0, 5.0))
    assert route_length(open_) is not None and route_length(open_) > 8.0
    assert route_length(shut) is None


def _hits_by_hand(pose, post, margin=0.05):
    """Independent check: does a post (x, y, r) touch the pair rectangle (both bases and the bar,
    2.14 x 0.50 m, plus margin) at bar pose (x, y, yaw)?"""
    x, y, yaw = pose
    dx, dy = post[0] - x, post[1] - y
    u = math.cos(yaw) * dx + math.sin(yaw) * dy
    v = -math.sin(yaw) * dx + math.cos(yaw) * dy
    hu, hv = 0.8 + 0.27 + margin, 0.25 + margin
    return math.hypot(max(abs(u) - hu, 0.0), max(abs(v) - hv, 0.0)) < post[2]


def test_transition_blocked_between_two_clear_poses():
    """A tiny post in the notch the pair sweeps moving diagonally by one grid cell: both end
    poses are clear, the move is not."""
    from who_leads.envs.tidycarry.scene import Scene, Shape, pair_hits, transition_clear

    post = (5.0 + 1.20, 5.0 - 0.17, 0.005)
    sc = Scene("T1", 0, (14.0, 10.0), (), (Shape("cylinder", post[:2], radius=post[2]),),
               (5.0, 5.0), 0.0, (11.0, 5.0))
    a, b = (5.0, 5.0, 0.0), (5.2, 5.2, 0.0)
    assert not _hits_by_hand(a, post) and not _hits_by_hand(b, post)
    assert any(_hits_by_hand((5.0 + 0.2 * f, 5.0 + 0.2 * f, 0.0), post)
               for f in np.linspace(0, 1, 101))
    shapes = sc.obstacles
    assert not pair_hits(sc, a[:2], a[2], shapes, margin=0.05)
    assert not pair_hits(sc, b[:2], b[2], shapes, margin=0.05)
    assert not transition_clear(sc, a, b)
    assert transition_clear(sc, a, (5.0, 5.2, 0.0))  # straight along y keeps it outside


def test_route_moves_are_clear_by_an_independent_check():
    from who_leads.envs.tidycarry.scene import route, test_scenes

    for sc in test_scenes("T1", n=6):
        length, poses = route(sc)
        assert poses[0] == (*sc.start_center, sc.start_yaw)
        assert poses[-1][:2] == sc.goal
        post = (*sc.obstacles[0].center, sc.obstacles[0].radius)
        for a, b in zip(poses, poses[1:], strict=False):
            turn = (b[2] - a[2] + math.pi / 2) % math.pi - math.pi / 2
            for f in np.linspace(0, 1, 41):
                p = (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * turn)
                assert not _hits_by_hand(p, post, margin=0.04)


def test_route_needs_a_clear_start_pose():
    from who_leads.envs.tidycarry.scene import Scene, Shape, route_length

    # the post overlaps the pair at its start yaw; no fallback to a neighbouring yaw
    sc = Scene("T1", 0, (14.0, 10.0), (), (Shape("cylinder", (5.9, 5.0), radius=0.3),),
               (5.0, 5.0), 0.0, (11.0, 5.0))
    assert route_length(sc) is None

