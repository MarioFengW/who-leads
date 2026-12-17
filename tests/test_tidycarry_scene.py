"""Scene generators and the Scene JSON format."""

import json
import math

import numpy as np
import pytest

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import (
    IN_THE_WAY_SHARE,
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
    share = np.mean([in_the_way(sc) for sc in scenes])
    print(task, "in the way:", share)
    assert abs(share - IN_THE_WAY_SHARE) < 0.1  # Bernoulli(0.8) per scene: sd 0.023 at n = 300


def test_in_the_way_matches_the_corridor():
    base = dict(task="T1", seed=None, arena=(14.0, 10.0), walls=(), start_center=(3.0, 5.0),
                start_yaw=0.0, goal=(9.0, 5.0))
    on_line = Scene(obstacles=(Shape("cylinder", (6.0, 5.3), radius=0.4),), **base)
    off_line = Scene(obstacles=(Shape("cylinder", (6.0, 6.5), radius=0.4),), **base)
    assert in_the_way(on_line)
    assert not in_the_way(off_line)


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


def test_fixed_test_sets():
    a = test_scenes("T4", n=5)
    b = test_scenes("T4", n=5)
    assert a == b
    assert [s.seed for s in a] == [TEST_SEED_BASE + i for i in range(5)]
    assert test_scenes("T4", n=5, key=1) != a
    assert scene_from_seed("T4", 0) != scene_from_seed("T1", 0)
