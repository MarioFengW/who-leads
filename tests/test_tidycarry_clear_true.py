"""--r-clear-true (reward.ClearTrue, T148 plan 9.6): clearance cost with true shapes."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, Shape, point_distance, rect_hits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tidycarry"))
import reward as rw  # noqa: E402
import train_ppo as tp  # noqa: E402

P = Params()
ARENA = (14.0, 10.0)


def _rot(yaw, x, y):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array((c * x - s * y, s * x + c * y))


def _box(center, half, yaw=0.0):
    return Shape("box", tuple(center), half=tuple(half), yaw=yaw)


def _post(center, r):
    return Shape("cylinder", tuple(center), radius=r)


def _outline(center, half, yaw, step=0.002):
    """Dense points on a rectangle's outline (brute-force reference)."""
    hx, hy = half
    xs = np.linspace(-hx, hx, max(2, int(2 * hx / step)))
    ys = np.linspace(-hy, hy, max(2, int(2 * hy / step)))
    local = np.concatenate([np.stack([xs, np.full_like(xs, hy)], 1),
                            np.stack([xs, np.full_like(xs, -hy)], 1),
                            np.stack([np.full_like(ys, hx), ys], 1),
                            np.stack([np.full_like(ys, -hx), ys], 1)])
    c, s = math.cos(yaw), math.sin(yaw)
    return local @ np.array(((c, s), (-s, c))) + np.asarray(center)


# --- geometry ---------------------------------------------------------------------------------


ROT = _box((5.0, 5.0), (0.6, 0.3), math.radians(30))


@pytest.mark.parametrize("local, want", [
    ((0.6 + 0.1, 0.3 + 0.1), math.hypot(0.1, 0.1)),  # outside, near a corner
    ((-0.6 - 0.1, -0.3 - 0.05), math.hypot(0.1, 0.05)),  # the opposite corner
    ((0.6 + 0.15, 0.1), 0.15),  # outside, near the short edge
    ((-0.2, -0.3 - 0.07), 0.07),  # outside, near the long edge
    ((0.1, 0.05), -0.25),  # inside: minus the distance to the nearest edge
    ((0.55, 0.0), -0.05),
])
def test_point_distance_to_a_rotated_box(local, want):
    """A point (a rectangle of size 0) against a box turned by 30 deg."""
    pt = np.array(ROT.center) + _rot(ROT.yaw, *local)
    s = rw.ShapeSet([ROT])
    assert s.distance(pt, (0.0, 0.0), 0.0) == pytest.approx(want, abs=1e-12)
    assert s.distance(pt, (0.0, 0.0), 1.234) == pytest.approx(want, abs=1e-12)


def test_point_distance_matches_scene_point_distance():
    rng = np.random.default_rng(0)
    for _ in range(300):
        sh = _box(rng.uniform(2, 8, 2), rng.uniform(0.2, 0.6, 2), rng.uniform(-4, 4))
        pt = rng.uniform(0, 10, 2) if rng.random() < 0.5 else (
            np.array(sh.center) + rng.uniform(-0.6, 0.6, 2))
        assert rw.ShapeSet([sh]).distance(pt, (0, 0), rng.uniform(-4, 4)) == pytest.approx(
            point_distance(pt, sh), abs=1e-12)


def test_rectangle_against_a_diamond():
    """A box turned 45 deg (a diamond, vertex at x = 0.5 sqrt 2) and an upright square at x."""
    s = rw.ShapeSet([_box((0, 0), (0.5, 0.5), math.pi / 4)])
    for x in (1.2, 2.0, 3.5):
        assert s.distance((x, 0.0), (0.25, 0.25), 0.0) == pytest.approx(x - 0.25 - 0.5 * 2**0.5)
    # the square turned 45 deg too: two parallel faces 0.5 + 0.25 apart along the diagonal
    assert s.distance((2.0, 2.0), (0.25, 0.25), math.pi / 4) == pytest.approx(
        2 * 2**0.5 - 0.75)


def test_rectangle_corner_to_corner_and_overlap_depth():
    s = rw.ShapeSet([_box((0, 0), (0.5, 0.3))])
    assert s.distance((1.0 + 0.3, 0.6 + 0.4), (0.5, 0.3), 0.0) == pytest.approx(0.5)  # 3-4-5
    assert s.distance((0.9, 0.0), (0.5, 0.3), 0.0) == pytest.approx(-0.1)  # overlap 0.1 in x
    # a small turned box at the centre: it must move 0.3 + its own reach along y to get out
    assert s.distance((0.0, 0.0), (0.1, 0.1), 0.3) == pytest.approx(-0.3 - 0.1 * (
        math.cos(0.3) + math.sin(0.3)))


def test_rectangle_against_boxes_matches_brute_force():
    """Random turned rectangles against random turned boxes: when apart, the distance equals the
    smallest distance between dense outline samples; when they overlap (scene.rect_hits), it is
    negative."""
    rng = np.random.default_rng(1)
    apart = overlap = 0
    for _ in range(200):
        sh = _box(rng.uniform(4, 6, 2), rng.uniform(0.2, 0.6, 2), rng.uniform(-4, 4))
        c, h, y = rng.uniform(3, 7, 2), rng.uniform(0.08, 0.9, 2), rng.uniform(-4, 4)
        d = rw.ShapeSet([sh]).distance(c, h, y)
        if rect_hits(c, h, y, sh):
            overlap += 1
            assert d < 0
            continue
        apart += 1
        a, b = _outline(c, h, y), _outline(sh.center, sh.half, sh.yaw)
        ref = min(np.linalg.norm(b - p, axis=1).min() for p in a[::3])
        assert d >= 0 and d == pytest.approx(ref, abs=4e-3)
    assert apart > 50 and overlap > 20


def test_rectangle_against_a_post():
    s = rw.ShapeSet([_post((1.0, 0.0), 0.3)])
    assert s.distance((0, 0), (0.27, 0.25), 0.0) == pytest.approx(1.0 - 0.27 - 0.3)
    assert s.distance((0, 0), (0.27, 0.25), math.pi / 2) == pytest.approx(1.0 - 0.25 - 0.3)
    # post centre inside, 0.17 m from the near short face
    assert s.distance((0.9, 0), (0.27, 0.25), 0.0) == pytest.approx(-0.17 - 0.3)
    assert s.distance((0.0, 0.8), (0.27, 0.25), 0.0) == pytest.approx(
        math.hypot(1.0 - 0.27, 0.8 - 0.25) - 0.3)  # nearest point: a corner


def test_walls_count_and_start_and_goal_do_not():
    """The outer walls are statics; an empty scene's only shapes; start and goal are not."""
    sc = Scene("T1", 1, ARENA, (), (), (3.0, 5.0), 0.0, (9.0, 5.0))
    s = rw.ShapeSet.of_scene(sc)
    assert len(s.box_h) == 4 and len(s.post_r) == 0
    assert s.distance((0.6, 5.0), (0.27, 0.25), 0.0) == pytest.approx(0.33)
    assert s.distance((0.6, 5.0), (0.27, 0.25), math.pi / 2) == pytest.approx(0.35)
    assert s.distance((7.0, 9.5), (0.27, 0.25), 0.0) == pytest.approx(0.25)
    assert s.distance((13.9, 9.9), (0.27, 0.25), 0.0) < 0  # through the corner
    assert s.distance((9.0, 5.0), (0.27, 0.25), 0.0) == pytest.approx(4.73)  # the goal is free
    wall = _box((7.0, 5.0), (0.075, 2.0))
    sc2 = Scene("Maze", 1, ARENA, (wall,), (), (3.0, 5.0), 0.0, (9.0, 5.0))
    assert rw.ShapeSet.of_scene(sc2).distance((6.0, 5.0), (0.27, 0.25), 0.0) == pytest.approx(
        1.0 - 0.075 - 0.27)


def test_body_footprints_from_the_state():
    raw = {"robot_pose": np.array([[2.0, 3.0, 0.4], [3.5, 3.6, -1.0]]),
           "bar_pos": np.array([2.7, 3.3, 0.6]), "bar_mat": _mat(0.4, 0.0, 0.0)}
    f = rw.body_footprints(raw, P)
    assert f == {"robot0": ((2.0, 3.0), (0.27, 0.25), 0.4),
                 "robot1": ((3.5, 3.6), (0.27, 0.25), -1.0)}
    # a level bar: its outline is the 1.8 x 0.16 rectangle, counter-clockwise
    out = rw.bar_outline(raw, P)
    want = np.array([np.array((2.7, 3.3)) + _rot(0.4, sx * 0.9, sy * 0.08)
                     for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    assert len(out) == 4
    assert sorted(map(tuple, out.round(9))) == sorted(map(tuple, want.round(9)))
    assert rw._poly_sdf(np.array([[2.7, 3.3]]), out)[0] == pytest.approx(-0.08)


def _mat(yaw, pitch, roll):
    """Bar axes (columns: long, across, up) for yaw about z, then pitch about y, then roll about
    x (body axes, as MuJoCo's quaternion composition)."""
    cz, sz, cy, sy, cx, sx = (math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch),
                              math.cos(roll), math.sin(roll))
    rz = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    ry = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rx = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    return rz @ ry @ rx


def _bar_corners(pos, mat):
    """The bar geom's 8 corners projected on the floor (independent of reward.py)."""
    pts = [np.asarray(pos) + mat @ (np.array((i, j, k)) * np.array(
        (P.bar_length, P.bar_width, P.bar_thickness)) / 2)
        for i in (1, -1) for j in (1, -1) for k in (1, -1)]
    return np.array(pts)[:, :2]


def _bar_env(scene, pos, mat):
    raw = {"robot_pose": np.array([[pos[0] - 0.8, pos[1], 0.0], [pos[0] + 0.8, pos[1], math.pi]]),
           "bar_pos": np.asarray(pos, float), "bar_mat": mat}
    return SimpleNamespace(scene=scene, raw_state=lambda: raw)


EMPTY = Scene("T1", 1, ARENA, (), (), (3.0, 5.0), 0.0, (9.0, 5.0))


def test_a_pitched_bar_is_measured_by_its_projected_corners():
    """Review fixture (clear-r1): 30 deg of pitch, the bar centre 0.95 m from the right wall's
    face. Projected, the bar reaches 0.9 cos 30 + 0.002 sin 30 = 0.7804 m towards the wall: the gap
    is 0.1696 m (the level rectangle would say 0.05 m)."""
    mat = _mat(0.0, math.radians(30), 0.0)
    env = _bar_env(EMPTY, (14.0 - 0.95, 5.0, 0.6), mat)
    c = rw.ClearTrue(argparse.Namespace(r_clear_true=1.0, clear_margin=0.3), P)
    c.reset(env)
    want = 0.95 - (0.9 * math.cos(math.radians(30)) + 0.002 * math.sin(math.radians(30)))
    assert want == pytest.approx(0.1696, abs=1e-4)
    ref = 14.0 - _bar_corners(env.raw_state()["bar_pos"], mat)[:, 0].max()
    d = c.distances(env)
    assert d["bar"] == pytest.approx(want, abs=1e-12) and d["bar"] == pytest.approx(ref, abs=1e-12)
    assert rw.clear_cost(d["bar"], 0.3) == pytest.approx(((0.3 - 0.1696) / 0.3) ** 2, abs=1e-3)


@pytest.mark.parametrize("pitch, roll", [(25, 0), (0, 40), (20, -35), (-50, 70)])
def test_a_tilted_bar_against_walls_boxes_and_posts(pitch, roll):
    """Pitch and roll together: the bar distance equals the one from its 8 projected corners
    (half-planes: the nearest corner; a turned box and a post: brute force on dense outlines of
    the corners' hull and the shape), and an overlap is negative."""
    yaw = 0.3
    mat = _mat(yaw, math.radians(pitch), math.radians(roll))
    pos = np.array((7.0, 0.6, 0.6))
    proj = _bar_corners(pos, mat)
    out = rw.bar_outline({"bar_pos": pos, "bar_mat": mat}, P)
    assert {tuple(p) for p in out.round(9)} <= {tuple(p) for p in proj.round(9)}
    assert rw.ShapeSet.of_scene(EMPTY).polygon_distance(out) == pytest.approx(
        proj[:, 1].min(), abs=1e-12)  # the bottom wall's face is y = 0
    hull = np.concatenate([np.linspace(a, b, 400) for a, b in zip(out, np.roll(out, -1, 0),
                                                                  strict=True)])
    box = _box((7.4, 1.9), (0.35, 0.2), 0.7)
    s = rw.ShapeSet([box])
    ref = np.min([np.linalg.norm(_outline(box.center, box.half, box.yaw) - p, axis=1).min()
                  for p in hull[::4]])
    assert s.polygon_distance(out) == pytest.approx(ref, abs=4e-3)
    post = _post((6.5, 1.5), 0.2)
    ref = np.linalg.norm(hull - post.center, axis=1).min() - 0.2
    assert rw.ShapeSet([post]).polygon_distance(out) == pytest.approx(ref, abs=1e-3)
    # overlap: a wall face 0.1 m inside the bar's reach (depth = overshoot of the nearest corner)
    wall = _box((proj[:, 0].max() - 0.1 + 0.5, 0.6), (0.5, 3.0))
    assert rw.ShapeSet([wall]).polygon_distance(out) == pytest.approx(-0.1, abs=1e-12)
    assert rw.ShapeSet([_post(tuple(pos[:2]), 0.05)]).polygon_distance(out) < -0.05


def _env_with(obstacles, start=(5.0, 5.0), yaw=0.0):
    env = TidyCarryEnv("T4", P)
    env.reset(scene=Scene("T4", 1, ARENA, (), tuple(obstacles), start, yaw, (11.0, 5.0)))
    return env


def test_the_bar_is_measured_where_the_bases_are_far():
    """A thin post 0.3 m beside the bar's middle: the bar is 0.3 - 0.08 - 0.05 = 0.17 m from it,
    the bases (centres at +-0.8 m along the bar) much farther."""
    env = _env_with([_post((5.0, 5.3), 0.05)])
    c = rw.ClearTrue(argparse.Namespace(r_clear_true=2.0, clear_margin=0.3), P)
    c.reset(env)
    d = c.distances(env)
    assert d["bar"] == pytest.approx(0.17, abs=2e-3)
    assert d["robot0"] > 0.45 and d["robot1"] > 0.45
    want = -2.0 * ((0.3 - d["bar"]) / 0.3) ** 2
    assert c(env) == pytest.approx(want)
    assert c.total == pytest.approx(want) and c.min == pytest.approx(d["bar"])


def test_a_base_against_a_turned_box_in_the_env():
    """Robot 1's base (centre at x = 5.8, facing its partner) and a box turned 30 deg ahead of
    it, with its leftmost corner level with the base: the distance is that corner's to the
    base's outer face, 0.2 m."""
    yaw = math.radians(30)
    corners = [_rot(yaw, sx * 0.4, sy * 0.2) for sx in (1, -1) for sy in (1, -1)]
    tip = min(corners, key=lambda v: v[0])  # leftmost corner, from the box centre
    centre = np.array((5.8 + 0.27 + 0.2, 5.0)) - tip
    env = _env_with([_box(centre, (0.4, 0.2), yaw)])
    c = rw.ClearTrue(argparse.Namespace(r_clear_true=1.0, clear_margin=0.3), P)
    c.reset(env)
    x, y, _ = env.raw_state()["robot_pose"][1]
    assert abs(centre[1] + tip[1] - y) < 0.25  # the corner faces the base's face
    d = c.distances(env)
    assert d["robot1"] == pytest.approx(centre[0] + tip[0] - (x + 0.27), abs=1e-6)
    assert d["robot1"] == pytest.approx(0.2, abs=0.01)
    assert c(env) == pytest.approx(-((0.3 - d["robot1"]) / 0.3) ** 2
                                   - rw.clear_cost(d["bar"], 0.3) - rw.clear_cost(d["robot0"], 0.3))


def test_cost_is_zero_beyond_the_margin_and_never_a_reward():
    assert rw.clear_cost(0.3, 0.3) == 0.0 and rw.clear_cost(5.0, 0.3) == 0.0
    assert rw.clear_cost(0.15, 0.3) == pytest.approx(0.25)
    assert rw.clear_cost(0.0, 0.3) == 1.0 and rw.clear_cost(-0.2, 0.3) == 1.0
    xs = np.linspace(-0.5, 1.0, 301)
    cs = [rw.clear_cost(x, 0.3) for x in xs]
    assert all(0.0 <= v <= 1.0 for v in cs)
    assert all(a >= b for a, b in zip(cs[:-1], cs[1:], strict=True))
    env = _env_with([_post((5.0, 8.0), 0.3)])  # everything far from everything
    c = rw.ClearTrue(argparse.Namespace(r_clear_true=1.0, clear_margin=0.3), P)
    c.reset(env)
    assert min(c.distances(env).values()) > 0.3 and c(env) == 0.0


# --- train_ppo: flag, lanes, records ----------------------------------------------------------


def _parse(argv):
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


def _stream(a, lane, steps):
    ln = tp.Lane(a, lane, tp.lane_partners(a, lane, None))
    rng = np.random.default_rng(lane)
    seats = 1 if ln.partners else 2
    out = [ln.reset()]
    for _ in range(steps):
        out.append(ln.step(rng.uniform(-1, 1, (seats, 3)).astype(np.float32)))
    return out


@pytest.mark.parametrize("scenes", ["T4", "T8e"])
def test_off_is_the_old_lane_and_on_only_adds_its_cost(scenes):
    """Without the option, and with --r-clear-true 0: the same stream (observations, rewards,
    ends, trip records, guess targets) as a namespace from before the option. With W: the same
    observations, ends and trips; each reward lower by exactly the cost (between 0 and 3 W), and
    the trip records carry clear_true (the summed difference), clear_min and trip_reward."""
    base = ["--scenes", scenes, "--lanes", "2", "--seed", "3", "--contact-ends"]
    plain = _parse(base)
    del plain.r_clear_true, plain.clear_margin  # a namespace from before the option
    steps = 300
    ref = _stream(plain, 0, steps)
    zero = _stream(_parse(base + ["--r-clear-true", "0"]), 0, steps)
    on = _stream(_parse(base + ["--r-clear-true", "1.5", "--clear-margin", "0.4"]), 0, steps)
    trips, paid, total, costly = 0, 0.0, 0.0, 0
    assert np.array_equal(ref[0], zero[0]) and np.array_equal(ref[0], on[0])
    for x, y, z in zip(ref[1:], zero[1:], on[1:], strict=True):
        for k in (0, 5, 6):  # obs, final obs, guess targets
            assert (x[k] is None and y[k] is None and z[k] is None) or (
                np.array_equal(x[k], y[k]) and np.array_equal(x[k], z[k]))
        assert x[1] == y[1] and x[2:5] == y[2:5]
        assert x[2:4] == z[2:4]
        diff = z[1] - x[1]
        assert -4.5 - 1e-9 <= diff <= 1e-12
        costly += diff < 0
        paid += diff
        total += z[1]
        if x[4] is not None:
            trips += 1
            for k in ("clear_true", "clear_min", "trip_reward"):
                assert k not in x[4] and k not in y[4]
            assert {k: v for k, v in z[4].items()
                    if k not in ("clear_true", "clear_min", "trip_reward")} == x[4]
            assert z[4]["clear_true"] == pytest.approx(paid)
            assert z[4]["trip_reward"] == pytest.approx(total)
            assert math.isfinite(z[4]["clear_min"])
            if x[4]["outcome"] == "collision":
                assert z[4]["clear_min"] < 0.02  # a body touched a static
            paid = total = 0.0
    assert trips >= 2 and costly > 0


@pytest.mark.parametrize("bad", [["--r-clear-true", "-1"], ["--r-clear-true", "nan"],
                                 ["--clear-margin", "-0.3"], ["--clear-margin", "0"],
                                 ["--clear-margin", "inf"]])
def test_bad_clear_true_settings_refused(bad):
    with pytest.raises(SystemExit, match="clear"):
        tp.check_clear_true_args(_parse(bad))
    with pytest.raises(SystemExit, match="clear"):
        tp.check_partner_args(_parse(bad))


def test_defaults_are_off_and_a_third_of_a_metre():
    a = _parse([])
    assert a.r_clear_true == 0.0 and a.clear_margin == rw.CLEAR_MARGIN == 0.3
    tp.check_clear_true_args(a)


def test_training_with_clear_true_logs_it(tmp_path):
    out = tmp_path / "run"
    subprocess.run([sys.executable, str(Path(tp.__file__)), "--output-dir", str(out), "--lanes",
                    "2", "--scenes", "T4", "--n-steps", "64", "--batch-size", "96",
                    "--epochs", "1", "--eval-n", "1", "--robot-steps", "384", "--log-every", "96",
                    "--seed", "1", "--torch-threads", "1", "--workers", "1", "--contact-ends",
                    "--r-clear-true", "0.05"], check=True, capture_output=True)
    rows = [json.loads(x) for x in (out / "outcomes.jsonl").read_text().splitlines()]
    assert rows and all(k in r for r in rows
                        for k in ("clear_true_mean", "clear_min_mean", "trip_reward_mean"))
    assert any(r["episodes"] for r in rows)
    cfg = json.loads((out / "cmd.txt").read_text().split("\n", 1)[1])
    assert cfg["r_clear_true"] == 0.05 and cfg["clear_margin"] == 0.3
