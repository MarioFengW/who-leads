"""train_ppo --route-margin M (scene.roomy_route_steps / has_roomy_route, the route_margin of
sample_scene, scene_from_seed and scenes.make_scene): off by default changes nothing, the eval
scenes never change, and with M > 0 every training scene has a roomy route.

The golden digests below were computed with the code of commit ddcbba1 (the base before
--route-margin): `git archive ddcbba1 src scripts | tar -x -C TMP`, then with TMP/src and
TMP/scripts/tidycarry on sys.path, `_digest(...)` (this file) of
- test_scenes(task, 128, key)[:n] for n in 32, 64, 128 (EVAL_DIGESTS),
- [scenes.make_scene(kind, seed, Params()) for seed in range(n)], n = 40 for the exam-like kinds,
  200 for the others (TRAIN_DIGESTS).
A digest is the sha256 of each scene's json.dumps(scene.to_json(), sort_keys=True) + "\\n", in
order (meta included, so the route length of an eval scene counts too)."""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry import scene as sc
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import (
    PAIR_MARGIN,
    Scene,
    Shape,
    _grown_gap,
    blocked_by_seed,
    check_scene,
    has_roomy_route,
    in_the_way,
    pair_hits,
    rect_hits,
    roomy_route_steps,
    scene_from_seed,
    test_scenes,
    transition_clear,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import scenes as kinds  # noqa: E402
import test_tidycarry_speed as sp  # noqa: E402
import train_ppo as tp  # noqa: E402
from test_tidycarry_speed import _actions, _parse, _same, _vec_stream  # noqa: E402

short_trips = sp.short_trips  # the fixture: trips of at most 2 s


def _digest(scenes) -> str:
    h = hashlib.sha256()
    for s in scenes:
        h.update(json.dumps(s.to_json(), sort_keys=True).encode())
        h.update(b"\n")
    return h.hexdigest()


def _n_train(kind: str) -> int:
    return 40 if kind in kinds.EXAM_LIKE else 200


# ddcbba1, see the module docstring: "task/key" -> {n: digest of the first n scenes}
EVAL_DIGESTS = {
    "T1/0": {32: "7389c4c159eb97647f91db6e39d607958ec8e21b94586c2b0b6186fff03deceb",
             64: "0f7ddc5ae8bfeee5547c19e22335d8933404a85edd220332f1e4683312a85184",
             128: "5d3c51a08dd40d817281f87f16a9b2ef1c5732ea60fb0ea35bd90d1a0f950eee"},
    "T1/7": {32: "69747a48ce92a42b4ab5cbbfc51203fcdbc06f9f6367d0ef01b5a6aea2b65ce9",
             64: "246b3635cead8fb51e0e6f907ed557990219ac014d24ae058a3c53a86e87161a",
             128: "b1426657bbf3467b2ec54b4553fe4228f9f9b5cb7dd61c72e72c832e4b36e8ae"},
    "T1/8": {32: "85b3c064693d6a111b54e3adae11ee43cbab9b02207ef8b613f965cc09a1dcde",
             64: "4f26b16db2f0d071373fb349264535ce71fef4b0df6bc4ed5b896cbda13c9d00",
             128: "693219f0b2805b2946db979767bd9c9878d5fd66224292a92fc56f07c53ba691"},
    "T4/0": {32: "05a9fa14518883986d6ebadb5a10fd31cf1b37e6808915941b5684b6bff41bd7",
             64: "febd9fddcfa1b0bb5753cf8aea20a6646015cfdf5f63ba5bc2287ac2ddad6a99",
             128: "a5105b0d51f978f3fdc1a8c3f74f69bd78b82ce9aa006b3bab049caf75afbe6a"},
    "T4/7": {32: "cb57847f3f6b6cd4bc37e22eb38992e8bc16a164aab5c5407955514a6d20f9ca",
             64: "627815a8350507bd92b7b0f76633675203a0ec021d74f95c4bf88b223be84fa1",
             128: "638f163e5c9003acf5801abd34a53e1171a1dcafbde8436b32978f76f8563047"},
    "T4/8": {32: "5d73ab4c4be1cea9c26609a807a878b018bece701fd6ee11be665adc77df1dda",
             64: "44f9ccbce7bd822604ee55cc3c931746f8eaa684cce84c365a7d712eb51a6b17",
             128: "adb0990d3539f8652c7f9aa94a824dc6038a788971c352e464c380ba8dc8c6aa"},
    "T8/0": {32: "308341a65ebc2936360498edb8411747f37239c23819d064188caa66d76fc741",
             64: "1121164b73d266aff5305a3469b880ca6b4436ef07623b2e653d6a3b2df05601",
             128: "27c2d6f29425e255ecb42dd49689392eed4a4b61a89aaf2a6ba36fa555da391b"},
    "T8/7": {32: "36c4a52fbf2f7080e5c883a98dcc5292ada05185b1559c42146785a146f04b3b",
             64: "eeb8bad691dba620a52aa4f5ee1231b8a8c88686b4c249cadd3cf9ffd73441f2",
             128: "6ecb4960294c379fdbc8758991e7282172fc7bbb4668ae496ff0798231ccf01d"},
    "T8/8": {32: "97f1a72e3cbd8451d5323678872fae3bd3e72553a4ddcc31e70394287e2137dc",
             64: "ddf3caa93787583bd18e31e7987521085a65d5d8a7437756aa15b7fad5be1f40",
             128: "5d61ebbc7fba03b629556b09eb8e4848aaaad82e3369998d4aa0d8bb9e27ad31"},
}
# ddcbba1: kind -> digest of make_scene(kind, seed, Params()) for seed in range(_n_train(kind))
TRAIN_DIGESTS = {
    "T1": "523cc8c3ecf80f7b9936f461cc0b618803756312f1a4ffd2db7fea71b427a88a",
    "T4": "bad84dfa85a4263b52612c339f7b4251f5b525264aba1082b5f15747d629f621",
    "T8": "77d8a76e2480e4b9f77866e651a17818946ad6dafbc73efa6aac4f5dc6aa4663",
    "empty-short": "e8bd6724113abad29659f8252992807ae6bf30eda72ef5db7ef71854d6a887d8",
    "empty-long": "b22cd4d9d3b2dca1a846bafa0ea6eac6ed9639d95d7a9023cde8c06eee09e6fa",
    "T1clear": "4e91673541707f3450512b8143a34b24f8c9ae692e8f10d66b624c157037cb4c",
    "T1small": "4e865445a51d2f6857c16f5c255fe25fd67302f5c473fe8dd0fb90dfe7a66a58",
    "T1e": "5e0ee29e6387969fd45397904771d9d613d8fb5d8fcf7c021e65d08b4130b537",
    "T4e": "1430cc8cd165c37c387663e4c57e5c41d299bbe8bb73631093f1a21e69119e80",
    "T8e": "7de084c543628aa2c788dbdc7821800c9a617983bd64c1e5f02432040db4e2a6",
}

# -------------------------------------------------------------------------------------------------
# 1. the held-out eval scenes are those of ddcbba1, byte for byte
# -------------------------------------------------------------------------------------------------

# all 9 sets (3 tasks x test key 0, EVAL_KEY, SELECT_KEY) take about a minute together
EVAL_CASES = [(t, k) for t in ("T1", "T4", "T8") for k in (0, tp.EVAL_KEY, tp.SELECT_KEY)]


@pytest.mark.parametrize("task,key", EVAL_CASES)
def test_eval_scenes_are_those_of_the_base_commit(task, key):
    scenes = test_scenes(task, 128, key)
    got = {n: _digest(scenes[:n]) for n in (32, 64, 128)}
    assert got == EVAL_DIGESTS[f"{task}/{key}"]


def test_train_ppo_eval_scenes_are_test_scenes():
    p = Params()
    for kind, key in (("T4", tp.SELECT_KEY), ("T8", tp.EVAL_KEY)):
        got = tp.eval_scenes(kind, 32, p, key)
        want = test_scenes(kind, 32, key)
        assert [s.to_json() for s in got] == [s.to_json() for s in want]


def test_eval_scene_with_margin_zero_is_the_eval_scene():
    """route_margin 0.0 / None passed down to scene_from_seed changes no eval scene either."""
    p = Params()
    for task in ("T1", "T8"):
        for i in range(4):
            seed = sc.TEST_SEED_BASE + tp.SELECT_KEY * 100_000 + i
            want = test_scenes(task, i + 1, tp.SELECT_KEY)[i].to_json()
            for m in (None, 0.0):
                assert scene_from_seed(task, seed, p, "eval", m).to_json() == want
                assert sc._finish(sc.scene_from_seed_steps(task, seed, p, "eval", m)).to_json() \
                    == want


# -------------------------------------------------------------------------------------------------
# 2. flag off: the training scenes of ddcbba1
# -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [k for k in kinds.SCENE_KINDS if k != kinds.GOAL_APPROACH])
def test_flag_off_training_scenes_are_those_of_the_base_commit(kind):
    p, n = Params(), _n_train(kind)
    want = TRAIN_DIGESTS[kind]
    assert _digest(kinds.make_scene(kind, s, p) for s in range(n)) == want
    for m in (None, 0.0):
        assert _digest(kinds.make_scene(kind, s, p, route_margin=m) for s in range(n)) == want
        assert _digest(sc._finish(kinds.make_scene_steps(kind, s, p, m))
                       for s in range(n)) == want
    assert _digest(sc._finish(kinds.make_scene_steps(kind, s, p)) for s in range(n)) == want


def test_goal_approach_ignores_route_margin():
    """v3a17: goal-approach (B4, not in ddcbba1) keeps its own clearance check; --route-margin
    leaves its scenes as they are, sliced or not."""
    p = Params()
    for s in range(3):
        want = kinds.make_scene(kinds.GOAL_APPROACH, s, p).to_json()
        assert kinds.make_scene(kinds.GOAL_APPROACH, s, p, route_margin=0.2).to_json() == want
        assert sc._finish(kinds.make_scene_steps(kinds.GOAL_APPROACH, s, p, 0.2)).to_json() \
            == want


# -------------------------------------------------------------------------------------------------
# 3. the fast proof is sound
# -------------------------------------------------------------------------------------------------


def _fine_clear(scene, a, b, p, margin) -> bool:
    """Independent of transition_clear: poses every 5 mm and 0.25 degree along the straight
    move (shorter turn mod pi), each tested with pair_hits."""
    (x0, y0, t0), (x1, y1, t1) = a, b
    turn = (t1 - t0 + math.pi / 2) % math.pi - math.pi / 2
    n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / 0.005),
            math.ceil(abs(turn) / math.radians(0.25)))
    shapes = scene.walls + scene.obstacles
    for i in range(n + 1):
        f = i / n
        if pair_hits(scene, (x0 + f * (x1 - x0), y0 + f * (y1 - y0)), t0 + f * turn, shapes,
                     margin=margin, params=p):
            return False
    return True


def _check_poses(scene, poses, p, margin) -> None:
    assert poses[0] == (*scene.start_center, scene.start_yaw)  # the exact start pose
    assert poses[-1][:2] == tuple(scene.goal)  # the exact goal
    for a, b in zip(poses, poses[1:], strict=False):
        assert transition_clear(scene, a, b, p, margin), (scene.seed, a, b)
        assert _fine_clear(scene, a, b, p, margin), (scene.seed, a, b)


def _corridor(width: float, start_yaw: float = 0.0, y0: float = 5.0) -> Scene:
    """Two boxes from the arena's bottom and top edges leave a corridor of `width` m around
    y = y0 between x = 4 and x = 10; start left of it, goal right of it."""
    lo, hi = y0 - width / 2, y0 + width / 2
    obstacles = (Shape("box", (7.0, lo / 2), half=(3.0, lo / 2)),
                 Shape("box", (7.0, (hi + 10.0) / 2), half=(3.0, (10.0 - hi) / 2)))
    return Scene("T4", None, (14.0, 10.0), (), obstacles, (2.2, y0), start_yaw, (11.8, y0))


def test_roomy_route_poses_are_clear():
    """Flag-off scenes of T1 / T4 / T8 in both layouts, margins 0.1 / 0.2 / 0.3, and corridors
    just wide enough: every returned route starts at the exact start pose, ends at the exact goal
    and each move passes transition_clear and a finer independent check at that margin."""
    p = Params()
    proved = 0
    for task in ("T1", "T4", "T8"):
        for layout in ("train", "eval"):
            for margin in (0.1, 0.2, 0.3):
                for seed in range(10):
                    scene = scene_from_seed(task, 100 + seed, p, layout)
                    poses = sc._finish(roomy_route_steps(scene, p, margin))
                    if poses is not None:
                        _check_poses(scene, poses, p, margin)
                        proved += 1
    tight = 0
    b = p.pair_half_extent[1]
    for margin in (0.1, 0.2, 0.3):
        for extra in (0.12, 0.13, 0.15, 0.2):
            for y0 in (5.0, 5.03, 5.05, 5.07):
                scene = _corridor(2 * (b + margin) + extra, 0.02, y0)
                poses = sc._finish(roomy_route_steps(scene, p, margin))
                if poses is not None:
                    _check_poses(scene, poses, p, margin)
                    tight += extra < 0.15
                    proved += 1
    assert tight >= 3  # some routes squeeze through with little to spare
    assert proved >= 150, proved


def _post_at_gap(rng, center, yaw, half, gap: float) -> Shape:
    """A post in a random direction from `center` whose surface is `gap` m from the rectangle
    (center, yaw, half) (bisection on the disc's exact gap)."""
    r = float(rng.uniform(0.15, 0.6))
    phi = float(rng.uniform(-math.pi, math.pi))
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        c = (center[0] + mid * math.cos(phi), center[1] + mid * math.sin(phi))
        if _grown_gap(center, yaw, half, (Shape("cylinder", c, radius=r),), (1e3, 1e3)) < gap:
            lo = mid
        else:
            hi = mid
    return Shape("cylinder", (center[0] + hi * math.cos(phi), center[1] + hi * math.sin(phi)),
                 radius=r)


def test_roomy_route_tight_start_and_goal():
    """Off-grid start poses and goals with a post just a few cm from the grown pair: the turn and
    the straight move that join the grid, and the last move to the goal, are where the proof
    leans on its end-pose gaps; each returned move must still be clear."""
    p = Params()
    a, b = p.pair_half_extent
    rng = np.random.default_rng(11)
    proved = 0
    for i in range(160):
        margin = (0.1, 0.2, 0.3)[i % 3]
        half = (a + margin, b + margin)
        start = (float(rng.uniform(3, 5)), float(rng.uniform(3, 7)))
        yaw = float(rng.uniform(-math.pi, math.pi))
        goal = (float(rng.uniform(9, 11)), float(rng.uniform(3, 7)))
        gyaw = float(rng.uniform(0, math.pi))
        posts = (_post_at_gap(rng, start, yaw, half, float(rng.uniform(0.0, 0.12))),
                 _post_at_gap(rng, goal, gyaw, half, float(rng.uniform(0.0, 0.12))))
        scene = Scene("T4", i, (14.0, 10.0), (), posts, start, yaw, goal)
        poses = sc._finish(roomy_route_steps(scene, p, margin))
        if poses is not None:
            _check_poses(scene, poses, p, margin)
            proved += 1
    assert proved >= 60, proved


def _outline(center, half, yaw, n: int) -> np.ndarray:
    """n points per side on the outline of a rectangle."""
    hx, hy = half
    t = np.linspace(-1, 1, n)
    local = np.concatenate([np.stack([hx * t, np.full(n, hy)], 1),
                            np.stack([hx * t, np.full(n, -hy)], 1),
                            np.stack([np.full(n, hx), hy * t], 1),
                            np.stack([np.full(n, -hx), hy * t], 1)])
    return local @ sc._rot(yaw).T + np.asarray(center)


def _circle(center, r: float, n: int) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return np.stack([center[0] + r * np.cos(a), center[1] + r * np.sin(a)], 1)


def test_grown_gap_is_a_lower_bound():
    """Against the distance between densely sampled outlines (never below the true distance):
    _grown_gap is never above it, and is <= 0 whenever rect_hits says the shapes overlap. Discs
    are exact, so their gap is also close to the sampled distance."""
    rng = np.random.default_rng(5)
    huge = (1e3, 1e3)  # an arena far away, so only the shape counts
    hits = 0
    for _ in range(600):
        center = rng.uniform(-1, 1, 2) + 500
        half = tuple(rng.uniform(0.2, 1.4, 2))
        yaw = float(rng.uniform(-math.pi, math.pi))
        rect = _outline(center, half, yaw, 300)
        where = tuple(center + rng.uniform(-2.5, 2.5, 2))
        if rng.random() < 0.5:
            shape = Shape("cylinder", where, radius=float(rng.uniform(0.1, 0.8)))
            other = _circle(where, shape.radius, 800)
        else:
            shape = Shape("box", where, half=tuple(rng.uniform(0.1, 0.8, 2)),
                          yaw=float(rng.uniform(0, math.pi)))
            other = _outline(where, shape.half, shape.yaw, 200)
        gap = _grown_gap(center, yaw, half, (shape,), huge)
        if rect_hits(center, half, yaw, shape):
            hits += 1
            assert gap <= 1e-12
            continue
        d = np.min(np.hypot(*(rect[:, None, :] - other[None, :, :]).transpose(2, 0, 1)))
        assert gap <= d + 1e-9, (center, half, yaw, shape, gap, d)
        if shape.type == "cylinder":
            assert gap >= d - 0.01
    assert 100 < hits < 500
    # the arena's edges: the gap is the smallest distance from a corner to an edge
    for _ in range(200):
        center = tuple(rng.uniform(1, 13, 1)) + tuple(rng.uniform(1, 9, 1))
        half = tuple(rng.uniform(0.2, 1.2, 2))
        yaw = float(rng.uniform(-math.pi, math.pi))
        corners = sc._box_corners(center, half, yaw)
        want = min(corners[:, 0].min(), 14 - corners[:, 0].max(), corners[:, 1].min(),
                   10 - corners[:, 1].max())
        assert _grown_gap(center, yaw, half, (), (14.0, 10.0)) == pytest.approx(want, abs=1e-9)


# -------------------------------------------------------------------------------------------------
# 4. has_roomy_route on hand-built scenes
# -------------------------------------------------------------------------------------------------


def test_has_roomy_route_hand_built():
    p = Params()
    a, b = p.pair_half_extent
    empty = Scene("T1", None, (14.0, 10.0), (), (), (3.0, 5.0), 0.4, (10.0, 6.0))
    for m in (0.1, 0.2, 0.3, 0.5):
        assert has_roomy_route(empty, p, m)
    # an obstacle 0.1 m from the pair at the start pose: fine at 0.05, not at 0.15
    post = Shape("cylinder", (3.0, 5.0 + b + 0.1 + 0.3), radius=0.3)
    near = Scene("T1", None, (14.0, 10.0), (), (post,), (3.0, 5.0), 0.0, (10.0, 6.0))
    assert has_roomy_route(near, p, 0.05)
    assert not has_roomy_route(near, p, 0.15)
    assert not pair_hits(near, near.start_center, 0.0, near.obstacles, margin=0.09, params=p)
    # a corridor: open when wide enough for the grown pair plus a little, shut when narrower
    for m in (0.1, 0.2, 0.3):
        need = 2 * (b + m)
        assert has_roomy_route(_corridor(need + 0.15), p, m), m
        assert not has_roomy_route(_corridor(need - 0.01), p, m), m
        assert not has_roomy_route(_corridor(need - 0.05, 1.0), p, m), m
    # a wall across the arena
    wall = Shape("box", (7.0, 5.0), half=(0.1, 5.5))
    shut = Scene("T1", None, (14.0, 10.0), (), (wall,), (3.0, 5.0), 0.0, (11.0, 5.0))
    assert not has_roomy_route(shut, p, 0.1)
    # 0.2 m from the pair to the arena's edge at the start pose: room for 0.1, not for 0.25
    edge = Scene("T1", None, (14.0, 10.0), (), (), (a + 0.2, 5.0), 0.0, (10.0, 5.0))
    assert has_roomy_route(edge, p, 0.1)
    assert not has_roomy_route(edge, p, 0.25)


# -------------------------------------------------------------------------------------------------
# 5. flag on: every kind's scene has a roomy route, and a passing seed keeps its scene
# -------------------------------------------------------------------------------------------------

LABELLED = ("T1", "T4", "T8", "T1e", "T4e", "T8e")


def _passes(scene, p, m) -> bool:
    shapes = scene.walls + scene.obstacles
    return (not pair_hits(scene, scene.start_center, scene.start_yaw, shapes, margin=m, params=p)
            and has_roomy_route(scene, p, m))


@pytest.mark.parametrize("m", [0.15, 0.25])
@pytest.mark.parametrize("kind", [k for k in kinds.SCENE_KINDS if k != kinds.GOAL_APPROACH])
def test_flag_on_scenes(kind, m):
    p = Params()
    n = 12 if kind in kinds.EXAM_LIKE else 40
    kept = changed = yaw_only = 0
    for seed in range(n):
        on = kinds.make_scene(kind, seed, p, route_margin=m)
        off = kinds.make_scene(kind, seed, p)
        problems = check_scene(on, p)
        if kind == "empty-short":  # check_scene's "train" trip range is 3-7 m (off too)
            problems = [x for x in problems if not x.startswith("trip ")]
        assert problems == [], (seed, problems)
        if kind in LABELLED:
            assert in_the_way(on, p) == blocked_by_seed(seed)
        if kind == "T1clear":
            assert not in_the_way(on, p)
        shapes = on.walls + on.obstacles
        assert not pair_hits(on, on.start_center, on.start_yaw, shapes, margin=m, params=p)
        assert has_roomy_route(on, p, m), seed
        if kind not in kinds.EMPTY_TRIPS and kind != "T1small":
            assert on.meta["route_margin"] == m
        # deterministic, also with the cache emptied; in slices the same
        scene_from_seed.cache_clear()
        again = kinds.make_scene(kind, seed, p, route_margin=m)
        assert again.to_json() == on.to_json()
        assert sc._finish(kinds.make_scene_steps(kind, seed, p, m)).to_json() == on.to_json()
        # a seed whose flag-off scene already passes keeps it; one that does not gets another
        base = kinds.make_scene("T1", seed, p) if kind == "T1small" else off
        if _passes(base, p, m):
            assert on == off, seed
            kept += 1
        else:
            assert on != off, seed
            changed += 1
            if (on.obstacles, on.start_center, on.goal) == (off.obstacles, off.start_center,
                                                            off.goal):
                # only the start yaw was drawn again: the old one lacked room M (T1small: in
                # the T1 scene, before its post is halved)
                assert pair_hits(base, base.start_center, base.start_yaw, base.obstacles,
                                 margin=m, params=p), seed
                yaw_only += 1
    assert kept > 0
    if kind in ("T1", "T4", "T8"):
        assert changed > yaw_only > 0  # both paths are exercised: a new yaw, a new scene


# -------------------------------------------------------------------------------------------------
# 6. lanes
# -------------------------------------------------------------------------------------------------

MIX = ["--scenes", "T1:0.25,T4:0.2,T8:0.2,T1e:0.1,empty-short:0.1,T1clear:0.1,T1small:0.05",
       "--seed", "3"]


def _trips(monkeypatch, argv, ahead: int, steps: int):
    """(kind, seed, scene) of every trip a lane starts, prefetch run to the end between steps."""
    seen = []
    real = tp.Lane._scene

    def record(self, kind, seed):
        scene = real(self, kind, seed)
        seen.append((kind, seed, scene))
        return scene

    monkeypatch.setattr(tp.Lane, "_scene", record)
    lane = tp.Lane(_parse(argv + ["--lanes", "2"]), 0, None, ahead)
    misses = lane.misses  # the first trip starts in the constructor, before any look-ahead
    lane.reset()
    misses_after_reset = lane.misses
    for x in _actions(2, steps, seed=4):
        while any(lane.prefetch(d) for d in range(ahead)):
            pass
        lane.step(x)
    return seen, lane, misses, misses_after_reset


def test_lane_with_route_margin(monkeypatch, short_trips):
    p = tp.train_params(_parse(MIX))
    off, _, _, _ = _trips(monkeypatch, MIX, 2, 300)
    on, lane, first, after_reset = _trips(monkeypatch, MIX + ["--route-margin", "0.2"], 2, 300)
    assert lane.route_margin == 0.2
    k = min(len(off), len(on))
    assert k >= 12
    assert [x[:2] for x in on[:k]] == [x[:2] for x in off[:k]]  # the same scene stream
    assert len({x[0] for x in on}) >= 4
    for kind, seed, scene in on:
        assert scene.to_json() == kinds.make_scene(kind, seed, p, route_margin=0.2).to_json()
    # with the builds finished ahead, only trips started before any look-ahead were built on the
    # spot (the constructor's and reset's first trips)
    assert first == 1 and after_reset == 2 and lane.misses == after_reset
    assert any(not (a.to_json() == b.to_json()) for (_, _, a), (_, _, b) in zip(on, off,
                                                                              strict=False))


def test_both_vec_envs_same_stream_with_route_margin(short_trips):
    pytest.importorskip("stable_baselines3")
    base = MIX + ["--route-margin", "0.2", "--lanes", "3"]
    a = _parse(base)
    actions = _actions(tp.transitions_per_step(a), 200, seed=6)
    pipe, pipe_trips = _vec_stream(_parse(base + ["--vec-env", "pipe"]), actions)
    for how in (["--vec-env", "fast", "--workers", "2"], ["--workers", "1", "--prefetch", "0"]):
        fast, fast_trips = _vec_stream(_parse(base + how), actions)
        for t, (x, y) in enumerate(zip(pipe, fast, strict=True)):
            assert _same(x, y), f"{how}: step {t}"
        assert _same(pipe_trips, fast_trips), how
    assert len(pipe_trips) >= 10


# -------------------------------------------------------------------------------------------------
# 7. arguments
# -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["-0.01", "nan", "inf", "-inf", "0.5000001", "1"])
def test_bad_route_margin_refused(bad):
    a = _parse([f"--route-margin={bad}"])
    with pytest.raises(SystemExit):
        tp.check_route_margin_args(a)
    with pytest.raises(SystemExit):
        tp.check_partner_args(a)


def test_route_margin_default_and_good_values():
    assert _parse([]).route_margin == 0.0
    for good in ("0", "0.1", "0.5"):
        a = _parse(["--route-margin", good])
        tp.check_route_margin_args(a)
        tp.check_partner_args(a)
    assert PAIR_MARGIN == 0.10  # the start room with the flag on is max(PAIR_MARGIN, M)
