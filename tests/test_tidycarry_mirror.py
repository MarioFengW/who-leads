"""Exact left-right mirror test (RUN-PLAN: the symmetric brain needs one before it is used).

Mirror the scene across the arena's midline and mirror both robots' actions: each robot's
observation in the mirrored world must be the mirror of its observation in the original world, at
reset and at every step, including contact with posts and walls.
"""

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import (
    ACTION_SIGN,
    OBS_SIGN,
    mirror_action,
    mirror_obs,
    mirror_scene,
)
from who_leads.envs.tidycarry.obs import OBS_DIM
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.partners import Scripted
from who_leads.envs.tidycarry.scene import scene_from_seed

# no sensor noise (drawn in the world frame, it does not mirror); every obstacle listed
QUIET = Params(wrist_noise_force=0.0, wrist_noise_moment=0.0, obstacle_range=None)


def test_mirror_is_an_involution():
    x = np.random.default_rng(0).normal(size=(2, OBS_DIM + 1)).astype(np.float32)
    np.testing.assert_array_equal(mirror_obs(mirror_obs(x)), x)
    np.testing.assert_array_equal(mirror_obs(x)[:, OBS_DIM:], x[:, OBS_DIM:])  # time left kept
    a = np.array([[0.3, -0.2, 0.5]], np.float32)
    np.testing.assert_array_equal(mirror_action(mirror_action(a)), a)
    assert set(np.unique(OBS_SIGN)) == {-1.0, 1.0} and ACTION_SIGN.tolist() == [1, -1, -1]


def test_mirror_scene_round_trip():
    sc = scene_from_seed("T4", 7)
    back = mirror_scene(mirror_scene(sc))  # equal up to rounding of h - (h - y)
    for x, y in zip(back.obstacles + back.walls, sc.obstacles + sc.walls, strict=True):
        np.testing.assert_allclose(x.center, y.center, atol=1e-12)
        assert (x.type, x.radius, x.half, x.yaw) == (y.type, y.radius, y.half, y.yaw)
    np.testing.assert_allclose(back.goal, sc.goal, atol=1e-12)
    np.testing.assert_allclose(back.start_center, sc.start_center, atol=1e-12)
    assert back.start_yaw == sc.start_yaw


def _pair(styles, env, seed, sides=None):
    rng = np.random.default_rng(seed)
    robots = [Scripted(s) for s in styles]
    for i, r in enumerate(robots):
        r.reset(env, i, rng)
        if sides is not None:
            r.side = sides[i]
    return robots


CASES = [("T1", 3, "eval", ("firm", "easy")), ("T1", 8, "eval", ("easy", "firm")),
         ("T1", 21, "eval", ("firm", "firm")), ("T4", 7, "train", ("firm", "easy")),
         ("T8", 11, "train", ("changer", "easy")), ("T1", 5, "eval", ("wrong", "firm")),
         ("T1", 5, "eval", ("offby", "firm"))]


@pytest.mark.parametrize("task, seed, layout, styles", CASES)
def test_mirrored_world_gives_mirrored_observations(task, seed, layout, styles):
    """Scripted partners carry the bar through the original world (round posts, into walls and
    posts, pulling against each other); the mirrored world gets the mirrored actions. Every
    observation must be the mirror image, at reset and at every decision, to the end of the trip."""
    sc = scene_from_seed(task, seed, QUIET, layout)
    a, b = TidyCarryEnv(task, QUIET), TidyCarryEnv(task, QUIET)
    oa, _ = a.reset(scene=sc)
    ob, _ = b.reset(scene=mirror_scene(sc))
    np.testing.assert_allclose(ob, mirror_obs(oa), atol=1e-6)
    robots = _pair(styles, a, seed)
    for t in range(2000):
        act = np.stack([r.act(a) for r in robots])
        oa, _, term_a, trunc_a, ia = a.step(act)
        ob, _, term_b, trunc_b, ib = b.step(mirror_action(act))
        np.testing.assert_allclose(ob, mirror_obs(oa), atol=1e-5, err_msg=f"decision {t}")
        assert (term_a, trunc_a, ia["events"]) == (term_b, trunc_b, ib["events"])
        if term_a or trunc_a:
            break
    assert t > 50, f"trip ended after {t} decisions ({ia['outcome']}): too short to test much"


@pytest.mark.parametrize("task, seed, layout, styles", CASES[:4])
def test_scripted_partners_are_mirror_symmetric(task, seed, layout, styles):
    """The same partners (same draws, sides flipped) in the mirrored world act as the mirror image:
    so a mirrored partner pool and the scripted partners do not carry a left-right habit."""
    sc = scene_from_seed(task, seed, QUIET, layout)
    a, b = TidyCarryEnv(task, QUIET), TidyCarryEnv(task, QUIET)
    a.reset(scene=sc)
    b.reset(scene=mirror_scene(sc))
    ra = _pair(styles, a, seed)
    rb = _pair(styles, b, seed, sides=[-r.side for r in ra])
    for _ in range(300):
        act_a = np.stack([r.act(a) for r in ra])
        act_b = np.stack([r.act(b) for r in rb])
        np.testing.assert_allclose(act_b, mirror_action(act_a), atol=1e-4)
        *_, term, trunc, _ = a.step(act_a)
        b.step(act_b)
        if term or trunc:
            break
