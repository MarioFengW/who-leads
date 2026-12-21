"""--pool-goal-shift / --pool-post-shift (pool_edit.py, who-leads PROPOSAL B1): a pool partner sees
an edited world on half its trips; the learner, the reward and every other draw are untouched."""

import dataclasses
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import mirror_obs
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, Shape

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts" / "tidycarry"))
import pf_pool_edit as pf  # noqa: E402
import pool_edit as pe  # noqa: E402
import test_tidycarry_speed as sp  # noqa: E402
import train_ppo as tp  # noqa: E402
from test_tidycarry_speed import _actions, _parse, _partner  # noqa: E402

short_trips = sp.short_trips  # the fixture: trips of at most 2 s
P = Params()


def _scene(goal=(10.0, 5.0), post=(5.2, 5.3), radius=0.3, yaw=0.0):
    obs = () if post is None else (Shape("cylinder", post, radius=radius),)
    return Scene("T1", 3, (14.0, 10.0), (), obs, (3.0, 5.0), yaw, goal, 45.0)


def _obs(scene):
    env = TidyCarryEnv("T1", P)
    obs, _ = env.reset(scene=scene)
    return env, obs


def test_world_x_shift_is_local_minus_y_at_90_degrees():
    row = np.zeros(93, np.float32)
    row[0:2] = (0.0, 1.0)  # yaw 90 deg
    pe.shift_goal(row, np.array((0.2, 0.0)))
    assert row[26] == pytest.approx(0.0, abs=1e-7) and row[27] == pytest.approx(-0.2 / 5)
    row2 = np.zeros(93, np.float32)
    row2[0:2] = (0.0, 1.0)
    pe.shift_goal(row2, np.array((0.0, 0.3)))  # world +y = local +x
    assert row2[26] == pytest.approx(0.3 / 5) and row2[27] == pytest.approx(0.0, abs=1e-7)


@pytest.mark.parametrize("yaw", [0.0, 1.0, -2.2])
@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("mirrored", [False, True])
def test_goal_edit_is_the_row_of_a_moved_goal(yaw, seat, mirrored):
    """Editing seat's row equals the row the env builds with the goal really moved, in both seats
    and both mirror states (edit first, then mirror); the other row and the rest are untouched."""
    shift = np.array((0.17, -0.21))
    sc = _scene(yaw=yaw)
    _, obs = _obs(sc)
    _, want = _obs(dataclasses.replace(sc, goal=tuple(np.asarray(sc.goal) + shift)))
    ed = pe.PoolEdit(Namespace(seed=0, pool_goal_shift="0.1,0.3", pool_post_shift=""), 0)
    ed.goal_shift = shift
    ed._goal_xy = np.asarray(sc.goal, float)
    got = ed.edit(obs, seat)
    assert got is not obs and np.array_equal(got[1 - seat], obs[1 - seat])
    view = (lambda x: mirror_obs(x)) if mirrored else (lambda x: x)
    np.testing.assert_allclose(view(got)[seat], view(want)[seat], atol=1e-6)
    assert np.array_equal(np.delete(got[seat], [26, 27]), np.delete(obs[seat], [26, 27]))


@pytest.mark.parametrize("seat", [0, 1])
@pytest.mark.parametrize("off", [0.3, -0.3])
def test_post_edit_is_the_row_of_a_moved_and_grown_post(seat, off):
    sc = _scene(post=(5.2, 5.0 + off))
    ed = pe.PoolEdit(Namespace(seed=1, pool_goal_shift="", pool_post_shift="0.2,0.4"), 0)
    ed.draw(sc, force=True)
    # the post sits off the line to one side: the shift goes to the other (wider) side
    assert ed.post_shift[1] * off < 0 and ed.post_shift[0] == pytest.approx(0.0, abs=1e-12)
    d = float(np.hypot(*ed.post_shift))
    assert 0.2 <= d <= 0.4 and ed.post_grow == d
    _, obs = _obs(sc)
    moved = _scene(post=tuple(np.array((5.2, 5.0 + off)) + ed.post_shift), radius=0.3 + d)
    _, want = _obs(moved)
    got = ed.edit(obs, seat)
    assert ed.seen and ed.record() == {"post_shift": [round(float(x), 4) for x in ed.post_shift],
                                       "post_seen": True}
    np.testing.assert_allclose(got[seat], want[seat], atol=1e-6)
    assert np.array_equal(got[1 - seat], obs[1 - seat])
    # the far edge stays: the phantom contains the real post
    far = np.array((5.2, 5.0 + off)) - ed.post_shift / d * 0.3
    assert np.hypot(*(far - (np.array((5.2, 5.0 + off)) + ed.post_shift))) == pytest.approx(
        0.3 + d)


def test_post_edit_skips_unblocked_and_unseen():
    clear = _scene(post=(6.5, 8.5))  # far off the path
    ed = pe.PoolEdit(Namespace(seed=1, pool_goal_shift="", pool_post_shift="0.2,0.4"), 0)
    ed.draw(clear, force=True)
    assert ed.post_shift is None and not ed.edited
    _, obs = _obs(clear)
    assert ed.edit(obs, 0) is obs
    # blocked, but the partner does not sense the post (range 0 = blind): row unchanged
    sc = _scene()
    ed.draw(sc, force=True)
    env = TidyCarryEnv("T1", dataclasses.replace(P, obstacle_range=0.0))
    obs, _ = env.reset(scene=sc)
    got = ed.edit(obs, 1)
    assert np.array_equal(got, obs) and not ed.seen


def test_half_the_trips_and_the_ranges():
    ed = pe.PoolEdit(Namespace(seed=3, pool_goal_shift="0.1,0.3", pool_post_shift=""), 2)
    sc = _scene()
    r, ang, n = [], [], 2000
    for _ in range(n):
        ed.draw(sc)
        if ed.goal_shift is not None:
            r.append(float(np.hypot(*ed.goal_shift)))
            ang.append(math.atan2(ed.goal_shift[1], ed.goal_shift[0]))
    assert 0.45 < len(r) / n < 0.55
    assert min(r) >= 0.1 and max(r) <= 0.3 and abs(np.mean(r) - 0.2) < 0.01
    assert abs(np.mean(np.cos(ang))) < 0.08 and abs(np.mean(np.sin(ang))) < 0.08


@pytest.mark.parametrize("bad", ["0.3", "a,b", "0.3,0.1", "-0.1,0.2", "0,0", "0.1,inf"])
def test_bad_ranges_refused(bad):
    with pytest.raises(SystemExit, match="pool-goal-shift"):
        pe.parse_range(bad, "--pool-goal-shift")
    assert pe.parse_range("", "--x") is None and pe.parse_range("0,0.3", "--x") == (0.0, 0.3)


def test_flags_need_pool_lanes():
    for flag in ("--pool-goal-shift", "--pool-post-shift"):
        with pytest.raises(SystemExit, match="needs pool lanes"):
            tp.check_partner_args(_parse(["--lanes", "2", flag, "0.1,0.3"]))
        with pytest.raises(SystemExit, match="needs pool lanes"):  # lanes but no --pool
            tp.check_partner_args(_parse(["--lanes", "2", "--pool-lanes", "1", flag, "0.1,0.3"]))
        with pytest.raises(SystemExit, match=flag[2:]):
            tp.check_partner_args(_parse(["--lanes", "2", flag, "0.3,0.1"]))
    a = _parse([])
    assert a.pool_goal_shift == "" and a.pool_post_shift == ""


# --- the lane ------------------------------------------------------------------------------------


def _run(a, partners, steps, spy=None):
    lane = tp.Lane(a, 0, tp.lane_partners(a, 0, partners))
    if spy is not None:
        for _, actor, _ in lane.partners:
            real = actor.act

            def act(row, real=real):
                spy.append((row.copy(), lane.pobs[1 - lane.seat].copy(), lane.mirrored,
                            None if lane.edit is None else lane.edit.goal_shift))
                return real(row)

            actor.act = act
    out, trips = [lane.reset()], []
    trips.append((lane.kind, lane.env.scene.seed, lane.seat, lane.partner[0], lane.mirrored))
    for x in _actions(1, steps, seed=4):
        res = lane.step(x)
        out.append(res)
        if res[4] is not None:
            trips.append((lane.kind, lane.env.scene.seed, lane.seat, lane.partner[0],
                          lane.mirrored))
    return out, trips


@pytest.fixture
def pool(tmp_path):
    pytest.importorskip("stable_baselines3")
    return [_partner(tmp_path / f"p{k}", (0, 0), k) for k in (1, 2)]


def _args(pool, extra=()):
    return _parse(["--scenes", "T1", "--lanes", "1", "--pool", f"a={pool[0]},b={pool[1]}",
                   "--pool-lanes", "1", "--pool-mirror", "0.5", "--seed", "5", *extra])


def test_off_is_the_old_lane(pool, short_trips):
    plain = _args(pool)
    del plain.pool_goal_shift, plain.pool_post_shift  # a namespace from before the options
    ref, tr = _run(plain, tp.load_pool(plain), 400)
    off, tr0 = _run(_args(pool), tp.load_pool(plain), 400)
    assert tr == tr0 and len(tr) >= 4
    assert np.array_equal(ref[0], off[0])
    for x, y in zip(ref[1:], off[1:], strict=True):
        for k in (0, 5, 6):
            assert (x[k] is None and y[k] is None) or np.array_equal(x[k], y[k])
        assert x[1:5] == y[1:5]


@pytest.mark.parametrize("flag", ["--pool-goal-shift", "--pool-post-shift"])
def test_on_edits_only_the_partner_and_keeps_the_draws(pool, short_trips, flag):
    off_args, on_args = _args(pool), _args(pool, (flag, "0.2,0.4"))
    _, tr_off = _run(off_args, tp.load_pool(off_args), 600)
    spy = []
    on, tr_on = _run(on_args, tp.load_pool(on_args), 600, spy)
    # the same trips (scene, seat, partner, mirror) in the same order, as far as both got
    m = min(len(tr_off), len(tr_on))
    assert m >= 4 and tr_off[:m] == tr_on[:m]
    key = "goal_shift" if flag == "--pool-goal-shift" else "post_shift"
    recs = [r[4] for r in on[1:] if r[4] is not None]
    assert all(key in r for r in recs)
    edited = [r for r in recs if r[key] is not None]
    if flag == "--pool-goal-shift":
        assert 0 < len(edited) < len(recs)
        changed = 0
        for row, prow, mirrored, shift in spy:
            want = prow.copy()
            if shift is not None:
                pe.shift_goal(want, shift)
            want = mirror_obs(want[None])[0] if mirrored else want
            assert np.allclose(row[0, :93], want[:93], atol=1e-6)
            changed += shift is not None
        assert changed > 0
    else:
        assert all("post_seen" in r for r in recs)
        assert len(edited) > 0


def test_preflight_helpers():
    assert [pf.balance(i, 4) for i in (0, 1, 4, 8, 15)] == [
        (0, False, 0), (1, False, 0), (0, True, 0), (0, False, 1), (3, True, 1)]
    seeds = pf.scene_seeds(5, 0)
    assert seeds == pf.scene_seeds(5, 0) and len(set(seeds)) == 5
    rows = []
    for i in range(4):
        base = {"i": i, "outcome": "success" if i < 2 else "timeout", "entered_goal": i < 3,
                "phase": None if i < 2 else "settle" if i == 2 else "pass", "blocked": i % 2 == 0,
                "post_side": "left"}
        rows.append({**base, "cond": "clean"})
        rows.append({**base, "cond": "goal", "outcome": "success" if i < 1 else "timeout",
                     "phase": None if i < 1 else "settle"})
        if base["blocked"]:
            rows.append({**base, "cond": "post", "post_side": "right" if i == 0 else "not_reached"})
    v = pf.verdicts(rows)
    g = v["goal_shift"]["bars"]
    assert g["settle_rise"]["value"] == pytest.approx(0.5) and g["entry_drop"]["value"] == 0.0
    assert g["keep_success"]["value"] == 0.5 and v["goal_shift"]["verdict"] == "fail"
    p = v["post_shift"]["bars"]["flip"]
    assert p["flips"] == 1 and p["edited_blocked"] == 2 and p["unresolved_either"] == 1
    assert p["value"] == 0.5 and p["pass"]
