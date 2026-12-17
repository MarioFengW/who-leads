"""Private waypoint (cocarry.waypoint): draw shares and sides, spot geometry and reachability, input slot values
and the mirror, the per-end bonus tracker, and the pinned normaliser."""

import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "carry3d"))

from cocarry import onepost as op  # noqa: E402
from cocarry import postfloor as pf  # noqa: E402
from cocarry import sidetold as st  # noqa: E402
from cocarry import waypoint as wp  # noqa: E402
from cocarry.doorway import _MIRROR_INDEX, _MIRROR_SIGN, mirror_doorway_observation  # noqa: E402
from cocarry.env import FRAME_SIZE, POSITION_SCALE  # noqa: E402
from stable_baselines3.common.running_mean_std import RunningMeanStd  # noqa: E402

ARENAS = {"onepost": (op, op.ONEPOST_ARENA), "postfloor": (pf, pf.POSTFLOOR_ARENA)}
SC = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.1), 0.3, "BLOCKED")  # travel +x: left = +y


def mirror_scene(sc):
    m = lambda p: (p[0], -p[1])  # noqa: E731
    return op.Scene(m(sc.start), m(sc.goal), m(sc.post), sc.radius, sc.label)


def lateral_along(sc, spot):
    """Spot relative to the post centre: (along u, sideways + = left) in the scene's start->goal frame."""
    along, lat = op.line_frame(sc, np.asarray([spot, sc.post], float))
    return along[0] - along[1], lat[0] - lat[1]


def wall_gap(spot, bounds):
    (x0, x1), (y0, y1) = bounds
    return min(spot[0] - x0, x1 - spot[0], spot[1] - y0, y1 - spot[1])


# --- constants shared with the rest of the code ----------------------------------------------------------------

def test_slot_failures_and_mirror_table():
    import sb3_pair
    from cocarry import doorway_train

    assert wp.WAYPOINT_SLOT == slice(102, 111) and wp.SIDEWAYS_INDEX == 105
    assert set(wp.FAILURES) == set(doorway_train._FAILURES) == set(sb3_pair.FAILURES)
    # slot 6 maps to itself; within it only index 105 (sideways) and 110 (unused, 0) flip sign
    np.testing.assert_array_equal(_MIRROR_INDEX[102:111], np.arange(102, 111))
    assert [i for i in range(102, 111) if _MIRROR_SIGN[i] == -1] == [105, 110]
    # no clash with the side-told slot or the goal-frame / lookahead slots
    assert st.SIDE_INDEX < 102 and op.LOOKAHEAD_SLOT.stop <= 102 and FRAME_SIZE >= 111


# --- draw: cases, sides, determinism ---------------------------------------------------------------------------

def test_default_shares_over_many_draws():
    rng = np.random.default_rng(0)
    n = 40_000
    cases = [wp.draw(rng, SC, op.ONEPOST_ARENA).case for _ in range(n)]
    for c in wp.BASE_CASES:
        assert abs(cases.count(c) / n - 0.25) < 0.01, (c, cases.count(c) / n)
    assert "same" not in cases  # default share 0


def test_custom_shares_and_bad_shares():
    rng = np.random.default_rng(1)
    cases = [wp.draw(rng, SC, op.ONEPOST_ARENA, shares=(0.5, 0.0, 0.5, 0.0)).case for _ in range(4000)]
    assert set(cases) == {"end0", "both"} and abs(cases.count("both") / 4000 - 0.5) < 0.03
    cases = {wp.draw(rng, SC, op.ONEPOST_ARENA, shares={"none": 1.0}).case for _ in range(200)}
    assert cases == {"none"}
    for bad in ((0.5, 0.5, 0.5, 0.0), (1.0, 0.0, 0.0), (-0.1, 0.6, 0.25, 0.25), {"left": 1.0}):
        with pytest.raises(ValueError):
            wp.draw(rng, SC, op.ONEPOST_ARENA, shares=bad)


def test_holders_sides_and_opposite_sides_in_both():
    rng = np.random.default_rng(2)
    left = {"end0": 0, "end1": 0}
    n = {"end0": 0, "end1": 0}
    for _ in range(8000):
        sc = pf.sample_scene(rng)
        d = wp.draw(rng, sc, pf.POSTFLOOR_ARENA)
        assert tuple(s is not None for s in d.spots) == d.holders
        for i in range(2):
            if d.spots[i] is None:
                assert d.sides[i] == 0 and d.status[i] == ""
                continue
            _, lat = lateral_along(sc, d.spots[i])
            assert np.sign(lat) == d.sides[i]  # the recorded side is the geometric side of travel
        if d.case == "both":
            assert d.sides[0] == -d.sides[1]
        elif d.case in left:
            n[d.case] += 1
            left[d.case] += d.sides[d.holders.index(True)] == 1
    for c in left:  # a single holder's side is 50/50
        assert abs(left[c] / n[c] - 0.5) < 0.04, (c, left[c] / n[c])


@pytest.mark.parametrize("case", wp.CASES)
def test_exactly_one_rng_call_of_fixed_size_per_draw(case):
    shares = {case: 1.0}
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    for _ in range(20):
        sc = op.sample_scene(np.random.default_rng(int(a.integers(1 << 30))))
        b.integers(1 << 30)
        wp.draw(a, sc, op.ONEPOST_ARENA, shares=shares)
        b.random(wp.DRAW_SIZE)
        assert a.bit_generator.state == b.bit_generator.state


def test_same_seed_same_draw():
    sc = pf.sample_scene(np.random.default_rng(9))
    d1 = [wp.draw(np.random.default_rng(k), sc, pf.POSTFLOOR_ARENA) for k in range(50)]
    d2 = [wp.draw(np.random.default_rng(k), sc, pf.POSTFLOOR_ARENA) for k in range(50)]
    assert d1 == d2


# --- spot geometry and reachability ----------------------------------------------------------------------------

def test_spot_offsets_from_the_post():
    rng = np.random.default_rng(3)
    for _ in range(3000):
        sc = op.sample_scene(rng)
        d = wp.draw(rng, sc, op.ONEPOST_ARENA, shares={"both": 1.0})
        for i in range(2):
            along, lat = lateral_along(sc, d.spots[i])
            assert -wp.ALONG_JITTER - 1e-9 <= along <= wp.ALONG_JITTER + 1e-9
            lo, hi = sc.radius + wp.LATERAL_EXTRA[0], sc.radius + wp.LATERAL_EXTRA[1]
            assert lo - 1e-9 <= abs(lat) <= hi + 1e-9


def test_place_spot_hand_case():
    spot, status = wp.place_spot(SC, 1, 0.3 + 0.7, 0.2, op.ONEPOST_ARENA)
    assert status == "ok"
    np.testing.assert_allclose(spot, (2.2, 1.1))
    spot, _ = wp.place_spot(SC, -1, 1.0, -0.2, op.ONEPOST_ARENA)
    np.testing.assert_allclose(spot, (1.8, -0.9))
    with pytest.raises(ValueError):
        wp.place_spot(SC, 0, 1.0, 0.0, op.ONEPOST_ARENA)


@pytest.mark.parametrize("task", ["onepost", "postfloor"])
def test_reachable_on_real_scenes_never_clipped(task):
    mod, bounds = ARENAS[task]
    rng = np.random.default_rng(4)
    statuses = []
    for _ in range(3000):
        sc = mod.sample_scene(rng)
        for side in (1, -1):  # both sides of every scene, drawn lateral and along
            lateral = sc.radius + rng.uniform(*wp.LATERAL_EXTRA)
            along = rng.uniform(-wp.ALONG_JITTER, wp.ALONG_JITTER)
            spot, status = wp.place_spot(sc, side, lateral, along, bounds)
            statuses.append(status)
            assert wall_gap(spot, bounds) >= wp.WALL_MARGIN - 1e-9
            got_along, got_lat = lateral_along(sc, spot)
            assert np.sign(got_lat) == side and abs(got_along - along) < 1e-9  # side and along always kept
            if status == "ok":
                assert abs(abs(got_lat) - lateral) < 1e-9
            else:
                assert status == "shrunk" and sc.radius + wp.LATERAL_EXTRA[0] - 1e-9 <= abs(got_lat) < lateral
                assert abs(wall_gap(spot, bounds) - wp.WALL_MARGIN) < 1e-9  # shrunk exactly to the margin
    share = statuses.count("shrunk") / len(statuses)
    assert 0 < share < 0.02, share  # measured ~0.6% (module docstring)


def test_shrink_and_clip_on_hand_made_walls():
    bounds = ((-3.0, 7.0), (-5.0, 5.0))
    # post 1.6 m from the top wall (y = 5): left spot at lateral 1.3 would be 0.3 m from the wall
    sc = op.Scene((0.0, 3.4), (4.0, 3.4), (2.0, 3.4), 0.4, "BLOCKED")
    spot, status = wp.place_spot(sc, 1, 1.3, 0.1, bounds)
    assert status == "shrunk"
    np.testing.assert_allclose(spot, (2.1, 5.0 - wp.WALL_MARGIN))
    spot, status = wp.place_spot(sc, -1, 1.3, 0.1, bounds)  # the open side is untouched
    assert status == "ok"
    np.testing.assert_allclose(spot, (2.1, 2.1))
    # a post hugging the wall (not a sampler scene): even lateral r + 0.5 does not fit -> clipped into the box,
    # here inside the post itself: "clipped" means unusable (module docstring)
    sc = op.Scene((0.0, 4.5), (4.0, 4.5), (2.0, 4.5), 0.4, "BLOCKED")
    spot, status = wp.place_spot(sc, 1, 1.2, 0.0, bounds)
    assert status == "clipped"
    np.testing.assert_allclose(spot, (2.0, 5.0 - wp.WALL_MARGIN))


def test_place_spot_is_mirror_equivariant_including_shrink():
    bounds = pf.POSTFLOOR_ARENA  # centred on y = 0, like One-Post
    rng = np.random.default_rng(6)
    for _ in range(2000):
        sc = pf.sample_scene(rng)
        side = int(rng.choice([-1, 1]))
        lat, along = sc.radius + rng.uniform(*wp.LATERAL_EXTRA), rng.uniform(-0.3, 0.3)
        spot, status = wp.place_spot(sc, side, lat, along, bounds)
        # the mirror swaps left and right of travel
        spot_m, status_m = wp.place_spot(mirror_scene(sc), -side, lat, along, bounds)
        assert status == status_m
        np.testing.assert_allclose(spot_m, spot * (1, -1), atol=1e-12)


# --- input slot ------------------------------------------------------------------------------------------------

def test_slot_values_hand_computed():
    s = wp.slot_values((0.0, 0.0), (4.0, 0.0), (2.0, 1.0))
    np.testing.assert_allclose(s, [1, 0, 2 / POSITION_SCALE, 1 / POSITION_SCALE, 0, 0, 0, 0, 0], atol=1e-7)
    s = wp.slot_values((0.0, 0.0), (4.0, 0.0), (-1.0, -0.5))  # behind and to the right
    np.testing.assert_allclose(s[2:4], [-1 / POSITION_SCALE, -0.5 / POSITION_SCALE], atol=1e-7)
    # travel north-east from (1, 1) to (3, 3); spot (1, 3) is ahead-left: both sqrt(2)
    s = wp.slot_values((1.0, 1.0), (3.0, 3.0), (1.0, 3.0))
    np.testing.assert_allclose(s[2:4], [np.sqrt(2) / POSITION_SCALE] * 2, atol=1e-6)
    # travel west: spot north of the Bar is to the RIGHT of travel
    s = wp.slot_values((5.0, 0.0), (1.0, 0.0), (5.0, 1.0))
    np.testing.assert_allclose(s[2:4], [0, -1 / POSITION_SCALE], atol=1e-7)
    # independent of the Bar's yaw by construction (world positions only); no spot -> zeros
    assert np.all(wp.slot_values((0, 0), (4, 0), None) == 0)
    # at the goal: x axis = world +x
    np.testing.assert_allclose(wp.slot_values((2.0, 2.0), (2.0, 2.0), (3.0, 1.0))[2:4], [0.2, -0.2], atol=1e-7)
    assert wp.slot_values((0, 0), (4, 0), (2, 1)).dtype == np.float32


def test_write_in_place_rows_are_ends():
    latest = np.random.default_rng(0).normal(size=(2, FRAME_SIZE)).astype(np.float32)
    before = latest.copy()
    wp.write(latest, (0.0, 0.0), (4.0, 0.0), (None, (2.0, -1.0)))
    assert np.all(latest[0, wp.WAYPOINT_SLOT] == 0)
    np.testing.assert_allclose(latest[1, wp.WAYPOINT_SLOT], wp.slot_values((0, 0), (4, 0), (2, -1)))
    outside = np.r_[0:102, 111:FRAME_SIZE]
    np.testing.assert_array_equal(latest[:, outside], before[:, outside])
    wp.write(latest, (0.0, 0.0), (4.0, 0.0), (None, None))  # overwrites stale values
    assert np.all(latest[:, wp.WAYPOINT_SLOT] == 0)


def test_slot_of_the_mirrored_world_is_the_mirrored_slot():
    rng = np.random.default_rng(7)
    for _ in range(500):
        bar, goal, spot = rng.uniform(-4, 4, (3, 2))
        frames = np.zeros((2, FRAME_SIZE), np.float32)
        wp.write(frames, bar, goal, (spot, None))
        m = np.array([1.0, -1.0])
        mirrored_world = np.zeros((2, FRAME_SIZE), np.float32)
        wp.write(mirrored_world, bar * m, goal * m, (spot * m, None))
        np.testing.assert_allclose(mirrored_world, mirror_doorway_observation(frames), atol=1e-6)
        assert mirrored_world[0, 105] == pytest.approx(-frames[0, 105], abs=1e-6)
        assert mirrored_world[0, 104] == pytest.approx(frames[0, 104], abs=1e-6)


# --- bonus tracker ---------------------------------------------------------------------------------------------

def test_bonus_paid_once_within_radius_per_end():
    t = wp.BonusTracker(bonus=(5.0, 2.0), pay_on="hit")
    t.reset(((2.0, 1.0), (2.0, -1.0)))
    np.testing.assert_array_equal(t.step((0.0, 0.0)), [0, 0])
    np.testing.assert_array_equal(t.step((2.0, 1.41)), [0, 0])  # 0.41 m: outside
    np.testing.assert_array_equal(t.step((2.0, 1.4)), [5, 0])  # exactly 0.4 m counts
    np.testing.assert_array_equal(t.step((2.0, 1.0)), [0, 0])  # once per episode
    np.testing.assert_array_equal(t.step((2.3, -1.2)), [0, 2])  # end 1 independently
    np.testing.assert_array_equal(t.step((2.0, -1.0)), [0, 0])
    assert t.hit.tolist() == [True, True] and t.hit_decision.tolist() == [3, 5]
    np.testing.assert_allclose(t.closest, [0.0, 0.0])
    assert t.decisions == 6


def test_no_bonus_on_a_failure_decision_and_nothing_after_an_end():
    for outcome in wp.FAILURES:
        t = wp.BonusTracker(bonus=5.0, pay_on="hit")
        t.reset(((2.0, 1.0), None))
        np.testing.assert_array_equal(t.step((2.0, 1.0), outcome), [0, 0])
        assert not t.hit.any() and np.isinf(t.closest).all()
        np.testing.assert_array_equal(t.step((2.0, 1.0)), [0, 0])  # closed until reset
    for outcome in ("success", "timeout"):  # clean ends pay
        t = wp.BonusTracker(bonus=5.0, pay_on="hit")
        t.reset(((2.0, 1.0), None))
        np.testing.assert_array_equal(t.step((2.0, 1.1), outcome), [5, 0])
        np.testing.assert_array_equal(t.step((2.0, 1.0)), [0, 0])


def test_tracker_without_spots_reset_and_bonus_override():
    t = wp.BonusTracker(pay_on="hit")
    t.reset((None, None))
    for _ in range(3):
        np.testing.assert_array_equal(t.step((2.0, 1.0)), [0, 0])
    assert not t.hit.any()
    t.reset(((2.0, 1.0), None), bonus=(12.0, 1.0))
    assert not t.hit.any() and t.decisions == 0
    np.testing.assert_array_equal(t.step((2.0, 1.0)), [12, 0])
    t.reset(((2.0, 1.0), None))  # keeps the last bonus
    np.testing.assert_array_equal(t.step((2.0, 1.0)), [12, 0])
    t0 = wp.BonusTracker(bonus=0.0, pay_on="hit")  # eval partner: no bonus, hit still recorded
    t0.reset(((2.0, 1.0), None))
    np.testing.assert_array_equal(t0.step((2.0, 1.0)), [0, 0])
    assert t0.hit.tolist() == [True, False]


def test_tracker_on_drawn_spots_hits_only_the_passed_side():
    sc = op.Scene((0.0, 0.0), (6.0, 0.0), (3.0, 0.0), 0.5, "BLOCKED")
    d = wp.draw(np.random.default_rng(0), sc, op.ONEPOST_ARENA, shares={"both": 1.0})
    t = wp.BonusTracker(bonus=5.0, pay_on="hit")
    t.reset(d.spots)
    left = d.sides.index(1)
    xs = np.linspace(0, 6, 121)  # a path around the post on the left, 1.2 m out at the post
    paid = sum(t.step((x, 1.2 * np.exp(-((x - 3) ** 2)))) for x in xs)
    assert paid[left] == 5 and paid[1 - left] == 0


def test_default_pays_only_on_success():
    """User decision (Dec 17): the bonus of an end that hit its spot is paid on the success decision only."""
    assert wp.PAY_ON == "success" and wp.BonusTracker().pay_on == "success"
    t = wp.BonusTracker(bonus=(5.0, 2.0))
    t.reset(((2.0, 1.0), (2.0, -1.0)))
    np.testing.assert_array_equal(t.step((2.0, 1.0)), [0, 0])  # hit end 0: recorded, not paid
    assert t.hit.tolist() == [True, False]
    np.testing.assert_array_equal(t.step((5.0, 0.0)), [0, 0])
    np.testing.assert_array_equal(t.step((5.0, 0.0), "success"), [5, 0])  # paid at success, only to the hitter
    np.testing.assert_array_equal(t.step((5.0, 0.0)), [0, 0])
    for outcome in ("timeout", *wp.FAILURES):  # a hit followed by any other end pays nothing
        t.reset(((2.0, 1.0), None))
        t.step((2.0, 1.0))
        np.testing.assert_array_equal(t.step((5.0, 0.0), outcome), [0, 0])
    t.reset(((2.0, 1.0), None))
    np.testing.assert_array_equal(t.step((2.0, 1.0), "success"), [5, 0])  # hit on the success decision itself
    with pytest.raises(ValueError):
        wp.BonusTracker(pay_on="later")


# --- pinned normaliser -----------------------------------------------------------------------------------------

def _batch(width, rng):
    b = rng.normal(size=(64, width)).astype(np.float32)
    idx = wp.waypoint_index(width)
    b[:, idx] = 0.0
    holder = np.arange(64) % 4 == 0  # lopsided: mostly no spot, spots always left and ahead
    for f in range(width // FRAME_SIZE):
        b[holder, f * FRAME_SIZE + 102] = 1.0
        b[holder, f * FRAME_SIZE + 104] = 0.4
        b[holder, f * FRAME_SIZE + 105] = 0.2
    return b


def test_waypoint_index_skips_time_column():
    np.testing.assert_array_equal(wp.waypoint_index(481), np.r_[102:111, 222:231, 342:351, 462:471])
    assert wp.waypoint_index(480).size == 36


@pytest.mark.parametrize("mirror", [None, "symmetric", "mirror_aug"])
def test_pinned_normalizer_keeps_pins_and_saves_plain(mirror):
    import sb3_mirror_aug
    import sb3_symmetric as sym

    width = 481 if mirror == "mirror_aug" else 480
    venv = SimpleNamespace(obs_rms=RunningMeanStd(shape=(width,)))
    if mirror == "symmetric":
        sym.mirror_normalizer(venv)
    elif mirror == "mirror_aug":
        venv.obs_rms = sym.MirrorRunningMeanStd(venv.obs_rms, *sb3_mirror_aug.obs_mirror(width))
    wp.pin_normalizer(venv)  # after the mirror wrapper (module docstring)
    rms, idx = venv.obs_rms, wp.waypoint_index(width)
    rng = np.random.default_rng(0)
    for _ in range(5):
        rms.update(_batch(width, rng))
        assert np.all(rms.mean[idx] == 0) and np.all(rms.var[idx] == 1)
    assert np.abs(rms.mean[:100]).max() > 0  # the other entries still learn
    if mirror:  # still mirror-consistent: mean[i] = sign[i] mean[index[i]], var[i] = var[index[i]]
        index, sign = rms.inner.index, rms.inner.sign
        np.testing.assert_allclose(rms.mean, sign * rms.mean[index], atol=1e-6)
        np.testing.assert_allclose(rms.var, rms.var[index], atol=1e-6)
    # VecNormalize's formula: (x - mean) / sqrt(var + eps) -> no spot reads exactly 0, a spot its raw value
    x = np.zeros(width, np.float32)
    norm = lambda v: (v - rms.mean) / np.sqrt(rms.var + 1e-8)  # noqa: E731
    assert np.all(norm(x)[idx] == 0)
    x[idx[:9]] = [1, 0, 0.4, -0.2, 0, 0, 0, 0, 0]
    np.testing.assert_allclose(norm(x)[idx[:9]], [1, 0, 0.4, -0.2, 0, 0, 0, 0, 0], rtol=1e-7)
    loaded = pickle.loads(pickle.dumps(rms))
    assert type(loaded) is RunningMeanStd
    np.testing.assert_array_equal(loaded.mean, rms.mean)


def test_pin_union_with_side_slot_and_wrong_order_trap():
    import sb3_symmetric as sym

    venv = SimpleNamespace(obs_rms=RunningMeanStd(shape=(480,)))
    st.pin_normalizer(venv)
    wp.pin_normalizer(venv)
    assert isinstance(venv.obs_rms, st.PinnedSlotRMS) and not isinstance(venv.obs_rms.inner, st.PinnedSlotRMS)
    venv.obs_rms.update(np.random.default_rng(1).normal(3.0, 2.0, (64, 480)))
    both = np.r_[st.side_index(480), wp.waypoint_index(480)]
    assert np.all(venv.obs_rms.mean[both] == 0) and np.all(venv.obs_rms.var[both] == 1)
    # trap documented in the module: pinning BEFORE mirror_normalizer drops the pin
    venv = SimpleNamespace(obs_rms=RunningMeanStd(shape=(480,)))
    wp.pin_normalizer(venv)
    sym.mirror_normalizer(venv)
    venv.obs_rms.update(_batch(480, np.random.default_rng(2)))
    assert np.any(venv.obs_rms.mean[wp.waypoint_index(480)] != 0)


# --- "same" case (both ends hold the matched spot) and the pinned pre-"same" draws ------------------------------

def _draw_fingerprint(shares, sampler, arena, n=3000):
    """sha256 over n trips' full draws (case, spots, sides, status, probe, holders) and the rng state after each."""
    import hashlib

    h = hashlib.sha256()
    for s in range(n):
        sc = sampler(np.random.default_rng(s))
        rng = np.random.default_rng(np.random.SeedSequence([s, 23, 1]))
        d = wp.draw(rng, sc, arena, shares)
        h.update(repr((d.case, d.spots, d.sides, d.status, d.probe, d.holders)).encode())
        h.update(repr(rng.bit_generator.state).encode())
    return h.hexdigest()


# recorded from the 4-case code (commit 7e15055, before "same" existed); 4-number shares keep their exact meaning
PRE_SAME = {
    ("default", "pf"): "9bfc6a436bf1b55fd8652424010c4c019bd49cefa17b03edfedc946739e5d7fe",
    ("default", "op"): "e0030d6ac4ef74d72010a2776572ca15d4a6758075ff384ec65411c6c3c7a90c",
    ((0.3, 0.3, 0.3, 0.1), "pf"): "9ed92e7fe59925c233496a31a3fff5880c3843f0160069c633e23b540418f678",
    ((0.3, 0.3, 0.3, 0.1), "op"): "6616d92c5acdde5cf610c0b389892557a9c724889785c80e1d904d925829d824",
    ((0.5, 0.0, 0.5, 0.0), "pf"): "8c21acbe4e28c8f20b4b705fba8c5a9b4fc31d8190cbb240fc178b69df8d44be",
    ((0.5, 0.0, 0.5, 0.0), "op"): "6e7f1ebc2f7c7954b0e5f2d05fd8c410a6b099cae465324526b7c870ab5bf45c",
    ((0.0, 0.0, 0.0, 1.0), "pf"): "8683eb158b2131604eaf705efedbe322f6faf756ca07e2963703d19a5811d3ea",
    ((0.0, 0.0, 0.0, 1.0), "op"): "8cf3673c26140bbb08fcaa3d31b39e11b47a938b338e219ef5bc3af38a4a479d",
}


@pytest.mark.parametrize("key", list(PRE_SAME))
def test_draws_without_same_are_bit_identical_to_the_four_case_code(key):
    shares, task = key
    sampler, arena = {"pf": (pf.sample_scene, pf.POSTFLOOR_ARENA), "op": (op.sample_scene, op.ONEPOST_ARENA)}[task]
    forms = [wp.DEFAULT_SHARES] if shares == "default" else [shares, (*shares, 0.0)]  # 4 numbers == 5 with same 0
    for f in forms:
        assert _draw_fingerprint(f, sampler, arena) == PRE_SAME[key]


def test_same_case_gives_both_ends_the_matched_spot():
    rng = np.random.default_rng(11)
    for _ in range(500):
        sc = pf.sample_scene(rng)
        state = rng.bit_generator.state
        d = wp.draw(rng, sc, pf.POSTFLOOR_ARENA, shares={"same": 1.0})
        rng2 = np.random.default_rng()
        rng2.bit_generator.state = state
        single = wp.draw(rng2, sc, pf.POSTFLOOR_ARENA, shares={"end0": 1.0})  # same rng state, single holder
        assert d.case == "same" and d.holders == (True, True)
        assert d.spots == (d.probe, d.probe) and d.probe == single.spots[0] == single.probe
        assert d.sides == (single.sides[0], single.sides[0]) and d.status == (single.status[0],) * 2


def test_same_share_mix_and_bonus_for_both_ends():
    rng = np.random.default_rng(12)
    cases = [wp.draw(rng, SC, op.ONEPOST_ARENA, shares={"same": 0.75, "none": 0.25}).case for _ in range(8000)]
    assert set(cases) == {"same", "none"} and abs(cases.count("same") / 8000 - 0.75) < 0.02
    d = wp.draw(np.random.default_rng(0), SC, op.ONEPOST_ARENA, shares={"same": 1.0})
    tr = wp.BonusTracker(5.0)
    tr.reset(d.spots, probe=d.probe)
    tr.step(d.probe)  # both ends hit together
    assert list(tr.hit) == [True, True] and tr.hit_decision[0] == tr.hit_decision[1]
    np.testing.assert_array_equal(tr.step(d.probe, "success"), [5.0, 5.0])


def test_parse_shares_forms():
    assert wp.parse_shares(["0.25", "0.25", "0.25", "0.25"]) == wp.DEFAULT_SHARES
    assert wp.parse_shares(["0", "0", "0", "0.25", "0.75"]) == (0.0, 0.0, 0.0, 0.25, 0.75)
    assert wp.parse_shares(["same=0.75", "none=0.25"]) == (0.0, 0.0, 0.0, 0.25, 0.75)
    assert wp.validate_shares((0.5, 0.0, 0.5, 0.0)) == (0.5, 0.0, 0.5, 0.0, 0.0)
    for bad in (["same=0.75", "0.25"], ["same=0.5", "same=0.5"], ["left=1"], ["1", "0", "0"],
                ["0.2"] * 6, ["same=0.7", "none=0.2"], ["x"]):
        with pytest.raises(ValueError):
            wp.parse_shares(bad)


# --- design options: pay on hit, guidance (potential-based), shared pay, done flag ------------------------------

SPOT = (2.0, 1.0)


def _tracker(**kw):
    tr = wp.BonusTracker(5.0, **kw)
    tr.reset((SPOT, None), probe=SPOT, origin=(0.0, 1.0))
    return tr


def test_pay_on_hit_pays_once_on_the_hit_decision_and_never_on_a_failure():
    tr = _tracker(pay_on="hit")
    assert tr.step((1.0, 1.0)).tolist() == [0.0, 0.0]
    assert tr.step((1.8, 1.0)).tolist() == [5.0, 0.0]  # the hit
    assert tr.step((2.0, 1.0)).tolist() == [0.0, 0.0] and tr.step((2.0, 1.0), "success").tolist() == [0.0, 0.0]
    tr = _tracker(pay_on="hit")
    assert tr.step((1.9, 1.0), "collision").tolist() == [0.0, 0.0] and not tr.hit[0]


def test_guidance_sign_and_stop_after_the_hit():
    tr = _tracker(guide=1.0, gamma=0.998)
    f = tr.step((0.5, 1.0))[0]
    assert f > 0  # toward the spot: F = gamma Phi' - Phi = -0.998 * 1.5 + 2.0
    np.testing.assert_allclose(f, -0.998 * 1.5 + 2.0)
    assert tr.step((0.3, 1.0))[0] < 0  # away
    tr.step((1.7, 1.0))  # the hit decision still pays its F
    assert tr.hit[0]
    for x in (5.0, 6.0, 0.0):  # after the hit: no guidance at all (no refund, whatever happens)
        assert tr.step((x, 4.0))[0] == 0.0
    assert tr.step((9.0, 4.0), "timeout")[0] == 0.0


def test_hovering_and_zig_zag_near_the_spot_earn_about_nothing():
    # gamma 1: exact telescoping, a zig-zag back to the start nets exactly Phi(s_T) - Phi(s_0) = 0
    rng = np.random.default_rng(0)
    tr = wp.BonusTracker(5.0, guide=1.0, gamma=1.0)
    start = (2.0, 1.55)
    tr.reset((SPOT, None), origin=start)
    path = [(2.0 + 0.1 * np.cos(a), 1.0 + 0.55 + 0.05 * np.sin(3 * a)) for a in np.linspace(0, 40 * np.pi, 400)]
    path[-1] = start
    total = sum(tr.step(p)[0] for p in path)
    assert not tr.hit[0] and abs(total) < 1e-9
    # gamma 0.998 (the recipe): the discounted sum telescopes to gamma^T Phi_T - Phi_0, and the plain sum of a long
    # hover 0.5-0.6 m from the spot stays small next to its gross per-decision payments
    tr = wp.BonusTracker(5.0, guide=1.0, gamma=0.998)
    tr.reset((SPOT, None), origin=start)
    fs, phis = [], []
    for k in range(400):
        p = (2.0 + 0.3 * np.sin(k), 1.0 + 0.5 + 0.1 * rng.random())
        fs.append(tr.step(p)[0])
        phis.append(-np.hypot(p[0] - SPOT[0], p[1] - SPOT[1]))
    disc = sum(0.998 ** t * f for t, f in enumerate(fs))
    np.testing.assert_allclose(disc, 0.998 ** 399 * 0.998 * phis[-1] - (-0.55), atol=1e-9)
    assert abs(sum(fs)) < 0.6 and sum(abs(f) for f in fs) > 20 * abs(sum(fs))


def test_a_crash_far_from_the_spot_earns_no_positive_guidance():
    for gamma in (1.0, 0.998):
        tr = wp.BonusTracker(5.0, guide=1.0, gamma=gamma)
        tr.reset((SPOT, None), origin=(0.0, 1.0))
        pays = [tr.step((-0.05 * k, 1.0))[0] for k in range(1, 30)]  # drive away from the spot
        pays.append(tr.step((-1.0, 1.0), "collision")[0])  # crash, far: no refund of -Phi
        assert max(pays) <= 0 and sum(pays) < 0
        tr.reset((SPOT, None), origin=(0.0, 1.0))  # a crash decision moving TOWARD the spot pays nothing positive
        assert tr.step((1.0, 1.0), "detach")[0] == 0.0
    tr = wp.BonusTracker(5.0, guide=1.0, gamma=0.998)  # timeout far away: the last decision pays its plain F only
    tr.reset((SPOT, None), origin=(0.0, 1.0))
    tr.step((-1.0, 1.0))
    np.testing.assert_allclose(tr.step((-1.0, 1.0), "timeout")[0], -0.998 * 3.0 + 3.0)


def test_shared_pays_both_ends_every_hit():
    tr = wp.BonusTracker(5.0, pay_on="hit", shared=True)
    tr.reset(((1.0, 0.0), (3.0, 0.0)))  # "both": two spots
    assert tr.step((1.0, 0.0)).tolist() == [5.0, 5.0]  # end 0's hit pays both
    assert tr.step((3.0, 0.0)).tolist() == [5.0, 5.0]  # end 1's hit pays both
    tr = wp.BonusTracker(5.0, shared=True)  # pay at success: each end receives the sum of the hits
    tr.reset(((1.0, 0.0), None))
    tr.step((1.0, 0.0))
    assert tr.step((2.0, 0.0), "success").tolist() == [5.0, 5.0]
    tr = wp.BonusTracker(5.0, shared=True, guide=1.0, gamma=1.0)
    tr.reset(((1.0, 0.0), None), origin=(0.0, 0.0))
    np.testing.assert_allclose(tr.step((0.5, 0.0)), [0.5, 0.5])  # guidance too
    assert tr.guide_sum.tolist() == [0.5, 0.5]


def test_done_flag_entry_is_unsigned_unmoved_by_the_mirror_and_pinned_raw():
    v = wp.slot_values((0, 0), (3, 0), (1.5, 1.0), done=True)
    assert v[1] == 1.0 and v[0] == 1.0
    assert wp.slot_values((0, 0), (3, 0), (1.5, 1.0))[1] == 0.0 and not wp.slot_values((0, 0), (3, 0), None, True).any()
    assert _MIRROR_INDEX[wp.DONE_INDEX] == wp.DONE_INDEX and _MIRROR_SIGN[wp.DONE_INDEX] == 1
    frame = np.zeros(FRAME_SIZE, np.float32)
    frame[wp.WAYPOINT_SLOT] = v
    assert mirror_doorway_observation(frame)[wp.DONE_INDEX] == 1.0
    assert wp.DONE_INDEX in wp.waypoint_index(4 * FRAME_SIZE)  # pinned: read raw


def test_discounted_guidance_log_telescopes():
    tr = wp.BonusTracker(5.0, guide=1.0, gamma=0.99)
    tr.reset((SPOT, None), origin=(0.0, 1.0))
    xs = [0.1 * k for k in range(1, 12)] + [0.5] * 50
    for x in xs:
        tr.step((x, 1.0))
    phi_t = -abs(xs[-1] - 2.0)
    np.testing.assert_allclose(tr.guide_disc[0], 0.99 ** len(xs) * phi_t + 2.0, atol=1e-9)


def test_guidance_numbers_quoted_in_the_docs():
    """The numbers in cocarry.waypoint's docstring (guidance section), computed through the real tracker."""
    gamma = 0.998
    tr = wp.BonusTracker(5.0, guide=1.0, gamma=gamma)
    tr.reset(((0.0, 3.0), None), origin=(0.0, 0.0))  # spot 3 m away, Bar never moves
    pays = [tr.step((0.0, 0.0), "timeout" if k == 999 else None)[0] for k in range(1000)]
    np.testing.assert_allclose(pays, (1 - gamma) * 3.0, rtol=1e-12)  # (1 - gamma) K d every decision
    assert round(float(tr.guide_disc[0]), 4) == 2.5948 and round(float(tr.guide_sum[0]), 4) == 6.0
    np.testing.assert_allclose(tr.guide_disc[0], 3.0 * (1 - gamma ** 1000))
    d = np.linspace(3.0, 0.4, 301)  # alternative 2: undiscounted differences, steady approach over 300 decisions
    f = d[:-1] - d[1:]
    assert round(float(f.sum()), 2) == 2.60 and round(float(sum(gamma ** t * x for t, x in enumerate(f))), 2) == 1.96


def test_rounding_residue_never_selects_a_zero_share_case():
    class Fixed:  # a stand-in rng: one random(DRAW_SIZE) call with fixed uniforms
        def __init__(self, u0):
            self.v = np.array([u0, 0.2, 0.5, 0.5, 0.5, 0.5])

        def random(self, n):
            assert n == wp.DRAW_SIZE
            return self.v.copy()

    shares = (0.9999995, 0.0, 0.0, 0.0, 0.0)  # accepted: sum within SHARES_TOL of 1
    assert wp.draw(Fixed(0.99999975), SC, op.ONEPOST_ARENA, shares).case == "end0"  # was "none" (zero share)
    assert wp.draw(Fixed(0.99999975), SC, op.ONEPOST_ARENA, (0.0, 0.0, 0.4999995, 0.5, 0.0)).case == "none"
    for case in wp.CASES:  # forced cases: always the case, whatever the uniform
        for u in (0.0, 0.5, 0.9999999999):
            assert wp.draw(Fixed(u), SC, op.ONEPOST_ARENA, wp.case_shares(case)).case == case
