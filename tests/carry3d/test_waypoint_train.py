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
    assert seen == set(wp.BASE_CASES)  # default shares: "same" 0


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


def _next_trip(env):
    env._next = env._obs(env.lane.reset(env.width), fresh=True)
    return env._next


def test_same_case_both_ends_see_the_matched_spot():
    env = _env(seed=4, waypoint_bonus=5.0, waypoint_shares={"same": 1.0})
    for _ in range(10):
        obs = _next_trip(env)
        d = env.wp
        assert d.case == "same" and d.spots == (d.probe, d.probe)
        bar = env.lane.env.telemetry().bar_pose[:2]
        newest = obs.reshape(2, -1, 120)[:, -1]
        want = wp.slot_values(bar, env.scene.goal, d.probe)
        for end in range(2):
            np.testing.assert_allclose(newest[end, wp.WAYPOINT_SLOT], want, atol=1e-6)


def test_hidden_spots_are_drawn_and_paid_but_slot_6_stays_zero():
    shown, hidden = _env(seed=6, waypoint_bonus=5.0), _env(seed=6, waypoint_bonus=5.0, waypoint_hidden=True)
    shown_same = _env(seed=6, waypoint_bonus=5.0, waypoint_shares={"same": 1.0})
    hidden_same = _env(seed=6, waypoint_bonus=5.0, waypoint_shares={"same": 1.0}, waypoint_hidden=True)
    rng = np.random.default_rng(0)
    for trip in range(12):
        assert shown.wp == hidden.wp and shown_same.wp == hidden_same.wp  # the same draws (same seed)
        assert shown.scene == hidden.scene
        for t in range(40):  # a few real decisions: every observation of every frame has slot 6 exactly 0
            a = rng.uniform(-0.3, 0.3, (2, 3)).astype(np.float32)
            for env in (hidden, hidden_same):
                obs, *_ = env.step(a)
                frames = obs.reshape(2, -1, 120)
                assert not frames[:, :, wp.WAYPOINT_SLOT].any()
            shown.step(a)
            assert (shown_same.step(a)[0].reshape(2, -1, 120)[:, -1, 102] == 1.0).all()  # the shown twin sees it
        for env in (shown, hidden, shown_same, hidden_same):
            _next_trip(env)
    # the tracker still pays a hidden holder at success
    hidden_same.wp_tracker.radius = 100.0
    hidden_same.wp_tracker.step(hidden_same.last_bar_xy)
    np.testing.assert_array_equal(hidden_same.wp_tracker.step(hidden_same.last_bar_xy, "success"), [5.0, 5.0])


def test_hidden_needs_the_bonus():
    with pytest.raises(ValueError):
        _env(waypoint_hidden=True)


def test_same_case_training_counts():
    from sb3_pair import OutcomeLog

    log = OutcomeLog(Path("/dev/null"))
    for hit, ok in (([True, True], "success"), ([True, True], "collision"), ([False, False], "success")):
        log._count_waypoint({"outcome": ok, "waypoint": {"case": "same", "hit": hit, "hit_decision": [3, 3],
                                                         "probe_hit": hit[0]}})
    w = log.wp
    assert (w["same|n"], w["same|success"], w["same|hit0"], w["same|hit1"]) == (3, 2, 2, 2)
    assert (w["same|both_hit"], w["same|neither_hit"], w["same|both_hit_success"], w["same|probe_hit"]) == (2, 1, 1, 2)


def test_saved_normaliser_records_shares_and_hidden():
    from types import SimpleNamespace

    import sb3_pair

    venv = SimpleNamespace(norm_obs=False)
    sb3_pair.set_waypoint(venv, 5.0, wp.parse_shares(["same=0.75", "none=0.25"]), hidden=True)
    rec = sb3_pair.vecnorm_waypoint(venv)
    assert rec["shares"] == [0.0, 0.0, 0.0, 0.25, 0.75] and rec["cases"] == list(wp.CASES)
    assert rec["hidden"] is True and rec["pay_on"] == "success"
    assert sb3_pair.waypoint_trained_cases(rec) == ["none", "same"]
    args = SimpleNamespace(waypoint_bonus=5.0, waypoint_hidden=True)
    assert sb3_pair.eval_waypoint_cases(venv, args) == (["end0", "end1", "both", "none", "same"],
                                                        {"waypoint_hidden": True, "waypoint_done_flag": False})
    with pytest.raises(ValueError):  # a mismatch is refused, never silently shown
        sb3_pair.eval_waypoint_cases(venv, SimpleNamespace(waypoint_bonus=5.0, waypoint_hidden=False))
    old = SimpleNamespace(waypoint={"bonus": 5.0, "shares": [0.25] * 4, "pay_on": "success"})  # pre-"same" file
    assert not sb3_pair.waypoint_hidden(old.waypoint)
    assert sb3_pair.eval_waypoint_cases(old, SimpleNamespace(waypoint_bonus=5.0)) == (
        list(wp.BASE_CASES), {"waypoint_hidden": False, "waypoint_done_flag": False})


def test_cli_share_forms_parse():
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent/x", "--task", "postfloor",
            "--eval-modes", "both"]
    for extra, ok in ((["--waypoint-hidden"], False), (["--waypoint-shares", "same=1"], False),
                      (["--waypoint-bonus", "5", "--waypoint-shares", "same=0.75", "0.25"], False),
                      (["--waypoint-bonus", "5", "--waypoint-shares", "1", "0", "0"], False)):
        r = subprocess.run(base + extra, capture_output=True, text=True, cwd=root)
        assert r.returncode == 2, (extra, r.stderr[-500:])



# --- design options (RUNS.md section 4): pay on hit, guidance, done flag, shared ---------------------------------

def test_default_design_options_change_nothing():
    a = _env(seed=8, waypoint_bonus=5.0)
    b = _env(seed=8, waypoint_bonus=5.0, waypoint_pay="success", waypoint_guide=0.0, waypoint_done_flag=False,
             waypoint_shared=False)
    rng = np.random.default_rng(1)
    oa, ob = a.reset()[0], b.reset()[0]
    for _ in range(300):
        act = rng.uniform(-1, 1, (2, 3)).astype(np.float32)
        ra, rb = a.step(act), b.step(act)
        np.testing.assert_array_equal(ra[0], rb[0])
        assert ra[1:4] == rb[1:4] and ra[4].keys() == rb[4].keys()


def test_design_options_need_the_bonus_and_guide_needs_gamma():
    for kw in ({"waypoint_pay": "hit"}, {"waypoint_guide": 1.0, "waypoint_gamma": 0.99}, {"waypoint_done_flag": True},
               {"waypoint_shared": True}):
        with pytest.raises(ValueError):
            _env(**kw)
    with pytest.raises(ValueError):
        _env(waypoint_bonus=5.0, waypoint_guide=1.0)  # no gamma
    with pytest.raises(ValueError):
        _env(waypoint_bonus=5.0, waypoint_guide=1.0, waypoint_gamma=0.99, action_hold=2)


def _single_holder_trip(env, tries=40):
    for _ in range(tries):
        if env.wp.case in ("end0", "end1"):
            return int(env.wp.case[-1])
        _next_trip(env)
        env.reset()
    raise AssertionError("no single-holder trip")


def test_done_flag_shows_from_the_hit_on_and_only_with_the_flag():
    for flag in (False, True):
        env = _env(seed=5, waypoint_bonus=5.0, waypoint_done_flag=flag)
        env.reset()
        holder = _single_holder_trip(env)
        env.wp_tracker.radius = 100.0  # the next decision is the hit
        obs, *_ = env.step(np.zeros((2, 3), np.float32))
        newest = obs.reshape(2, -1, 120)[:, -1]
        assert newest[holder, wp.DONE_INDEX] == float(flag) and newest[1 - holder, wp.DONE_INDEX] == 0.0
        assert newest[holder, wp.FLAG_INDEX] == 1.0 and newest[holder, wp.AHEAD_INDEX] != 0.0  # spot keeps showing
        obs, *_ = env.step(np.zeros((2, 3), np.float32))
        assert obs.reshape(2, -1, 120)[holder, -1, wp.DONE_INDEX] == float(flag)
        # the history: the newest two frames carry the flag, the older ones (before the hit) do not
        assert list(obs.reshape(2, -1, 120)[holder, :, wp.DONE_INDEX]) == ([0, 0, 1, 1] if flag else [0, 0, 0, 0])


def test_guidance_and_shared_reach_the_private_reward_and_logs():
    env = _env(seed=5, waypoint_bonus=5.0, waypoint_guide=1.0, waypoint_gamma=0.998, waypoint_shared=True,
               waypoint_pay="hit")
    env.reset()
    _single_holder_trip(env)
    paid = []
    for _ in range(5):
        _, _, _, _, info = env.step(np.full((2, 3), 0.3, np.float32))
        paid.append(info["end_bonus"])  # guidance is paid (non-zero) every decision until the hit
        assert info["end_bonus"][0] == info["end_bonus"][1]  # shared: both ends receive it
    np.testing.assert_allclose(env.wp_tracker.guide_sum, np.sum(paid, axis=0))


def test_guidance_log_is_a_per_trip_mean_per_end():
    from sb3_pair import OutcomeLog

    log = OutcomeLog(Path("/dev/null"))
    for g in ([1.0, 0.0], [3.0, 0.5]):
        log._count_waypoint({"outcome": "success", "waypoint": {"case": "end0", "hit": [True, False],
                                                                "hit_decision": [3, -1], "probe_hit": True,
                                                                "guide": g}})
    w = log.wp
    assert w["all|n"] == 2 and w["all|guide0"] == 4.0 and w["all|guide1"] == 0.5 and w["end0|guide0"] == 4.0


def test_done_flag_mismatch_is_refused_in_the_end_of_run_eval():
    from types import SimpleNamespace

    import sb3_pair

    venv = SimpleNamespace(norm_obs=False)
    sb3_pair.set_waypoint(venv, 5.0, wp.DEFAULT_SHARES, done_flag=True, guide=1.0, shared=True, pay_on="hit")
    rec = sb3_pair.vecnorm_waypoint(venv)
    assert rec["done_flag"] and rec["guide"] == 1.0 and rec["shared"] and rec["pay_on"] == "hit"
    with pytest.raises(ValueError):
        sb3_pair.eval_waypoint_cases(venv, SimpleNamespace(waypoint_bonus=5.0))
    assert sb3_pair.eval_waypoint_cases(venv, SimpleNamespace(waypoint_bonus=5.0, waypoint_done_flag=True))[1] == {
        "waypoint_hidden": False, "waypoint_done_flag": True}


def test_pool_partner_without_the_done_flag_reads_zero_there():
    from types import SimpleNamespace

    from sb3_pool import partner_frame

    frame = np.zeros(120, np.float32)
    frame[wp.WAYPOINT_SLOT] = wp.slot_values((0, 0), (3, 0), (1.5, 1.0), done=True)
    plain_way = SimpleNamespace(post_goal_frame=False, lookahead=False, waypoint=True)
    flag_way = SimpleNamespace(post_goal_frame=False, lookahead=False, waypoint=True, waypoint_done_flag=True)
    assert partner_frame(plain_way, frame)[wp.DONE_INDEX] == 0.0 and partner_frame(plain_way, frame)[102] == 1.0
    assert partner_frame(flag_way, frame)[wp.DONE_INDEX] == 1.0
