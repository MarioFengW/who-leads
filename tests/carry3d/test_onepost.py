"""One-Post Floor: scene generator, larger arena, per-episode post size, plateau stop."""

import json
import sys

import numpy as np
import pytest

from cocarry import onepost as op
from cocarry.doorway import HiddenGoalDoorway
from cocarry.env import ARENA_X_BOUNDS, ARENA_Y_BOUNDS, CarryingEnv


def test_scenes_keep_their_promises():
    rng = np.random.default_rng(0)
    labels = []
    for _ in range(300):
        sc = op.sample_scene(rng)
        labels.append(sc.label)
        s, g, p = map(np.asarray, (sc.start, sc.goal, sc.post))
        assert op.TRIP[0] <= sc.trip <= op.TRIP[1]
        assert op.POST_RADIUS[0] <= sc.radius <= op.POST_RADIUS[1]
        assert min(np.linalg.norm(p - s), np.linalg.norm(p - g)) >= sc.radius + op.REACH
        along, lat = op.line_frame(sc, p[None])
        if sc.label == "BLOCKED":
            assert 0 < along[0] < sc.trip and abs(lat[0]) <= sc.radius + 1e-9
        else:
            assert op.segment_distance(p, s, g) >= sc.radius + op.CLEAR_EXTRA - 1e-9
    assert 0.4 < labels.count("BLOCKED") / len(labels) < 0.6


def test_eval_scenes_are_fixed_and_balanced():
    a, b = op.eval_scenes(10), op.eval_scenes(10)
    assert a == b
    assert [sc.label for sc in a].count("BLOCKED") == 5


def test_passing_side():
    sc = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.0), 0.3, "BLOCKED")
    path = np.array([[0, 0], [1, 0.5], [2, 0.8], [3, 0.4], [4, 0]])
    assert op.passing_side(sc, path) == "left"
    assert op.passing_side(sc, path * [1, -1]) == "right"
    assert op.passing_side(sc, path[:2]) is None


def test_default_arena_unchanged():
    env = CarryingEnv()
    assert env.arena_bounds == (ARENA_X_BOUNDS, ARENA_Y_BOUNDS)
    obs = env.reset(3)[0, -1]
    np.testing.assert_allclose(obs[38] * 5 + ARENA_X_BOUNDS[0], 0.0, atol=1e-5)  # Bar at x = 0


def test_large_arena_walls_and_post_resize():
    env = HiddenGoalDoorway(post_radius=0.35, arena_bounds=op.ONEPOST_ARENA)
    wall = env.env.reset(0, bar_pose=(5.0, 0.0, 0.0), goal_center=(4.0, 0.0),
                         obstacle_centers=((1.65, 5.45), (1.65, -5.45), (-5.0, 0.0)))
    np.testing.assert_allclose(wall[0, -1, 41] * 5, 1.0, atol=1e-5)  # east wall 1 m away
    outcomes = {}
    for size in (0.45, 0.25):
        env.reset(1, doorway_width=op.PARKED_DOORWAY_WIDTH, bar_pose=(1.0, 0.0, 0.0), goal_x=4.0,
                  goal_y=0.0, info_mode="both", post_center=(1.0, 1.08), post_size=size)
        out = None
        for _ in range(3):
            _, out, _ = env.step(np.zeros((2, 3)))
            if out:
                break
        outcomes[size] = out
    assert outcomes == {0.45: "collision", 0.25: None}


@pytest.fixture
def outcome_log(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import OutcomeLog

    return OutcomeLog(tmp_path / "outcomes.jsonl", plateau=(0.5, 0.01, 2_000_000, 500_000))


def test_plateau_stop_waits_for_arm_then_patience(outcome_log):
    log = outcome_log
    curve = [0.1] * 10 + [0.6, 0.8, 0.9, 0.95] + [0.955] * 30
    for i, rate in enumerate(curve):
        log._check_plateau({"robot_steps": (i + 1) * 250_000, "episodes": 100,
                            "success": int(rate * 100)})
        if log.stop:
            break
    info = json.loads((log.path.parent / "plateau.json").read_text())
    # 2-row window: best (>1 point gain) last moves when the window first averages 95% (3.75M)
    assert info["best_at"] == 3_750_000 and info["stopped_at"] == 5_750_000


def test_route_distance_goes_around_the_post():
    straight = op.route_distance((0, 0), (4, 0), (2, 3), 0.5)
    assert straight == pytest.approx(4.0)
    around = op.route_distance((0, 0), (4, 0), (2, 0), 0.5)
    # tangent 2 x sqrt(4 - 0.25) + arc 0.5 x (pi - 2 acos(0.25)) ~= 3.873 + 0.253
    assert around == pytest.approx(2 * np.sqrt(3.75) + 0.5 * (np.pi - 2 * np.arccos(0.25)))
    assert around > 4.0


def test_trip_and_route_progress_rewards():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.3)
    legacy = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    legacy.reset()
    assert legacy.lane.potential == pytest.approx(1 - 4.0 / 4.5)
    env = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg,
                  route_progress=True, trip_progress=True)
    env.reset()
    lane = env.lane
    assert lane.trip_scale == pytest.approx(op.route_distance((0, 0), (4, 0), (2, 0), 0.6), abs=0.02)
    assert lane.potential == pytest.approx(0.0, abs=0.02)  # start of the trip


def test_route_distance_is_continuous_and_handles_degenerate_points():
    import warnings

    c, R, g = np.array([2.0, 0.0]), 0.6, np.array([4.5, 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no 0/0 RuntimeWarning
        assert op.segment_distance((1, 1), (2, 2), (2, 2)) == pytest.approx(np.sqrt(2))
        assert op.route_distance(g, g, c, R) == pytest.approx(0.0)
        assert np.isfinite(op.route_distance(c, g, c, R))  # start on the post centre
    # a fine grid near the post, including the part of the clearance disk a Bar centre can reach
    # (a lengthwise carry gets 0.16 m inside it): the route length changes smoothly, at most
    # ~sqrt(1 + (R / rho)^2) x the step (no cliffs, no NaN)
    h = 0.002
    reach = R - 0.16
    def check(pts):
        pts = np.asarray(pts)
        d = np.array([op.route_distance(q, g, c, R) for q in pts])
        assert np.all(np.isfinite(d))
        ok = np.hypot(*(pts - c).T) >= reach
        both = ok[1:] & ok[:-1]
        assert np.max(np.abs(np.diff(d))[both]) <= 1.75 * h
    for y in np.arange(-1.2, 1.2, 0.05):
        check([(x, y) for x in np.arange(0.5, 3.5, h)])
    for x in (1.0, 1.7, 2.0, 2.3):
        check([(x, y) for y in np.arange(-1.2, 1.2, h)])
    # a tangential path inside the reachable band (no jump where the goal becomes visible)
    for rho in (reach, R - 0.08):
        th = np.arange(0, 2 * np.pi, h / rho)
        d = np.array([op.route_distance(c + rho * np.array([np.cos(t), np.sin(t)]), g, c, R) for t in th])
        assert np.max(np.abs(np.diff(d))) <= 1.75 * h
    # inside the disk, stepping outward always shortens the route (no post-hugging bonus)
    for ang in np.linspace(0, 2 * np.pi, 13):
        u = np.array([np.cos(ang), np.sin(ang)])
        inner, outer = op.route_distance(c + 0.3 * u, g, c, R), op.route_distance(c + 0.4 * u, g, c, R)
        assert outer < inner


def test_mirror_matches_a_physically_mirrored_onepost_scene():
    from cocarry.doorway import HapticObsConfig, mirror_doorway_observation
    from cocarry.env import mirror_actions

    cfg = HapticObsConfig(noise_std=0)
    a = HiddenGoalDoorway(haptic=cfg, post_radius=0.35, arena_bounds=op.ONEPOST_ARENA)
    b = HiddenGoalDoorway(haptic=cfg, post_radius=0.35, arena_bounds=op.ONEPOST_ARENA)
    common = dict(doorway_width=op.PARKED_DOORWAY_WIDTH, info_mode="both", goal_x=3.0, post_size=0.4)
    obs = a.reset(7, goal_y=1.2, bar_pose=(0.5, 0.4, 0.05), post_center=(1.8, 0.9), **common)
    ref = b.reset(7, goal_y=-1.2, bar_pose=(0.5, -0.4, -0.05), post_center=(1.8, -0.9), **common)
    rng = np.random.default_rng(3)
    for _ in range(40):
        np.testing.assert_allclose(mirror_doorway_observation(obs)[::-1], ref, rtol=0, atol=1e-5)
        action = np.tile((0.3, 0.2, 0.05), (2, 1)) + rng.uniform(-0.05, 0.05, (2, 3))
        obs, out, _ = a.step(action)
        ref, out_m, _ = b.step(mirror_actions(action))
        assert out == out_m


def test_onepost_eval_summary_counts_each_episode_once():
    sys.path.insert(0, "scripts/carry3d")
    from onepost_eval import summarize

    def row(label, outcome, ok25, side=None):
        return {"order": "AA", "mode": "both", "label": label, "outcome": outcome,
                "success": int(outcome == "success"), "ok25": ok25, "ok8": 0, "side": side}

    rows = [row("BLOCKED", "success", 1, "left"), row("BLOCKED", "timeout", 1),
            row("CLEAR", "collision", 0, "right")]
    rows[0]["passage_side"] = "left"
    s = summarize(rows)
    assert s["AA both BLOCKED"]["success"] == 1 and s["AA both BLOCKED"]["n"] == 2
    assert s["AA both BLOCKED"]["ok25"] == 2 and s["AA both BLOCKED"]["side_left"] == 1
    assert s["AA both CLEAR"]["success"] == 0 and s["AA both CLEAR"]["collision"] == 1
    assert s["AA both ALL"]["success"] == 1 and s["AA both ALL"]["n"] == 3
    assert s["AA both ALL"]["side_right"] == 1 and s["AA both ALL"].get("passage_right", 0) == 0
    assert s["AA both ALL"]["passage_left"] == 1


def test_route_margin_and_radius_are_validated():
    from cocarry.doorway_train import DoorwayTrainConfig

    for bad in (float("nan"), -0.1, float("inf")):
        with pytest.raises(ValueError):
            DoorwayTrainConfig(route_margin=bad)
        with pytest.raises(ValueError):
            op.route_distance((0, 0), (4, 0), (2, 0), bad)
    assert op.route_distance((0, 0), (4, 0), (2, 0), 0.0) == pytest.approx(4.0)
    assert op.route_distance((2, 0), (4, 0), (2, 0), 0.0) == pytest.approx(2.0)


def test_discounted_shaping_is_policy_invariant_and_terminal_zero():
    from cocarry.doorway_train import doorway_reward

    z = np.zeros(2)
    a = np.zeros((2, 3))
    kw = dict(wrist_force=z, wrist_moment=z, actions=a, previous_actions=a, physics_steps=2)
    g = 0.998
    # gain progress, hold it 100 decisions, give it back: the discounted sum of the shaping term
    # is a profit with the legacy form and exactly 2 * (g^T * phi_T - phi_0) = 0 with the discounted one
    phis = [0.0] + [0.5] * 100 + [0.0]

    def loop(**extra):
        return sum(g**t * (doorway_reward(p0, p1, None, **kw, **extra) + 0.005)
                   for t, (p0, p1) in enumerate(zip(phis[:-1], phis[1:])))

    assert loop() > 0.15
    assert loop(shaping_gamma=g) == pytest.approx(0.0, abs=1e-12)
    # terminal states count as potential 0
    crash = doorway_reward(0.7, 0.7, "collision", shaping_gamma=g, **kw)
    assert crash == pytest.approx(2 * (0 - 0.7) - 0.005 - 5.0)
    win = doorway_reward(1.8, 1.8, "success", shaping_gamma=g, **kw)
    assert win == pytest.approx(2 * (0 - 1.8) - 0.005 + 15.0)
    to = doorway_reward(0.4, 0.5, "timeout", shaping_gamma=g, **kw)
    assert to == pytest.approx(2 * (g * 0.5 - 0.4) - 0.005)


def test_lr_schedule_never_negative():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import lr_schedule

    f = lr_schedule(True)
    assert f(1.0) == pytest.approx(3e-4) and f(0.0) == 0.0 and f(-0.778) == 0.0
    assert lr_schedule(False) == 3e-4


def test_config_and_cli_guards():
    from cocarry.doorway_train import DoorwayTrainConfig

    for bad in (0, -1):
        with pytest.raises(ValueError):
            DoorwayTrainConfig(goal_dwell_steps=bad)
    with pytest.raises(ValueError):
        DoorwayTrainConfig(shaping_gamma=1.5)
    import subprocess

    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent", "--task", "onepost"]
    for extra in (["--hold-steps", "0"], ["--collision-cost", "2"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, r.stderr
    r = subprocess.run(base[:-2] + ["--discounted-shaping"], capture_output=True, text=True)
    assert r.returncode == 2, r.stderr


def test_zero_hold_cannot_succeed_outside_the_goal():
    env = CarryingEnv(arena_bounds=op.ONEPOST_ARENA, goal_center=(3.0, 2.0))
    env.reset(0)
    env.goal_dwell_steps = 0
    _, outcome, _ = env.step(np.zeros((2, 3)))
    assert outcome != "success"


def test_lane_state_round_trip_keeps_trip_scale():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.3)
    env = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg,
                  route_progress=True, trip_progress=True)
    env.reset()
    lane = env.lane
    state = lane.get_state()
    scale = lane.trip_scale
    lane.trip_scale = None
    lane.set_state(state)
    assert lane.trip_scale == scale and lane.soft_hits == 0
    with pytest.raises(ValueError):
        lane.set_state(state[:7])


def test_timeout_terminal_flag():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    for flag, want in ((False, (False, True)), (True, (True, False))):
        env = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg,
                      timeout_terminal=flag)
        env.reset()
        env.lane.env.env.max_steps = env.lane.env.env._step_count + 4
        for _ in range(10):
            _, _, term, trunc, info = env.step(np.zeros((2, 3), np.float32))
            if term or trunc:
                break
        assert info["outcome"] == "timeout" and (term, trunc) == want


def test_init_from_keeps_loaded_batch_size_unless_given(tmp_path):
    import argparse
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import init_load_kwargs
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env

    assert init_load_kwargs(argparse.Namespace(batch_size=None)) == {}
    assert init_load_kwargs(argparse.Namespace(batch_size=16384)) == {"batch_size": 16384}
    venv = make_vec_env("CartPole-v1", n_envs=2)
    PPO("MlpPolicy", venv, n_steps=64, batch_size=32, device="cpu").save(tmp_path / "m")
    kept = PPO.load(tmp_path / "m.zip", env=venv, device="cpu",
                    **init_load_kwargs(argparse.Namespace(batch_size=None)))
    over = PPO.load(tmp_path / "m.zip", env=venv, device="cpu",
                    **init_load_kwargs(argparse.Namespace(batch_size=64)))
    assert kept.batch_size == 32 and over.batch_size == 64
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent",
                        "--task", "onepost", "--batch-size", "0"], capture_output=True, text=True)
    assert r.returncode == 2, r.stderr




def test_clearance_geometry():
    b = op.ONEPOST_ARENA
    R = 0.4
    # Bar across x at the origin (yaw 0: long axis along y), Movers at its ends
    bar, movers = (0.0, 0.0, 0.0), [[0.0, -0.54], [0.0, 0.54]]
    assert op.clearance_cost(movers, bar, (3.0, 0.0), R, b, 0.4) == 0.0
    # post beside the Bar's broad side: Bar box gap = 0.075
    g = op.clearance_gaps(movers, bar, (0.08 + R + 0.075, 0.0), R, b)
    assert g[-2] == pytest.approx(0.075)
    # post off the Bar's end (along y)
    g = op.clearance_gaps(movers, bar, (0.0, 0.60 + R + 0.1), R, b)
    assert g[-2] == pytest.approx(0.1)
    # corner: post diagonal from the box corner
    c = np.array([0.08, 0.60]) + (R + 0.1) * np.array([1, 1]) / np.sqrt(2)
    assert op.clearance_gaps(movers, bar, c, R, b)[-2] == pytest.approx(0.1)
    # Bar vs wall: Bar lengthwise along x near the x1 wall
    bar_w = (6.0 - 0.60 - 0.05, 0.0, np.pi / 2)
    assert op.clearance_gaps([[3.0, 0.0], [3.5, 0.0]], bar_w, None, R, b)[-1] == pytest.approx(0.05)
    # each term capped at 1; at most 6 terms (4 without the post)
    straddle = op.clearance_cost([[-0.54, 0.0], [0.54, 0.0]], (0.0, 0.0, np.pi / 2), (0.0, 0.0), 0.45, b, 0.4)
    assert straddle == pytest.approx(3.0)
    assert len(op.clearance_gaps(movers, bar, (3.0, 0.0), R, b)) == 6
    assert len(op.clearance_gaps(movers, bar, None, R, b)) == 3
    # moving away lowers the cost monotonically
    xs = np.linspace(3.0 - 1.6, 3.0 - 0.6, 11)
    costs = [op.clearance_cost([[x, -0.54], [x, 0.54]], (x, 0.0, 0.0), (3.0, 0.0), 0.4, b, 0.4) for x in xs]
    assert all(a <= b_ + 1e-12 for a, b_ in zip(costs, costs[1:]))


def test_clearance_in_the_lane_is_separate_from_progress():
    from cocarry.doorway_train import doorway_reward

    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 0.7, 0.0, 0.3)  # post close to the start: clearance term nonzero
    plain = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    clr = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, clearance_band=0.4)
    plain.reset(); clr.reset()
    info = clr.lane.env.telemetry()
    want = -op.clearance_cost(info.mover_poses, info.bar_pose, (0.7, 0.0), 0.3, op.ONEPOST_ARENA, 0.4)
    assert want < -0.1
    assert clr.lane.clearance == pytest.approx(want)
    assert clr.lane.potential == pytest.approx(plain.lane.potential)  # progress untouched
    z, a = np.zeros(2), np.zeros((2, 3))
    kw = dict(wrist_force=z, wrist_moment=z, actions=a, previous_actions=a, physics_steps=2)
    # a crash keeps the full progress clawback whatever the clearance, and neither charges nor refunds it
    base = doorway_reward(0.6, 0.6, "collision", **kw)
    assert doorway_reward(0.6, 0.6, "collision", clearance=-0.8, next_clearance=-2.0, **kw) == pytest.approx(base)
    assert doorway_reward(0.6, 0.6, "success", clearance=-0.8, next_clearance=0.0, **kw) == \
        pytest.approx(doorway_reward(0.6, 0.6, "success", **kw))
    # mid-episode: closing in costs, moving away refunds
    assert doorway_reward(0.5, 0.5, None, clearance=0.0, next_clearance=-0.5, **kw) == pytest.approx(-1.005)
    assert doorway_reward(0.5, 0.5, None, clearance=-0.5, next_clearance=0.0, **kw) == pytest.approx(0.995)
    # discounted shaping: closes at 0 on a terminal timeout, keeps the next potential on a cut-short one
    g = 0.998
    for phi in (-1.9767, 0.7):
        assert doorway_reward(phi, phi, "timeout", shaping_gamma=g, timeout_terminal=True, **kw) == \
            pytest.approx(2 * (0 - phi) - 0.005)
        assert doorway_reward(phi, phi, "timeout", shaping_gamma=g, **kw) == \
            pytest.approx(2 * (g * phi - phi) - 0.005)
    st = clr.lane.get_state()
    clr.lane.clearance = 0.0
    clr.lane.set_state(st)
    assert clr.lane.clearance == pytest.approx(want)


def test_clearance_config_and_cli_guards():
    import subprocess

    from cocarry.doorway_train import DoorwayTrainConfig

    with pytest.raises(ValueError):
        DoorwayTrainConfig(clearance_band=0.4)  # no arena / post slot
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent"]
    for extra in (["--clearance-band", "0.4"], ["--task", "onepost", "--clearance-band", "0"],
                  ["--task", "onepost", "--clearance-band", "nan"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stderr)
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    env = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", no_post=True,
                  start_goal=(0.0, 0.0, 4.0, 0.0, 1.05, 0.0, 0.3), clearance_band=0.4)
    env.reset()
    walls_only = -op.clearance_cost(env.lane.env.telemetry().mover_poses, env.lane.env.telemetry().bar_pose,
                                    None, 0.3, op.ONEPOST_ARENA, 0.4)
    assert env.lane.clearance == pytest.approx(walls_only)


def test_eval_seed_index_does_not_depend_on_n():
    a, b = op.eval_scenes(16), op.eval_scenes(64)
    assert a[8] == b[32] and a[0] == b[0]  # first CLEAR and first BLOCKED scenes are shared


def test_time_obs_counts_down_and_is_zero_at_the_limit():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    plain = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    env = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, time_obs=True)
    o0, _ = env.reset()
    p0, _ = plain.reset()
    assert o0.shape == (2, p0.shape[1] + 1) and np.all(o0[:, -1] == 1.0)
    np.testing.assert_array_equal(o0[:, :-1], p0)
    o1, *_ = env.step(np.zeros((2, 3), np.float32))
    assert o1[0, -1] == pytest.approx(1 - 1 / 800)
    env.lane.env.env.max_steps = env.lane.env.env._step_count + 4
    for _ in range(10):
        o, _, term, trunc, info = env.step(np.zeros((2, 3), np.float32))
        if term or trunc:
            break
    assert info["outcome"] == "timeout" and np.all(o[:, -1] == 0.0)


def test_soft_contact_keeps_training_episode_going_but_costs():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 0.75, 0.0, 0.3)  # post just ahead of the Bar's broad side
    strict = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    soft = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, soft_contact_cost=0.5)
    strict.reset(); soft.reset()
    push = np.tile(np.array([0.4, 0.0, 0.0], np.float32), (2, 1))
    for t in range(60):
        _, r_strict, term, trunc, info = strict.step(push)
        _, r_soft, sterm, strunc, sinfo = soft.step(push)
        if term:
            break
    assert info["outcome"] == "collision"
    assert not sterm and "outcome" not in sinfo  # the touch did not end the soft episode
    assert r_soft < r_strict + 5.0  # and it was charged (strict pays -5 + clawback instead)
    assert soft.lane.env.env.soft_collision_steps > 0


def test_new_flags_need_their_context():
    import subprocess

    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent"]
    for extra in (["--time-obs"], ["--soft-contact-cost", "0.5"], ["--task", "onepost", "--soft-contact-cost", "0"],
                  ["--task", "onepost", "--init-std", "0.5"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stderr)


def _tiny_saved_model(tmp_path, time_obs, frame_history=None):
    sys.path.insert(0, "scripts/carry3d")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_pair import PairEnv, RobotVecEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    venv = VecNormalize(RobotVecEnv(DummyVecEnv([lambda: PairEnv(
        3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, time_obs=time_obs,
        frame_history=frame_history)])))
    model = PPO("MlpPolicy", venv, n_steps=32, batch_size=32, n_epochs=1, device="cpu", seed=0)
    model.learn(32)
    model.save(tmp_path / "model.zip")
    venv.save(str(tmp_path / "vecnormalize.pkl"))
    return model


def test_reset_action_std_sets_std_and_clears_its_adam_state(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import reset_action_std

    model = _tiny_saved_model(tmp_path, False)
    assert model.policy.log_std in model.policy.optimizer.state
    reset_action_std(model, 1.0)
    assert np.allclose(model.policy.log_std.detach().numpy(), 0.0)
    assert model.policy.log_std not in model.policy.optimizer.state


def test_onepost_eval_runs_a_time_obs_model_and_rejects_a_mismatch(tmp_path):
    _tiny_saved_model(tmp_path, True)
    sys.path.insert(0, "scripts/carry3d")
    import onepost_eval as oe
    import sb3_stranger_eval as se
    from cocarry import onepost as op

    agent = se.load(f"{tmp_path}@mirror")
    assert agent.time_obs
    row = np.random.default_rng(0).normal(size=481).astype(np.float32)
    assert agent.act(row).shape == (3,)
    oe._init({"A": str(tmp_path)}, time_obs=True)
    sc = op.eval_scenes(2)[0]
    r = oe.run_one(("AA", "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 1, 0))
    assert r["decisions"] >= 1 and isinstance(r["outcome"], str)


def test_frame_history_stacks_the_last_n_frames_and_restarts_each_episode():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    four = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    env = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg,
                  frame_history=24, time_obs=True)
    assert env.observation_space.shape == (2, 24 * 120 + 1)
    o, _ = env.reset(); f, _ = four.reset()
    np.testing.assert_array_equal(o[:, -121:-1], f[:, -120:])
    act = np.tile(np.array([0.3, 0.0, 0.0], np.float32), (2, 1))
    for _ in range(6):
        o, *_ = env.step(act); f, *_ = four.step(act)
    # the newest 4 frames match the env's own 4-frame stack
    np.testing.assert_array_equal(o[:, -481:-1], f)
    env.lane.env.env.max_steps = env.lane.env.env._step_count + 3
    for _ in range(10):
        o, _, term, trunc, info = env.step(act)
        if term or trunc:
            break
    assert info["outcome"] == "timeout" and np.all(o[:, -1] == 0.0)
    nxt, _ = env.reset()  # a new episode: first frame repeated through the whole history
    h = nxt[:, :-1].reshape(2, 24, 120)
    assert np.all(h == h[:, :1]) and np.all(nxt[:, -1] == 1.0)


def test_onepost_eval_runs_a_long_history_model(tmp_path):
    _tiny_saved_model(tmp_path, False, frame_history=8)
    sys.path.insert(0, "scripts/carry3d")
    import onepost_eval as oe
    from cocarry import onepost as op

    oe._init({"A": f"{tmp_path}@mirror"}, time_obs=False)
    assert oe._AGENTS["A"].frame_history == 8
    sc = op.eval_scenes(2)[0]
    r = oe.run_one(("AA", "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 1, 0))
    assert r["decisions"] >= 1


def test_seat_rebuilds_each_trained_layout_from_the_default_observation():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv
    from sb3_stranger_eval import Agent, Seat, time_left

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    base = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    ref = {(4, False): PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg),
           (24, True): PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg,
                               frame_history=24, time_obs=True)}
    seen = {}
    seats = {}
    for key in ref:
        agent = Agent(None, None)
        agent.frame_history, agent.time_obs = key
        agent.act = lambda own, key=key: seen.__setitem__(key, own) or np.zeros(3, np.float32)
        seats[key] = Seat(agent)
    o, _ = base.reset()
    refs = {k: e.reset()[0] for k, e in ref.items()}
    act = np.tile(np.array([0.3, 0.1, 0.0], np.float32), (2, 1))
    for _ in range(30):
        for k in ref:
            seats[k].act(o[0], time_left(base))
            np.testing.assert_array_equal(seen[k], refs[k][0])
        o, *_ = base.step(act)
        refs = {k: e.step(act)[0] for k, e in ref.items()}


def test_mixed_layout_pair_shares_one_bar_in_both_evaluators(tmp_path):
    a, b = tmp_path / "h24", tmp_path / "time"
    a.mkdir(); b.mkdir()
    _tiny_saved_model(a, False, frame_history=24)
    _tiny_saved_model(b, True)
    sys.path.insert(0, "scripts/carry3d")
    import onepost_eval as oe
    import sb3_stranger_eval as se
    from cocarry import onepost as op

    oe._init({"A": str(a), "B": f"{b}@mirror"})
    sc = op.eval_scenes(2)[0]
    for order in ("AB", "BA"):
        r = oe.run_one((order, "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 1, 0))
        assert r["decisions"] >= 1
    row = se.run_pair([se.load(str(a)), se.load(str(b))], "both", 0.0, 1)
    assert row is not None


def test_post_obs_index_covers_slot_two_of_every_frame():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import post_obs_index

    idx = post_obs_index(481)
    assert len(idx) == 36 and idx[0] == 66 and idx[8] == 74 and idx[9] == 186 and idx[-1] == 434


def test_post_slot_holds_the_post():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    a = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=(0, 0, 4, 0, 2.0, 1.0, 0.3))
    b = PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=(0, 0, 4, 0, 2.0, -1.0, 0.3))
    oa, ob = a.reset()[0], b.reset()[0]
    diff = np.flatnonzero(np.abs(oa[0] - ob[0]) > 1e-6)
    assert set(diff) <= set(range(66, 75)) | {f * 120 + j for f in range(4) for j in range(66, 75)}
    assert len(diff) > 0


def _calib_env(seed0, lanes=4):
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_pair import PairEnv, RobotVecEnv

    return RobotVecEnv(DummyVecEnv([
        (lambda k=k: PairEnv(seed0 + k, 4.8, 0.25, 1.0, info_mode="both", task="onepost"))
        for k in range(lanes)]))


def _train_venv(model):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_pair import PairEnv, RobotVecEnv

    v = VecNormalize(RobotVecEnv(DummyVecEnv([lambda: PairEnv(
        42, 4.8, 0.25, 1.0, info_mode="both", task="onepost")])))
    src = model.get_env()
    v.obs_rms.mean[:], v.obs_rms.var[:], v.obs_rms.count = src.obs_rms.mean, src.obs_rms.var, 3e6
    return v


def test_refit_leaves_training_scenes_and_random_draws_unchanged(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    import torch
    from sb3_pair import POST_FLOOR_STD, post_obs_index, refit_obs_entries

    model = _tiny_saved_model(tmp_path, False)
    a, b = _train_venv(model), _train_venv(model)
    idx = post_obs_index(480)
    torch.manual_seed(0); np.random.seed(0)
    r = refit_obs_entries(a, model, _calib_env(9000, 8), 400, idx, np.tile(POST_FLOOR_STD, 4),
                          scene_col=4, min_scenes=3)
    ta, na = torch.rand(3), np.random.rand(3)
    a.reset(); oa = a.get_original_obs()
    torch.manual_seed(0); np.random.seed(0)
    tb, nb = torch.rand(3), np.random.rand(3)
    b.reset(); ob = b.get_original_obs()
    assert torch.equal(ta, tb) and np.array_equal(na, nb)
    np.testing.assert_array_equal(oa, ob)
    assert r["scenes"] >= 3


def test_refit_rejects_a_thin_sample_and_recurrent_policies(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import POST_FLOOR_STD, post_obs_index, refit_obs_entries

    model = _tiny_saved_model(tmp_path, False)
    v = _train_venv(model)
    with pytest.raises(ValueError, match="distinct posts"):
        refit_obs_entries(v, model, _calib_env(9000, 1), 1, post_obs_index(480),
                          np.tile(POST_FLOOR_STD, 4), scene_col=4)
    import subprocess
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent",
                        "--task", "onepost", "--init-from", "/nonexistent", "--refit-post-obs", "100",
                        "--recurrent"], capture_output=True, text=True)
    assert r.returncode == 2 and "feed-forward" in r.stderr


def test_refit_stats_floor_keeps_a_shifted_post_inside_the_clip():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import POST_FLOOR_STD, refit_stats

    one_scene = np.tile(np.array([1.0, 1.0, 0.3, 0.05, 0.07, 0.0, 0.0, 0.0, 0.0]), (50, 1))
    old_var = np.full(9, 4.0)
    mean, var = refit_stats(one_scene, old_var, POST_FLOOR_STD)
    # invariant values keep the old scale; varying ones get the floor instead of zero
    assert np.all(var[[0, 1, 5, 6, 7, 8]] == 4.0) and np.all(var[[2, 3, 4]] >= POST_FLOOR_STD[[2, 3, 4]] ** 2)
    shifted = one_scene[0] + np.array([0, 0, 1.0 / 5, -1.0 / 5, 0.04 / 5, 0, 0, 0, 0])  # 1 m and 4 cm
    z = (shifted - mean) / np.sqrt(var + 1e-8)
    assert np.all(np.abs(z) < 10)
    # old variance zero and a constant sample: position and radius still get their floors
    mean, var = refit_stats(one_scene, np.zeros(9), POST_FLOOR_STD)
    np.testing.assert_allclose(var[[2, 3, 4]], POST_FLOOR_STD[[2, 3, 4]] ** 2)
    assert np.all(var[[0, 1, 5, 6, 7, 8]] == 0.0)
    z = (shifted - mean) / np.sqrt(var + 1e-8)
    assert np.all(np.abs(z) < 10)


def test_refit_obs_entries_changes_only_the_given_entries(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import POST_FLOOR_STD, post_obs_index, refit_obs_entries

    model = _tiny_saved_model(tmp_path, False)
    venv = _train_venv(model)
    venv.obs_rms.var[:] = 9.0
    mean0, var0, count0 = venv.obs_rms.mean.copy(), venv.obs_rms.var.copy(), venv.obs_rms.count
    ret0 = venv.ret_rms.var.copy()
    idx = post_obs_index(480)
    r = refit_obs_entries(venv, model, _calib_env(9000, 8), 400, idx, np.tile(POST_FLOOR_STD, 4),
                          scene_col=4, min_scenes=3)
    other = np.setdiff1d(np.arange(480), idx)
    np.testing.assert_array_equal(venv.obs_rms.mean[other], mean0[other])
    np.testing.assert_array_equal(venv.obs_rms.var[other], var0[other])
    assert venv.obs_rms.count == count0 and np.array_equal(venv.ret_rms.var, ret0)
    assert np.allclose(r["old_std"], 3.0) and not np.allclose(r["new_std"], 3.0)
    assert 0.0 <= r["clipped_frac"] < 0.05


def test_reinit_input_columns_redraws_only_post_columns_and_their_adam_moments(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    import torch
    from sb3_pair import post_obs_index, reinit_input_columns

    model = _tiny_saved_model(tmp_path, False)
    idx = post_obs_index(480)
    other = np.setdiff1d(np.arange(480), idx)
    before = {}
    for name in ("policy_net", "value_net"):
        layer = getattr(model.policy.mlp_extractor, name)[0]
        st = model.policy.optimizer.state[layer.weight]
        before[name] = (layer.weight.detach().clone(), layer.bias.detach().clone(),
                        st["exp_avg"].clone(), st["exp_avg_sq"].clone())
    r = reinit_input_columns(model, idx, seed=3)
    for name in ("policy_net", "value_net"):
        layer = getattr(model.policy.mlp_extractor, name)[0]
        w0, b0, m0, v0 = before[name]
        st = model.policy.optimizer.state[layer.weight]
        assert torch.equal(layer.weight[:, other], w0[:, other]) and torch.equal(layer.bias, b0)
        assert not torch.equal(layer.weight[:, idx], w0[:, idx])
        assert torch.all(st["exp_avg"][:, idx] == 0) and torch.all(st["exp_avg_sq"][:, idx] == 0)
        assert torch.equal(st["exp_avg"][:, other], m0[:, other])
        old, new, ref = r[name]
        assert abs(new - ref) / ref < 0.2
    p = __import__("subprocess").run(
        [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent", "--task", "onepost",
         "--reinit-post-weights"], capture_output=True, text=True)
    assert p.returncode == 2


def test_near_goal_start_keeps_goal_and_post_and_obeys_the_start_rules():
    rng = np.random.default_rng(0)
    moved = 0
    for _ in range(200):
        sc = op.sample_scene(rng)
        nb = op.near_goal_start(sc, rng)
        assert nb.goal == sc.goal and nb.post == sc.post and nb.radius == sc.radius and nb.label == sc.label
        if nb.start != sc.start:
            moved += 1
            d = np.linalg.norm(np.subtract(nb.start, nb.goal))
            assert op.NEAR_GOAL_DIST[0] - 1e-9 <= d <= op.NEAR_GOAL_DIST[1] + 1e-9
            assert op._post_ok(np.asarray(nb.post), nb.radius, np.asarray(nb.start), np.asarray(nb.goal))
            (x0, x1), (y0, y1) = op.ONEPOST_ARENA
            m = op.SG_WALL_MARGIN
            assert x0 + m <= nb.start[0] <= x1 - m and y0 + m <= nb.start[1] <= y1 - m
    assert moved > 180


def test_training_scene_mix_options():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    def mix(**kw):
        env = PairEnv(3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", **kw)
        labels, near = [], []
        for _ in range(120):
            env.lane.env.reset()  # draws a scene through the patched reset
            sc = env.scene
            labels.append(sc.label == "BLOCKED")
            near.append(np.linalg.norm(np.subtract(sc.start, sc.goal)) <= op.NEAR_GOAL_DIST[1] + 1e-9)
        return np.mean(labels), np.mean(near), env

    b, _, _ = mix(blocked_share=0.0)
    assert b == 0.0
    b, _, _ = mix(blocked_share=1.0)
    assert b == 1.0
    _, n, _ = mix(near_goal_frac=0.5)
    assert 0.3 < n < 0.8  # about half (plus normal draws that happen to be short)
    env = PairEnv(3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", blocked_share=0.1,
                  blocked_share_ramp=1000, lanes=10)
    assert env.current_blocked_share() == pytest.approx(0.1)
    env.decisions = 25  # 25 x 2 x 10 = 500 of 1000 robot-steps
    assert env.current_blocked_share() == pytest.approx(0.3)
    env.decisions = 10_000
    assert env.current_blocked_share() == pytest.approx(0.5)


def test_stall_summary_speed_and_window_use_decisions():
    import importlib.util
    spec = importlib.util.spec_from_file_location("stall", "docs/runs-dec15/one-post-floor/tools/stall.py")
    stall = importlib.util.module_from_spec(spec)
    sys.path.insert(0, "scripts/carry3d")
    spec.loader.exec_module(stall)
    sc = op.Scene((0.0, 0.0), (3.0, 0.0), (1.5, 2.0), 0.3, "CLEAR")
    rec = []
    for t in range(120):  # Bar centre moves 0.1 m/s along x: 0.004 m per 40 ms decision
        x = 0.004 * t
        bar = np.array([x, 0.0, 0.0])
        movers = np.array([[x, -0.54, 0.0], [x, 0.54, 0.0]])
        rec.append((bar, movers, np.zeros((2, 3)), np.zeros(2)))
    acts = np.zeros((120, 2, 3)); acts[-50:] = 1.0
    s = stall.summary(sc, rec, acts)
    assert s["bar_speed"] == pytest.approx(0.1, rel=1e-6)
    assert s["bar_m"] == pytest.approx(3.0 - 0.004 * np.mean(np.arange(70, 120)), rel=1e-6)  # last 50 decisions
    assert np.allclose(s["act"], 1.0)


def test_recurrent_model_evaluates_with_its_own_lstm_state_per_seat(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    from sb3_contrib import RecurrentPPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from sb3_pair import PairEnv, RobotVecEnv
    import onepost_eval as oe
    import sb3_stranger_eval as se

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    venv = VecNormalize(RobotVecEnv(DummyVecEnv([lambda: PairEnv(
        3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)])))
    model = RecurrentPPO("MlpLstmPolicy", venv, n_steps=32, batch_size=32, n_epochs=1, device="cpu", seed=0)
    model.learn(32)
    model.save(tmp_path / "model.zip")
    venv.save(str(tmp_path / "vecnormalize.pkl"))
    agent = se.load(str(tmp_path))
    assert agent.recurrent
    with pytest.raises(ValueError):
        agent.act(np.zeros(480, np.float32))
    seat, other = se.Seat(agent), se.Seat(agent)
    row = np.random.default_rng(0).normal(size=480).astype(np.float32)
    seat.act(row, 1.0)
    s1 = [x.copy() for x in seat._state]
    seat.act(row, 1.0)
    assert any(not np.allclose(a, b) for a, b in zip(s1, seat._state))  # state is carried
    assert other._state is None  # each seat has its own state
    # parity: two Seats step by step against one batched predict with carried state
    rows = np.random.default_rng(1).normal(size=(12, 2, 480)).astype(np.float32)
    seats, state, start = [se.Seat(agent), se.Seat(agent)], None, np.ones(2, bool)
    for t in range(12):
        got = np.stack([seats[e].act(rows[t, e], 1.0) for e in range(2)])
        # the Seats rebuild a 4-frame history from each row's newest frame; give batched predict the same
        own = np.stack([seats[e]._hist.ravel() for e in range(2)])
        want, state = model.predict(venv.normalize_obs(own), state=state, episode_start=start, deterministic=True)
        start = np.zeros(2, bool)
        np.testing.assert_allclose(got, want, atol=1e-6)
    # run_one is deterministic with a carried state, also as @mirror
    sc = op.eval_scenes(2)[0]
    job = ("AA", "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 1, 0)
    for spec in (str(tmp_path), f"{tmp_path}@mirror"):
        oe._init({"A": spec})
        r1, r2 = oe.run_one(job), oe.run_one(job)
        assert (r1["path"], r1["decisions"], r1["outcome"]) == (r2["path"], r2["decisions"], r2["outcome"])
    # the loader keeps plain PPO models plain
    ff = tmp_path / "ff"; ff.mkdir()
    _tiny_saved_model(ff, False)
    plain = se.load(str(ff))
    assert not plain.recurrent
    with pytest.raises(ValueError):
        plain.act_recurrent(np.zeros(480, np.float32), None, True)


def test_no_fail_clawback_reaches_the_env_and_keeps_progress_on_a_crash():
    sys.path.insert(0, "scripts/carry3d")
    from cocarry.doorway_train import doorway_reward
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 2.0, 0.3)
    assert PairEnv(1, 4.8, 0.25, 1.0, task="onepost", start_goal=sg).lane.fail_clawback is True
    assert PairEnv(1, 4.8, 0.25, 1.0, task="onepost", start_goal=sg,
                   fail_clawback=False).lane.fail_clawback is False
    z = np.zeros(2)
    a = np.zeros((2, 3))
    kept = doorway_reward(0.8, 0.8, "collision", z, z, a, a, collision_cost=2.0, fail_clawback=False)
    clawed = doorway_reward(0.8, 0.8, "collision", z, z, a, a, collision_cost=2.0, fail_clawback=True)
    assert kept > clawed
    # a timeout is not a failure: no clawback, no terminal cost, either way
    for flag in (True, False):
        assert doorway_reward(0.8, 0.8, "timeout", z, z, a, a, fail_clawback=flag) == pytest.approx(
            doorway_reward(0.8, 0.8, None, z, z, a, a))


def test_std_floor_clamps_only_from_below(tmp_path):
    sys.path.insert(0, "scripts/carry3d")
    import torch
    from sb3_pair import StdFloor

    model = _tiny_saved_model(tmp_path, False)
    with torch.no_grad():
        model.policy.log_std.copy_(torch.log(torch.tensor([0.01, 0.5, 0.2])))
    cb = StdFloor(0.2)
    cb.init_callback(model)
    cb.on_rollout_start()
    assert np.allclose(model.policy.log_std.exp().detach().numpy(), [0.2, 0.5, 0.2], atol=1e-6)

    class Watch(StdFloor):  # records the spread the policy samples with at every rollout step
        seen = []

        def _on_step(self):
            obs = torch.as_tensor(self.model._last_obs, dtype=torch.float32)
            Watch.seen.append(float(self.model.policy.get_distribution(obs).distribution.stddev.min()))
            return True

    with torch.no_grad():
        model.policy.log_std.fill_(np.log(0.05))
    model.n_epochs = 5
    model.learn(96, callback=Watch(0.6))  # 2 robots x 32 steps: 2 rollouts, an update between
    assert len(Watch.seen) == 64 and min(Watch.seen) >= 0.6 - 1e-6


def test_set_ent_coef_on_warm_start_and_guards(tmp_path):
    import argparse
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import warm_settings_diff

    model = _tiny_saved_model(tmp_path, False)
    args = argparse.Namespace(gamma=model.gamma, n_steps=model.n_steps, ent_coef=0.003,
                              target_kl=model.target_kl, set_ent_coef=False)
    assert warm_settings_diff(model, args) == {"ent_coef": (0.003, 0.0)}
    assert model.ent_coef == 0.0
    args.set_ent_coef = True
    assert warm_settings_diff(model, args) == {} and model.ent_coef == 0.003
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", "/nonexistent"]
    for extra in (["--task", "onepost", "--set-ent-coef"], ["--no-fail-clawback"],
                  ["--task", "onepost", "--no-fail-clawback", "--discounted-shaping"],
                  ["--task", "onepost", "--min-std", "0"], ["--task", "onepost", "--min-std", "nan"],
                  ["--task", "onepost", "--ent-coef", "-0.01"], ["--task", "onepost", "--ent-coef", "inf"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stderr)


def test_onepost_eval_sampling_is_seeded_and_differs_from_the_mean(tmp_path):
    _tiny_saved_model(tmp_path, False)
    sys.path.insert(0, "scripts/carry3d")
    import onepost_eval as oe
    from cocarry import onepost as op

    sc = op.eval_scenes(2)[0]
    job = ("AA", "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 1, 0)
    oe._init({"A": str(tmp_path)})
    det = oe.run_one(job)["path"]
    oe._init({"A": str(tmp_path)}, noise=(0.3, 0))
    assert oe._AGENTS["A"].stochastic
    a, b = oe.run_one(job)["path"], oe.run_one(job)["path"]
    oe._init({"A": str(tmp_path)}, noise=(0.3, 1))
    c = oe.run_one(job)["path"]
    oe._init({"A": str(tmp_path)})  # leave the module deterministic for later tests
    assert a == b and a != det and a != c


def test_sampled_eval_is_labelled_and_guarded(tmp_path):
    import subprocess

    _tiny_saved_model(tmp_path, False)
    base = [sys.executable, "scripts/carry3d/onepost_eval.py", str(tmp_path), str(tmp_path / "e.json"),
            "--modes", "both", "--n", "2", "--workers", "1"]
    for extra in (["--noise-seed", "1"], ["--sample-std", "0.3", "--noise-seed", "-1"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 2, (extra, r.stderr)
    r = subprocess.run(base + ["--sample-std", "0.3", "--noise-seed", "2"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert all(line.startswith(("===", "SAMPLED")) for line in r.stdout.splitlines() if line.strip())
    d = json.loads((tmp_path / "e.json").read_text())
    assert d["sample_std"] == 0.3 and d["noise_seed"] == 2
    plot = [sys.executable, "scripts/carry3d/onepost_plot.py", str(tmp_path / "e.json"), str(tmp_path / "p.png"),
            "--n", "1"]
    assert subprocess.run(plot, capture_output=True, text=True).returncode == 2
    assert subprocess.run(plot + ["--allow-sampled"], capture_output=True, text=True).returncode == 0
    r = subprocess.run(base, capture_output=True, text=True)
    d = json.loads((tmp_path / "e.json").read_text())
    assert r.returncode == 0 and d["sample_std"] is None and d["noise_seed"] is None


def _frame_with(movers, post, radius):
    """A synthetic 120-number frame: Mover xy (Bar frame, m) and a post (centre m, radius m)."""
    from cocarry.env import FRAME_SIZE, POSITION_SCALE

    f = np.zeros(FRAME_SIZE, np.float32)
    f[0:2], f[7:9] = np.asarray(movers[0]) / POSITION_SCALE, np.asarray(movers[1]) / POSITION_SCALE
    f[66:75] = (1, 1, post[0] / POSITION_SCALE, post[1] / POSITION_SCALE, radius / POSITION_SCALE, 0, 0, 0, 0)
    return f


def test_post_edge_distance_is_the_segment_distance():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import post_edge_distance

    m = ((-0.7, 0.0), (0.7, 0.0))
    cases = [((0.0, 2.0), 0.3, 1.7), ((2.7, 0.0), 0.3, 1.7), ((1.0, -1.0), 0.25, float(np.sqrt(1.09) - 0.25)), ((-0.7, 0.5), 0.4, 0.1)]
    frames = np.stack([_frame_with(m, p, r) for p, r, _ in cases])
    np.testing.assert_allclose(post_edge_distance(frames), [d for *_, d in cases], atol=1e-5)


def test_mask_far_post_zeroes_only_far_post_slots_and_commutes_with_mirror():
    sys.path.insert(0, "scripts/carry3d")
    from cocarry.doorway import mirror_doorway_observation
    from cocarry.env import FRAME_SIZE
    from sb3_pair import POST_SLOT, mask_far_post

    rng = np.random.default_rng(0)
    m = ((-0.6, 0.1), (0.7, -0.1))
    near, far = _frame_with(m, (0.0, 1.2), 0.3), _frame_with(m, (0.0, 3.0), 0.3)
    for f in (near, far):
        f[:66] += rng.normal(size=66).astype(np.float32) * 0.1
        f[75:] = rng.normal(size=FRAME_SIZE - 75)
        f[0:2], f[7:9] = np.asarray(m[0]) / 5, np.asarray(m[1]) / 5
    row = np.concatenate([near, far, far, near, [0.37]]).astype(np.float32)  # 4 frames + time left
    out = mask_far_post(row, 1.5)
    assert out[-1] == np.float32(0.37)
    frames, src = out[:-1].reshape(4, FRAME_SIZE), row[:-1].reshape(4, FRAME_SIZE)
    for i, is_far in enumerate((False, True, True, False)):
        np.testing.assert_array_equal(frames[i, POST_SLOT], 0.0 if is_far else src[i, POST_SLOT])
        keep = np.ones(FRAME_SIZE, bool)
        keep[POST_SLOT] = False
        np.testing.assert_array_equal(frames[i, keep], src[i, keep])
    np.testing.assert_array_equal(mask_far_post(row, None), row)
    body = row[:-1].reshape(4, FRAME_SIZE)
    mirrored = mirror_doorway_observation(body).ravel()
    np.testing.assert_allclose(mask_far_post(mirrored, 1.5),
                               mirror_doorway_observation(mask_far_post(body.ravel(), 1.5).reshape(4, FRAME_SIZE)).ravel())


def test_pairenv_post_range_matches_masking_the_plain_observation():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import POST_SLOT, PairEnv, mask_far_post

    for sg, expect_seen in (((0.0, 0.0, 4.0, 0.0, 2.0, 2.5, 0.3), False),   # CLEAR, post far
                            ((0.0, 0.0, 4.0, 0.0, 1.4, 0.0, 0.3), True)):   # post ~0.4 m from the front Mover
        plain = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
        ranged = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, post_range=1.5)
        a, _ = plain.reset()
        b, _ = ranged.reset()
        rng = np.random.default_rng(1)
        for _ in range(15):
            np.testing.assert_array_equal(b, mask_far_post(a, 1.5))
            act = rng.uniform(-1, 1, (2, 3)).astype(np.float32)
            a, *_ = plain.step(act)
            b, *_ = ranged.step(act)
        first = ranged.reset()[0] if False else b
        seen = bool(np.any(first.reshape(2, -1, 120)[:, -1, POST_SLOT.start] == 1.0))
        assert seen == expect_seen


@pytest.fixture(scope="module")
def ranged_run(tmp_path_factory):
    """A real --post-range 1.5 training run through sb3_pair (tiny), with a numbered checkpoint."""
    import subprocess

    out = tmp_path_factory.mktemp("ranged") / "run"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(out), "--task", "onepost",
                        "--post-range", "1.5", "--lanes", "1", "--n-steps", "32", "--batch-size", "32",
                        "--robot-steps", "128", "--checkpoint-every", "64", "--eval-scenes", "1",
                        "--eval-modes", "both", "--both-informed-frac", "1.0"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    return out


def _far_post_row():
    m = ((-0.7, 0.0), (0.7, 0.0))
    return np.concatenate([_frame_with(m, (0.0, 3.0), 0.3)] * 4)


def test_post_range_travels_inside_final_and_numbered_checkpoints(ranged_run, tmp_path):
    """OP-30: copy only model.zip + vecnormalize.pkl (no sidecar) for the final and a numbered checkpoint;
    the evaluator must still apply the range."""
    import shutil

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_pair import POST_RANGE_FILE, mask_far_post, saved_post_range

    assert not (ranged_run / POST_RANGE_FILE).exists()  # no sidecar is written any more
    ck = sorted((ranged_run / "checkpoints").glob("model_*_steps.zip"))
    assert ck, list((ranged_run / "checkpoints").iterdir())
    steps = ck[0].name.split("_")[1]
    final, numbered = tmp_path / "final", tmp_path / "numbered"
    final.mkdir()
    shutil.copy(ranged_run / "model.zip", final / "model.zip")
    shutil.copy(ranged_run / "vecnormalize.pkl", final / "vecnormalize.pkl")
    (numbered / "checkpoints").mkdir(parents=True)
    for name in (f"model_{steps}_steps.zip", f"model_vecnormalize_{steps}_steps.pkl"):
        shutil.copy(ranged_run / "checkpoints" / name, numbered / "checkpoints" / name)
    row = _far_post_row()
    for spec in (str(final), f"{numbered}:{steps}", str(ranged_run), f"{ranged_run}:{steps}"):
        agent = se.load(spec)
        assert agent.post_range == 1.5, spec
        want = agent.model.predict(agent.venv.normalize_obs(mask_far_post(row, 1.5)), deterministic=True)[0]
        np.testing.assert_allclose(agent.act(row), want, atol=1e-6)
    assert saved_post_range(final) == 1.5
    from sb3_pair import saved_clearance_band
    assert saved_clearance_band(final) == (True, None)  # a real run records its band (none here) in the normalizer


def test_post_range_sidecar_warm_start_and_direct_tools(ranged_run, tmp_path):
    import json as _json
    import shutil
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_pair import POST_RANGE_FILE, saved_post_range

    model = _tiny_saved_model(tmp_path, False)  # an old, unrestricted model keeps working
    assert saved_post_range(tmp_path) is None and se.load(str(tmp_path)).post_range is None
    (tmp_path / POST_RANGE_FILE).write_text(_json.dumps({"post_range": 1.5}))  # sidecar disagrees: refused
    with pytest.raises(ValueError, match="disagrees"):
        se.load(str(tmp_path))
    init = tmp_path / "init"
    init.mkdir()
    shutil.copy(ranged_run / "model.zip", init / "model.zip")
    shutil.copy(ranged_run / "vecnormalize.pkl", init / "vecnormalize.pkl")
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "o"), "--task", "onepost"]
    for extra in (["--init-from", str(init)], ["--init-from", str(init), "--post-range", "2.0"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2 and "post range" in r.stderr, (extra, r.stderr[-500:])
    reused = tmp_path / "reused"
    reused.mkdir()
    (reused / POST_RANGE_FILE).write_text(_json.dumps({"post_range": 1.5}))
    for extra in ([], ["--post-range", "1.5"]):  # any sidecar in a fresh output dir is stale
        r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(reused), "--task",
                            "onepost", "--lanes", "1", "--robot-steps", "64"] + extra,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "left from an earlier run" in r.stderr, (extra, r.stderr[-500:])
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_paths.py", str(ranged_run), str(tmp_path / "p.png")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--post-range" in r.stderr, r.stderr[-500:]
    # OP-31: the pre-fix format (plain normalizer + post_range.json sidecar) is refused by both direct tools
    (tmp_path / "checkpoints").mkdir(exist_ok=True)
    model.save(tmp_path / "checkpoints" / "model_64_steps.zip")
    shutil.copy(tmp_path / "vecnormalize.pkl", tmp_path / "checkpoints" / "model_vecnormalize_64_steps.pkl")
    for cmd in (["scripts/carry3d/sb3_paths.py", str(tmp_path), str(tmp_path / "q.png")],
                ["scripts/carry3d/sb3_eval_checkpoint.py", str(tmp_path), "64", str(tmp_path / "e.json")]):
        r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and "--post-range" in r.stderr, (cmd, r.stderr[-500:])
    for flag in (["--post-range", "1.5"], ["--task", "onepost", "--post-range", "0"],
                 ["--task", "onepost", "--post-range", "1.5", "--no-post"]):
        r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x")] + flag,
                           capture_output=True, text=True)
        assert r.returncode == 2, (flag, r.stderr)


def _postmove():
    import importlib.util

    spec = importlib.util.spec_from_file_location("postmove", "docs/runs-dec15/one-post-floor/tools/postmove.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, "scripts/carry3d")
    spec.loader.exec_module(mod)
    return mod


def test_postmove_gate_check_rejects_wrong_provenance_and_outcome_mismatch(tmp_path):
    import json as _json
    import subprocess

    pm = _postmove()
    rows = [{"k": 40, "j": j, "original": j == 0, "success": int(j % 2 == 0),
             "outcome": "success" if j % 2 == 0 else "timeout"} for j in range(3)]
    d = {"spec": "/lab/R:5", "ks": [40], "m": 2, "eval_key": 7, "rows": rows}
    good = {"models": ["/lab/R:5"], "eval_key": 7, "n": 64, "no_post": False, "sample_std": None,
            "rows": [{"k": 40, "mode": "both", "order": "AA", "outcome": "success"}]}
    assert pm.gate_provenance(d, good) == []
    for change in ({"models": ["/lab/OTHER:5"]}, {"eval_key": 8}, {"n": 100}, {"no_post": True},
                   {"sample_std": 0.3}):
        assert pm.gate_provenance(d, {**good, **change}), change  # wrong metadata, identical outcomes
    legacy = {k: v for k, v in d.items() if k != "eval_key"}
    assert pm.gate_provenance(legacy, good) and pm.gate_provenance(legacy, good, legacy_eval_key=7) == []
    tool = "docs/runs-dec15/one-post-floor/tools/postmove.py"
    (tmp_path / "d.json").write_text(_json.dumps(d))
    for name, gate, code in (("good", good, 0), ("wrongkey", {**good, "eval_key": 8}, 1),
                             ("mismatch", {**good, "rows": [{**good["rows"][0], "outcome": "timeout"}]}, 1)):
        (tmp_path / f"{name}.json").write_text(_json.dumps(gate))
        r = subprocess.run([sys.executable, tool, "--tally", str(tmp_path / "d.json"), "--gate",
                            str(tmp_path / f"{name}.json")], capture_output=True, text=True)
        assert r.returncode == code, (name, r.stdout, r.stderr)


def test_clearance_reward_on_real_environment_steps():
    """Stand-in review fix 1: step the real PairEnv (R3 reward settings) with and without --clearance-band 0.30 on
    the same seed and actions: approach, retreat, then drive into the post. Mid-episode the reward difference is
    exactly 2 x the change in lane.clearance; on the crash step it is 0; after the automatic reset the lane's
    clearance is recomputed for the new start; both robots get the same reward through RobotVecEnv."""
    sys.path.insert(0, "scripts/carry3d")
    from stable_baselines3.common.vec_env import DummyVecEnv
    from sb3_pair import PairEnv, RobotVecEnv

    sg = (0.0, 0.0, 4.0, 0.0, 1.3, 0.05, 0.3)
    kw = dict(info_mode="both", task="onepost", start_goal=sg, route_progress=True, trip_progress=True,
              route_margin=0.70, shaping_gamma=0.998)
    plain, clr = PairEnv(5, 4.8, 0.25, 1.0, **kw), PairEnv(5, 4.8, 0.25, 1.0, clearance_band=0.30, **kw)
    plain.reset(); clr.reset()
    fwd, back = np.tile([[1.0, 0.0, 0.0]], (2, 1)), np.tile([[-1.0, 0.0, 0.0]], (2, 1))
    changes, crashed, phase, backed = [], False, "in", 0
    for _ in range(1500):
        # approach until well inside the band, back off for 40 decisions, then drive into the post
        if phase == "in" and clr.lane.clearance < -0.3:
            phase = "back"
        if phase == "back":
            backed += 1
            phase = "crash" if backed > 40 else phase
        a = back if phase == "back" else fwd
        c0 = clr.lane.clearance
        _, rp, tp, _, ip = plain.step(a)
        _, rc, tc, _, ic = clr.step(a)
        assert tp == tc and ip == ic  # the term does not touch physics
        if ic.get("outcome") == "collision":
            assert rc == pytest.approx(rp, abs=1e-9)  # the end neither charges nor refunds
            assert clr.lane.clearance == pytest.approx(clr.lane._clearance())  # recomputed after the reset
            crashed = True
            break
        assert tc is False
        c1 = clr.lane.clearance
        assert rc - rp == pytest.approx(2 * (c1 - c0), abs=1e-6)
        changes.append(c1 - c0)
    assert crashed, "the scripted drive should end in a collision with the post"
    assert min(changes) < -0.01 and max(changes) > 0.01  # both closing in (cost) and backing off (refund) happened
    vec = RobotVecEnv(DummyVecEnv([lambda: PairEnv(5, 4.8, 0.25, 1.0, clearance_band=0.30, **kw)]))
    vec.reset()
    for _ in range(30):
        _, r, _, _ = vec.step(np.tile([1.0, 0.0, 0.0], (2, 1)))
        assert r[0] == r[1]


def test_clearance_band_is_saved_and_checked_on_init_from(tmp_path):
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import saved_clearance_band

    old = tmp_path / "old"
    old.mkdir()
    _tiny_saved_model(old, False)  # a run saved before bands were recorded: unknown, not an error
    assert saved_clearance_band(old) == (False, None)
    run = tmp_path / "run"  # a real tiny run through the CLI records its band in every saved normalizer
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task", "onepost",
                        "--clearance-band", "0.3", "--lanes", "1", "--n-steps", "32", "--batch-size", "32",
                        "--robot-steps", "128", "--checkpoint-every", "64", "--eval-scenes", "1",
                        "--eval-modes", "both", "--both-informed-frac", "1.0"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert saved_clearance_band(run) == (True, 0.3)
    import pickle
    ck = sorted((run / "checkpoints").glob("model_vecnormalize_*_steps.pkl"))
    assert ck and all(vars(pickle.load(open(c, "rb"))).get("clearance_band") == 0.3 for c in ck)
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "o"), "--task", "onepost",
            "--init-from", str(run)]
    for extra in ([], ["--clearance-band", "0.4"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2 and "--clearance-band 0.3" in r.stderr, (extra, r.stderr[-400:])


def test_footprint_range_is_the_same_for_both_robots_and_matches_the_simulator():
    """P9 / OP-32: on the real environment the partner slot is zeros, so the footprint geometry reflects the own
    Mover through the Bar centre. Both robots must get the same distance, equal (within Mover/Bar compliance) to the
    simulator's post-edge distance to the true Mover-Mover segment."""
    sys.path.insert(0, "scripts/carry3d")
    from cocarry.env import FRAME_SIZE
    from sb3_pair import PairEnv, post_edge_distance

    def seg(p, a, b):
        ab = b - a
        t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
        return float(np.linalg.norm(p - (a + t * ab)))

    sg = (0.0, 0.0, 4.0, 0.0, 1.8, 1.0, 0.3)
    env = PairEnv(3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    obs, _ = env.reset()
    ph = env.lane.env
    while not hasattr(ph, "_data"):
        ph = ph.env
    rng = np.random.default_rng(2)
    for _ in range(40):
        latest = [np.asarray(obs[i]).reshape(-1, FRAME_SIZE)[-1] for i in range(2)]
        assert np.all(latest[0][7:14] == 0) and np.all(latest[1][7:14] == 0)  # the zero partner slot (OP-32)
        d = [float(post_edge_distance(f)) for f in latest]
        m = ph._data.xpos[ph._body_ids, :2]
        true = seg(np.array([1.8, 1.0]), m[0], m[1]) - 0.3
        assert d[0] == pytest.approx(d[1], abs=0.02) and d[0] == pytest.approx(true, abs=0.03)
        obs, _, term, trunc, _ = env.step(rng.uniform(-0.3, 0.3, (2, 3)).astype(np.float32))
        assert not (term or trunc)


def test_post_fade_is_smooth_and_pairenv_applies_it():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import POST_SLOT, PairEnv, mask_far_post, post_visibility

    d = np.array([0.0, 0.99, 1.0, 1.5, 2.0, 2.01, 5.0])
    np.testing.assert_allclose(post_visibility(d, 1.5, 1.0), [1, 1, 1, 0.5, 0, 0, 0], atol=1e-6)
    np.testing.assert_array_equal(post_visibility(d, 1.5), [1, 1, 1, 1, 0, 0, 0])
    m = ((-0.6, 0.0), (0.6, 0.0))
    row = np.concatenate([_frame_with(m, (0.0, 0.3 + 1.5), 0.3)] * 4)  # post edge 1.5 m from the Bar
    out = mask_far_post(row, 1.5, 1.0).reshape(4, -1)
    np.testing.assert_allclose(out[:, POST_SLOT], row.reshape(4, -1)[:, POST_SLOT] * 0.5, atol=1e-5)
    sg = (0.0, 0.0, 4.0, 0.0, 1.9, 0.6, 0.3)
    plain = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg)
    faded = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, post_range=1.5, post_fade=1.0)
    a, _ = plain.reset()
    b, _ = faded.reset()
    rng = np.random.default_rng(1)
    partial = False
    for _ in range(60):
        np.testing.assert_allclose(b, mask_far_post(a, 1.5, 1.0), atol=1e-6)
        w = b.reshape(2, -1, 120)[:, -1, POST_SLOT.start]
        partial |= bool(np.any((w > 0.01) & (w < 0.99)))
        act = np.tile([[0.6, 0.0, 0.0]], (2, 1)).astype(np.float32)
        a, *_ = plain.step(act)
        b, *_ = faded.step(act)
    assert partial, "the drive should pass through the fade band"


def test_post_sense_versions_and_cli_guards(tmp_path):
    import pickle
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_pair import mask_far_post, vecnorm_post_sense

    class V:  # stands in for an unpickled normalizer's attribute dict
        pass

    v1, v2, v0 = V(), V(), V()
    v1.post_range, v1.post_range_version = 1.5, 1
    v2.post_range, v2.post_fade, v2.post_range_version = 1.5, 1.0, 2
    assert vecnorm_post_sense(v0) == (None, 0.0, "footprint")
    assert vecnorm_post_sense(v1) == (1.5, 0.0, "half")  # the OPq8_rng runs keep what they trained with
    assert vecnorm_post_sense(v2) == (1.5, 1.0, "footprint")
    run = tmp_path / "run"  # a real tiny faded run: the evaluator applies range, fade and geometry
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task", "onepost",
                        "--post-range", "1.5", "--post-fade", "1.0", "--lanes", "1", "--n-steps", "32",
                        "--batch-size", "32", "--robot-steps", "64", "--eval-scenes", "1", "--eval-modes", "both",
                        "--both-informed-frac", "1.0"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    agent = se.load(str(run))
    assert (agent.post_range, agent.post_fade, agent.post_geometry) == (1.5, 1.0, "footprint")
    m = ((-0.6, 0.0), (0.6, 0.0))
    row = np.concatenate([_frame_with(m, (0.0, 2.1), 0.3)] * 4)
    want = agent.model.predict(agent.venv.normalize_obs(mask_far_post(row, 1.5, 1.0)), deterministic=True)[0]
    np.testing.assert_allclose(agent.act(row), want, atol=1e-6)
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x"), "--task", "onepost"]
    for extra in (["--post-fade", "1.0"], ["--post-range", "1.5", "--post-fade", "3.0"],
                  ["--init-from", str(run), "--post-range", "1.5"],  # fade differs
                  ["--use-sde", "--min-std", "0.2"], ["--sde-sample-freq", "25"], ["--use-sde", "--symmetric"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, (extra, r.stderr[-400:])


def test_gsde_run_trains_and_saves(tmp_path):
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se

    run = tmp_path / "sde"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task", "onepost",
                        "--use-sde", "--sde-sample-freq", "25", "--lanes", "1", "--n-steps", "64",
                        "--batch-size", "64", "--robot-steps", "256", "--eval-scenes", "1", "--eval-modes", "both",
                        "--both-informed-frac", "1.0"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    agent = se.load(str(run))
    assert agent.model.use_sde and agent.model.sde_sample_freq == 25
    row = np.zeros(agent.venv.obs_rms.mean.shape, np.float32)
    np.testing.assert_array_equal(agent.act(row), agent.act(row))  # evaluation stays deterministic
    # the initial spread on real observations is about 1 (SB3's default log_std_init 0 gives about 10)
    from sb3_pair import PairEnv
    obs, _ = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost").reset(seed=3)
    import torch as th
    with th.no_grad():
        dist = agent.model.policy.get_distribution(th.as_tensor(agent.venv.normalize_obs(obs), dtype=th.float32))
        std = dist.distribution.stddev.numpy()
    assert 0.3 < float(np.median(std)) < 3.0, std
    bad = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(run), str(tmp_path / "e.json"),
                          "--n", "2", "--sample-std", "0.3"], capture_output=True, text=True, timeout=600)
    assert bad.returncode != 0 and "gSDE" in bad.stderr


def test_action_hold_equals_repeated_plain_steps_and_rebuilds_history():
    """P4: one held step = K plain env decisions with the same action (summed reward, same physics), stopping at an
    episode end; the observation history is one frame per policy step, as the evaluators' Seat builds it."""
    sys.path.insert(0, "scripts/carry3d")
    from cocarry.env import FRAME_SIZE
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 1.3, 0.05, 0.3)
    kw = dict(info_mode="both", task="onepost", start_goal=sg, route_progress=True, trip_progress=True,
              route_margin=0.70)
    plain, held = PairEnv(5, 4.8, 0.25, 1.0, **kw), PairEnv(5, 4.8, 0.25, 1.0, action_hold=4, **kw)
    a0, _ = plain.reset()
    b0, _ = held.reset()
    np.testing.assert_array_equal(a0, b0)  # first frame repeated 4 times in both
    rng = np.random.default_rng(0)
    latest, ended = [b0.reshape(2, -1, FRAME_SIZE)[:, -1]], False
    for _ in range(200):
        act = np.clip(rng.normal(0.4, 0.3, (2, 3)), -1, 1).astype(np.float32)
        total, out = 0.0, None
        for _ in range(4):
            a, r, term, trunc, info = plain.step(act)
            total += r
            if term or trunc:
                out = info["outcome"]
                break
        b, rb, tb, trb, ib = held.step(act)
        assert rb == pytest.approx(total, abs=1e-9) and (tb, trb) == (term, trunc) and ib.get("outcome") == out
        if term or trunc:
            ended = True
            break
        np.testing.assert_array_equal(b.reshape(2, -1, FRAME_SIZE)[:, -1], a.reshape(2, -1, FRAME_SIZE)[:, -1])
        latest.append(b.reshape(2, -1, FRAME_SIZE)[:, -1])
        want = np.stack(([latest[0]] * 4 + latest)[-4:], axis=1).reshape(2, -1)  # last 4 policy-step frames
        np.testing.assert_array_equal(b, want)
    assert ended, "the drive should end the episode inside a hold"


def test_action_hold_run_is_saved_and_replayed_by_onepost_eval(tmp_path):
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import onepost_eval as oe
    import sb3_stranger_eval as se

    run = tmp_path / "hold"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task", "onepost",
                        "--action-hold", "4", "--lanes", "1", "--n-steps", "32", "--batch-size", "32",
                        "--robot-steps", "64", "--eval-scenes", "1", "--eval-modes", "both",
                        "--both-informed-frac", "1.0"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert se.load(str(run)).action_hold == 4
    oe._init({"A": str(run)})
    sc = op.eval_scenes(4)[0]
    row = oe.run_one(("AA", "both", 0, (sc.start, sc.goal, sc.post, sc.radius, sc.label), 7, 0))
    assert row["decisions"] <= op.MAX_DECISIONS // 4 + 1  # policy steps, 4 env decisions each
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x"), "--task", "onepost"]
    for extra in (["--action-hold", "1", "--init-from", str(run)], ["--action-hold", "4", "--time-obs"],
                  ["--action-hold", "40"], ["--action-hold", "4", "--frame-history", "8"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, (extra, r.stderr[-400:])
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_paths.py", str(run), str(tmp_path / "p.png")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--action-hold" in r.stderr


def test_route_clamp_keeps_start_and_goal_outside_and_goal_potential_zero():
    """S6: over thousands of training BLOCKED scenes at margin 0.85 (and with --route-body), the capped
    radius keeps start and goal outside the disk; the route length is 0 at the goal and grows when leaving it."""
    from cocarry import onepost as op

    rng = np.random.default_rng(5)
    binds = {"m085": 0, "body": 0}
    n = 3000
    for _ in range(n):
        sc = op.sample_scene(rng, 1.0)
        assert sc.label == "BLOCKED"
        c, s, g = (np.asarray(v) for v in (sc.post, sc.start, sc.goal))
        cap = min(np.linalg.norm(g - c), np.linalg.norm(s - c)) - 0.05
        for key, wide in (("m085", sc.radius + 0.85), ("body", sc.radius + 0.10 + 0.68)):
            radius = min(wide, cap)
            binds[key] += wide > cap
            assert np.linalg.norm(g - c) > radius and np.linalg.norm(s - c) > radius
            assert op.route_distance(g, g, c, radius) == 0.0
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                p = g + 0.03 * np.array([np.cos(ang), np.sin(ang)])
                assert op.route_distance(p, g, c, radius) > 0.0
    print("clamp binds", {k: f"{v}/{n}" for k, v in binds.items()})
    # binds when the goal or the start is within r + 0.90 (about 15% each, about a third together)
    assert 0.20 < binds["m085"] / n < 0.45


def _scene_with_goal_near_post():
    """A BLOCKED training scene whose goal lies inside the post's 0.85 m margin disk."""
    from cocarry import onepost as op

    rng = np.random.default_rng(11)
    while True:
        sc = op.sample_scene(rng, 1.0)
        if np.linalg.norm(np.subtract(sc.goal, sc.post)) < sc.radius + 0.85 - 0.05:
            return sc


def test_route_clamp_in_the_real_env_reset_step_end_and_autoreset():
    sys.path.insert(0, "scripts/carry3d")
    from cocarry import onepost as op
    from sb3_pair import PairEnv

    sc = _scene_with_goal_near_post()
    kw = dict(info_mode="both", task="onepost", start_goal=sc.as_tuple(), route_progress=True,
              trip_progress=True, route_margin=0.85)
    plain, clamped = PairEnv(5, 4.8, 0.25, 1.0, **kw), PairEnv(5, 4.8, 0.25, 1.0, route_clamp=True, **kw)
    plain.reset(), clamped.reset()
    assert plain.lane.route_cap == np.inf
    c, g = np.asarray(sc.post), np.asarray(sc.goal)
    bar = clamped.lane.env.telemetry().bar_pose[:2]
    want = min(np.linalg.norm(g - c), np.linalg.norm(bar - c)) - 0.05
    assert clamped.lane.route_cap == pytest.approx(want)
    assert clamped.lane._route_radius(bar, 0.0) == pytest.approx(want)
    assert want < sc.radius + 0.85
    # unclamped, the goal itself reads a positive route length; clamped, it is 0
    assert plain.lane._route_length(g) > 0.01
    assert clamped.lane._route_length(g) == 0.0
    # the potential after each step is the state function of the Bar pose, capped radius included
    rng = np.random.default_rng(0)
    for _ in range(30):
        clamped.step(np.clip(rng.normal(0.3, 0.3, (2, 3)), -1, 1).astype(np.float32))
        pose = clamped.lane.env.telemetry().bar_pose
        assert clamped.lane.potential == pytest.approx(
            clamped.lane._potential(pose[:2], clamped.lane.env.doorway_width, float(pose[2])))
    # snapshot keeps the cap
    st = clamped.lane.get_state()
    clamped.lane.route_cap = 99.0
    clamped.lane.set_state(st)
    assert clamped.lane.route_cap == pytest.approx(want)
    # episode end then auto-reset into a sampled scene: the cap is recomputed for the new scene
    rand = PairEnv(9, 4.8, 0.25, 1.0, info_mode="both", task="onepost", route_progress=True, trip_progress=True,
                   route_margin=0.85, route_clamp=True, blocked_share=1.0)
    rand.reset()
    rand.lane.env.env.max_steps = rand.lane.env.env._step_count + 3
    for _ in range(10):
        *_, term, trunc, info = rand.step(np.zeros((2, 3), np.float32))
        if term or trunc:
            break
    assert term or trunc
    sc2 = rand.scene
    bar2 = rand.lane.env.telemetry().bar_pose[:2]
    c2 = np.asarray(sc2.post)
    assert rand.lane.route_cap == pytest.approx(
        min(np.linalg.norm(np.asarray(sc2.goal) - c2), np.linalg.norm(bar2 - c2)) - 0.05)
    assert op.route_distance(sc2.goal, sc2.goal, c2, rand.lane._route_radius(bar2, 0.0)) == 0.0


def test_route_body_radius_follows_the_bar_and_stays_a_state_potential():
    sys.path.insert(0, "scripts/carry3d")
    from cocarry import onepost as op
    from sb3_pair import PairEnv

    # the extent: 0.68 side-on (post along the Bar's long axis, local y), 0.14 lengthwise
    assert op.body_extent_toward((0, 0), 0.0, (0, 2)) == pytest.approx(0.68)
    assert op.body_extent_toward((0, 0), 0.0, (2, 0)) == pytest.approx(0.14)
    assert op.body_extent_toward((0, 0), np.pi, (0, 2)) == pytest.approx(0.68)  # same body turned half round
    sc = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.0), 0.3, "BLOCKED")
    kw = dict(info_mode="both", task="onepost", start_goal=sc.as_tuple(), route_progress=True, trip_progress=True)
    env = PairEnv(5, 4.8, 0.25, 1.0, route_body=True, **kw)
    env.reset()
    lane = env.lane
    xy = np.array([1.0, 0.0])
    # heading for the post (+x) with the Bar across x (yaw 0: long axis along y) is the narrow way: radius 0.3+0.10+0.14
    assert lane._route_radius(xy, 0.0) == pytest.approx(min(0.54, lane.route_cap))
    assert lane._route_radius(xy, np.pi / 2) == pytest.approx(min(0.3 + 0.10 + 0.68, lane.route_cap))
    # a full turn in place returns the same potential (a function of the pose only), so spinning earns 0 net
    phis = [lane._potential(xy, 4.8, yaw) for yaw in np.linspace(0, 2 * np.pi, 9)]
    assert phis[0] == pytest.approx(phis[-1]) and max(phis) > min(phis)
    # real steps: turning in place (same turn command at both ends) changes the potential, and the
    # potential is always the state function of the current pose
    for _ in range(60):
        env.step(np.array([[0, 0, 1.0], [0, 0, 1.0]], np.float32))
        pose = lane.env.telemetry().bar_pose
        assert lane.potential == pytest.approx(lane._potential(pose[:2], 4.8, float(pose[2])))
    assert abs(lane.env.telemetry().bar_pose[2]) > 0.3
    with pytest.raises(ValueError):
        lane._route_length(xy)  # route_body without a yaw is refused


def test_route_clamp_and_body_cli_guards(tmp_path):
    import subprocess

    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x"), "--task", "onepost",
            "--robot-steps", "64"]
    for extra, msg in ((["--route-clamp"], "need"), (["--route-body", "--route-progress", "--route-margin", "0.7"],
                                                       "not used")):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode != 0 and msg in r.stderr, r.stderr[-500:]


def test_pass_bonus_paid_once_when_the_bar_gets_past_the_post_and_kept():
    """Clean-pass bonus on real steps: the same actions in two envs differ by exactly the bonus, once,
    at the first decision whose Bar centre is past the post along the start->goal line; the flag
    clears at the episode end; CLEAR (here: 'given') scenes and failures never pay."""
    import dataclasses as dc

    sys.path.insert(0, "scripts/carry3d")
    from cocarry import onepost as op
    from sb3_pair import PairEnv

    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 1.2, 0.3)  # post beside the straight line: a side-on carry passes it
    kw = dict(info_mode="both", task="onepost", start_goal=sg, route_progress=True, trip_progress=True,
              route_margin=0.70)
    plain, bonus = PairEnv(5, 4.8, 0.25, 1.0, **kw), PairEnv(5, 4.8, 0.25, 1.0, pass_bonus=5.0, **kw)
    plain.reset(), bonus.reset()
    # a scene not labelled BLOCKED never pays: run a few steps first
    for _ in range(3):
        a = np.array([[1.0, 0, 0], [1.0, 0, 0]], np.float32)
        assert plain.step(a)[1] == bonus.step(a)[1]
    bonus.scene = dc.replace(bonus.scene, label="BLOCKED")
    diffs, xs = [], []
    for _ in range(200):
        a = np.array([[1.0, 0, 0], [1.0, 0, 0]], np.float32)
        _, r0, t0, u0, _ = plain.step(a)
        _, r1, t1, u1, _ = bonus.step(a)
        diffs.append(r1 - r0)
        xs.append(float(bonus.last_bar_xy[0]))
        assert (t0, u0) == (t1, u1)
        if t0 or u0:
            break
    diffs = np.asarray(diffs)
    paid = np.flatnonzero(np.abs(diffs) > 1e-9)
    assert len(paid) == 1 and diffs[paid[0]] == pytest.approx(5.0)
    assert xs[paid[0]] >= 2.0 and (paid[0] == 0 or xs[paid[0] - 1] < 2.0)
    assert bonus.passed_post or t1 or u1
    # the flag clears at an episode end
    bonus.lane.env.env.max_steps = bonus.lane.env.env._step_count + 2
    for _ in range(5):
        *_, term, trunc, _ = bonus.step(np.zeros((2, 3), np.float32))
        if term or trunc:
            break
    assert (term or trunc) and not bonus.passed_post
    # a failing step never pays
    bonus.passed_post = False
    assert bonus._pass_bonus(op.Scene((0, 0), (4, 0), (2, 1.2), 0.3, "BLOCKED"), "collision") == 0.0


def test_near_post_start_geometry_over_many_blocked_scenes():
    from cocarry import onepost as op
    from cocarry.env import GRASP_OFFSET, MOVER_RADIUS

    rng = np.random.default_rng(3)
    found, n = 0, 2000
    for _ in range(n):
        sc = op.sample_scene(rng, 1.0)
        out = op.near_post_start(sc, rng)
        if out is None:
            continue
        found += 1
        new, yaw = out
        assert (new.goal, new.post, new.radius, new.label) == (sc.goal, sc.post, sc.radius, "BLOCKED")
        along, lat = op.line_frame(sc, np.asarray([new.start, sc.post]))
        gap = along[1] - along[0] - sc.radius
        assert 0.6 - 1e-9 <= gap <= 1.5 + 1e-9 and abs(lat[0] - lat[1]) <= 0.3 + 1e-9
        assert -np.pi / 2 <= yaw < np.pi / 2
        ax = np.array([-np.sin(yaw), np.cos(yaw)])
        m = np.asarray(new.start) + np.outer([-GRASP_OFFSET, GRASP_OFFSET], ax)
        assert op.segment_distance(sc.post, m[0], m[1]) >= sc.radius + MOVER_RADIUS + 0.05 - 1e-9
    assert found / n > 0.95


def test_near_post_starts_in_the_real_env_fade_and_leave_scene_draws_alone():
    sys.path.insert(0, "scripts/carry3d")
    from cocarry import onepost as op
    from sb3_pair import PairEnv

    kw = dict(info_mode="both", task="onepost", route_progress=True, trip_progress=True, route_margin=0.70,
              blocked_share=1.0)
    plain = PairEnv(21, 4.8, 0.25, 1.0, **kw)
    prac = PairEnv(21, 4.8, 0.25, 1.0, near_post_frac=0.99, near_post_fade=10**12, **kw)
    plain.reset(), prac.reset()
    seen = 0
    for ep in range(6):
        assert (prac.scene.goal, prac.scene.post, prac.scene.radius) == \
            (plain.scene.goal, plain.scene.post, plain.scene.radius)  # the same scene draws
        if prac.scene.start != plain.scene.start:
            seen += 1
            pose = prac.lane.env.telemetry().bar_pose
            np.testing.assert_allclose(pose[:2], prac.scene.start, atol=1e-6)
            along, _ = op.line_frame(plain.scene, np.asarray([prac.scene.start, prac.scene.post]))
            assert 0.6 - 1e-6 <= along[1] - along[0] - prac.scene.radius <= 1.5 + 1e-6
            # the potential's trip scale is this practice start's own route length
            assert prac.lane.trip_scale == pytest.approx(max(prac.lane._route_length(pose[:2], float(pose[2])), 0.25))
        # standing still for a few decisions: no contact at the start, then force an end -> auto-reset
        for _ in range(5):
            *_, term, trunc, info = prac.step(np.zeros((2, 3), np.float32))
            assert not term, info
        for env in (plain, prac):
            env.lane.env.env.max_steps = env.lane.env.env._step_count + 1
            for _ in range(3):
                *_, term, trunc, _ = env.step(np.zeros((2, 3), np.float32))
                if term or trunc:
                    break
            assert trunc
    assert seen >= 4 and prac.near_post_starts == seen + int(prac.scene.start != plain.scene.start)  # + the last auto-reset
    # the share fades to 0
    prac.near_post_fade, prac.decisions = 1000, 10**6
    assert prac.current_near_post_share() == 0.0
    prac.decisions = 0
    assert prac.current_near_post_share() == pytest.approx(0.99)


def test_start_yaw_full_and_near_goal_fade_in_the_real_env():
    """Training-only start options: --start-yaw-full draws the start angle in [-90, 90) degrees (same single draw,
    so the scenes are unchanged); given scenes (eval) keep the narrow angle; --near-goal-fade fades the share."""
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    kw = dict(info_mode="both", task="onepost", route_progress=True, trip_progress=True, route_margin=0.70)
    narrow, wide = PairEnv(31, 4.8, 0.25, 1.0, **kw), PairEnv(31, 4.8, 0.25, 1.0, start_yaw_full=True, **kw)
    narrow.reset(), wide.reset()
    yaws = []
    for _ in range(12):
        assert (wide.scene.start, wide.scene.goal, wide.scene.post) == (narrow.scene.start, narrow.scene.goal,
                                                                         narrow.scene.post)
        y0 = float(narrow.lane.env.telemetry().bar_pose[2])
        y1 = float(wide.lane.env.telemetry().bar_pose[2])
        assert abs(y0) <= np.deg2rad(5) + 1e-6
        assert y1 == pytest.approx(y0 * 18.0, abs=1e-5)  # the same uniform draw, scaled from 5 to 90 degrees
        yaws.append(y1)
        for env in (narrow, wide):  # no contact at the start, then end the episode -> auto-reset
            *_, term, _, info = env.step(np.zeros((2, 3), np.float32))
            assert not term, info
            env.lane.env.env.max_steps = env.lane.env.env._step_count + 1
            for _ in range(3):
                *_, term, trunc, _ = env.step(np.zeros((2, 3), np.float32))
                if term or trunc:
                    break
            assert trunc
    assert max(np.abs(yaws)) > np.deg2rad(30)
    # a given (eval) scene keeps the narrow angle
    sg = (0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 0.3)
    ev = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=sg, start_yaw_full=True)
    ev.reset()
    assert abs(float(ev.lane.env.telemetry().bar_pose[2])) <= np.deg2rad(5) + 1e-6
    # the near-goal share fades linearly
    fade = PairEnv(7, 4.8, 0.25, 1.0, near_goal_frac=0.6, near_goal_fade=1000, **kw)
    assert fade.current_near_goal_share() == pytest.approx(0.6 * (1 - min(1, fade.decisions * 2 / 1000)))
    fade.decisions = 250
    assert fade.current_near_goal_share() == pytest.approx(0.3)
    fade.decisions = 10**6
    assert fade.current_near_goal_share() == 0.0
    const = PairEnv(7, 4.8, 0.25, 1.0, near_goal_frac=0.6, **kw)
    const.decisions = 10**6
    assert const.current_near_goal_share() == pytest.approx(0.6)


def test_route_width_uses_the_width_across_travel_and_stays_a_state_potential():
    sys.path.insert(0, "scripts/carry3d")
    from cocarry import onepost as op
    from sb3_pair import PairEnv

    # lengthwise toward the goal (long axis = local y along +x: yaw -90 deg) is narrow; side-on (yaw 0) is wide
    assert op.body_halfwidth_across((0, 0), -np.pi / 2, (4, 0)) == pytest.approx(0.14)
    assert op.body_halfwidth_across((0, 0), 0.0, (4, 0)) == pytest.approx(0.68)
    assert op.body_halfwidth_across((0, 0), np.pi / 2, (4, 0)) == pytest.approx(0.14)
    sc = op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.0), 0.3, "BLOCKED")
    kw = dict(info_mode="both", task="onepost", start_goal=sc.as_tuple(), route_progress=True, trip_progress=True)
    env = PairEnv(5, 4.8, 0.25, 1.0, route_width=True, **kw)
    env.reset()
    lane = env.lane
    xy = np.array([1.0, 0.0])
    assert lane._route_radius(xy, -np.pi / 2) == pytest.approx(min(0.3 + 0.10 + 0.14, lane.route_cap))
    assert lane._route_radius(xy, 0.0) == pytest.approx(min(0.3 + 0.10 + 0.68, lane.route_cap))
    # a lengthwise Bar is credited with a shorter remaining route (more progress) than a side-on Bar
    assert lane._route_length(xy, -np.pi / 2) < lane._route_length(xy, 0.0)
    phis = [lane._potential(xy, 4.8, yaw) for yaw in np.linspace(0, 2 * np.pi, 9)]
    assert phis[0] == pytest.approx(phis[-1]) and max(phis) > min(phis)
    for _ in range(40):  # real steps (turning in place): the potential is the state function of the pose
        env.step(np.array([[0, 0, 1.0], [0, 0, 1.0]], np.float32))
        pose = lane.env.telemetry().bar_pose
        assert lane.potential == pytest.approx(lane._potential(pose[:2], 4.8, float(pose[2])))
    with pytest.raises(ValueError):
        PairEnv(5, 4.8, 0.25, 1.0, route_width=True, route_body=True, **kw)
# ---- post ladder (--post-ladder) and failure replay (--fail-replay): training-only scene options ----

# sample_scene(default_rng(0)) x 4 at f53d25a (before radius_range / blocked_offset_limit), as_tuple rounded
GOLDEN_SCENES_F53D25A = [
    (0.618720283, -2.754158856, -0.900834187, 1.879621435, 2.462255186, 0.99484413, 0.432551115),
    (-0.798486548, 1.377932679, 0.053933724, 2.179073534, 1.102025183, -0.346625312, 0.358292244),
    (-0.254300341, 1.023746488, 2.883137069, 0.692310669, 1.38093906, 0.726309978, 0.326735511),
    (4.336927006, 2.604261096, 1.14677118, 0.429178984, 2.383606418, 1.395813296, 0.314373878)]


def _drive(env, target, speed=0.8):
    """One decision pushing the Bar centre toward `target` (world xy): Bar-frame actions, no turn."""
    pose = env.lane.env.telemetry().bar_pose
    d = np.asarray(target, float) - pose[:2]
    d = d / max(np.linalg.norm(d), 1e-9) * speed
    c, s = np.cos(pose[2]), np.sin(pose[2])
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])  # R(-yaw) d
    return env.step(np.tile(np.array([local[0], local[1], 0.0], np.float32), (2, 1)))


def _end_by_timeout(env):
    """Force a timeout now (real step), then restore the normal limit for the next episode."""
    inner = env.lane.env.env
    keep, inner.max_steps = inner.max_steps, inner._step_count + 1
    try:
        for _ in range(3):
            *_, term, trunc, info = env.step(np.zeros((2, 3), np.float32))
            if term or trunc:
                assert info["outcome"] == "timeout"
                return info
        raise AssertionError("no episode end")
    finally:
        inner.max_steps = keep


def test_default_scene_stream_is_unchanged():
    """Flags off: sample_scene draws exactly what f53d25a drew, and PairEnv's training scenes are the
    seed-7 stream (scene, then yaw) whatever new option is merely available (fail replay with an empty
    queue draws nothing extra)."""
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    rng = np.random.default_rng(0)
    got = [tuple(round(v, 9) for v in op.sample_scene(rng).as_tuple()) for _ in range(4)]
    assert got == GOLDEN_SCENES_F53D25A
    rng = np.random.default_rng(1)
    a = [op.sample_scene(rng) for _ in range(20)]
    rng = np.random.default_rng(1)
    assert a == [op.sample_scene(rng, op.BLOCKED_FRAC, op.POST_RADIUS) for _ in range(20)]
    plain = PairEnv(3, 4.8, 0.25, 1.0, info_mode="both", task="onepost")
    replay = PairEnv(3, 4.8, 0.25, 1.0, info_mode="both", task="onepost", fail_replay=0.5)
    goal_rng = np.random.default_rng(np.random.SeedSequence([3, 7]))
    for ep in range(4):
        want = op.sample_scene(goal_rng, op.BLOCKED_FRAC)
        yaw = float(np.deg2rad(goal_rng.uniform(-5, 5)))
        for env in (plain, replay):
            assert env.scene == want and env.scene_yaw == yaw
            assert float(env.lane.env.telemetry().bar_pose[2]) == pytest.approx(yaw, abs=1e-6)
            _end_by_timeout(env)
    assert replay.replay_tries == 0 and replay.replay_queue == []


def test_ladder_ranges_and_thin_blocked_scenes():
    from cocarry.env import MOVER_RADIUS

    ranges = [op.ladder_radius_range(k) for k in range(op.LADDER_RUNGS)]
    assert ranges[0] == pytest.approx(op.LADDER_THIN) and ranges[-1] == op.POST_RADIUS
    assert all(b[0] > a[0] and b[1] > a[1] for a, b in zip(ranges, ranges[1:]))
    with pytest.raises(ValueError):
        op.ladder_radius_range(op.LADDER_RUNGS)
    # offset limit: normal posts unchanged; thin posts keep normal metres up to body contact
    for r in (0.25, 0.3, 0.45):
        assert op.blocked_offset_limit(r) == op.BLOCKED_OFFSET * r
    assert op.blocked_offset_limit(0.05) == pytest.approx(0.19)
    assert op.blocked_offset_limit(0.10) == pytest.approx(0.24)
    rng = np.random.default_rng(4)
    off_line = 0
    for _ in range(400):
        sc = op.sample_scene(rng, 1.0, ranges[0])
        assert sc.label == "BLOCKED" and ranges[0][0] <= sc.radius <= ranges[0][1]
        along, lat = op.line_frame(sc, np.asarray(sc.post)[None])
        assert 0 < along[0] < sc.trip
        # a straight lengthwise carry (Mover discs MOVER_RADIUS wide) along the line still hits the post
        assert abs(lat[0]) <= sc.radius + MOVER_RADIUS + 1e-9
        off_line += abs(lat[0]) > sc.radius  # ... though the Bar centre line itself often misses it
    assert off_line > 100


def test_post_ladder_rung_climbs_on_the_shared_window_only(capsys):
    """Real lanes (two PairEnvs in one vector env, as SubprocVecEnv lanes would be): real timeouts at rung 0
    fill the shared window with failures; the rung moves only once the window of rung-0 episodes reaches 80%;
    episodes reported with another rung do not count; every lane gets the new rung and draws its next scene
    (BLOCKED) from the new range; the last rung is the normal radius range and the ladder stops there."""
    sys.path.insert(0, "scripts/carry3d")
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from sb3_pair import LadderCallback, PairEnv, RobotVecEnv

    def make(i):
        return lambda: PairEnv(40 + i, 4.8, 0.25, 1.0, info_mode="both", task="onepost", post_ladder=True)

    robots = RobotVecEnv(DummyVecEnv([make(0), make(1)]))
    robots.reset()
    lanes = robots.pairs.envs
    for env in lanes:
        assert env.scene.label == "BLOCKED" and env.scene_rung == 0
        assert op.LADDER_THIN[0] <= env.scene.radius <= op.LADDER_THIN[1]
    cb = LadderCallback(robots.pairs, window=10)
    cb.num_timesteps = 0
    ends = 0
    keep = lanes[0].lane.env.env.max_steps
    while ends < 10:  # real timeouts from both lanes
        for env in lanes:
            env.lane.env.env.max_steps = env.lane.env.env._step_count + 1
        _, _, dones, infos = robots.step(np.zeros((4, 3), np.float32))
        for env in lanes:
            env.lane.env.env.max_steps = keep
        assert all(i["ladder_rung"] == 0 for i in infos if "outcome" in i)
        ends += sum("outcome" in i for i in infos)
        cb.locals = {"infos": infos}
        cb._on_step()
    assert cb.rung == 0 and cb.window_success() == 0.0 and len(cb.recent) == 10
    win = {"outcome": "success", "ladder_rung": 0}
    for _ in range(7):
        cb.locals = {"infos": [win, {}]}
        cb._on_step()
    assert cb.rung == 0 and cb.window_success() == pytest.approx(0.7)
    cb.locals = {"infos": [{"outcome": "success", "ladder_rung": 3}]}  # another rung: ignored
    cb._on_step()
    assert cb.rung == 0 and cb.window_success() == pytest.approx(0.7)
    cb.locals = {"infos": [win]}
    cb._on_step()
    assert cb.rung == 1 and len(cb.recent) == 0 and cb.changes[-1][1:] == (1, pytest.approx(0.8))
    assert "post ladder: rung 1" in capsys.readouterr().out
    assert [env.ladder_rung for env in lanes] == [1, 1]
    for env in lanes:
        assert env.scene_rung == 0  # the scene in progress keeps its rung
        info = _end_by_timeout(env)
        assert info["ladder_rung"] == 0
        lo, hi = op.ladder_radius_range(1)
        assert env.scene_rung == 1 and lo <= env.scene.radius <= hi and env.scene.label == "BLOCKED"
    for rung in range(1, op.LADDER_RUNGS - 1):
        cb.locals = {"infos": [{"outcome": "success", "ladder_rung": rung}] * 10}
        cb._on_step()
    assert cb.rung == op.LADDER_RUNGS - 1
    cb.locals = {"infos": [{"outcome": "success", "ladder_rung": cb.rung}] * 20}
    cb._on_step()
    assert cb.rung == op.LADDER_RUNGS - 1  # no rung past the normal range
    for env in lanes:
        _end_by_timeout(env)
        assert op.POST_RADIUS[0] <= env.scene.radius <= op.POST_RADIUS[1] and env.scene.label == "BLOCKED"
        along, lat = op.line_frame(env.scene, np.asarray(env.scene.post)[None])
        assert abs(lat[0]) <= env.scene.radius + 1e-9  # last rung: the normal BLOCKED rule
    # the push reaches separate lane processes
    sub = SubprocVecEnv([make(0), make(1)])
    try:
        cb2 = LadderCallback(sub, window=10)
        cb2.num_timesteps = 0
        cb2.locals = {"infos": [win] * 10}
        cb2._on_step()
        assert sub.get_attr("ladder_rung") == [1, 1]
    finally:
        sub.close()
    with pytest.raises(ValueError):
        PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost").set_ladder_rung(1)
    with pytest.raises(ValueError):
        PairEnv(1, 4.8, 0.25, 1.0, info_mode="both", task="onepost", start_goal=(0, 0, 4, 0, 2, 0, 0.3),
                post_ladder=True)


def test_fail_replay_redraws_a_crashed_scene_until_it_is_passed():
    """Real env: drive into the post (collision) -> the scene is queued and redrawn at a later reset with the
    same start, yaw, goal, post and radius; a try that times out without passing keeps it; a clean passage
    past the post empties the queue. The base scene stream is not disturbed (a non-replayed reset is the
    plain env's scene)."""
    sys.path.insert(0, "scripts/carry3d")
    import sb3_pair
    from sb3_pair import PairEnv

    kw = dict(info_mode="both", task="onepost", blocked_share=1.0)
    env, plain = PairEnv(11, 4.8, 0.25, 1.0, fail_replay=0.99, **kw), PairEnv(11, 4.8, 0.25, 1.0, **kw)
    assert env.scene == plain.scene
    failed = (env.scene, env.scene_yaw)
    for _ in range(op.MAX_DECISIONS):
        *_, term, trunc, info = _drive(env, failed[0].post)
        if term or trunc:
            break
    assert info["outcome"] == "collision"
    assert env.replay_queue == [failed]
    assert env.replay_entry == failed and env.scene == failed[0] and env.replays == 1  # replayed at once (p 0.99)
    pose = env.lane.env.telemetry().bar_pose
    np.testing.assert_allclose(pose[:2], failed[0].start, atol=1e-6)
    assert float(pose[2]) == pytest.approx(failed[1], abs=1e-6)
    assert env.lane.env.env.obstacles[2].radius == pytest.approx(failed[0].radius)
    np.testing.assert_allclose(env.lane.env.env.obstacles[2].center, failed[0].post, atol=1e-9)
    _end_by_timeout(plain)
    _end_by_timeout(env)  # timeout, never got past the post: still queued
    assert env.replay_queue == [failed]
    _end_by_timeout(plain)
    assert env.scene in (failed[0], plain.scene)
    # a clean pass empties the queue: a roomy hand-made BLOCKED scene, passed around its south side
    hand = (op.Scene((0.0, 0.0), (4.0, 0.0), (2.0, 0.1), 0.1, "BLOCKED"), 0.0)
    env.replay_queue = [hand]
    for _ in range(5):
        _end_by_timeout(env)
        if env.replay_entry == hand:
            break
    assert env.scene == hand[0] and not env.ep_passed
    for target in ((0.3, -1.0), (3.2, -1.0)):
        for _ in range(400):
            *_, term, trunc, info = _drive(env, target)
            assert not (term or trunc), info
            if np.linalg.norm(env.last_bar_xy - np.asarray(target)) < 0.15 or env.ep_passed:
                break
    assert env.ep_passed and env.replay_queue == [hand]
    _end_by_timeout(env)
    assert env.replay_queue == []
    # cap: the oldest drops out
    env.replay_queue = [(op.Scene((0.0, float(k)), (4.0, 0.0), (2.0, 0.0), 0.3, "BLOCKED"), 0.0)
                        for k in range(sb3_pair.FAIL_REPLAY_CAP)]
    first = env.replay_queue[0]
    env.replay_entry, env.ep_passed = None, False
    env._track_replay("collision")
    assert env.scene.label == "BLOCKED"
    assert len(env.replay_queue) == sb3_pair.FAIL_REPLAY_CAP and first not in env.replay_queue
    assert env.replay_queue[-1] == (env.scene, env.scene_yaw)


def test_ladder_and_replay_cli_guards_runs_and_eval_post_radius(tmp_path):
    import subprocess

    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x")]
    for extra in (["--task", "onepost", "--post-ladder", "--blocked-share", "0.5"],
                  ["--post-ladder"], ["--task", "onepost", "--post-ladder", "--no-post"],
                  ["--task", "onepost", "--ladder-window", "50"],
                  ["--task", "onepost", "--post-ladder", "--ladder-window", "5"],
                  ["--fail-replay", "0.25"], ["--task", "onepost", "--fail-replay", "1.5"],
                  ["--task", "onepost", "--fail-replay", "0.25", "--no-post"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, (extra, r.stderr[-400:])
    tiny = ["--task", "onepost", "--lanes", "1", "--n-steps", "64", "--batch-size", "64", "--robot-steps", "256",
            "--eval-scenes", "1", "--eval-modes", "both", "--both-informed-frac", "1.0"]
    for name, extra in (("ladder", ["--post-ladder", "--ladder-window", "10"]), ("replay", ["--fail-replay", "0.25"])):
        run = tmp_path / name
        r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run)] + tiny + extra,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr[-2000:]
        assert (run / "model.zip").is_file() and (run / "vecnormalize.pkl").is_file()
        assert (run / "eval.json").is_file()
        if name == "ladder":
            head = (run / "progress.csv").read_text().splitlines()[0].split(",")
            assert "ladder/rung" in head and "ladder/window_success" in head
    out = tmp_path / "e.json"
    r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(tmp_path / "ladder"), str(out),
                        "--n", "2", "--modes", "both", "--workers", "1", "--post-radius", "0.1"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    data = json.loads(out.read_text())
    assert data["post_radius"] == 0.1 and [row["radius"] for row in data["rows"]] == [0.1, 0.1]
    scenes = op.eval_scenes(2)
    assert [row["label"] for row in data["rows"]] == [sc.label for sc in scenes]
    for bad in ("0", "0.9"):
        r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(tmp_path / "ladder"), str(out),
                            "--n", "2", "--post-radius", bad], capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, r.stderr[-400:]
# --- Items 6 and 7: --post-goal-frame and --lookahead (spare obstacle slots 3 and 4) ---

_KNOWN = {"both": (1.0, 1.0), "informed_minus": (1.0, 0.0), "informed_plus": (0.0, 1.0), "both_blind": (0.0, 0.0)}


def _record_states(env):
    """Record, after every env decision and reset, the state the features must be computed from (taken
    before the lane auto-resets): telemetry, goal, post, Information Mode."""
    door, log = env.lane.env, []
    step, reset = door.step, door.reset

    def snap(info):
        post = door.obstacles[2]
        log.append((info, np.asarray(door.goal_center, float), np.asarray(post.center, float),
                    float(post.radius), door.info_mode))

    def rec_step(actions):
        out = step(actions)
        snap(out[2])
        return out

    def rec_reset(*a, **k):
        out = reset(*a, **k)
        snap(door.telemetry())
        return out

    door.step, door.reset = rec_step, rec_reset
    return log


def _expected_slots(state):
    """Independent recomputation in arena axes (world frame, complex numbers) of slots 3 and 4: (2, 9) each."""
    info, goal, post, r, mode = state
    c = np.asarray(info.bar_pose[:2], float)
    u = (goal - c) / np.linalg.norm(goal - c)
    q = post - c
    along, lat = q @ u / 5.0, (u[0] * q[1] - u[1] * q[0]) / 5.0
    pgf = np.zeros((2, 9))
    for i, k in enumerate(_KNOWN[mode]):
        pgf[i, :5] = (1.0, k, along * k, lat * k, r / 5.0)
    zc, zp = complex(*c), complex(*post)
    v = complex(*info.bar_twist[:2])
    w = float(info.bar_twist[2])
    gaps = []
    for t in (0.5, 1.0):
        ct = zc + v * t
        movers = [ct + (complex(*m[:2]) - zc) * np.exp(1j * w * t) for m in info.mover_poses]
        gaps.append([abs(m - zp) - r - 0.14 for m in movers] + [abs(ct - zp) - r])
    g = np.array(gaps).T / 5.0  # rows Mover 0, Mover 1, Bar; columns 0.5 s, 1.0 s
    la = np.zeros((2, 9))
    for i in range(2):
        la[i, 0] = 1.0
        la[i, 1:3], la[i, 4:6], la[i, 6:8] = g[i], g[1 - i], g[2]
    return pgf, la


def _check_latest(obs, state, pgf_on, la_on):
    from cocarry.env import FRAME_SIZE

    latest = obs.reshape(2, -1, FRAME_SIZE)[:, -1]
    pgf, la = _expected_slots(state)
    np.testing.assert_allclose(latest[:, op.GOAL_FRAME_SLOT], pgf if pgf_on else 0.0, atol=2e-6)
    np.testing.assert_allclose(latest[:, op.LOOKAHEAD_SLOT], la if la_on else 0.0, atol=2e-6)
    np.testing.assert_array_equal(latest[:, 93:120], 0.0)


def test_spare_obstacle_slots_are_zero_in_onepost_frames():
    """Placement check: slots 3-7 (75:120) are all zero in every One-Post frame (reset, steps, timeout,
    collision end, auto-reset), in the masked and the raw history."""
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    env = PairEnv(3, 4.8, 0.25, 1.0, task="onepost")
    obs, _ = env.reset()
    rng, ends = np.random.default_rng(1), 0
    env.lane.env.env.max_steps = env.lane.env.env._step_count + 40
    for _ in range(400):
        assert not np.any(obs.reshape(2, -1, 120)[:, :, 75:120])
        assert not np.any(env.lane.env.raw_observation()[:, :, 75:120])
        obs, _, term, trunc, _ = env.step(np.clip(rng.normal(0.5, 0.5, (2, 3)), -1, 1).astype(np.float32))
        if term or trunc:
            ends += 1
            obs, _ = env.reset()
    assert ends >= 2


@pytest.mark.parametrize("flags", [dict(post_goal_frame=True), dict(lookahead=True),
                                   dict(post_goal_frame=True, lookahead=True)])
def test_features_match_telemetry_on_reset_steps_timeout_collision_and_autoreset(flags):
    """The new numbers equal an independent world-frame recomputation from telemetry at every decision; the rest
    of every observation (all 4 frames) is bit-for-bit the default observation of a twin env without the flags."""
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    pgf_on, la_on = flags.get("post_goal_frame", False), flags.get("lookahead", False)
    for mode in ("both", "informed_minus", "informed_plus", "both_blind"):
        kw = dict(task="onepost", info_mode=mode, blocked_share=1.0)
        plain, feat = PairEnv(21, 4.8, 0.25, 1.0, **kw), PairEnv(21, 4.8, 0.25, 1.0, **kw, **flags)
        log = _record_states(feat)
        a, _ = plain.reset()
        b, _ = feat.reset()
        assert not log  # the first scene was built in __init__; check it against the lane's own state now
        state0 = (feat.lane.env.telemetry(), np.asarray(feat.lane.env.goal_center, float),
                  np.asarray(feat.lane.env.obstacles[2].center, float), float(feat.lane.env.obstacles[2].radius), mode)
        _check_latest(b, state0, pgf_on, la_on)

        def same_outside(x, y):
            y = y.reshape(2, -1, 120).copy()
            y[:, :, 75:93] = 0.0
            np.testing.assert_array_equal(x, y.reshape(2, -1))

        same_outside(a, b)
        outcomes = []
        # phase 1: timeout after 30 decisions; phase 2: drive straight into the post (collision); then auto-reset
        for phase in ("timeout", "collision"):
            if phase == "timeout":
                for e in (plain, feat):
                    e.lane.env.env.max_steps = e.lane.env.env._step_count + 60
            rng = np.random.default_rng(len(outcomes))
            for k in range(800):
                if phase == "timeout":
                    act = np.clip(rng.normal(0.3, 0.4, (2, 3)), -1, 1).astype(np.float32)
                else:
                    c = feat.lane.env.telemetry().bar_pose
                    post = np.asarray(feat.lane.env.obstacles[2].center)
                    d = (post - c[:2]) @ np.array([[np.cos(c[2]), -np.sin(c[2])], [np.sin(c[2]), np.cos(c[2])]])
                    d = d / np.linalg.norm(d)
                    act = np.tile(np.array([d[0], d[1], 0.0], np.float32), (2, 1))
                a, _, ta, tra, ia = plain.step(act)
                b, _, tb, trb, ib = feat.step(act)
                assert (ta, tra, ia.get("outcome")) == (tb, trb, ib.get("outcome"))
                same_outside(a, b)
                if tb or trb:
                    outcomes.append(ib["outcome"])
                    if ib["outcome"] == "timeout":  # the returned frame is the old episode's final state
                        _check_latest(b, log[-2], pgf_on, la_on)
                        b, _ = feat.reset()  # the next episode's first frame (auto-reset scene)
                        a, _ = plain.reset()
                        same_outside(a, b)
                    _check_latest(b, log[-1], pgf_on, la_on)  # new episode: its reset state
                    break
                _check_latest(b, log[-1], pgf_on, la_on)
            for e in (plain, feat):
                e.lane.env.env.max_steps = 10**6
        assert outcomes == ["timeout", "collision"], outcomes


def test_feature_option_guards_in_pairenv_and_agent():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv, agreed_obs_features, check_obs_features, set_obs_features, vecnorm_obs_features
    from sb3_stranger_eval import Agent

    with pytest.raises(ValueError):
        PairEnv(0, 4.8, 0.25, 1.0, lookahead=True)  # openfloor
    with pytest.raises(ValueError):
        PairEnv(0, 4.8, 0.25, 1.0, task="onepost", post_goal_frame=True, post_range=1.0)
    plain = PairEnv(0, 4.8, 0.25, 1.0, task="onepost")
    feat = PairEnv(0, 4.8, 0.25, 1.0, task="onepost", lookahead=True)
    a, b = plain.reset()[0], feat.reset()[0]
    check_obs_features(a, False, False)
    check_obs_features(b, False, True)
    check_obs_features(b, False, False, absent=False)  # Agent._in's check: only required inputs
    for row, flags in ((a, (False, True)), (a, (True, False)), (b, (False, False)), (b, (True, True))):
        with pytest.raises(ValueError):
            check_obs_features(row, *flags)
    agent = Agent(None, None)
    agent.lookahead = True
    with pytest.raises(ValueError):
        agent._in(a[0])  # a lookahead model given a default row is refused
    with pytest.raises(ValueError):
        agreed_obs_features([agent, Agent(None, None)])

    class V:
        pass

    v = V()
    assert vecnorm_obs_features(v) == (False, False)
    set_obs_features(v, True, False)
    assert vecnorm_obs_features(v) == (True, False)
    v.obs_features_version = 99
    with pytest.raises(ValueError):
        vecnorm_obs_features(v)


@pytest.fixture(scope="module")
def feature_runs(tmp_path_factory):
    import subprocess

    runs = {}
    for flag in ("--post-goal-frame", "--lookahead"):
        run = tmp_path_factory.mktemp("feat") / flag.strip("-")
        r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task",
                            "onepost", flag, "--lanes", "1", "--n-steps", "64", "--batch-size", "64",
                            "--robot-steps", "256", "--checkpoint-every", "128", "--eval-scenes", "1",
                            "--eval-modes", "both", "--both-informed-frac", "1.0"],
                           capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        runs[flag] = run
    return runs


def test_feature_runs_train_save_and_replay_in_onepost_eval(feature_runs, tmp_path):
    import pickle
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_pair import vecnorm_obs_features

    for flag, want in (("--post-goal-frame", (True, False)), ("--lookahead", (False, True))):
        run = feature_runs[flag]
        assert json.loads((run / "eval.json").read_text())  # in-training evaluation ran
        with open(run / "vecnormalize.pkl", "rb") as f:
            assert vecnorm_obs_features(pickle.load(f)) == want
        steps = sorted(run.glob("checkpoints/model_vecnormalize_*_steps.pkl"))
        assert steps
        with open(steps[-1], "rb") as f:
            assert vecnorm_obs_features(pickle.load(f)) == want
        assert (se.load(str(run)).post_goal_frame, se.load(str(run)).lookahead) == want
        out = tmp_path / f"{flag.strip('-')}.json"
        r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(run), str(out), "--n", "2",
                            "--modes", "both", "--workers", "2"], capture_output=True, text=True, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        assert len(json.loads(out.read_text())["rows"]) == 2


def test_feature_version_guards_refuse_mismatches(feature_runs, tmp_path):
    import subprocess

    pgf, la = feature_runs["--post-goal-frame"], feature_runs["--lookahead"]
    # two ends trained with different inputs cannot share a bar
    r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(pgf), str(la), str(tmp_path / "e.json"),
                        "--n", "2", "--modes", "both", "--workers", "1"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "--post-goal-frame / --lookahead" in r.stderr, r.stderr[-800:]
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x"), "--task", "onepost",
            "--lanes", "1", "--robot-steps", "64"]
    for extra in (["--init-from", str(pgf)],  # trained with, continued without
                  ["--init-from", str(pgf), "--lookahead"],
                  ["--init-from", str(la), "--post-goal-frame"],
                  ["--init-from", str(la), "--lookahead", "--post-goal-frame"],
                  ["--lookahead", "--post-range", "1.0"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, (extra, r.stderr[-400:])
    # --symmetric + --post-goal-frame is allowed (tests/carry3d/test_sym_goalframe.py); --lookahead is not
    r = subprocess.run(base + ["--lookahead", "--symmetric"], capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--symmetric cannot be combined with --lookahead" in r.stderr
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "y"),
                        "--lookahead"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2  # openfloor
    # a feature model fed a default observation (an evaluator building PairEnv without it) is refused
    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_pair import PairEnv

    agent = se.load(str(pgf))
    row = PairEnv(0, 4.8, 0.25, 1.0, task="onepost").reset()[0][0]
    with pytest.raises(ValueError):
        agent.act(row)
    # direct tools that call model.predict on default observations refuse feature models
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_paths.py", str(la), str(tmp_path / "p.png")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--lookahead" in r.stderr, r.stderr[-800:]
    # a default model cannot share a bar with a feature model, nor continue as one
    default = tmp_path / "d"
    r = subprocess.run(base[:3] + [str(default)] + base[4:] + ["--n-steps", "32", "--batch-size", "32",
                                                                "--eval-scenes", "1", "--eval-modes", "both"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(default), str(la), str(tmp_path / "f.json"),
                        "--n", "2", "--modes", "both", "--workers", "1"], capture_output=True, text=True, timeout=300)
    assert r.returncode == 2 and "--post-goal-frame / --lookahead" in r.stderr, r.stderr[-800:]
    with pytest.raises(ValueError):
        se.run_pair([se.load(str(default)), se.load(str(la))], "both", 0.0, 1)
    r = subprocess.run(base + ["--init-from", str(default), "--lookahead"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2


# --- User design (Dec 16): larger practice posts and a larger BLOCKED share ---

def test_larger_practice_posts_and_ramp_end_reach_the_physics():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PRACTICE_RADIUS_CAP, PairEnv

    env = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", blocked_share=1.0,
                  post_radius_max=PRACTICE_RADIUS_CAP)
    radii = []
    for _ in range(30):
        env.reset()
        post = env.lane.env.obstacles[2]
        assert env.scene.label == "BLOCKED"
        assert post.radius == pytest.approx(env.scene.radius)  # the drawn radius is the physical post
        assert tuple(post.center) == pytest.approx(env.scene.post)
        radii.append(env.scene.radius)
    assert min(radii) >= op.POST_RADIUS[0] and max(radii) <= PRACTICE_RADIUS_CAP
    assert sum(r > op.POST_RADIUS[1] for r in radii) >= 8  # about half are larger than any test post
    ramp = PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", blocked_share=0.125,
                   blocked_share_ramp=1000, blocked_share_final=0.75, lanes=2)
    assert ramp.current_blocked_share() == 0.125
    ramp.decisions = 125  # 125 x 2 robots x 2 lanes = 500 robot-steps: half way
    assert ramp.current_blocked_share() == pytest.approx(0.4375)
    ramp.decisions = 10_000
    assert ramp.current_blocked_share() == pytest.approx(0.75)
    for bad in (0.44, 0.71):
        with pytest.raises(ValueError):
            PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", post_radius_max=bad)
    with pytest.raises(ValueError):
        PairEnv(5, 4.8, 0.25, 1.0, info_mode="both", task="onepost", post_radius_max=0.6, post_ladder=True)


def test_larger_posts_cli_guards_and_tiny_run(tmp_path):
    import subprocess

    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "x")]
    for extra in (["--post-radius-max", "0.6"], ["--task", "onepost", "--post-radius-max", "0.8"],
                  ["--task", "onepost", "--post-radius-max", "0.6", "--no-post"],
                  ["--task", "onepost", "--post-radius-max", "0.6", "--post-ladder"],
                  ["--task", "onepost", "--blocked-share", "0.1", "--blocked-share-final", "0.75"],
                  ["--task", "onepost", "--blocked-share", "0.1", "--blocked-share-ramp", "100",
                   "--blocked-share-final", "1.5"]):
        r = subprocess.run(base + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2, (extra, r.stderr[-400:])
    run = tmp_path / "big"
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(run), "--task", "onepost",
                        "--lanes", "1", "--n-steps", "64", "--batch-size", "64", "--robot-steps", "256",
                        "--eval-scenes", "1", "--eval-modes", "both", "--both-informed-frac", "1.0",
                        "--blocked-share", "0.125", "--blocked-share-ramp", "100", "--blocked-share-final", "0.75",
                        "--post-radius-max", "0.7"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (run / "model.zip").is_file() and (run / "eval.json").is_file()


# --- --blank-parked ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("flags", [dict(), dict(lookahead=True, time_obs=True)])
def test_blank_parked_zeroes_slots_on_reset_steps_timeout_collision_and_autoreset(flags):
    """Slots 48:66 are zero in every frame of every observation (reset, steps, the timeout frame, the collision
    end and the auto-reset); every other number is bit-for-bit the twin env's without the option."""
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import PairEnv

    kw = dict(task="onepost", blocked_share=1.0, **flags)
    plain, blank = PairEnv(23, 4.8, 0.25, 1.0, **kw), PairEnv(23, 4.8, 0.25, 1.0, blank_parked=True, **kw)

    def check(x, y):
        x, y = np.asarray(x), np.asarray(y)
        extra = x.shape[-1] % 120
        np.testing.assert_array_equal(x[:, x.shape[-1] - extra:], y[:, y.shape[-1] - extra:])
        xf = x[:, :x.shape[-1] - extra].reshape(2, -1, 120).copy()
        yf = y[:, :y.shape[-1] - extra].reshape(2, -1, 120)
        assert np.all(xf[:, :, 48] == 1.0)  # the plain env shows both boxes
        assert np.all(yf[:, :, 48:66] == 0.0)
        xf[:, :, 48:66] = 0.0
        np.testing.assert_array_equal(xf, yf)

    a, _ = plain.reset()
    b, _ = blank.reset()
    check(a, b)
    outcomes = []
    for phase in ("timeout", "collision"):
        if phase == "timeout":
            for e in (plain, blank):
                e.lane.env.env.max_steps = e.lane.env.env._step_count + 60
        rng = np.random.default_rng(len(outcomes))
        for _ in range(800):
            if phase == "timeout":
                act = np.clip(rng.normal(0.3, 0.4, (2, 3)), -1, 1).astype(np.float32)
            else:
                c = blank.lane.env.telemetry().bar_pose
                post = np.asarray(blank.lane.env.obstacles[2].center)
                d = (post - c[:2]) @ np.array([[np.cos(c[2]), -np.sin(c[2])], [np.sin(c[2]), np.cos(c[2])]])
                d = d / np.linalg.norm(d)
                act = np.tile(np.array([d[0], d[1], 0.0], np.float32), (2, 1))
            a, ra, ta, tra, ia = plain.step(act)
            b, rb, tb, trb, ib = blank.step(act)
            assert (ra, ta, tra, ia.get("outcome")) == (rb, tb, trb, ib.get("outcome"))
            check(a, b)
            if tb or trb:
                outcomes.append(ib["outcome"])
                a, _ = plain.reset()  # the auto-reset scene's first observation
                b, _ = blank.reset()
                check(a, b)
                break
        for e in (plain, blank):
            e.lane.env.env.max_steps = 10**6
    assert outcomes == ["timeout", "collision"], outcomes


def test_blank_parked_guards_in_pairenv_agent_and_normalizer():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_pair import (PairEnv, blank_parked_slots, check_parked_present, set_blank_parked,
                          vecnorm_blank_parked)
    from sb3_stranger_eval import Agent

    with pytest.raises(ValueError):
        PairEnv(0, 4.8, 0.25, 1.0, blank_parked=True)  # openfloor
    plain = PairEnv(0, 4.8, 0.25, 1.0, task="onepost").reset()[0]
    blank = PairEnv(0, 4.8, 0.25, 1.0, task="onepost", blank_parked=True).reset()[0]
    np.testing.assert_array_equal(blank_parked_slots(plain), blank)
    check_parked_present(plain)
    check_parked_present(np.zeros(480, np.float32))  # a dummy row (no walls) is not an env row
    with pytest.raises(ValueError):
        check_parked_present(blank[0])

    class Venv:
        def normalize_obs(self, row):
            return row

    agent = Agent(None, Venv())
    with pytest.raises(ValueError):
        agent._in(blank[0])  # a model trained with the boxes is refused a blanked env row
    agent.blank_parked = True
    np.testing.assert_array_equal(agent._in(plain[0]), blank[0])  # a blank model blanks a default env row
    agent.mirror = True
    from cocarry.doorway import mirror_doorway_observation
    np.testing.assert_array_equal(agent._in(plain[0]),
                                  mirror_doorway_observation(blank[0].reshape(-1, 120)).ravel())

    class V:
        pass

    v = V()
    assert vecnorm_blank_parked(v) is False
    set_blank_parked(v, True)
    assert vecnorm_blank_parked(v) is True
    v.blank_parked_version = 99
    with pytest.raises(ValueError):
        vecnorm_blank_parked(v)


def test_blank_parked_run_trains_saves_replays_and_refuses_mismatches(tmp_path):
    import pickle
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_pair import vecnorm_blank_parked

    run = tmp_path / "blank"
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--task", "onepost", "--lanes", "1", "--n-steps", "64",
            "--batch-size", "64", "--eval-scenes", "1", "--eval-modes", "both"]
    r = subprocess.run(base + ["--output-dir", str(run), "--blank-parked", "--robot-steps", "256",
                               "--checkpoint-every", "128"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert json.loads((run / "eval.json").read_text())
    for pkl in [run / "vecnormalize.pkl", *run.glob("checkpoints/model_vecnormalize_*_steps.pkl")]:
        with open(pkl, "rb") as f:
            assert vecnorm_blank_parked(pickle.load(f)) is True
    assert se.load(str(run)).blank_parked and se.load(f"{run}@mirror").blank_parked
    out = tmp_path / "e.json"
    r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(run), str(out), "--n", "2",
                        "--modes", "both", "--workers", "1"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert len(json.loads(out.read_text())["rows"]) == 2
    # continuing without the flag, or a default run continued with it, is refused
    default = tmp_path / "default"
    r = subprocess.run(base + ["--output-dir", str(default), "--robot-steps", "64", "--checkpoint-every", "0"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    for extra in (["--init-from", str(run)], ["--init-from", str(default), "--blank-parked"]):
        r = subprocess.run(base + ["--output-dir", str(tmp_path / "x"), "--robot-steps", "64"] + extra,
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 2 and "--blank-parked" in r.stderr, (extra, r.stderr[-400:])
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_pair.py", "--output-dir", str(tmp_path / "y"),
                        "--blank-parked"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 2  # openfloor
    # tools that call model.predict on raw env rows refuse it
    r = subprocess.run([sys.executable, "scripts/carry3d/sb3_paths.py", str(run), str(tmp_path / "p.png")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode != 0 and "--blank-parked" in r.stderr, r.stderr[-800:]
    # a blank model and a default model can share a bar: each end feeds its own network
    r = subprocess.run([sys.executable, "scripts/carry3d/onepost_eval.py", str(run), str(default), str(out), "--n",
                        "2", "--modes", "both", "--workers", "1"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]


# --- --mirror-aug ------------------------------------------------------------------------------------------------

def _mirror_scene(sc):
    """The scene reflected across the room's centre line y = 0 (ONEPOST_ARENA y is (-4, 4))."""
    (sx, sy), (gx, gy), (px, py) = sc.start, sc.goal, sc.post
    return op.Scene((sx, -sy), (gx, -gy), (px, -py), sc.radius, sc.label)


def test_mirror_aug_maps_are_involutions_on_real_observations_and_actions():
    sys.path.insert(0, "scripts/carry3d")
    from sb3_mirror_aug import mirror_act, mirror_obs, obs_mirror
    from sb3_pair import PairEnv

    for kw in (dict(), dict(post_goal_frame=True, lookahead=True, time_obs=True), dict(blank_parked=True)):
        env = PairEnv(3, 4.8, 0.25, 1.0, task="onepost", **kw)
        obs, _ = env.reset()
        rng = np.random.default_rng(0)
        rows, acts = [obs], []
        for _ in range(40):
            act = np.clip(rng.normal(0.3, 0.5, (2, 3)), -1, 1).astype(np.float32)
            obs, *_ = env.step(act)
            rows.append(obs)
            acts.append(act)
        rows, acts = np.concatenate(rows), np.concatenate(acts)
        np.testing.assert_array_equal(mirror_obs(mirror_obs(rows)), rows)
        np.testing.assert_array_equal(mirror_act(mirror_act(acts)), acts)
        assert not np.array_equal(mirror_obs(rows), rows)
        index, sign = obs_mirror(rows.shape[-1])
        assert sorted(index) == list(range(rows.shape[-1]))  # a signed permutation
        if kw.get("time_obs"):
            assert index[-1] == rows.shape[-1] - 1 and sign[-1] == 1.0  # time left unchanged
    with pytest.raises(ValueError):
        obs_mirror(122)


def test_mirror_aug_map_matches_physically_mirrored_scene_in_pairenv(monkeypatch):
    """The key check: a One-Post scene and its mirror (across the room's centre line, module docstring of
    sb3_mirror_aug: the start->goal-line reflection up to a rigid motion), started at mirrored Bar poses, driven by
    mirrored actions. At every decision robot e's observation in the mirrored scene equals M_o of robot 1-e's
    observation in the original (the Bar ends swap), with --post-goal-frame and --lookahead on, 4-frame history,
    to the end of the episode. Observation noise off (it is i.i.d., so symmetric only in distribution)."""
    import dataclasses

    sys.path.insert(0, "scripts/carry3d")
    from cocarry.env import mirror_actions
    from sb3_mirror_aug import mirror_obs
    from sb3_pair import PairEnv

    orig_reset = HiddenGoalDoorway.reset

    def reset(self, *a, **k):
        if getattr(self, "_flip_yaw", False) and k.get("bar_pose") is not None:
            x, y, yaw = k["bar_pose"]
            k["bar_pose"] = (x, y, -yaw)
        return orig_reset(self, *a, **k)

    monkeypatch.setattr(HiddenGoalDoorway, "reset", reset)
    worst, steps_run = [], 0
    rng = np.random.default_rng(11)
    for k in range(3):
        while True:
            sc = op.sample_scene(rng, 1.0)
            if abs(sc.goal[1] - sc.start[1]) > 0.5:  # a slanted start->goal line
                break
        envs = []
        for scene, flip in ((sc, False), (_mirror_scene(sc), True)):
            e = PairEnv(40 + k, 4.8, 0.25, 1.0, task="onepost", start_goal=scene.as_tuple(),
                        post_goal_frame=True, lookahead=True)
            e.lane.env.haptic = dataclasses.replace(e.lane.env.haptic, noise_std=0.0)
            e.lane.env._flip_yaw = flip
            e._next = None
            envs.append(e)
        a, _ = envs[0].reset()
        b, _ = envs[1].reset()
        assert envs[0].lane.env.telemetry().bar_pose[2] == -envs[1].lane.env.telemetry().bar_pose[2] != 0
        diffs = [np.max(np.abs(b - mirror_obs(a)[::-1]))]
        # head for the goal with a sideways weave and some turning, then whatever ends the episode
        for t in range(800):
            act = np.clip(np.array([[0.6, 0.4 * np.sin(t / 15), 0.3 * np.cos(t / 23)]] * 2)
                          + rng.normal(0, 0.1, (2, 3)), -1, 1).astype(np.float32)
            a, ra, ta, tra, ia = envs[0].step(act)
            b, rb, tb, trb, ib = envs[1].step(mirror_actions(act).astype(np.float32))
            diffs.append(np.max(np.abs(b - mirror_obs(a)[::-1])))
            assert (ta, tra, ia.get("outcome")) == (tb, trb, ib.get("outcome"))
            assert abs(ra - rb) < 1e-6
            steps_run += 1
            if ta or tra:
                break
        worst.append(max(diffs))
        print(f"scene {k}: {len(diffs) - 1} decisions, outcome {ia.get('outcome')}, max |obs diff| {max(diffs):.2e}")
    assert steps_run >= 150
    assert max(worst) < 1e-5, worst


def _robot_venv(n=1, seed=0, **kw):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    from sb3_pair import PairEnv, RobotVecEnv

    robots = RobotVecEnv(DummyVecEnv([lambda i=i: PairEnv(seed * 100 + i, 4.8, 0.25, 1.0, task="onepost", **kw)
                                      for i in range(n)]))
    return VecNormalize(robots, gamma=0.995)


def test_mirror_aug_minibatches_carry_mirrored_samples_with_pre_update_log_probs():
    import torch

    sys.path.insert(0, "scripts/carry3d")
    import sb3_mirror_aug as ma

    venv = _robot_venv(lookahead=True)
    ma.mirror_normalizer(venv)
    seen = {}

    class Probe(ma.MirrorAugPPO):
        def train(self):
            buf = self.rollout_buffer
            aug = ma._AugmentedBuffer(buf, self._mirror_rollout())
            batches = list(aug.get(32))
            seen["batches"] = batches
            seen["n"] = buf.buffer_size * buf.n_envs

    model = Probe("MlpPolicy", venv, n_steps=64, batch_size=32, n_epochs=1, seed=0, device="cpu",
                  policy_kwargs={"net_arch": [32, 32]})
    model.learn(128)
    batches = seen["batches"]
    assert sum(len(b.observations) for b in batches) == 2 * seen["n"]
    for b in batches:
        h = len(b.observations) // 2
        x, m = [type(b)(*(t[:h] for t in b)), type(b)(*(t[h:] for t in b))]
        np.testing.assert_array_equal(m.observations.numpy(), ma.mirror_obs(x.observations.numpy()))
        np.testing.assert_array_equal(m.actions.numpy(), ma.mirror_act(x.actions.numpy()))
        torch.testing.assert_close(m.advantages, x.advantages)
        torch.testing.assert_close(m.returns, x.returns)
        with torch.no_grad():
            v, lp, _ = model.policy.evaluate_actions(m.observations, m.actions)
            _, lp_x, _ = model.policy.evaluate_actions(x.observations, x.actions)
        torch.testing.assert_close(m.old_log_prob, lp.flatten())  # pi_old of the mirrored pair
        torch.testing.assert_close(m.old_values, v.flatten())
        torch.testing.assert_close(x.old_log_prob, lp_x.flatten(), atol=1e-5, rtol=1e-5)  # SB3's stored one
    # the normalizer commutes with the mirror (stored normalized rows mirror exactly)
    raw = venv.get_original_obs()
    np.testing.assert_allclose(venv.normalize_obs(ma.mirror_obs(raw)), ma.mirror_obs(venv.normalize_obs(raw)),
                               atol=1e-6)


def test_mirror_aug_off_is_plain_ppo_bit_for_bit():
    """Default-off: sb3_pair builds plain PPO; and the subclass's update with the augmentation path disabled gives
    bit-identical weights to PPO's after a seeded run (the subclass changes nothing but `train`)."""
    import torch
    from stable_baselines3 import PPO

    sys.path.insert(0, "scripts/carry3d")
    import sb3_mirror_aug as ma

    class Off(ma.MirrorAugPPO):
        def train(self):
            PPO.train(self)

    params = []
    for cls in (PPO, Off):
        torch.manual_seed(0)
        model = cls("MlpPolicy", _robot_venv(), n_steps=64, batch_size=32, n_epochs=2, seed=0, device="cpu",
                    policy_kwargs={"net_arch": [32, 32]})
        model.learn(256)
        params.append({k: v.clone() for k, v in model.policy.state_dict().items()})
    for k in params[0]:
        torch.testing.assert_close(params[0][k], params[1][k], rtol=0, atol=0)
    # and with the augmentation on, the same seeded run gives different weights (the path is live)
    torch.manual_seed(0)
    venv = _robot_venv()
    ma.mirror_normalizer(venv)
    on = ma.MirrorAugPPO("MlpPolicy", venv, n_steps=64, batch_size=32, n_epochs=2, seed=0, device="cpu",
                         policy_kwargs={"net_arch": [32, 32]})
    on.learn(256)
    assert any(not torch.equal(params[0][k], v) for k, v in on.policy.state_dict().items())


def test_mirror_aug_run_trains_and_saves(tmp_path):
    import pickle
    import subprocess

    sys.path.insert(0, "scripts/carry3d")
    import sb3_stranger_eval as se
    from sb3_mirror_aug import obs_mirror

    run = tmp_path / "maug"
    base = [sys.executable, "scripts/carry3d/sb3_pair.py", "--task", "onepost", "--lanes", "1", "--n-steps", "64",
            "--batch-size", "64", "--eval-scenes", "1", "--eval-modes", "both"]
    r = subprocess.run(base + ["--output-dir", str(run), "--mirror-aug", "--robot-steps", "256",
                               "--checkpoint-every", "0"], capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (run / "model.zip").is_file() and json.loads((run / "eval.json").read_text())
    with open(run / "vecnormalize.pkl", "rb") as f:
        rms = pickle.load(f).obs_rms
    index, sign = obs_mirror(rms.mean.shape[0])
    np.testing.assert_allclose(rms.mean, sign * rms.mean[index], atol=1e-6)  # mirror-consistent statistics
    np.testing.assert_allclose(rms.var, rms.var[index], rtol=1e-5)
    assert type(rms).__name__ == "RunningMeanStd"  # plain pickle; any loader reads it
    agent = se.load(str(run))
    assert agent.act(np.zeros(480, np.float32)).shape == (3,)
    # it continues as a mirror-aug run, and guards
    r = subprocess.run(base + ["--output-dir", str(tmp_path / "c"), "--mirror-aug", "--robot-steps", "64",
                               "--checkpoint-every", "0", "--init-from", str(run)],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-2000:]
    for extra in (["--symmetric"], ["--recurrent"], ["--use-sde"]):
        r = subprocess.run(base + ["--output-dir", str(tmp_path / "x"), "--mirror-aug", "--robot-steps", "64"]
                           + extra, capture_output=True, text=True, timeout=120)
        assert r.returncode == 2 and "--mirror-aug" in r.stderr, (extra, r.stderr[-400:])
