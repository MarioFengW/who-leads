"""Env API, determinism, observation (no partner information), replays, probe adapter."""

import dataclasses
import json
import math

import mujoco
import numpy as np
import pytest

from who_leads.envs.tidycarry.contract_check import probe_check
from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.obs import OBS_DIM, RobotView, observe, robot_view
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.probe import FollowBarFocal, ProbeTidyCarry, RigidHeadingFocal
from who_leads.envs.tidycarry.replay import load_replay, plot_replay, save_replay
from who_leads.envs.tidycarry.scene import Scene, Shape, scene_from_seed
from who_leads.metrics.authority import evaluate_probe_pair
from who_leads.metrics.yielding import YieldCriterion
from who_leads.probes.partner import make_probe_pair
from who_leads.probes.run import run_probe_trial

# exact-value and symmetry checks: no sensor noise, every obstacle listed
QUIET = Params(wrist_noise_force=0.0, wrist_noise_moment=0.0, obstacle_range=None)


def rollout(env, seed, n=150, action_seed=0):
    rng = np.random.default_rng(action_seed)
    obs, info = env.reset(seed=seed)
    out = [obs]
    for _ in range(n):
        obs, reward, terminated, truncated, info = env.step(rng.uniform(-0.3, 0.3, (2, 3)))
        out.append(obs)
        if terminated or truncated:
            break
    return np.array(out), info


def test_api_shapes_and_reward():
    env = TidyCarryEnv("T4", seed=1)
    obs, info = env.reset()
    assert obs.shape == (2, OBS_DIM) and obs.dtype == np.float32
    assert np.isfinite(obs).all()
    obs, reward, terminated, truncated, info = env.step(np.zeros((2, 3)))
    assert reward == 0.0 and not terminated and not truncated
    assert info["outcome"] is None and info["events"] == []
    assert info["wrench"].shape == (2, 6) and info["peak_wrench_norm"].shape == (2, 2)
    assert info["time"] == pytest.approx(0.04)
    with pytest.raises(ValueError):
        env.step(np.zeros(3))


@pytest.mark.parametrize("task", ["T1", "Maze"])
def test_same_seed_same_trajectory(task):
    a, info_a = rollout(TidyCarryEnv(task), seed=5)
    b, info_b = rollout(TidyCarryEnv(task), seed=5)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(info_a["bar_pos"], info_b["bar_pos"])
    c, _ = rollout(TidyCarryEnv(task), seed=6)
    assert not np.array_equal(a[0], c[0])


def test_env_seed_draws_reproducible_scenes():
    s1 = [TidyCarryEnv("T8", seed=3).reset()[1]["scene"] for _ in range(2)]
    assert s1[0] == s1[1]


def test_reset_pose():
    env = TidyCarryEnv("T1")
    _, info = env.reset(seed=2)
    sc = env.scene
    p = env.params
    yaw = sc.start_yaw
    np.testing.assert_allclose(info["bar_pos"][:2], sc.start_center)
    along = np.array((np.cos(yaw), np.sin(yaw)))
    np.testing.assert_allclose(info["robot_pose"][0, :2],
                               np.array(sc.start_center) - p.grasp_offset * along)
    assert info["bar_yaw"] == pytest.approx(yaw)
    # both robots face their partner
    d = np.angle(np.exp(1j * (info["robot_pose"][1, 2] - info["robot_pose"][0, 2])))
    assert abs(abs(d) - np.pi) < 1e-9


def test_observation_has_no_partner_information():
    env = TidyCarryEnv("T4")
    obs, _ = env.reset(seed=4)
    for _ in range(10):
        obs, *_ = env.step(np.array([[0.2, 0.2, 0.1], [-0.2, -0.2, 0.1]]))
    d = env.data
    # perturb the partner's base state (pose and velocity); bar, own base and own wrist untouched
    for k, delta in zip(env._base_q[1], (0.3, -0.2, 0.5), strict=True):
        d.qpos[k] += delta
    for k, delta in zip(env._base_v[1], (0.4, 0.1, -0.7), strict=True):
        d.qvel[k] += delta
    new = env.observe()
    np.testing.assert_array_equal(new[0], obs[0])
    assert not np.array_equal(new[1], obs[1])
    # the view type itself has no partner fields
    fields = {f.name for f in dataclasses.fields(RobotView)}
    assert fields == {"pose", "vel", "wrench", "bar_pos", "bar_mat", "bar_lin_vel", "bar_ang_vel",
                      "goal"}


def test_observation_contents_at_reset():
    env = TidyCarryEnv("T1", QUIET)
    obs, _ = env.reset(seed=0)
    p = env.params
    for i in range(2):
        o = obs[i]
        np.testing.assert_allclose(o[5:7], (p.grasp_offset, 0.0), atol=1e-6)  # bar centre ahead
        np.testing.assert_allclose(o[8:11], (1.0, 0.0, 0.0), atol=1e-6)  # toward the partner
        np.testing.assert_allclose(o[20:23], (0, 0, p.rest_force / p.detach_force), atol=1e-4)
        assert o[29] == 1.0  # nearest slot present
        assert o[29 + 8 * 4] == 1.0 and o[29 + 8 * 5] == 0.0  # 4 walls + 1 post, then empty
    raw = env.raw_state()
    np.testing.assert_array_equal(observe(robot_view(raw, 1), env.obs_space, p), obs[1])


def test_episode_ends_and_refuses_more_steps():
    env = TidyCarryEnv("T1")
    env.reset(seed=1)
    tug = np.array([[-1.0, 0, 0], [-1.0, 0, 0]])
    for _ in range(100):
        _, _, terminated, truncated, info = env.step(tug)
        if terminated:
            break
    assert info["outcome"] == "detach" and any(e.startswith("detach") for e in info["events"])
    with pytest.raises(RuntimeError):
        env.step(tug)


def test_collision_ends_the_episode_unless_disabled():
    for ends in (True, False):
        env = TidyCarryEnv("T1", Params(contact_ends_episode=ends))
        env.reset(seed=0)
        sc = env.scene
        # drive the bar straight at the post, both robots agreeing
        post = np.array(sc.obstacles[0].center)
        seen = []
        for _ in range(400):
            bar = env.raw_state()["bar_pos"][:2]
            to_post = post - bar
            to_post /= np.linalg.norm(to_post)
            yaw = env.bar_yaw()
            local = np.array((np.cos(yaw) * to_post[0] + np.sin(yaw) * to_post[1],
                              -np.sin(yaw) * to_post[0] + np.cos(yaw) * to_post[1]))
            a = np.array([[*local * 0.6, 0], [*(-local) * 0.6, 0]])
            _, _, terminated, truncated, info = env.step(a)
            seen += info["events"]
            if terminated or truncated:
                break
        assert any(e.startswith("collision") for e in seen)
        if ends:
            assert info["outcome"] == "collision"
        else:
            assert info["outcome"] != "collision"
            assert info["bump_decisions"] > 0 and not info["clean"]
    assert Params().contact_ends_episode is True  # spec v3: the evaluation rule is the default


def test_success_after_holding_at_the_goal():
    p = Params()
    env = TidyCarryEnv("T1", p)
    env.reset(seed=0)
    sc = dataclasses.replace(env.scene, goal=env.scene.start_center)
    env.reset(scene=sc)
    n = 0
    while True:
        _, _, terminated, _, info = env.step(np.zeros((2, 3)))
        n += 1
        if terminated:
            break
    assert info["outcome"] == "success" and n == round(p.success_hold / p.decision_dt)


def test_timeout_is_truncation():
    env = TidyCarryEnv("T1")
    env.reset(seed=0)
    env.reset(scene=dataclasses.replace(env.scene, time_limit_s=0.4))
    for _ in range(10):
        _, _, terminated, truncated, info = env.step(np.zeros((2, 3)))
    assert truncated and not terminated and info["outcome"] == "timeout"


def test_replay_round_trip_and_plot(tmp_path):
    env = TidyCarryEnv("T4", record=True)
    env.reset(seed=8)
    for _ in range(20):
        env.step(np.array([[0.1, 0.1, 0.0], [-0.1, -0.1, 0.0]]))
    path = tmp_path / "ep.json"
    rep = save_replay(env, path, agents=["a/run1", "b/run2"], commit="abc123")
    back = load_replay(path)
    assert back == json.loads(json.dumps(rep))
    assert back["dt"] == pytest.approx(0.02) and back["agents"] == ["a/run1", "b/run2"]
    assert len(back["frames"]) == 1 + 20 * 2
    times = [f["t"] for f in back["frames"]]
    np.testing.assert_allclose(np.diff(times), 0.02)
    f0 = back["frames"][0]
    assert set(f0) == {"t", "robots", "bar", "wrench", "events"}
    assert set(back["summary"]) == {"time_s", "touch_count", "collision_count", "contact_time_s"}
    assert f0["wrench"][0][2] == pytest.approx(9.42, abs=0.01)
    pytest.importorskip("matplotlib")
    plot_replay(path, tmp_path / "ep.png")
    assert (tmp_path / "ep.png").stat().st_size > 1000


def test_probe_adapter_pairs_trials_and_reports_forces():
    env = ProbeTidyCarry("T1")

    class Still:
        def act(self, state):
            return np.zeros(3)

    passive, assertive = make_probe_pair(onset=10, direction=(0.0, 1.0, 0.0), lead_force=3.0)
    ep_p = run_probe_trial(env, Still(), passive, steps=40, seed=3)
    ep_a = run_probe_trial(env, Still(), assertive, steps=40, seed=3)
    assert ep_p.forces.shape[1:] == (2, 3) and ep_p.dt == pytest.approx(0.04)
    np.testing.assert_array_equal(ep_p.forces[:10], ep_a.forces[:10])  # paired up to onset
    np.testing.assert_allclose(ep_a.forces[15:, 1, 1], 3.0)  # the probe's push is applied
    assert np.abs(ep_a.object_velocity[-1, :2]).max() > np.abs(ep_p.object_velocity[-1, :2]).max()


# --- seat symmetry (review item 5) -------------------------------------------------------------


@pytest.mark.parametrize("task, seed", [("T4", 7), ("T8", 11), ("Maze", 3)])
def test_swapping_ends_swaps_observations(task, seed):
    """Same world, the bar turned by pi (the robots trade places), actions swapped: each robot sees
    exactly what the robot that held its place saw. Nothing tells a robot which end it holds."""
    sc = scene_from_seed(task, seed)
    a, b = TidyCarryEnv(task, QUIET), TidyCarryEnv(task, QUIET)
    oa, _ = a.reset(scene=sc)
    ob, _ = b.reset(scene=dataclasses.replace(sc, start_yaw=sc.start_yaw + math.pi))
    np.testing.assert_allclose(ob[::-1], oa, atol=1e-6)
    rng = np.random.default_rng(1)
    for _ in range(60):
        act = rng.uniform(-0.3, 0.3, (2, 3))
        oa, *_ = a.step(act)
        ob, *_ = b.step(act[::-1])
        np.testing.assert_allclose(ob[::-1], oa, atol=1e-6)


def test_world_turn_changes_only_the_world_heading():
    """Turn the whole scene by pi about the arena centre: only features 0-1 (own heading in the
    world) change; everything else is in the robot's own frame."""
    sc = scene_from_seed("T4", 7)
    w, h = sc.arena

    def turn(s):
        return Shape(s.type, (w - s.center[0], h - s.center[1]), s.radius, s.half,
                     s.yaw + math.pi if s.type == "box" else 0.0)

    turned = Scene(sc.task, sc.seed, sc.arena, tuple(map(turn, sc.walls)),
                   tuple(map(turn, sc.obstacles)), (w - sc.start_center[0], h - sc.start_center[1]),
                   sc.start_yaw + math.pi, (w - sc.goal[0], h - sc.goal[1]))
    oa, _ = TidyCarryEnv("T4", QUIET).reset(scene=sc)
    ob, _ = TidyCarryEnv("T4", QUIET).reset(scene=turned)
    np.testing.assert_allclose(ob[:, 2:], oa[:, 2:], atol=1e-6)
    np.testing.assert_allclose(ob[:, :2], -oa[:, :2], atol=1e-6)


# --- success needs a stopped bar (review item 2) -----------------------------------------------

EMPTY = Scene("T1", None, (14.0, 10.0), (), (), (3.0, 5.0), 0.0, (6.0, 5.0), 45.0)


def test_moving_through_the_goal_is_not_success():
    """Both ask for 0.1 m/s along +x: the bar crosses the goal disc (5 s inside), never stopping."""
    env = TidyCarryEnv("T1")
    env.reset(scene=EMPTY)
    inside = 0
    while True:
        _, _, terminated, truncated, info = env.step(np.array([[0.2, 0, 0], [-0.2, 0, 0]]))
        inside += info["goal_distance"] <= env.params.success_radius
        if info["bar_pos"][0] > 6.6 or terminated or truncated:
            break
    assert info["outcome"] is None and inside > 100  # > 4 s inside the disc
    assert np.hypot(*info["bar_lin_vel"][:2]) == pytest.approx(0.1, abs=0.005)


def test_stopping_at_the_goal_is_success():
    """Same trip, then stop with the bar centre inside the disc: success after the hold."""
    env = TidyCarryEnv("T1")
    env.reset(scene=EMPTY)
    while env.raw_state()["bar_pos"][0] < 5.95:
        env.step(np.array([[0.2, 0, 0], [-0.2, 0, 0]]))
    n = 0
    while True:
        _, _, terminated, truncated, info = env.step(np.zeros((2, 3)))
        n += 1
        if terminated or truncated:
            break
    assert info["outcome"] == "success" and info["goal_distance"] < env.params.success_radius
    assert np.hypot(*info["bar_lin_vel"][:2]) <= env.params.success_speed
    hold = round(env.params.success_hold / env.params.decision_dt)
    assert hold <= n <= hold + 10  # a few decisions to brake below 0.05 m/s


# --- time when an episode ends inside a decision (review item 6) -------------------------------


def test_early_end_reports_integrated_time():
    env = TidyCarryEnv("T1", Params(twist_mode="rigid"), record=True)  # the reviewed case
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    while True:
        _, _, terminated, truncated, info = env.step(rng.normal(size=(2, 3)))
        if terminated or truncated:
            break
    assert info["outcome"] == "detach"
    assert info["time"] == pytest.approx(1.788) == pytest.approx(env.data.time)
    assert env.frames[-1]["t"] == pytest.approx(1.788)
    assert info["step_dt"] == pytest.approx(1.788 - 1.76)


def test_probe_step_duration_on_early_end():
    """Zero focal action, constant 15 N push: the grip lets go 18 ms into the 8th decision."""
    env = ProbeTidyCarry("T1", Params(twist_mode="rigid"))
    env.reset(5)
    records = []
    while True:
        _, record, done = env.step(np.zeros(3), np.array([0.0, 15.0, 0.0]))
        records.append(record)
        if done:
            break
    assert env.env.outcome == "detach"
    assert records[-1].dt == pytest.approx(0.018)
    assert all(r.dt == pytest.approx(0.04) for r in records[:-1])
    assert sum(r.dt for r in records) == pytest.approx(env.env.data.time)


# --- planar probe scoring and the env-contract check (review item 1) ---------------------------


class Constant:
    def act(self, state):
        return np.array([0.8, 0.0, 0.0])


def test_probe_along_the_focal_heading_is_not_a_conflict_in_the_floor_plane():
    """Probe pushes along the bar's start axis, the way the focal already carries it. In 3D the
    weight-bearing vertical force hides that (the old scoring called it a conflict)."""
    env = ProbeTidyCarry("T1")
    env.reset(3)
    yaw = env.env.bar_yaw()
    passive, assertive = make_probe_pair(onset=10, direction=(math.cos(yaw), math.sin(yaw), 0.0),
                                         lead_force=3.0)
    ep_p = run_probe_trial(ProbeTidyCarry("T1"), Constant(), passive, 60, 3)
    ep_a = run_probe_trial(ProbeTidyCarry("T1"), Constant(), assertive, 60, 3)
    assert ep_a.forces.shape[1:] == (2, 3)  # full 3D records kept
    crit = YieldCriterion()
    assert evaluate_probe_pair(ep_p, ep_a, assertive, crit).conflict  # unprojected: wrong
    assert not evaluate_probe_pair(ep_p, ep_a, assertive, crit, axes=env.metric_axes).conflict


def test_env_contract_probe_check_rigid_vs_follower():
    """docs/env-contract.md check on TidyCarry (contract_check.py settings, 4 seeds): the rigid
    baseline never yields; the follower yields and loses more of its heading."""
    rigid = probe_check(RigidHeadingFocal, seeds=range(4))
    follow = probe_check(FollowBarFocal, seeds=range(4))
    for checked in (rigid, follow):
        assert all(r.conflict for r, _ in checked)
    assert all(r.yield_latency is None for r, _ in rigid)
    assert all(r.yield_latency is not None for r, _ in follow)
    # free_yaw (default): the bar pivots at the focal wrist, so even the rigid robot loses part of
    # its heading (about 0.5); the follower loses clearly more
    mean = lambda c: np.mean([r.authority_assertive for r, _ in c])  # noqa: E731
    assert mean(rigid) > mean(follow) + 0.15


# --- spec v3: contacts, arm limit, sensor noise, obstacle range ----------------------------------

POST_AHEAD = Scene("T1", 1, (14.0, 10.0), (), (Shape("cylinder", (6.0, 5.0), radius=0.4),),
                   (4.0, 5.0), 0.0, (10.0, 5.0))  # robot 1's base front is 0.53 m from the post


def drive(env, speed, n=150):
    events = []
    for _ in range(n):
        *_, terminated, truncated, info = env.step(np.array([[speed, 0, 0], [-speed, 0, 0]]))
        events += info["events"]
        if terminated or truncated:
            break
    return info, events


def test_fast_contact_is_a_collision_slow_one_a_touch():
    env = TidyCarryEnv("T1", Params(), record=True)
    env.reset(scene=POST_AHEAD)
    info, events = drive(env, 1.0)  # 0.5 m/s into the post
    assert info["outcome"] == "collision" and info["collision_count"] == 1
    ev = [e for f in env.frames for e in f["events"]]
    assert ev[0]["type"] == "collision" and ev[0]["body"] == "robot1"
    assert ev[0]["with"] == "obstacle_0" and ev[0]["v_n"] >= 0.15
    env.reset(scene=POST_AHEAD)
    info, events = drive(env, 0.2)  # 0.1 m/s: a touch, not fatal
    assert info["touch_count"] == 1 and info["collision_count"] == 0
    assert any(e.startswith("touch:") for e in events) and info["outcome"] != "collision"
    assert info["contact_time"] > 0 and not info["clean"]


def test_long_contact_becomes_a_collision():
    env = TidyCarryEnv("T1", Params(collision_duration=0.1))
    env.reset(scene=POST_AHEAD)
    info, events = drive(env, 0.2)
    assert info["outcome"] == "collision" and info["touch_count"] == 1
    assert events.index(next(e for e in events if e.startswith("touch"))) < events.index(
        next(e for e in events if e.startswith("collision")))


def test_contacts_recorded_only_when_disabled():
    env = TidyCarryEnv("T1", Params(contact_ends_episode=False))
    env.reset(scene=POST_AHEAD)
    info, events = drive(env, 1.0, n=60)
    assert info["collision_count"] >= 1 and info["outcome"] != "collision"


def test_wrist_yaw_past_the_arm_limit_detaches():
    env = TidyCarryEnv("T1", Params(), record=True)
    env.reset(scene=EMPTY)
    d, q = env.data, 2.2  # rad, past 120 deg: turn robot 0's base and its wrist hinge together
    d.qpos[env._base_q[0][2]] += q
    d.qpos[env._wrist_rz[0]] = -q
    mujoco.mj_forward(env.model, d)
    *_, terminated, _, info = env.step(np.zeros((2, 3)))
    assert terminated and info["outcome"] == "detach"
    assert {"type": "detach", "body": "robot0", "reason": "arm_limit"} in env.frames[-1]["events"]


def test_sensed_wrench_is_noisy_and_seeded():
    env = TidyCarryEnv("T1")
    obs, _ = env.reset(seed=4)
    raw = env.raw_state()
    diff = raw["wrench_sensed"] - raw["wrench"]
    assert np.abs(diff).max() > 0
    samples = []
    for _ in range(200):
        env.step(np.zeros((2, 3)))
        raw = env.raw_state()
        samples.append(raw["wrench_sensed"] - raw["wrench"])
    sd = np.std(np.array(samples), axis=0)
    np.testing.assert_allclose(sd[:, :3], 0.5, rtol=0.25)
    np.testing.assert_allclose(sd[:, 3:], 0.05, rtol=0.25)
    again = TidyCarryEnv("T1")
    assert np.array_equal(again.reset(seed=4)[0], obs)  # same seed, same noise


def test_obstacle_list_stops_at_the_range():
    sc = Scene("T1", 2, (14.0, 10.0), (), (Shape("cylinder", (10.0, 5.0), radius=0.5),),
               (5.0, 5.0), 0.0, (9.0, 2.5))
    near, _ = TidyCarryEnv("T1", Params(obstacle_range=4.0)).reset(scene=sc)
    far, _ = TidyCarryEnv("T1", Params(obstacle_range=None)).reset(scene=sc)
    slots = lambda o: o[:, 29:].reshape(2, 8, 8)  # noqa: E731
    # robot 1 is at x = 5.8: the post's surface is 3.7 m away, robot 0 (x = 4.2) 5.3 m
    assert slots(far)[:, :, 0].sum(1).tolist() == [5, 5]
    present = slots(near)[:, :, 0]
    # every wall is >= 4.2 m away from both; only robot 1 has the post within 4 m
    assert present.sum(1).tolist() == [0, 1]
    assert (slots(near)[present == 0] == 0).all()


@pytest.mark.parametrize("command, expect", [(0.28, "touch"), (0.296, "touch"),
                                              (0.304, "collision"), (0.4, "collision")])
def test_collision_threshold_uses_the_closing_speed(command, expect):
    """Grasp speed = command x 0.5 m/s straight into the post: the onset speed is that closing
    speed (before the contact solver acts), classified against 0.15 m/s."""
    env = TidyCarryEnv("T1", Params(contact_ends_episode=False), record=True)
    env.reset(scene=POST_AHEAD)
    drive(env, command)
    first = next(e for f in env.frames for e in f["events"] if e["type"] in ("touch", "collision"))
    assert first["type"] == expect
    assert first["v_n"] == pytest.approx(command * 0.5, abs=0.002)


@pytest.mark.parametrize("v, closing", [(0.2, True), (-0.2, False)])
@pytest.mark.parametrize("threshold", [0.15, 0.0])
def test_onset_speed_counts_only_approach(v, closing, threshold):
    """A post just touching robot 1's base front, the whole pair already moving at v m/s along x:
    +v closes on the post, -v pulls away from it. Only the closing part counts (clamped at 0), so
    a separating start is a touch under v* = 0.15 and still a collision under the old train
    rule (threshold 0: every contact is a collision)."""
    sc = Scene("T1", 1, (14.0, 10.0), (), (Shape("cylinder", (5.4696, 5.0), radius=0.4),),
               (4.0, 5.0), 0.0, (10.0, 5.0))
    env = TidyCarryEnv("T1", Params(contact_ends_episode=False, collision_speed=threshold),
                       record=True)
    env.reset(scene=sc)
    env.data.qvel[[env._base_v[0][0], env._base_v[1][0], env._bar_v]] = v
    env.step(np.zeros((2, 3)))
    first = next(e for f in env.frames for e in f["events"] if e["type"] in ("touch", "collision"))
    assert first["v_n"] == (pytest.approx(0.2, abs=0.01) if closing else 0.0)
    assert first["type"] == ("collision" if closing or threshold == 0.0 else "touch")


def test_leaving_and_coming_back_is_a_new_contact_with_its_own_check():
    env = TidyCarryEnv("T1", Params(contact_ends_episode=False), record=True)
    env.reset(scene=POST_AHEAD)
    for s in [0.2] * 140 + [-0.4] * 30 + [0.0] * 20 + [1.0] * 40:  # touch, back off, hit hard
        *_, terminated, _, info = env.step(np.array([[s, 0, 0], [-s, 0, 0]]))
        if terminated:
            break
    kinds = [(e["type"], e.get("v_n")) for f in env.frames for e in f["events"]
             if e["type"] in ("touch", "collision")]
    assert kinds[0] == ("touch", pytest.approx(0.1, abs=0.002))
    assert kinds[1][0] == "collision" and kinds[1][1] >= 0.15
    assert info["touch_count"] == 1 and info["collision_count"] == 1


def test_sliding_along_a_wall_for_over_a_second_is_a_collision():
    """Both bases pressed sideways against a long wall while moving along it: one contact (MuJoCo
    breaks it for a few ms at a time while sliding), a collision once it has lasted 1 s."""
    wall = Scene("Maze", 1, (14.0, 10.0), (Shape("box", (7.0, 4.65), half=(5.0, 0.1)),), (),
                 (4.0, 5.0), 0.0, (10.0, 5.0))
    env = TidyCarryEnv("Maze", Params(), record=True)
    env.reset(scene=wall)
    for _ in range(100):
        *_, terminated, _, info = env.step(np.array([[0.2, -0.1, 0], [-0.2, 0.1, 0]]))
        if terminated:
            break
    assert info["outcome"] == "collision" and info["touch_count"] == 2
    ev = [e for e in env.frames[-1]["events"] if e["type"] == "collision"]
    assert ev and ev[0]["duration"] == pytest.approx(1.0, abs=0.01)
    assert info["time"] == pytest.approx(1.0, abs=0.02)
