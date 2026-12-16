import json
from dataclasses import astuple

import numpy as np
import pytest

from cocarry.doorway import (
    DECISION_REPEAT,
    DOORWAY_DOCK_X,
    DOORWAY_DOCK_YS,
    DOORWAY_PASSAGE_X,
    DOORWAY_X,
    DelayedDoorwayLeader,
    DoorwayLeader,
    HapticObsConfig,
    HiddenGoalDoorway,
    doorway_obstacles,
    doorway_width_for_progress,
    mirror_doorway_observation,
    motor_stiffness_from_action,
    run_doorway_match,
)
from cocarry.env import GOAL_DWELL_STEPS, GOAL_RADIUS, CarryingEnv, mirror_actions
from cocarry.policies import StraightAhead
from cocarry.roles import BarFollower


def test_nominal_motor_stiffness_is_byte_exact_for_three_four_and_mixed_actions():
    baseline, four, mixed = (HiddenGoalDoorway() for _ in range(3))
    for env in (baseline, four, mixed):
        env.reset(9103)
    rng = np.random.default_rng(9103)
    for _ in range(180):
        actions = rng.uniform(-0.23, 0.23, (2, 3))
        joint = np.column_stack((actions, np.ones(2)))
        obs, outcome, info = baseline.step(actions)
        for alternative, action in ((four, joint), (mixed, [actions[0], joint[1]])):
            other_obs, other_outcome, other_info = alternative.step(action)
            assert obs.tobytes() == other_obs.tobytes()
            assert outcome == other_outcome
            assert [np.asarray(v).tobytes() for v in astuple(info)] == [
                np.asarray(v).tobytes() for v in astuple(other_info)
            ]
        assert outcome is None
    expected = baseline.save_state()._env._physics.tobytes()
    assert (
        four.save_state()._env._physics.tobytes()
        == mixed.save_state()._env._physics.tobytes()
        == expected
    )


def test_stiffness_maps_monotonically_mirrors_and_restores():
    gains = motor_stiffness_from_action([-1, -0.4, 0.2, 1])
    assert gains[0] == pytest.approx(0.15)
    assert gains[-1] == 1.0
    assert np.all(np.diff(gains) > 0)
    actions = np.array([[0.2, -0.1, 0.13, -1], [0.22, 0.07, -0.08, 0.9]])
    reflected_actions = mirror_actions(actions)
    np.testing.assert_array_equal(reflected_actions[:, 3], actions[::-1, 3])
    np.testing.assert_array_equal(mirror_actions(reflected_actions), actions)
    config = HapticObsConfig(noise_std=0)
    env, reflected = HiddenGoalDoorway(haptic=config), HiddenGoalDoorway(haptic=config)
    for lane in (env, reflected):
        lane.reset(9104, jitter=False, info_mode="both", goal_y=0)
    for _ in range(30):
        obs, outcome, info = env.step(actions)
        mirror_obs, mirror_outcome, mirror_info = reflected.step(reflected_actions)
        assert outcome == mirror_outcome is None
        np.testing.assert_array_equal(
            info.motor_stiffness, mirror_info.motor_stiffness[::-1]
        )
        np.testing.assert_allclose(
            mirror_obs, mirror_doorway_observation(obs)[::-1], atol=1e-5, rtol=0
        )
    snapshot = env.save_state()
    after, _, _ = env.step(actions)
    env.step(actions[:, :3])
    np.testing.assert_array_equal(env.telemetry().motor_stiffness, [1.0, 1.0])
    env.restore_state(snapshot)
    np.testing.assert_array_equal(
        env.telemetry().motor_stiffness, motor_stiffness_from_action(actions[:, 3])
    )
    assert env.step(actions)[0].tobytes() == after.tobytes()


def test_width_curriculum_and_straight_carry_clearance():
    assert [
        doorway_width_for_progress(p) for p in (-1, 0, 0.15, 0.325, 0.5, 1)
    ] == pytest.approx([1.9, 1.9, 1.9, 1.4, 0.9, 0.9])
    env = HiddenGoalDoorway()
    assert env.max_decision_steps == 450
    for width, outcome in ((0.9, "collision"), (1.9, "success")):
        result = run_doorway_match(
            env,
            StraightAhead(),
            StraightAhead(),
            seed=2901,
            reset_options={"goal_y": 0, "jitter": False, "doorway_width": width},
        )
        north, south = env.obstacles
        assert north.center[0] == south.center[0] == DOORWAY_X
        assert north.center[1] - south.center[1] - 2 * north.half_extents[
            1
        ] == pytest.approx(width)
        assert result.outcome == outcome
        assert result.passed_doorway == (outcome == "success")
        assert result.docked == result.passed_doorway


@pytest.mark.parametrize(
    ("actions", "threshold", "other_threshold"),
    [
        ([[0, -0.9, 0], [0, 0.9, 0]], 35, 2),
        ([[0, 0, 1], [0, 0, -1]], 2, 35),
    ],
)
def test_decision_repeat_keeps_physical_detach(actions, threshold, other_threshold):
    direct = CarryingEnv(obstacles=doorway_obstacles(), goal_center=(3.5, 0))
    direct.reset()
    env = HiddenGoalDoorway()
    env.reset(2902, goal_y=0, jitter=False)
    outcome = None
    for _ in range(100):
        _, outcome, info = env.step(actions)
        force, moment = [], []
        for _ in range(DECISION_REPEAT):
            _, reference_outcome, reference = direct.step(actions)
            force.append(reference.peak_wrist_force_norms)
            moment.append(reference.peak_wrist_moment_norms)
            if reference_outcome is not None:
                break
        assert outcome == reference_outcome
        assert info.step_count == reference.step_count
        np.testing.assert_array_equal(info.bar_pose, reference.bar_pose)
        np.testing.assert_array_equal(
            info.peak_wrist_force_norms, np.max(force, axis=0)
        )
        np.testing.assert_array_equal(
            info.peak_wrist_moment_norms, np.max(moment, axis=0)
        )
        if outcome is not None:
            break
    assert outcome == "detach"
    reached = (env.peak_wrist_force, env.peak_wrist_moment)
    channel = int(threshold == 2)
    assert reached[channel] > threshold
    assert reached[1 - channel] < other_threshold


@pytest.mark.parametrize(
    ("mode", "goals"),
    [
        ("informed_minus", (0.9, None)),
        ("informed_plus", (None, 0.9)),
        ("both", (0.9, 0.9)),
        ("stale_minus", (-0.9, 0.9)),
        ("stale_plus", (0.9, -0.9)),
        ("both_blind", (None, None)),
    ],
)
def test_information_modes_change_only_goal_vector_and_visibility(mode, goals):
    env = HiddenGoalDoorway(haptic=HapticObsConfig(noise_std=0, wrist_delay_steps=0))
    obs = env.reset(
        2903, goal_y=0.9, info_mode=mode, stale_goal_y=-0.9, bar_pose=(0.2, -0.1, 0.3)
    )
    c, s = np.cos(0.3), np.sin(0.3)
    for index, goal_y in enumerate(goals):
        expected = env.raw_observation()[index]
        expected[:, 7:14] = 0
        expected[:, 32:34] = (
            0
            if goal_y is None
            else np.array([3.3, goal_y + 0.1]) @ [[c, -s], [s, c]] / 5
        )
        expected[:, 35] = float(goal_y is not None)
        np.testing.assert_array_equal(obs[index], expected)
    privileged = env.privileged_state()
    assert privileged.shape == (249,)
    np.testing.assert_array_equal(
        privileged[:240], env.raw_observation()[:, -1].ravel()
    )
    np.testing.assert_array_equal(
        privileged[240:],
        np.array(
            [
                3.5,
                0.9,
                0.9,
                *(
                    float(name == mode)
                    for name in (
                        "informed_minus",
                        "informed_plus",
                        "both",
                        "stale_minus",
                        "stale_plus",
                        "both_blind",
                    )
                ),
            ],
            dtype=np.float32,
        ),
    )


def test_seeded_scene_and_noise_are_reproducible_and_independent():
    noisy, replay = HiddenGoalDoorway(), HiddenGoalDoorway()
    clean = HiddenGoalDoorway(haptic=HapticObsConfig(noise_std=0))
    obs = noisy.reset(2904, info_mode="stale_plus")
    np.testing.assert_array_equal(obs, replay.reset(2904, info_mode="stale_plus"))
    clean_obs = clean.reset(2904, info_mode="stale_plus")
    assert noisy.stale_goal_y in set(DOORWAY_DOCK_YS) - {noisy.goal_y}
    actions = np.array([[0.6, 0.1, -0.05], [0.4, 0.1, -0.05]])
    for _ in range(6):
        obs, _, info = noisy.step(actions)
        clean_obs, _, clean_info = clean.step(actions)
        np.testing.assert_array_equal(obs, replay.step(actions)[0])
        np.testing.assert_array_equal(obs[..., 7:14], 0)
        np.testing.assert_array_equal(info.wrist_wrenches, clean_info.wrist_wrenches)
        np.testing.assert_array_equal(noisy.raw_observation(), clean.raw_observation())
        np.testing.assert_array_equal(obs[..., 14:17], clean_obs[..., 14:17])
        changed = (obs != clean_obs).any(axis=(0, 1)).nonzero()[0]
        np.testing.assert_array_equal(changed, np.arange(17, 29))


def test_scene_seed_keeps_geometry_and_other_draws_when_reset_fields_are_overridden():
    env = HiddenGoalDoorway()
    first = env.reset(3911, doorway_width=1.13)
    pose = env.telemetry().bar_pose
    obstacles = env.obstacles
    goal, mode = env.goal_y, env.info_mode
    different_goal = next(y for y in DOORWAY_DOCK_YS if y != goal)
    changed_goal = env.reset(3911, doorway_width=1.13, goal_y=different_goal)
    assert env.info_mode == mode
    np.testing.assert_array_equal(env.telemetry().bar_pose, pose)
    assert env.obstacles == obstacles
    np.testing.assert_array_equal(changed_goal[..., :32], first[..., :32])
    changed_mode = env.reset(3911, doorway_width=1.13, info_mode="stale_minus")
    assert env.goal_y == goal
    np.testing.assert_array_equal(env.telemetry().bar_pose, pose)
    assert env.obstacles == obstacles
    np.testing.assert_array_equal(changed_mode[..., :32], first[..., :32])


def test_both_blind_goal_is_hidden_over_multiple_decisions():
    lanes = [HiddenGoalDoorway() for _ in DOORWAY_DOCK_YS]
    observations = [
        env.reset(3912, goal_y=y, info_mode="both_blind", doorway_width=1.9)
        for env, y in zip(lanes, DOORWAY_DOCK_YS, strict=True)
    ]
    for _ in range(65):
        for obs in observations:
            assert obs.tobytes() == observations[0].tobytes()
        outcomes = [env.step([[0.6, 0, 0], [0.6, 0, 0]]) for env in lanes]
        assert all(outcome is None for _, outcome, _ in outcomes)
        observations = [obs for obs, _, _ in outcomes]


def test_first_dock_dwell_counts_wrong_docks_and_survives_snapshot_restore():
    env = HiddenGoalDoorway()
    env.reset(
        3913, goal_y=-0.9, info_mode="both_blind", bar_pose=(DOORWAY_DOCK_X, 0.9, 0)
    )
    still = np.zeros((2, 3))
    for _ in range(GOAL_DWELL_STEPS // DECISION_REPEAT - 1):
        _, outcome, _ = env.step(still)
        assert outcome is None and env.first_dock_dwelled_y is None
    snapshot = env.save_state()
    _, outcome, _ = env.step(still)
    assert outcome is None and env.first_dock_dwelled_y == 0.9
    env.restore_state(snapshot)
    assert env.first_dock_dwelled_y is None
    _, outcome, _ = env.step(still)
    assert outcome is None and env.first_dock_dwelled_y == 0.9


def test_sensor_delay_and_wrench_zeroing_leave_physics_intact():
    delayed = HiddenGoalDoorway(haptic=HapticObsConfig(noise_std=0))
    undelayed = HiddenGoalDoorway(
        haptic=HapticObsConfig(noise_std=0, wrist_delay_steps=0)
    )
    zeroed = HiddenGoalDoorway(
        haptic=HapticObsConfig(noise_std=0.02, zero_wrist_wrench=True)
    )
    direct = CarryingEnv(obstacles=doorway_obstacles(), goal_center=(3.5, 0))
    initial = direct.reset()
    for env in (delayed, undelayed, zeroed):
        obs = env.reset(2905, goal_y=0, jitter=False)
        np.testing.assert_array_equal(
            obs[..., 23:29], 0 if env is zeroed else initial[..., 23:29]
        )
    action = [[0.9, 0.0, 0.1], [0.6, 0.1, 0.1]]
    for _ in range(5):
        prev, _, _ = direct.step(action)
        curr, _, info = direct.step(action)
        assert not np.array_equal(prev[:, -1, 23:29], curr[:, -1, 23:29])
        obs, _, _ = delayed.step(action)
        current, _, _ = undelayed.step(action)
        zero, _, zero_info = zeroed.step(action)
        np.testing.assert_array_equal(obs[:, -1, 23:29], prev[:, -1, 23:29])
        np.testing.assert_array_equal(current[:, -1, 23:29], curr[:, -1, 23:29])
        np.testing.assert_array_equal(zero[..., 23:29], 0)
        np.testing.assert_array_equal(zero_info.wrist_wrenches, info.wrist_wrenches)
        assert np.linalg.norm(zero_info.wrist_wrenches) > 0


def test_snapshot_replays_after_different_width_and_goal():
    env = HiddenGoalDoorway()
    env.reset(
        2906,
        doorway_width=1.5,
        goal_y=-0.9,
        info_mode="stale_plus",
        bar_pose=(1.25, 0.0, 0.0),
    )
    drive = np.array([[0.8, 0, 0], [0.8, 0, 0]])
    for _ in range(20):
        obs, _, _ = env.step(drive)
    snapshot = env.save_state()

    def rollout(target):
        records = []
        for _ in range(70):
            obs, outcome, info = target.step(drive)
            assert outcome is None
            records.append(
                (
                    obs.tobytes(),
                    target.raw_observation().tobytes(),
                    outcome,
                    [np.asarray(field).tobytes() for field in astuple(info)],
                )
            )
        return (
            records,
            target.p95_wrist_force,
            target.peak_wrist_force,
            target.peak_wrist_moment,
        )

    expected = rollout(env)
    env.reset(2907, doorway_width=0.9, goal_y=0.9, info_mode="both_blind")
    for target in (env, HiddenGoalDoorway()):
        np.testing.assert_array_equal(target.restore_state(snapshot), obs)
        assert target.obstacles == doorway_obstacles(1.5)
        assert target.goal_center == (DOORWAY_DOCK_X, -0.9)
        assert target.info_mode == "stale_plus"
        assert target.decision_steps == 20
        assert rollout(target) == expected
        assert target.passed_doorway


def test_docking_counts_physics_steps_and_stops_mid_decision():
    env = HiddenGoalDoorway()
    # Starting inside the goal spends no physics Step toward the dwell.
    env.reset(2910, goal_y=0, bar_pose=(DOORWAY_DOCK_X, 0, 0))
    for _ in range(GOAL_DWELL_STEPS // DECISION_REPEAT - 1):
        _, outcome, _ = env.step(np.zeros((2, 3)))
        assert outcome is None
    _, outcome, info = env.step(np.zeros((2, 3)))
    assert outcome == "success"
    assert info.step_count == GOAL_DWELL_STEPS

    # A slow approach enters on Step 4 and ends on the first Step of a decision.
    env.reset(2910, goal_y=0, bar_pose=(DOORWAY_DOCK_X - GOAL_RADIUS - 0.0005, 0, 0))
    for _ in range(20):
        _, outcome, info = env.step([[0.1, 0, 0], [0.1, 0, 0]])
        if outcome is not None:
            break
    assert outcome == "success"
    assert info.step_count == 13
    assert env.decision_steps == 7


def test_carrying_scene_overrides_validate_and_reset_to_defaults():
    default_goal = (3.5, 0)
    slots = doorway_obstacles()
    env = CarryingEnv(obstacles=slots, movable_obstacles=True, goal_center=default_goal)
    centers = tuple(slot.center for slot in doorway_obstacles(1.5))
    env.reset(goal_center=(3.5, 0.9), obstacle_centers=centers)
    assert env.goal_center == (3.5, 0.9)
    assert env.obstacles == doorway_obstacles(1.5)
    env.reset()
    assert env.goal_center == default_goal
    assert env.obstacles == slots
    with pytest.raises(ValueError, match="goal_center"):
        CarryingEnv(goal_center=(0, float("nan")))
    with pytest.raises(ValueError, match="goal_center"):
        env.reset(goal_center=(0, float("inf")))
    with pytest.raises(ValueError, match="obstacle_centers"):
        env.reset(obstacle_centers=centers[:1])
    with pytest.raises(ValueError, match="obstacle_centers"):
        env.reset(obstacle_centers=((1, 2), (1, float("nan"))))
    with pytest.raises(ValueError, match="obstacle_centers"):
        CarryingEnv(obstacles=slots).reset(obstacle_centers=centers)
    with pytest.raises(ValueError, match="configuration"):
        CarryingEnv(obstacles=slots, movable_obstacles=True).restore_state(
            env.save_state()
        )


def test_exact_mirror_and_paired_doorway_rollouts():
    rng = np.random.default_rng(2908)
    frames = rng.normal(size=(2, 4, 120)).astype(np.float32)
    np.testing.assert_array_equal(
        mirror_doorway_observation(mirror_doorway_observation(frames)), frames
    )
    config = HapticObsConfig(noise_std=0)
    env, mirror = HiddenGoalDoorway(haptic=config), HiddenGoalDoorway(haptic=config)
    obs = env.reset(
        2908,
        doorway_width=1.15,
        goal_y=0.9,
        stale_goal_y=0.0,
        info_mode="stale_minus",
        bar_pose=(1.0, 0.03, 1.45),
    )
    reflected = mirror.reset(
        2908,
        doorway_width=1.15,
        goal_y=-0.9,
        stale_goal_y=0.0,
        info_mode="stale_plus",
        bar_pose=(1.0, -0.03, -1.45),
    )
    for _ in range(100):
        np.testing.assert_allclose(
            mirror_doorway_observation(obs)[::-1], reflected, rtol=0, atol=1e-5
        )
        action = np.tile((0.08, -0.75, 0.0), (2, 1)) + rng.uniform(-0.03, 0.03, (2, 3))
        obs, outcome, info = env.step(action)
        reflected, mirror_outcome, _ = mirror.step(mirror_actions(action))
        assert outcome == mirror_outcome is None
    assert info.bar_pose[0] >= DOORWAY_PASSAGE_X


@pytest.mark.parametrize("sign", [-1.0, 1.0])
@pytest.mark.parametrize("swapped", [False, True])
@pytest.mark.parametrize("goal_y", DOORWAY_DOCK_YS)
def test_scripted_diagnostic_passes_and_docks(sign, swapped, goal_y):
    env = HiddenGoalDoorway()
    result = run_doorway_match(
        env,
        DoorwayLeader(sign),
        BarFollower(),
        seed=43731,
        swapped=swapped,
        reset_options={
            "goal_y": goal_y,
            "info_mode": "informed_plus" if swapped else "informed_minus",
        },
    )
    assert result.passed_doorway
    assert result.docked and result.outcome == "success"
    assert result.peak_wrist_force < 35
    assert result.peak_wrist_moment < 2
    assert (
        np.linalg.norm(env.telemetry().bar_pose[:2] - (DOORWAY_DOCK_X, goal_y))
        <= GOAL_RADIUS
    )


def test_delayed_leader_and_raw_actor_assignment_with_trace(tmp_path):
    class RecordingActor:
        def reset(self, seed):
            self.seed = seed
            self.observations = []

        def act(self, obs_4frame, deterministic=True):
            self.observations.append(obs_4frame.copy())
            return np.zeros(3)

    a, b = RecordingActor(), RecordingActor()
    env = HiddenGoalDoorway(max_decision_steps=5)
    path = tmp_path / "doorway.json"
    for swapped in (False, True):
        result = run_doorway_match(
            env,
            a,
            b,
            seed=2909,
            swapped=swapped,
            dual_obs_for_raw=(True, False),
            reset_options={
                "goal_y": 0.9,
                "info_mode": "both_blind",
                "doorway_width": 1.3,
            },
            trace_path=path,
            trace_stride=2,
        )
        assert result.outcome == "timeout"
        assert result.decision_steps == 5
        assert result.trace_path == path
        assert len(a.observations) == len(b.observations) == 5
        assert np.any(np.asarray(a.observations)[..., 7:14])
        np.testing.assert_array_equal(np.asarray(b.observations)[..., 7:14], 0)
        np.testing.assert_array_equal(np.asarray(b.observations)[..., 32:34], 0)
        trace = json.loads(path.read_text())
        assert trace["swapped"] == swapped
        assert trace["goal"]["center"] == [3.5, 0.9]
        assert trace["obstacles"][0]["center"] == [DOORWAY_X, 1.6]
        assert [frame["step"] for frame in trace["frames"]] == [0, 4, 8, 10]
        assert trace["stride"] == 4

    obs = env.reset(2909, info_mode="both")[0]
    leader = DelayedDoorwayLeader(delay_decisions=3)
    for _ in range(3):
        np.testing.assert_array_equal(leader.act(obs), 0)
    assert np.any(leader.act(obs))
    leader.reset(2909)
    np.testing.assert_array_equal(leader.act(obs), 0)
