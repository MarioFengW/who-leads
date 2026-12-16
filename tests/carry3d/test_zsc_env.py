import numpy as np
import pytest

from cocarry.env import (
    DETACH_FORCE,
    DETACH_MOMENT,
    DETACH_SECONDS,
    CarryingEnv,
    ObstacleSlot,
)


def test_motor_stiffness_reduces_mismatch_load_without_changing_bar_support():
    assert (DETACH_FORCE, DETACH_MOMENT, DETACH_SECONDS) == (35.0, 2.0, 0.020)
    peaks = []
    for stiffness in (1.0, 0.7, 0.4, 0.15):
        env = CarryingEnv(obstacles=())
        env.reset(15)
        height = env.telemetry().bar_height
        env.set_motor_stiffness((stiffness, 1.0))
        peak = 0.0
        for _ in range(50):
            _, outcome, info = env.step([[0, -0.35, 0], [0, 0.35, 0]])
            assert outcome is None
            assert abs(info.bar_height - height) < 1e-6
            assert np.linalg.norm(info.motor_effort[0, :2]) <= 65 * stiffness + 1e-9
            peak = max(peak, float(info.peak_wrist_force_norms[0]))
        peaks.append(peak)
    assert np.all(np.diff(peaks) < 0)
    assert peaks[-1] < 0.65 * peaks[0]


def test_motor_stiffness_preserves_linear_and_angular_slew_and_reset():
    env = CarryingEnv(obstacles=())
    action = np.array([[1, 0, 1], [1, 0, 1]])
    commands = []
    for k in (1.0, 0.15):
        env.reset(72)
        np.testing.assert_array_equal(env.telemetry().motor_stiffness, [1.0, 1.0])
        env.set_motor_stiffness([k, k])
        _, outcome, info = env.step(action)
        assert outcome is None
        commands.append(info.grasp_commands)
        np.testing.assert_allclose(
            np.linalg.norm(info.grasp_commands[:, :2], axis=1), 0.030
        )
        np.testing.assert_allclose(info.grasp_commands[:, 2], 0.050)
    np.testing.assert_array_equal(*commands)
    for invalid in ([0.14, 1], [1, 1.01], [1, np.nan], [0.5]):
        with pytest.raises(ValueError, match="motor stiffness"):
            env.set_motor_stiffness(invalid)


def test_static_carry_has_preload_and_causal_observations():
    env = CarryingEnv()
    obs = env.reset(seed=7, pillar_offset=0.12)
    assert obs.shape == (2, 4, 120)
    assert obs.dtype == np.float32
    np.testing.assert_array_equal(obs[:, 0], obs[:, -1])
    np.testing.assert_allclose(obs[:, -1, 0], [0, 0], atol=1e-7)
    np.testing.assert_allclose(obs[:, -1, 1], [-0.108, 0.108], atol=1e-7)
    np.testing.assert_allclose(obs[:, -1, 25], [-0.2690743, -0.2690743], atol=1e-6)

    next_obs, outcome, info = env.step(np.zeros((2, 3)))
    assert outcome is None
    assert info.time == pytest.approx(0.02)
    np.testing.assert_array_equal(next_obs[:, :-1], obs[:, 1:])
    np.testing.assert_allclose(next_obs[:, -1], obs[:, -1], atol=1e-7)


@pytest.mark.parametrize(
    ("expected", "max_steps", "options", "actions"),
    [
        ("success", 10, {"bar_pose": (3.80, 0, 0)}, [[0, 0, 0], [0, 0, 0]]),
        ("collision", 250, {}, [[1, 0, 0], [1, 0, 0]]),
        ("detach", 100, {}, [[0, -0.4 / 0.45, 0], [0, 0.4 / 0.45, 0]]),
        (
            "drop",
            5,
            {
                "bar_height": 0.006,
                "bar_vertical_velocity": -5.0,
                "mover_offsets": ((-0.50, 0), (-0.50, 0)),
            },
            [[0, 0, 0], [0, 0, 0]],
        ),
        ("timeout", 9, {"bar_pose": (3.80, 0, 0)}, [[0, 0, 0], [0, 0, 0]]),
    ],
)
def test_episode_has_one_terminal_outcome(expected, max_steps, options, actions):
    env = CarryingEnv(max_steps=max_steps)
    env.reset(seed=0, pillar_offset=0, **options)
    for _ in range(max_steps):
        _, outcome, info = env.step(actions)
        if outcome is not None:
            break
    assert outcome == expected
    if outcome in ("success", "timeout"):
        assert info.step_count == max_steps
    if outcome == "drop":
        assert info.bar_height <= 0.002
        assert 0 < info.time < 0.020
    with pytest.raises(RuntimeError, match="reset"):
        env.step(actions)


@pytest.mark.parametrize("substep", [0.001, 0.002])
@pytest.mark.parametrize(("spread", "expected"), [(0.114, None), (0.120, "detach")])
def test_detach_requires_twenty_continuous_ms(substep, spread, expected):
    env = CarryingEnv(substep=substep)
    env.reset(pillar_offset=0, mover_offsets=((0, -spread), (0, spread)))

    _, outcome, info = env.step(np.zeros((2, 3)))

    assert info.peak_wrist_force_norms.min() > 35
    assert info.time == pytest.approx(0.020)
    assert outcome == expected
    if outcome is None:
        assert info.wrist_force_norms.max() < 35
        for _ in range(5):
            _, outcome, _ = env.step(np.zeros((2, 3)))
            assert outcome is None


def test_sustained_site_moment_alone_can_detach():
    env = CarryingEnv(max_steps=100)
    env.reset(pillar_offset=0)
    for _ in range(100):
        _, outcome, info = env.step([[0.4 / 0.45, 0, 0], [-0.4 / 0.45, 0, 0]])
        assert info.peak_wrist_force_norms.max() < 35
        if outcome is not None:
            break
    assert outcome == "detach"
    assert info.peak_wrist_moment_norms.min() > 2


def test_bar_frame_yaw_maps_to_opposite_grasp_motion_at_both_ends():
    env = CarryingEnv(obstacles=())
    pose = (1.5, 0, np.pi / 2)
    obs = env.reset(bar_pose=pose)
    np.testing.assert_allclose(obs[:, -1, :2], [[0, -0.108], [0, 0.108]], atol=1e-7)
    np.testing.assert_allclose(obs[0, -1, 32:34], [0, -0.46], atol=1e-7)

    action = [[0, 0, 5], [0, 0, 5]]
    _, outcome, info = env.step(action)
    assert outcome is None
    np.testing.assert_allclose(info.grasp_commands, [[0, 0.03, 0.05], [0, -0.03, 0.05]], atol=1e-8)

    env.reset(bar_pose=pose)
    for _ in range(20):
        _, outcome, clipped = env.step([[0, 0, 1], [0, 0, 1]])
        assert outcome is None
    env.reset(bar_pose=pose)
    for _ in range(20):
        _, outcome, saturated = env.step(action)
        assert outcome is None
    np.testing.assert_array_equal(clipped.grasp_commands, saturated.grasp_commands)
    np.testing.assert_allclose(np.linalg.norm(clipped.grasp_commands[:, :2], axis=1), 0.45)
    np.testing.assert_allclose(clipped.grasp_commands[:, 2], 0.9)


def test_motor_caps_and_slew_are_independent_of_load():
    env = CarryingEnv(obstacles=())
    for sources in (((0, 0), (0, 0)), ((0, -0.12), (0, 0.12))):
        env.reset(mover_offsets=sources)
        _, _, info = env.step([[1, 0, 0], [1, 0, 0]])
        np.testing.assert_allclose(info.grasp_commands, [[0.03, 0, 0], [0.03, 0, 0]])

    env.reset(planar_velocity=(4, -2, 3))
    _, _, info = env.step([[0, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(np.linalg.norm(info.motor_effort[:, :2], axis=1), 65.0)
    assert (info.motor_effort[:, 0] < 0).all()
    assert (info.motor_effort[:, 1] > 0).all()
    np.testing.assert_allclose(info.motor_effort[:, 2], -6.0)


def test_local_frame_has_only_own_wrench_and_previous_command():
    env = CarryingEnv()
    env.reset(seed=5, pillar_offset=-0.06, mover_offsets=((0.02, 0), (0, 0)))
    obs, _, info = env.step([[0.5, 0, 0], [0, 0, 0]])
    a, b = obs[:, -1]

    np.testing.assert_array_equal(a[:7], b[7:14])
    np.testing.assert_array_equal(a[7:14], b[:7])
    np.testing.assert_array_equal(a[14:23], b[14:23])
    np.testing.assert_array_equal(a[32:], b[32:])
    assert not np.isclose(*info.wrist_force_norms)
    np.testing.assert_allclose(
        np.linalg.norm(obs[:, -1, 23:26], axis=1) * 35, info.wrist_force_norms
    )
    np.testing.assert_allclose(
        np.linalg.norm(obs[:, -1, 26:29], axis=1) * 2, info.wrist_moment_norms
    )
    np.testing.assert_allclose(np.linalg.norm(a[29:31]), 0.03 / 0.45)
    np.testing.assert_array_equal(b[29:32], 0)


@pytest.mark.parametrize("offset", [-0.12, -0.06, 0, 0.06, 0.12])
@pytest.mark.parametrize("side", [-1, 1])
def test_task1_has_nominal_disk_clearance_on_both_bypasses(offset, side):
    env = CarryingEnv(max_steps=35)
    lane = offset + side * 1.15
    obs = env.reset(pillar_offset=offset, bar_pose=(1.55, lane, 0))
    np.testing.assert_allclose(
        obs[0, -1, 48:57],
        [1, 1, 0.02, -side * 0.23, 0.048, 0, 0, 0, 0],
    )
    np.testing.assert_array_equal(obs[..., 57:], 0)
    clearance = np.inf
    for _ in range(35):
        _, outcome, info = env.step([[1, 0, 0], [1, 0, 0]])
        clearance = min(
            clearance, np.linalg.norm(info.mover_poses[:, :2] - (1.65, offset), axis=1).min() - 0.38
        )
    assert info.bar_pose[0] > 1.65
    assert outcome == "timeout"
    assert clearance >= 0.23 - 1e-8


def test_subthreshold_wall_contact_does_not_end_carry():
    env = CarryingEnv(obstacles=())
    env.reset(bar_pose=(4.45 - 0.14, 0.0, 0.0))
    contact_seen = False
    for _ in range(20):
        _, outcome, info = env.step([[0.01, 0, 0], [0.01, 0, 0]])
        assert outcome is None
        contact_seen |= info.contact_observed
    assert contact_seen

    env.reset()
    _, _, info = env.step(np.zeros((2, 3)))
    assert not info.contact_observed


def test_obstacle_slots_keep_scene_order_with_mixed_shapes():
    env = CarryingEnv(
        obstacles=(
            ObstacleSlot("box", (2, 1), half_extents=(0.1, 0.5), yaw=np.pi / 2),
            ObstacleSlot("circle", (1, -1), radius=0.2),
        )
    )
    obs = env.reset(seed=4)
    np.testing.assert_allclose(obs[0, -1, 48:57], [1, 0, 0.4, 0.2, 0, 0.02, 0.1, 0, 1], atol=1e-7)
    np.testing.assert_allclose(obs[0, -1, 57:66], [1, 1, 0.2, -0.2, 0.04, 0, 0, 0, 0])
    np.testing.assert_array_equal(obs[..., 66:], 0)
