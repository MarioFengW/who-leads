"""Headless carrying simulation and the shared observation/action contract."""

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray

from cocarry import _fastphys

STEP_SECONDS = 0.020
PILLAR_OFFSETS = (-0.12, -0.06, 0.0, 0.06, 0.12)
ARENA_X_BOUNDS = (-0.45, 4.45)
ARENA_Y_BOUNDS = (-2.35, 2.35)
GOAL_CENTER = (3.80, 0.0)
SHORT_GOAL_CENTER = (2.95, 0.0)
GOAL_RADIUS = 0.08
GOAL_DWELL_STEPS = 10
MOVER_RADIUS = 0.14
BAR_HALF_LENGTH = 0.60
BAR_HALF_WIDTH = 0.08
BAR_HALF_THICKNESS = 0.002
BAR_MASS = 1.92
GRASP_OFFSET = 0.54
WRIST_HEIGHT = 0.450
GRAVITY = 9.81
WRIST_STIFFNESS = np.array((300.0, 300.0, 1000.0))
WRIST_DAMPING = np.array((18.0, 18.0, 35.0))
WRIST_ROT_STIFFNESS = np.array((6.0, 4.0, 6.0))
WRIST_ROT_DAMPING = np.array((0.35, 0.06, 0.40))
DETACH_FORCE = 35.0
DETACH_MOMENT = 2.0
DETACH_SECONDS = 0.020
MIN_MOTOR_STIFFNESS = 0.15
COLLISION_IMPULSE = 0.12
COLLISION_IMPULSE_SECONDS = 0.020
COLLISION_DEPTH = 0.002
COLLISION_DEPTH_SECONDS = 0.010
POSITION_SCALE = 5.0
SPEED_SCALE = 0.45
YAW_RATE_SCALE = 0.9
HISTORY_FRAMES = 4
FRAME_SIZE = 120
OBSTACLE_SLOTS = 8
OBSTACLE_SLOT_SIZE = 9

Outcome = Literal["success", "detach", "collision", "drop", "timeout"]
Observation = NDArray[np.float32]



def _wall_planes(x_bounds: tuple[float, float], y_bounds: tuple[float, float]) -> NDArray:
    """Inward-facing normals and offsets of the four wall half-planes."""
    return np.array(
        (
            (1, 0, x_bounds[0]),
            (-1, 0, -x_bounds[1]),
            (0, 1, y_bounds[0]),
            (0, -1, -y_bounds[1]),
        )
    )


_WALLS = _wall_planes(ARENA_X_BOUNDS, ARENA_Y_BOUNDS)
_END_Y = np.array((-GRASP_OFFSET, GRASP_OFFSET))
_TWIST_SCALE = np.array((SPEED_SCALE, SPEED_SCALE, YAW_RATE_SCALE))
_WRENCH_SCALE = np.array((DETACH_FORCE,) * 3 + (DETACH_MOMENT,) * 3)
_MOVER_NAMES = ("minus_end", "plus_end")


@dataclass(frozen=True)
class ObstacleSlot:
    """One vertical obstacle. The supplied sequence defines observation slot order."""

    kind: Literal["circle", "box"]
    center: tuple[float, float]
    radius: float = 0.0
    half_extents: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0


@dataclass(frozen=True)
class CarryingInfo:
    """Privileged telemetry. Pose angles are in radians and all other values are SI.

    Two-Mover arrays are in minus_end, plus_end order. Bar pose is (x, y, yaw),
    with height reported separately. Commands and motor effort are in arena axes.
    Wrench norms summarize the latest measurement and the peak within this Step.
    Wrist wrenches are the latest Bar-on-Mover (Fx, Fy, Fz, Mx, My, Mz) at each
    Bar wrist site in arena axes.
    Contact is reported across Substeps for step() and at the current instant
    for telemetry(). Motor stiffness is a dimensionless servo gain multiplier.
    """

    step_count: int
    time: float
    pillar_offset: float | None
    bar_pose: NDArray[np.float64]
    bar_height: float
    mover_poses: NDArray[np.float64]
    wrist_force_norms: NDArray[np.float64]
    wrist_moment_norms: NDArray[np.float64]
    peak_wrist_force_norms: NDArray[np.float64]
    peak_wrist_moment_norms: NDArray[np.float64]
    grasp_commands: NDArray[np.float64]
    motor_effort: NDArray[np.float64]
    wrist_wrenches: NDArray[np.float64]
    contact_observed: bool = False
    motor_stiffness: NDArray[np.float64] = field(default_factory=lambda: np.ones(2))
    # Bar planar twist (vx, vy, yaw rate) in arena axes, m/s and rad/s (None in hand-built infos).
    bar_twist: NDArray[np.float64] | None = None


@dataclass(frozen=True, eq=False)
class EnvSnapshot:
    """Opaque, immutable copy of everything a CarryingEnv needs to continue bit-exactly.

    Restore it into any CarryingEnv built with the same substep, horizon, goal
    and obstacle configuration. Restoring never mutates the snapshot.
    """

    _config: tuple
    _physics: NDArray[np.float64]
    _arrays: tuple[tuple[str, NDArray], ...]
    _contacts: tuple[tuple[tuple[int, int], tuple[int, float, int]], ...]
    _scalars: tuple[tuple[str, object], ...]
    _rng_state: dict


_SNAPSHOT_ARRAYS = (
    "_commands",
    "_motor_effort",
    "_motor_stiffness",
    "_wrench",
    "_midpoint",
    "_midpoint_moment",
    "_load_substeps",
    "_load_norms",
    "_peak_load_norms",
    "_history",
)
_SNAPSHOT_SCALARS = (
    "_step_count",
    "_dwell_steps",
    "_outcome",
    "_pillar_offset",
    "_started",
    "_lateral_force",
    "_goal_center",
    "_active_obstacles",
)
_SNAPSHOT_PHYSICS = mujoco.mjtState.mjSTATE_INTEGRATION


def _mover_xml(name: str, y: float) -> str:
    return f"""
    <body name="{name}" pos="0 {y} 0">
      <inertial pos="0 0 0.16" mass="8" diaginertia="0.20 0.20 0.10"/>
      <joint name="{name}_x" type="slide" axis="1 0 0"/>
      <joint name="{name}_y" type="slide" axis="0 1 0"/>
      <joint name="{name}_yaw" type="hinge" axis="0 0 1"/>
      <geom name="{name}_disk" type="cylinder" pos="0 0 0.10" size="{MOVER_RADIUS} 0.10"
            contype="1" conaffinity="7"/>
      <geom name="{name}_mast" type="cylinder" pos="0 0 0.3035" size="0.045 0.1035"
            contype="1" conaffinity="7"/>
      <site name="{name}_grasp" pos="0 0 {WRIST_HEIGHT}" size="0.025"/>
    </body>
    """


def _obstacle_xml(index: int, slot: ObstacleSlot, movable: bool) -> str:
    x, y = slot.center
    if slot.kind == "circle" and slot.radius > 0:
        shape = f'type="cylinder" size="{slot.radius} 0.4"'
    elif slot.kind == "box" and min(slot.half_extents) > 0:
        hx, hy = slot.half_extents
        shape = f'type="box" size="{hx} {hy} 0.4"'
    else:
        raise ValueError("each obstacle needs a positive radius or positive box half-extents")
    geom = f"""
    <geom name="obstacle_{index}" pos="0 0 0.4" euler="0 0 {slot.yaw}"
          {shape} contype="4" conaffinity="3"/>
    """
    return f'<body pos="{x} {y} 0" mocap="{str(movable).lower()}">{geom}</body>'


def _build_model(
    substep: float,
    obstacles: tuple[ObstacleSlot, ...],
    movable: bool,
    arena_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> mujoco.MjModel:
    walls = []
    floor_size = "5 4"
    if arena_bounds is None:
        for nx, ny, offset in _WALLS:
            x, y = (offset - 0.05) * np.array((nx, ny))
            hx, hy = (0.05, 2.45) if nx else (2.55, 0.05)
            # Shift the walls parallel to x to cover the longitudinal extent.
            x += 2.0 if ny else 0.0
            walls.append(
                f'<geom type="box" pos="{x} {y} 0.4" size="{hx} {hy} 0.4" contype="4" conaffinity="3"/>'
            )
    else:
        (x0, x1), (y0, y1) = arena_bounds
        xm, ym, xh, yh = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 + 0.1, (y1 - y0) / 2 + 0.1
        for (x, y), (hx, hy) in (
            ((x0 - 0.05, ym), (0.05, yh)),
            ((x1 + 0.05, ym), (0.05, yh)),
            ((xm, y0 - 0.05), (xh, 0.05)),
            ((xm, y1 + 0.05), (xh, 0.05)),
        ):
            walls.append(
                f'<geom type="box" pos="{x} {y} 0.4" size="{hx} {hy} 0.4" contype="4" conaffinity="3"/>'
            )
        floor_size = f"{max(5.0, abs(x0) + 1, abs(x1) + 1)} {max(4.0, abs(y0) + 1, abs(y1) + 1)}"
    obstacle_geoms = (_obstacle_xml(index, slot, movable) for index, slot in enumerate(obstacles))
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco model="playbook_carry">
      <compiler angle="radian"/>
      <option timestep="{substep}" gravity="0 0 -{GRAVITY}" integrator="implicitfast"
              solver="Newton" iterations="20" tolerance="1e-8"/>
      <default>
        <geom condim="3" friction="0.5 0.005 0.0001"
              solref="0.012 1" solimp="0.9 0.95 0.001 0.5 2" margin="0"/>
      </default>
      <worldbody>
        <geom name="floor" type="plane" size="{floor_size} 0.1" contype="8" conaffinity="2"/>
        {"".join(walls)}
        {"".join(obstacle_geoms)}
        {_mover_xml(_MOVER_NAMES[0], _END_Y[0])}
        {_mover_xml(_MOVER_NAMES[1], _END_Y[1])}
        <body name="bar" pos="0 0 {WRIST_HEIGHT}">
          <freejoint/>
          <geom type="box" size="{BAR_HALF_WIDTH} {BAR_HALF_LENGTH} {BAR_HALF_THICKNESS}"
                contype="2" conaffinity="13" mass="{BAR_MASS}"/>
          <site name="minus_wrist" pos="0 {-GRASP_OFFSET} 0" rgba="0.2 0.4 1 1"/>
          <site name="plus_wrist" pos="0 {GRASP_OFFSET} 0" rgba="1 0.4 0.2 1"/>
        </body>
      </worldbody>
    </mujoco>
    """)


def _yaw_rotation(yaw: float) -> NDArray[np.float64]:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array(((c, -s), (s, c)))


def _limit_norm(vector: NDArray[np.float64], limit: float) -> NDArray[np.float64]:
    norms = np.sqrt((vector * vector).sum(axis=1, keepdims=True))
    return vector * (limit / np.maximum(norms, limit))


def _finite_center(value: ArrayLike, name: str) -> tuple[float, float]:
    center = np.asarray(value, dtype=np.float64)
    if center.shape != (2,) or not np.isfinite(center).all():
        raise ValueError(f"{name} must be a finite (x, y) pair")
    return float(center[0]), float(center[1])


class CarryingEnv:
    """Two planar Movers physically carrying a free 3D Bar.

    The yaw-zero Bar lies along arena y, with minus_end at negative y and
    positive Bar-frame x pointing down the arena. Joint actions have shape
    (2, 3) in end order. Observations have shape (2, 4, 120), oldest frame first.
    Call reset before stepping. Each completed episode returns one outcome.

    Frame slices are own Mover state [0:7], partner state [7:14], Bar state
    [14:23], own wrench [23:29], own grasp command [29:32], goal [32:36],
    four wall half-planes [36:48], and eight obstacle slots [48:120].
    """

    def __init__(
        self,
        *,
        max_steps: int = 1500,
        substep: float = 0.002,
        obstacles: Sequence[ObstacleSlot] | None = None,
        short_goal: bool = False,
        goal_center: tuple[float, float] | None = None,
        movable_obstacles: bool = False,
        arena_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> None:
        if arena_bounds is not None:
            (x0, x1), (y0, y1) = arena_bounds
            if not (np.isfinite([x0, x1, y0, y1]).all() and x0 < x1 and y0 < y1):
                raise ValueError("arena_bounds must be finite ((x0, x1), (y0, y1)) with x0 < x1, y0 < y1")
            arena_bounds = ((float(x0), float(x1)), (float(y0), float(y1)))
        # None = the legacy arena (ARENA_X_BOUNDS, ARENA_Y_BOUNDS), built exactly as before.
        self._arena_bounds = arena_bounds
        self._walls = _WALLS if arena_bounds is None else _wall_planes(*arena_bounds)
        if max_steps < 1 or substep not in (0.001, 0.002):
            raise ValueError("expected a positive horizon and 1 ms or 2 ms Substeps")
        self.max_steps = max_steps
        self.substep = substep
        self._goal_center = (
            (SHORT_GOAL_CENTER if short_goal else GOAL_CENTER)
            if goal_center is None
            else _finite_center(goal_center, "goal_center")
        )
        self._default_goal_center = self._goal_center
        self._movable_obstacles = bool(movable_obstacles)
        self._substeps = round(STEP_SECONDS / substep)
        self._detach_substeps = round(DETACH_SECONDS / substep)
        self._impact_substeps = round(COLLISION_IMPULSE_SECONDS / substep)
        self._penetration_substeps = round(COLLISION_DEPTH_SECONDS / substep)
        self._rng = np.random.default_rng()
        self._task1 = obstacles is None
        self._obstacles = (
            (ObstacleSlot("circle", (1.65, 0.0), radius=0.24),)
            if obstacles is None
            else tuple(obstacles)
        )
        if len(self._obstacles) > OBSTACLE_SLOTS:
            raise ValueError("at most eight obstacles fit the observation contract")
        self._active_obstacles = self._obstacles
        self._model = _build_model(
            substep, self._obstacles, self._task1 or self._movable_obstacles, arena_bounds
        )
        self._obstacle_geom_ids = [
            self._model.geom(f"obstacle_{i}").id for i in range(len(self._obstacles))
        ]
        self._data = mujoco.MjData(self._model)
        self._body_ids = np.array([self._model.body(name).id for name in _MOVER_NAMES])
        self._bar_id = self._model.body("bar").id
        self._bar_matrix = self._data.xmat[self._bar_id].reshape(3, 3)
        self._grasp_ids = [self._model.site(f"{name}_grasp").id for name in _MOVER_NAMES]
        self._wrist_ids = [self._model.site(name).id for name in ("minus_wrist", "plus_wrist")]
        self._floor_id = self._model.geom("floor").id
        self._commands = np.zeros((2, 3))
        self._motor_effort = np.zeros((2, 3))
        self._motor_stiffness = np.ones(2)
        self._wrench = np.zeros((2, 6))  # Bar-on-Mover at the Bar wrist site, in arena axes.
        self._midpoint = np.zeros((2, 3))
        self._midpoint_moment = np.zeros((2, 3))
        self._contacts: dict[tuple[int, int], tuple[int, float, int]] = {}
        self._load_substeps = np.zeros((2, 2), dtype=int)
        self._load_norms = np.zeros((2, 2))
        self._peak_load_norms = np.zeros((2, 2))
        self._history = np.empty((2, HISTORY_FRAMES, FRAME_SIZE), dtype=np.float32)
        self._step_count = 0
        self._dwell_steps = 0
        self._outcome: Outcome | None = None
        # Training-only: when True, a collision is counted instead of ending the episode.
        self.soft_collisions = False
        # Success radius; training may widen it (default = GOAL_RADIUS).
        self.goal_radius = GOAL_RADIUS
        self.goal_dwell_steps = GOAL_DWELL_STEPS
        self.soft_collision_steps = 0
        self._last_penetration = False
        self._pillar_offset: float | None = None
        self._started = False
        self._lateral_force: tuple[int, float, int] | None = None
        self._fast: tuple | None = None  # compiled sub-step arguments (_fast_args)

    @property
    def arena_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """Inner wall faces ((x0, x1), (y0, y1)) in arena axes."""
        if self._arena_bounds is None:
            return (ARENA_X_BOUNDS, ARENA_Y_BOUNDS)
        return self._arena_bounds

    @property
    def goal_center(self) -> tuple[float, float]:
        """The center of the goal disk in arena axes."""
        return self._goal_center

    @property
    def obstacles(self) -> tuple[ObstacleSlot, ...]:
        """Current obstacle geometry in arena axes, in observation slot order."""
        if self._pillar_offset is None:
            return self._active_obstacles
        pillar = self._active_obstacles[0]
        return (replace(pillar, center=(pillar.center[0], self._pillar_offset)),)

    @property
    def active_contacts(self) -> int:
        """Number of non-floor geom pairs in contact after the latest Substep."""
        return len(self._contacts)

    def reset(
        self,
        seed: int | None = None,
        *,
        pillar_offset: float | None = None,
        bar_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
        planar_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
        mover_offsets: ArrayLike = ((0.0, 0.0), (0.0, 0.0)),
        bar_height: float | None = None,
        bar_vertical_velocity: float = 0.0,
        goal_center: tuple[float, float] | None = None,
        obstacle_centers: Sequence[tuple[float, float]] | None = None,
        obstacle_radii: Sequence[float | None] | None = None,
    ) -> Observation:
        """Return four copies of the initial observation in minus/plus end order.

        By default, reset samples one of the five Task 1 offsets from the seeded
        RNG and starts in a level carry with static gravity preload. Custom
        scenes and calibration starts can use the keyword overrides. Poses,
        velocities and per-Mover planar offsets are expressed in arena axes.
        Explicit obstacle centers require movable_obstacles and override the
        Task 1 offset when supplied. Omitting scene overrides restores defaults.
        """
        mover_offsets = np.asarray(mover_offsets, dtype=np.float64)
        start_values = (*bar_pose, *planar_velocity, bar_vertical_velocity)
        if (
            mover_offsets.shape != (2, 2)
            or not np.isfinite(mover_offsets).all()
            or not np.isfinite(start_values).all()
            or (bar_height is not None and not np.isfinite(bar_height))
        ):
            raise ValueError(
                "start poses and velocities must be finite and mover_offsets must be (2, 2)"
            )
        goal = (
            self._default_goal_center
            if goal_center is None
            else _finite_center(goal_center, "goal_center")
        )
        active_obstacles = self._obstacles
        if obstacle_centers is not None:
            if not self._movable_obstacles or len(obstacle_centers) != len(self._obstacles):
                raise ValueError("obstacle_centers requires one center per movable obstacle")
            active_obstacles = tuple(
                replace(slot, center=_finite_center(center, "obstacle_centers"))
                for slot, center in zip(self._obstacles, obstacle_centers)
            )
        if obstacle_radii is not None:
            # Per-episode circle radius (None keeps the built radius). Needs movable obstacles.
            if not self._movable_obstacles or len(obstacle_radii) != len(self._obstacles):
                raise ValueError("obstacle_radii requires one entry per movable obstacle")
            resized = []
            for slot, radius in zip(active_obstacles, obstacle_radii):
                if radius is not None:
                    if slot.kind != "circle" or not np.isfinite(radius) or radius <= 0:
                        raise ValueError("obstacle_radii only sets positive circle radii")
                    slot = replace(slot, radius=float(radius))
                resized.append(slot)
            active_obstacles = tuple(resized)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        if self._task1:
            if pillar_offset is None:
                pillar_offset = float(self._rng.choice(PILLAR_OFFSETS))
            elif pillar_offset not in PILLAR_OFFSETS:
                raise ValueError("pillar_offset must be one of the five Task 1 offsets")
        elif pillar_offset is not None:
            raise ValueError("pillar_offset only applies to the default Task 1 scene")
        self._pillar_offset = pillar_offset if obstacle_centers is None else None
        self._goal_center = goal
        self._active_obstacles = active_obstacles

        mujoco.mj_resetData(self._model, self._data)
        self._sync_obstacle_positions()
        x, y, yaw = bar_pose
        height = WRIST_HEIGHT - BAR_MASS * GRAVITY / (2 * WRIST_STIFFNESS[2])
        self._data.qpos[6:] = (
            x,
            y,
            height if bar_height is None else bar_height,
            np.cos(yaw / 2),
            0.0,
            0.0,
            np.sin(yaw / 2),
        )

        rotation = _yaw_rotation(yaw)
        end_offsets = np.outer(_END_Y, rotation[:, 1])
        vx, vy, yaw_rate = planar_velocity
        mover_qpos = self._data.qpos[:6].reshape(2, 3)
        mover_qpos[:, :2] = (x, y) + end_offsets + mover_offsets
        mover_qpos[:, 1] -= _END_Y
        mover_qpos[:, 2] = yaw
        mover_qvel = self._data.qvel[:6].reshape(2, 3)
        mover_qvel[:, :2] = (vx, vy) + yaw_rate * end_offsets[:, ::-1] * (-1, 1)
        mover_qvel[:, 2] = yaw_rate
        self._data.qvel[6:] = (vx, vy, bar_vertical_velocity, 0.0, 0.0, yaw_rate)

        self._commands.fill(0)
        self._motor_effort.fill(0)
        self._motor_stiffness.fill(1)
        self._load_substeps.fill(0)
        self._contacts.clear()
        self._step_count = 0
        self._dwell_steps = 0
        self.soft_collision_steps = 0
        self._outcome = None
        self._started = True
        self._lateral_force = None
        mujoco.mj_forward(self._model, self._data)
        self._measure_wrists()
        self._peak_load_norms[:] = self._load_norms
        self._history[:] = self._observe()[:, None]
        return self._history.copy()

    def _bar_yaw(self) -> float:
        return float(np.arctan2(self._bar_matrix[1, 0], self._bar_matrix[0, 0]))

    def _measure_wrists(self) -> None:
        data = self._data
        qvel = data.qvel
        bar_omega = self._bar_matrix @ qvel[9:12]
        rotation_error = np.empty(3)
        site_velocity = np.empty(3)
        shifted_moment = np.empty(3)
        for i, body_id in enumerate(self._body_ids):
            grasp = data.site_xpos[self._grasp_ids[i]]
            wrist = data.site_xpos[self._wrist_ids[i]]
            midpoint = self._midpoint[i]
            midpoint[:] = (grasp + wrist) * 0.5
            lever = midpoint - data.xpos[self._bar_id]
            mujoco.mju_cross(site_velocity, bar_omega, lever)
            site_velocity += qvel[6:9]
            mover_vx, mover_vy, mover_omega = qvel[i * 3 : i * 3 + 3]
            lever = midpoint - grasp
            site_velocity[0] -= mover_vx - mover_omega * lever[1]
            site_velocity[1] -= mover_vy + mover_omega * lever[0]
            force_local = WRIST_STIFFNESS * ((wrist - grasp) @ self._bar_matrix) + WRIST_DAMPING * (
                site_velocity @ self._bar_matrix
            )
            force = self._wrench[i, :3]
            force[:] = self._bar_matrix @ force_local

            mujoco.mju_subQuat(rotation_error, data.xquat[self._bar_id], data.xquat[body_id])
            rotation_error_world = data.xmat[body_id].reshape(3, 3) @ rotation_error
            omega_error = bar_omega.copy()
            omega_error[2] -= mover_omega
            moment_local = WRIST_ROT_STIFFNESS * (
                rotation_error_world @ self._bar_matrix
            ) + WRIST_ROT_DAMPING * (omega_error @ self._bar_matrix)
            self._midpoint_moment[i] = self._bar_matrix @ moment_local
            mujoco.mju_cross(shifted_moment, midpoint - wrist, force)
            self._wrench[i, 3:] = self._midpoint_moment[i] + shifted_moment
        squared = self._wrench.reshape(2, 2, 3)
        self._load_norms[:] = np.sqrt(np.einsum("ijk,ijk->ij", squared, squared))

    def _apply_wrists(self) -> None:
        data = self._data
        body_wrench = data.xfrc_applied
        body_wrench[self._bar_id].fill(0)
        moment_arm = np.empty(3)
        for i, body_id in enumerate(self._body_ids):
            force = self._wrench[i, :3]
            moment = self._midpoint_moment[i]
            midpoint = self._midpoint[i]
            mover = body_wrench[body_id]
            mover[:3] = force
            lever = midpoint - data.xipos[body_id]
            mujoco.mju_cross(mover[3:], lever, force)
            mover[3:] += moment
            bar = body_wrench[self._bar_id]
            bar[:3] -= force
            lever = midpoint - data.xipos[self._bar_id]
            mujoco.mju_cross(moment_arm, lever, force)
            bar[3:] -= moment + moment_arm

    def _target_commands(self, actions: NDArray[np.float64]) -> NDArray[np.float64]:
        rotation = _yaw_rotation(self._bar_yaw())
        target = np.clip(actions, -1, 1) * _TWIST_SCALE
        lever = self._data.site_xpos[self._grasp_ids, :2] - self._data.qpos[6:8]
        velocity = target[:, :2] @ rotation.T + target[:, 2:] * lever[:, ::-1] * (-1, 1)
        target[:, :2] = _limit_norm(velocity, SPEED_SCALE)
        return target

    def _apply_servo(self, target: NDArray[np.float64]) -> None:
        delta = target - self._commands
        self._commands[:, :2] += _limit_norm(delta[:, :2], 1.5 * self.substep)
        self._commands[:, 2] += np.clip(delta[:, 2], -2.5 * self.substep, 2.5 * self.substep)
        error = self._commands - self._data.qvel[:6].reshape(2, 3)
        stiffness = self._motor_stiffness
        linear = stiffness[:, None]
        self._motor_effort[:, :2] = _limit_norm(error[:, :2] * (200.0 * linear), 65.0 * linear)
        yaw_cap = 6.0 * stiffness
        self._motor_effort[:, 2] = np.clip(error[:, 2] * yaw_cap, -yaw_cap, yaw_cap)
        self._data.qfrc_applied[:6] = self._motor_effort.ravel()

    def set_motor_stiffness(self, stiffness: ArrayLike) -> None:
        """Set velocity-servo gain and effort multipliers in minus/plus end order."""
        values = np.asarray(stiffness, dtype=np.float64)
        if values.shape != (2,) or not np.all((MIN_MOTOR_STIFFNESS <= values) & (values <= 1.0)):
            raise ValueError("motor stiffness must be two values in [0.15, 1.0]")
        self._motor_stiffness[:] = values

    def _collision(self) -> bool:
        """Score the contact solve just integrated, before recomputing positions."""
        if not self._data.ncon:
            self._contacts.clear()
            return False
        pairs: dict[tuple[int, int], tuple[float, float]] = {}
        force = np.empty(6)
        for i, contact in enumerate(self._data.contact):
            pair = tuple(sorted(map(int, contact.geom)))
            if self._floor_id in pair:
                continue
            impulse, depth = pairs.get(pair, (0.0, 0.0))
            mujoco.mj_contactForce(self._model, self._data, i, force)
            pairs[pair] = (impulse + force[0] * self.substep, max(depth, -contact.dist))

        active = {}
        collision = False
        self._last_penetration = False
        for pair, (impulse, depth) in pairs.items():
            age, total_impulse, depth_substeps = self._contacts.get(pair, (0, 0.0, 0))
            if age < self._impact_substeps:
                total_impulse += impulse
            depth_substeps = depth_substeps + 1 if depth >= COLLISION_DEPTH else 0
            active[pair] = (age + 1, total_impulse, depth_substeps)
            penetration = depth_substeps >= self._penetration_substeps
            self._last_penetration |= penetration
            collision |= total_impulse >= COLLISION_IMPULSE or penetration
        self._contacts = active
        return collision

    def set_lateral_force(self, mover: int, force_y: float, steps: int) -> None:
        """Schedule signed arena-y Newtons on one Mover's center of mass.

        Mover 0 is minus_end and 1 is plus_end. Apply at every Substep of the
        next `steps` Steps. This replaces any pending force. Zero force or zero
        Steps clears it. Reset clears the schedule and snapshots preserve it.
        The schedule is hidden from Actors. For a y-reflected experiment use
        `1 - mover` and `-force_y`.
        """
        if not self._started or self._outcome is not None:
            raise RuntimeError("reset is required before scheduling a force")
        if not isinstance(mover, (int, np.integer)) or mover not in (0, 1):
            raise ValueError("mover must be 0 (minus_end) or 1 (plus_end)")
        if not isinstance(steps, (int, np.integer)) or steps < 0 or not np.isfinite(force_y):
            raise ValueError("expected a finite force and a nonnegative integer Step count")
        self._lateral_force = (
            (int(mover), float(force_y), int(steps)) if force_y and steps else None
        )

    def step(self, actions: ArrayLike) -> tuple[Observation, Outcome | None, CarryingInfo]:
        """Advance one 20 ms Step, unless a physical terminal event ends it early."""
        if not self._started or self._outcome is not None:
            raise RuntimeError("reset is required before stepping a new episode")
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (2, 3) or not np.isfinite(actions).all():
            raise ValueError("expected finite (2, 3) actions in minus_end, plus_end order")
        target = self._target_commands(actions)
        pulse = self._lateral_force
        self._peak_load_norms[:] = self._load_norms
        contact_observed = bool(self._data.ncon)
        if _fastphys.ENGINE is not None:
            contact_observed = self._fast_substeps(target, pulse, contact_observed)
        else:
            contact_observed = self._substep_range(0, target, pulse, contact_observed)

        if pulse is not None:
            mover, force_y, remaining = pulse
            self._lateral_force = (mover, force_y, remaining - 1) if remaining > 1 else None
        self._step_count += 1
        goal_error = self._data.qpos[6:8] - self._goal_center
        in_goal = goal_error @ goal_error <= self.goal_radius**2
        self._dwell_steps = self._dwell_steps + 1 if in_goal else 0
        if self._outcome is None:
            if in_goal and self._dwell_steps >= self.goal_dwell_steps:
                self._outcome = "success"
            elif self._step_count >= self.max_steps:
                self._outcome = "timeout"
        self._history[:, :-1] = self._history[:, 1:]
        self._history[:, -1] = self._observe()
        return self._history.copy(), self._outcome, self._telemetry(contact_observed)

    def _substep_range(self, start: int, target, pulse, contact_observed: bool) -> bool:
        """The numpy sub-step loop from sub-step `start` (sets self._outcome on an early end)."""
        for _ in range(start, self._substeps):
            if self._data.ncon and np.any(self._data.contact.geom == self._floor_id):
                self._outcome = "drop"
                break
            above_limit = self._load_norms > (DETACH_FORCE, DETACH_MOMENT)
            self._load_substeps[:] = (self._load_substeps + 1) * above_limit
            self._apply_wrists()
            if pulse is not None:
                mover, force_y, _ = pulse
                self._data.xfrc_applied[self._body_ids[mover], 1] += force_y
            self._apply_servo(target)
            mujoco.mj_step(self._model, self._data)
            contact_observed |= bool(self._data.ncon)
            collision = self._collision()
            mujoco.mj_step1(self._model, self._data)
            contact_observed |= bool(self._data.ncon)
            self._measure_wrists()
            np.maximum(self._peak_load_norms, self._load_norms, out=self._peak_load_norms)
            if self._data.ncon and np.any(self._data.contact.geom == self._floor_id):
                self._outcome = "drop"
            elif collision and self.soft_collisions and not self._last_penetration:
                self.soft_collision_steps += 1
            elif collision:
                self._outcome = "collision"
            elif np.any(self._load_substeps >= self._detach_substeps):
                self._outcome = "detach"
            if self._outcome is not None:
                break
        return contact_observed

    def _substep_tail(self, after_step1: bool) -> tuple[bool, bool]:
        """The numpy rest of one sub-step whose mj_step (and, if after_step1, mj_step1) the compiled
        kernel already ran. Returns (contact seen, episode ended)."""
        observed = bool(self._data.ncon)
        collision = False if after_step1 else self._collision()
        if not after_step1:
            mujoco.mj_step1(self._model, self._data)
            observed |= bool(self._data.ncon)
        self._measure_wrists()
        np.maximum(self._peak_load_norms, self._load_norms, out=self._peak_load_norms)
        if self._data.ncon and np.any(self._data.contact.geom == self._floor_id):
            self._outcome = "drop"
        elif collision and self.soft_collisions and not self._last_penetration:
            self.soft_collision_steps += 1
        elif collision:
            self._outcome = "collision"
        elif np.any(self._load_substeps >= self._detach_substeps):
            self._outcome = "detach"
        return observed, self._outcome is not None

    def _fast_args(self) -> tuple:
        """Fixed kernel arguments (MjData views and addresses never move during this env's life)."""
        if self._fast is None:
            engine, d = _fastphys.ENGINE, self._data
            scratch = np.zeros(32)
            addr = np.array((*engine.functions, self._model._address, d._address,
                             d.xfrc_applied.ctypes.data, d.xquat.ctypes.data, scratch.ctypes.data), np.int64)
            idx = np.array((*self._body_ids, self._bar_id, *self._grasp_ids, *self._wrist_ids), np.int64)
            consts = np.array((DETACH_FORCE, DETACH_MOMENT, 1.5 * self.substep, 2.5 * self.substep,
                               *WRIST_STIFFNESS, *WRIST_DAMPING, *WRIST_ROT_STIFFNESS, *WRIST_ROT_DAMPING))
            self._fast = (engine.ncon_view(d), d.qvel, d.xpos, d.xmat, d.xipos, d.site_xpos,
                          d.xfrc_applied, d.qfrc_applied, idx, scratch, consts, addr, engine.forms)
        return self._fast

    def _fast_substeps(self, target, pulse, contact_observed: bool) -> bool:
        """The sub-step loop through the compiled kernel (cocarry._fastphys); same results as
        _substep_range. Sub-steps with contacts finish in numpy."""
        ncon, qvel, xpos, xmat, xipos, site_xpos, xfrc, qfrc, idx, scratch, consts, addr, forms = \
            self._fast_args()
        mover, force_y = (pulse[0], pulse[1]) if pulse is not None else (-1, 0.0)
        target = np.ascontiguousarray(target, dtype=np.float64)
        k, n = 0, self._substeps
        while k < n:
            k, status, cleared = _fastphys.kernel(
                k, n, ncon, qvel, xpos, xmat, xipos, site_xpos, xfrc, qfrc, idx, self._commands,
                self._motor_effort, self._motor_stiffness, self._wrench, self._midpoint,
                self._midpoint_moment, self._load_substeps, self._load_norms, self._peak_load_norms,
                target, scratch, consts, addr, mover, float(force_y), self._detach_substeps, forms)
            if cleared:
                self._contacts.clear()
            if status == _fastphys.DONE:
                break
            if status == _fastphys.DETACH:
                self._outcome = "detach"
                break
            if status == _fastphys.CONTACT_AT_START:  # the whole sub-step k in numpy
                contact_observed = self._substep_range(n - 1, target, pulse, contact_observed)
                if self._outcome is not None:
                    break
            else:
                observed, ended = self._substep_tail(status == _fastphys.CONTACT_AFTER_STEP1)
                contact_observed |= observed
                if ended:
                    break
            k += 1
        return contact_observed

    def telemetry(self) -> CarryingInfo:
        """Return a detached copy of the latest privileged simulation telemetry."""
        if not self._started:
            raise RuntimeError("reset is required before reading telemetry")
        return self._telemetry(bool(self._data.ncon))

    def _telemetry(self, contact_observed: bool) -> CarryingInfo:
        qpos, qvel = self._data.qpos, self._data.qvel
        poses = qpos[:6].reshape(2, 3).copy()
        poses[:, 1] += _END_Y
        return CarryingInfo(
            step_count=self._step_count,
            time=self._data.time,
            pillar_offset=self._pillar_offset,
            bar_pose=np.array((qpos[6], qpos[7], self._bar_yaw())),
            bar_height=float(qpos[8]),
            mover_poses=poses,
            wrist_force_norms=self._load_norms[:, 0].copy(),
            wrist_moment_norms=self._load_norms[:, 1].copy(),
            peak_wrist_force_norms=self._peak_load_norms[:, 0].copy(),
            peak_wrist_moment_norms=self._peak_load_norms[:, 1].copy(),
            grasp_commands=self._commands.copy(),
            motor_effort=self._motor_effort.copy(),
            wrist_wrenches=self._wrench.copy(),
            contact_observed=contact_observed,
            motor_stiffness=self._motor_stiffness.copy(),
            bar_twist=np.array((qvel[6], qvel[7], (self._bar_matrix @ qvel[9:12])[2])),
        )

    def _config(self) -> tuple:
        return (
            self.max_steps,
            self.substep,
            self._task1,
            self._obstacles,
            self._default_goal_center,
            self._movable_obstacles,
            self._arena_bounds,
        )

    def _sync_obstacle_positions(self) -> None:
        if self._movable_obstacles:
            for i, obstacle in enumerate(self._active_obstacles):
                self._data.mocap_pos[i, :2] = obstacle.center
                geom = self._obstacle_geom_ids[i]
                if obstacle.kind == "circle" and self._model.geom_size[geom, 0] != obstacle.radius:
                    self._model.geom_size[geom, 0] = obstacle.radius
                    self._model.geom_rbound[geom] = np.hypot(obstacle.radius, 0.4)
                    self._model.geom_aabb[geom, 3:5] = obstacle.radius
                    # The body's bounding box drives the collision mid-phase: resize it too.
                    body = self._model.geom_bodyid[geom]
                    bvh = self._model.body_bvhadr[body]
                    self._model.bvh_aabb[bvh : bvh + self._model.body_bvhnum[body], 3:5] = obstacle.radius
        if self._task1 and self._pillar_offset is not None:
            self._data.mocap_pos[0, 1] = self._pillar_offset

    def save_state(self) -> EnvSnapshot:
        """Capture MuJoCo integration state plus servo slew, wrist debounce,
        contact counters, observation history, goal dwell, force schedule and reset RNG."""
        physics = np.empty(mujoco.mj_stateSize(self._model, _SNAPSHOT_PHYSICS))
        mujoco.mj_getState(self._model, self._data, physics, _SNAPSHOT_PHYSICS)
        arrays = tuple((name, getattr(self, name).copy()) for name in _SNAPSHOT_ARRAYS)
        for array in (physics, *(value for _, value in arrays)):
            array.flags.writeable = False
        return EnvSnapshot(
            _config=self._config(),
            _physics=physics,
            _arrays=arrays,
            _contacts=tuple(self._contacts.items()),
            _scalars=tuple((name, getattr(self, name)) for name in _SNAPSHOT_SCALARS),
            _rng_state=copy.deepcopy(self._rng.bit_generator.state),
        )

    def restore_state(self, snapshot: EnvSnapshot) -> Observation:
        """Return this environment to a saved state and its (2, 4, 120) observation.

        Replaying the same actions afterwards reproduces the original Steps byte
        for byte."""
        if snapshot._config != self._config():
            raise ValueError("snapshot was saved from a different environment configuration")
        mujoco.mj_setState(self._model, self._data, snapshot._physics, _SNAPSHOT_PHYSICS)
        self._motor_stiffness.fill(1.0)  # Snapshots made before stiffness used nominal gains.
        for name, value in snapshot._arrays:
            getattr(self, name)[...] = value
        self._contacts = dict(snapshot._contacts)
        for name, value in snapshot._scalars:
            setattr(self, name, value)
        self._sync_obstacle_positions()
        mujoco.mj_step1(self._model, self._data)
        self._rng = np.random.default_rng()
        self._rng.bit_generator.state = copy.deepcopy(snapshot._rng_state)
        return self._history.copy()

    def _observe(self) -> Observation:
        qpos, qvel = self._data.qpos, self._data.qvel
        yaw = self._bar_yaw()
        rotation = _yaw_rotation(yaw)
        center = qpos[6:8]
        movers = np.empty((2, 7))
        mover_xy = self._data.xpos[self._body_ids, :2]
        mover_velocities = qvel[:6].reshape(2, 3)
        relative_yaw = qpos[2:6:3] - yaw
        movers[:, :2] = (mover_xy - center) @ rotation / POSITION_SCALE
        movers[:, 2] = np.cos(relative_yaw)
        movers[:, 3] = np.sin(relative_yaw)
        movers[:, 4:6] = mover_velocities[:, :2] @ rotation / SPEED_SCALE
        movers[:, 6] = mover_velocities[:, 2] / YAW_RATE_SCALE

        frame = np.zeros((2, FRAME_SIZE), dtype=np.float32)
        frame[:, 0:7] = movers
        frame[:, 7:14] = movers[::-1]
        roll = np.arctan2(self._bar_matrix[2, 1], self._bar_matrix[2, 2])
        pitch = np.arctan2(-self._bar_matrix[2, 0], np.hypot(*self._bar_matrix[2, 1:]))
        frame[:, 14:17] = (qpos[8] / POSITION_SCALE, roll / np.pi, pitch / np.pi)
        frame[:, 17:19] = qvel[6:8] @ rotation / SPEED_SCALE
        frame[:, 19] = qvel[8] / SPEED_SCALE
        bar_omega = self._bar_matrix @ qvel[9:12]
        frame[:, 20:22] = bar_omega[:2] @ rotation / YAW_RATE_SCALE
        frame[:, 22] = bar_omega[2] / YAW_RATE_SCALE

        wrench = self._wrench.copy()
        wrench[:, :2] = wrench[:, :2] @ rotation
        wrench[:, 3:5] = wrench[:, 3:5] @ rotation
        frame[:, 23:29] = wrench / _WRENCH_SCALE
        frame[:, 29:31] = self._commands[:, :2] @ rotation / SPEED_SCALE
        frame[:, 31] = self._commands[:, 2] / YAW_RATE_SCALE
        frame[:, 32:34] = (self._goal_center - center) @ rotation / POSITION_SCALE
        frame[:, 34:36] = (GOAL_RADIUS / POSITION_SCALE, 0.0)

        normals = self._walls[:, :2]
        distance = (normals @ center - self._walls[:, 2]) / POSITION_SCALE
        frame[:, 36:48] = np.column_stack((normals @ rotation, distance)).ravel()
        for i, obstacle in enumerate(self.obstacles):
            obs_xy = (obstacle.center - center) @ rotation / POSITION_SCALE
            circle = obstacle.kind == "circle"
            angle = obstacle.yaw - yaw
            start = 48 + i * OBSTACLE_SLOT_SIZE
            frame[:, start : start + OBSTACLE_SLOT_SIZE] = (
                1.0,
                float(circle),
                *obs_xy,
                obstacle.radius / POSITION_SCALE,
                obstacle.half_extents[0] / POSITION_SCALE,
                obstacle.half_extents[1] / POSITION_SCALE,
                0.0 if circle else np.cos(angle),
                0.0 if circle else np.sin(angle),
            )
        return frame


# A y-mirror reflects arena y. It swaps minus_end and plus_end, negates y
# translations and yaw, and flips the polar/axial components of each vector.
_MIRROR_TWIST = np.array((1.0, -1.0, -1.0))
_MIRROR_MOTOR_ACTION = np.array((1.0, -1.0, -1.0, 1.0))
_MIRROR_WRENCH = np.array((1.0, -1.0, 1.0, -1.0, 1.0, -1.0))


def joint_motor_actions(actions: ArrayLike) -> NDArray[np.float64]:
    """Pack two local twists, allowing an optional stiffness action per Mover."""
    if isinstance(actions, np.ndarray) and actions.shape in ((2, 3), (2, 4)):
        joint = np.asarray(actions, dtype=np.float64)
    else:
        rows = tuple(np.asarray(action, dtype=np.float64) for action in actions)
        if len(rows) != 2 or any(row.shape not in ((3,), (4,)) for row in rows):
            raise ValueError("expected two Mover actions with three or four components each")
        if rows[0].shape != rows[1].shape:
            rows = tuple(np.append(row, 1.0) if row.size == 3 else row for row in rows)
        joint = np.stack(rows)
    if not np.isfinite(joint).all():
        raise ValueError("expected finite Mover actions")
    return joint


def mirror_actions(actions: ArrayLike) -> NDArray[np.float64]:
    """Reflect joint Bar-frame actions across arena y and exchange Bar ends."""
    joint = joint_motor_actions(actions)
    return joint[::-1] * _MIRROR_MOTOR_ACTION[:joint.shape[1]]


def mirror_reset_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """Reflect `CarryingEnv.reset` keyword options across arena y."""
    mirrored = dict(options)
    if mirrored.get("pillar_offset") is not None:
        mirrored["pillar_offset"] = -mirrored["pillar_offset"] + 0.0
    for key in ("bar_pose", "planar_velocity"):
        if key in mirrored:
            mirrored[key] = tuple(np.asarray(mirrored[key], dtype=np.float64) * _MIRROR_TWIST)
    if "mover_offsets" in mirrored:
        offsets = np.asarray(mirrored["mover_offsets"], dtype=np.float64)
        mirrored["mover_offsets"] = offsets[::-1] * (1.0, -1.0)
    return mirrored


def mirror_info(info: CarryingInfo) -> CarryingInfo:
    """Reflect privileged telemetry across arena y, swapping end order."""
    return replace(
        info,
        pillar_offset=None if info.pillar_offset is None else -info.pillar_offset + 0.0,
        bar_pose=info.bar_pose * _MIRROR_TWIST,
        mover_poses=info.mover_poses[::-1] * _MIRROR_TWIST,
        wrist_force_norms=info.wrist_force_norms[::-1].copy(),
        wrist_moment_norms=info.wrist_moment_norms[::-1].copy(),
        peak_wrist_force_norms=info.peak_wrist_force_norms[::-1].copy(),
        peak_wrist_moment_norms=info.peak_wrist_moment_norms[::-1].copy(),
        grasp_commands=info.grasp_commands[::-1] * _MIRROR_TWIST,
        motor_effort=info.motor_effort[::-1] * _MIRROR_TWIST,
        wrist_wrenches=info.wrist_wrenches[::-1] * _MIRROR_WRENCH,
        motor_stiffness=info.motor_stiffness[::-1].copy(),
        bar_twist=None if info.bar_twist is None else info.bar_twist * _MIRROR_TWIST,
    )
