"""Hidden-Goal Doorway simulation and held-out scripted diagnostics."""

import copy
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cocarry.env import (
    ARENA_X_BOUNDS,
    ARENA_Y_BOUNDS,
    FRAME_SIZE,
    GOAL_DWELL_STEPS,
    GOAL_RADIUS,
    HISTORY_FRAMES,
    POSITION_SCALE,
    SPEED_SCALE,
    YAW_RATE_SCALE,
    CarryingEnv,
    CarryingInfo,
    EnvSnapshot,
    Observation,
    ObstacleSlot,
    Outcome,
    joint_motor_actions,
)
from cocarry.export import trajectory_frame, write_trajectory
from cocarry.policies import Actor
from cocarry.roles import MIRROR_INDEX, MIRROR_SIGN

DOORWAY_X = 1.65
DOORWAY_PASSAGE_X = 2.20
DOORWAY_EVAL_WIDTH = 0.90
DOORWAY_START_WIDTH = 1.90
DOORWAY_BOX_HALF_EXTENTS = (0.12, 0.95)
DOORWAY_DOCK_X = 3.50
POST_PARKED = (-5.0, 0.0)  # outside the arena: the post slot is unused
DOORWAY_DOCK_YS = (-0.90, 0.0, 0.90)
DECISION_REPEAT = 2
DEFAULT_MAX_DECISION_STEPS = 450

InformationMode = Literal[
    "informed_minus", "informed_plus", "both", "stale_minus", "stale_plus", "both_blind"
]
_INFORMATION_MODES = get_args(InformationMode)
_GOAL_SOURCES = {
    "informed_minus": ("true", "blind"),
    "informed_plus": ("blind", "true"),
    "both": ("true", "true"),
    "stale_minus": ("stale", "true"),
    "stale_plus": ("true", "stale"),
    "both_blind": ("blind", "blind"),
}

# Use a bijective wall permutation. On valid wall normals it is equivalent
# to the legacy mirror, which reconstructs redundant entries from other walls.
_MIRROR_INDEX = MIRROR_INDEX.copy()
_MIRROR_SIGN = MIRROR_SIGN.copy()
_MIRROR_INDEX[36:48] = (*range(36, 42), *range(45, 48), *range(42, 45))
_MIRROR_SIGN[36:48] = (1, -1, 1, 1, -1, 1, 1, -1, 1, 1, -1, 1)
_MIRROR_INDEX[48:66] = (*range(57, 66), *range(48, 57))
_MIRROR_SIGN[[51, 56, 60, 65]] = -1
# Slots 2-7 (One-Post post and any later slots) stay in place; their y offset (+3) and
# sin(angle) (+8) flip sign like slots 0-1.
for _slot in range(2, 8):
    _MIRROR_SIGN[[48 + 9 * _slot + 3, 48 + 9 * _slot + 8]] = -1


def doorway_obstacles(
    width: float = DOORWAY_EVAL_WIDTH,
) -> tuple[ObstacleSlot, ObstacleSlot]:
    """North and south boxes with the requested clear opening between them."""
    if not np.isfinite(width) or width <= 0:
        raise ValueError("doorway width must be finite and positive")
    y = DOORWAY_BOX_HALF_EXTENTS[1] + width / 2
    return (
        ObstacleSlot("box", (DOORWAY_X, y), half_extents=DOORWAY_BOX_HALF_EXTENTS),
        ObstacleSlot("box", (DOORWAY_X, -y), half_extents=DOORWAY_BOX_HALF_EXTENTS),
    )


def doorway_width_for_progress(progress: float) -> float:
    return float(
        np.interp(progress, (0.15, 0.50), (DOORWAY_START_WIDTH, DOORWAY_EVAL_WIDTH))
    )


def motor_stiffness_from_action(action: ArrayLike) -> NDArray[np.float64]:
    """Map a normalized action to the nominal gain fraction."""
    command = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
    return 1.0 - 0.425 * (1.0 - command)


def mirror_doorway_observation(obs: NDArray) -> Observation:
    """Reflect one Mover's frames. Reverse Mover order separately for a joint history."""
    return np.asarray(obs, dtype=np.float32)[..., _MIRROR_INDEX] * _MIRROR_SIGN


@dataclass(frozen=True)
class HapticObsConfig:
    hide_partner: bool = True
    noise_std: float = 0.02
    wrist_delay_steps: int = 1
    zero_wrist_wrench: bool = False

    def __post_init__(self) -> None:
        if not np.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")
        if (
            not isinstance(self.wrist_delay_steps, (int, np.integer))
            or self.wrist_delay_steps < 0
        ):
            raise ValueError("wrist_delay_steps must be a nonnegative integer")


@dataclass(frozen=True, eq=False)
class DoorwaySnapshot:
    _env: EnvSnapshot
    _haptic: HapticObsConfig
    _obs_rng_state: dict
    _wrenches: tuple[Observation, ...]
    _masked_history: Observation
    _raw_history: Observation
    _goal_y: float
    _stale_goal_y: float | None
    _info_mode: InformationMode
    _doorway_width: float
    _passed_doorway: bool
    _decision_steps: int
    _force_records: tuple[float, ...]
    _peak_wrist_moment: float
    _first_dock_dwelled_y: float | None
    _dock_candidate_y: float | None
    _dock_dwell_steps: int


class HiddenGoalDoorway:
    """Hold one action for two physics Steps and expose local sensor histories."""

    def __init__(
        self,
        *,
        max_decision_steps: int = DEFAULT_MAX_DECISION_STEPS,
        haptic: HapticObsConfig = HapticObsConfig(),
        post_radius: float | None = None,
        arena_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> None:
        if (
            not isinstance(max_decision_steps, (int, np.integer))
            or max_decision_steps < 1
        ):
            raise ValueError("max_decision_steps must be a positive integer")
        self.max_decision_steps = max_decision_steps
        self.haptic = haptic
        # Optional round post (One-Post Floor): a third obstacle slot, parked off the
        # arena unless reset() is given post_center.
        self.post_radius = post_radius
        post = (
            (ObstacleSlot("circle", POST_PARKED, radius=post_radius),)
            if post_radius is not None
            else ()
        )
        self.env = CarryingEnv(
            max_steps=max_decision_steps * DECISION_REPEAT,
            obstacles=doorway_obstacles() + post,
            goal_center=(DOORWAY_DOCK_X, 0.0),
            movable_obstacles=True,
            arena_bounds=arena_bounds,
        )
        self._wrenches: deque[Observation] = deque(maxlen=haptic.wrist_delay_steps + 1)
        self._masked_history = np.empty(
            (2, HISTORY_FRAMES, FRAME_SIZE), dtype=np.float32
        )
        self._raw_history = np.empty_like(self._masked_history)

    def reset(
        self,
        seed: int | None = None,
        *,
        doorway_width: float = DOORWAY_EVAL_WIDTH,
        goal_y: float | None = None,
        info_mode: InformationMode | None = None,
        stale_goal_y: float | None = None,
        bar_pose: tuple[float, float, float] | None = None,
        jitter: bool = True,
        goal_x: float = DOORWAY_DOCK_X,
        post_center: tuple[float, float] | None = None,
        post_size: float | None = None,
    ) -> Observation:
        centers = tuple(slot.center for slot in doorway_obstacles(doorway_width))
        radii = None
        if self.post_radius is not None:
            centers += (POST_PARKED if post_center is None else tuple(post_center),)
            # post_size: this episode's post radius (None = the built post_radius).
            radii = (None, None, self.post_radius if post_size is None else post_size)
        elif post_center is not None or post_size is not None:
            raise ValueError("post_center needs HiddenGoalDoorway(post_radius=...)")
        scene_seed, obs_seed = np.random.SeedSequence(seed).spawn(2)
        goal_seed, mode_seed, stale_seed, pose_seed = scene_seed.spawn(4)
        if goal_y is None:
            goal_y = float(np.random.default_rng(goal_seed).choice(DOORWAY_DOCK_YS))
        if info_mode is None:
            info_mode = (
                np.random.default_rng(mode_seed)
                .choice(_INFORMATION_MODES[:3], p=(0.4, 0.4, 0.2))
                .item()
            )
        if info_mode not in _GOAL_SOURCES:
            raise ValueError(f"unknown Information Mode: {info_mode!r}")
        if info_mode in ("stale_minus", "stale_plus"):
            if stale_goal_y is None:
                stale_goal_y = float(
                    np.random.default_rng(stale_seed).choice(
                        [y for y in DOORWAY_DOCK_YS if y != goal_y]
                    )
                )
            if not np.isfinite(stale_goal_y) or stale_goal_y == goal_y:
                raise ValueError(
                    "stale_goal_y must be finite and different from goal_y"
                )
        else:
            stale_goal_y = None
        if bar_pose is None:
            rng = np.random.default_rng(pose_seed)
            bar_pose = (
                (
                    0.0,
                    float(rng.uniform(-0.05, 0.05)),
                    float(np.deg2rad(rng.uniform(-5, 5))),
                )
                if jitter
                else (0.0, 0.0, 0.0)
            )
        initial = self.env.reset(
            seed,
            bar_pose=bar_pose,
            goal_center=(goal_x, goal_y),
            obstacle_centers=centers,
            obstacle_radii=radii,
        )
        self._obs_rng = np.random.default_rng(obs_seed)
        self.goal_y = float(goal_y)
        self.stale_goal_y = stale_goal_y
        self.info_mode = info_mode
        self.doorway_width = float(doorway_width)
        self.passed_doorway = False
        self.first_dock_dwelled_y: float | None = None
        self._dock_candidate_y: float | None = None
        self._dock_dwell_steps = 0
        self.decision_steps = 0
        self._force_records: list[float] = []
        self.peak_wrist_moment = 0.0
        self._raw_history[:] = initial
        latest = initial[:, -1]
        self._wrenches.clear()
        self._wrenches.extend([latest[:, 23:29].copy()] * self._wrenches.maxlen)
        self._masked_history[:] = self._mask(latest, self.telemetry().bar_pose)[:, None]
        return self._masked_history.copy()

    def _mask(self, latest: Observation, bar_pose: NDArray[np.float64]) -> Observation:
        frame = latest.copy()
        if self.haptic.hide_partner:
            frame[:, 7:14] = 0
        frame[:, 23:29] = self._wrenches[0]
        if self.haptic.noise_std > 0:
            frame[:, 17:29] += self._obs_rng.normal(0, self.haptic.noise_std, (2, 12))
        if self.haptic.zero_wrist_wrench:
            frame[:, 23:29] = 0
        for mover, source in enumerate(_GOAL_SOURCES[self.info_mode]):
            frame[mover, 35] = float(source != "blind")
            if source == "blind":
                frame[mover, 32:34] = 0
            elif source == "stale":
                x, y, yaw = bar_pose
                c, s = np.cos(yaw), np.sin(yaw)
                dx, dy = DOORWAY_DOCK_X - x, self.stale_goal_y - y
                frame[mover, 32:34] = (
                    np.array((c * dx + s * dy, -s * dx + c * dy)) / POSITION_SCALE
                )
        return frame

    def step(
        self, actions: ArrayLike
    ) -> tuple[Observation, Outcome | None, CarryingInfo]:
        """Execute two twists and optional per-Mover stiffness commands."""
        joint = joint_motor_actions(actions)
        stiffness = (
            motor_stiffness_from_action(joint[:, 3])
            if joint.shape[1] == 4
            else (1.0, 1.0)
        )
        self.env.set_motor_stiffness(stiffness)
        peak_force, peak_moment = np.zeros((2, 2))
        contact_observed = False
        for _ in range(DECISION_REPEAT):
            raw, outcome, info = self.env.step(joint[:, :3])
            self._wrenches.append(raw[:, -1, 23:29].copy())
            self._force_records.extend(info.peak_wrist_force_norms.tolist())
            np.maximum(peak_force, info.peak_wrist_force_norms, out=peak_force)
            np.maximum(peak_moment, info.peak_wrist_moment_norms, out=peak_moment)
            contact_observed |= info.contact_observed
            if outcome not in ("collision", "detach", "drop"):
                self.passed_doorway |= bool(info.bar_pose[0] >= DOORWAY_PASSAGE_X)
                if self.first_dock_dwelled_y is None:
                    self._track_dock_dwell(info.bar_pose)
            if outcome is not None:
                break
        self.peak_wrist_moment = max(self.peak_wrist_moment, float(peak_moment.max()))
        self.decision_steps += 1
        self._raw_history[:, :-1] = self._raw_history[:, 1:]
        self._raw_history[:, -1] = raw[:, -1]
        self._masked_history[:, :-1] = self._masked_history[:, 1:]
        self._masked_history[:, -1] = self._mask(raw[:, -1], info.bar_pose)
        info = replace(
            info,
            peak_wrist_force_norms=peak_force,
            peak_wrist_moment_norms=peak_moment,
            contact_observed=contact_observed,
        )
        return self._masked_history.copy(), outcome, info

    def _track_dock_dwell(self, bar_pose: NDArray[np.float64]) -> None:
        """Record the first full dwell at any dock, independent of the true goal."""
        dx = float(bar_pose[0]) - DOORWAY_DOCK_X
        y = float(bar_pose[1])
        candidate = (
            next(
                (
                    dock
                    for dock in DOORWAY_DOCK_YS
                    if dx**2 + (y - dock) ** 2 <= GOAL_RADIUS**2
                ),
                None,
            )
            if abs(dx) <= GOAL_RADIUS
            else None
        )
        if candidate is None:
            self._dock_dwell_steps = 0
        elif candidate == self._dock_candidate_y:
            self._dock_dwell_steps += 1
        else:
            self._dock_dwell_steps = 1
        self._dock_candidate_y = candidate
        if self._dock_dwell_steps >= GOAL_DWELL_STEPS:
            self.first_dock_dwelled_y = candidate

    @property
    def goal_center(self) -> tuple[float, float]:
        return self.env.goal_center

    @property
    def obstacles(self) -> tuple[ObstacleSlot, ...]:
        return self.env.obstacles

    @property
    def peak_wrist_force(self) -> float:
        return max(self._force_records, default=0.0)

    @property
    def p95_wrist_force(self) -> float:
        """95th percentile of per-wrist peak force across all physics Steps."""
        return (
            float(np.percentile(self._force_records, 95))
            if self._force_records
            else 0.0
        )

    def telemetry(self) -> CarryingInfo:
        return self.env.telemetry()

    def raw_observation(self) -> Observation:
        return self._raw_history.copy()

    def privileged_state(self) -> NDArray[np.float32]:
        """Flatten two raw frames, true dock, width and mode for the critic."""
        mode = [self.info_mode == name for name in _INFORMATION_MODES]
        return np.concatenate(
            (
                self._raw_history[:, -1].ravel(),
                (*self.goal_center, self.doorway_width),
                mode,
            ),
            dtype=np.float32,
        )

    def save_state(self) -> DoorwaySnapshot:
        """Capture simulator, sensor and scoring state for replay."""
        wrenches = tuple(wrench.copy() for wrench in self._wrenches)
        masked = self._masked_history.copy()
        raw = self._raw_history.copy()
        for array in (*wrenches, masked, raw):
            array.flags.writeable = False
        return DoorwaySnapshot(
            self.env.save_state(),
            self.haptic,
            copy.deepcopy(self._obs_rng.bit_generator.state),
            wrenches,
            masked,
            raw,
            self.goal_y,
            self.stale_goal_y,
            self.info_mode,
            self.doorway_width,
            self.passed_doorway,
            self.decision_steps,
            tuple(self._force_records),
            self.peak_wrist_moment,
            self.first_dock_dwelled_y,
            self._dock_candidate_y,
            self._dock_dwell_steps,
        )

    def restore_state(self, snapshot: DoorwaySnapshot) -> Observation:
        if snapshot._haptic != self.haptic:
            raise ValueError(
                "snapshot was saved with a different haptic observation configuration"
            )
        self.env.restore_state(snapshot._env)
        self._obs_rng = np.random.default_rng()
        self._obs_rng.bit_generator.state = copy.deepcopy(snapshot._obs_rng_state)
        self._wrenches.clear()
        self._wrenches.extend(wrench.copy() for wrench in snapshot._wrenches)
        self._masked_history[:] = snapshot._masked_history
        self._raw_history[:] = snapshot._raw_history
        self.goal_y = snapshot._goal_y
        self.stale_goal_y = snapshot._stale_goal_y
        self.info_mode = snapshot._info_mode
        self.doorway_width = snapshot._doorway_width
        self.passed_doorway = snapshot._passed_doorway
        self.decision_steps = snapshot._decision_steps
        self._force_records = list(snapshot._force_records)
        self.peak_wrist_moment = snapshot._peak_wrist_moment
        self.first_dock_dwelled_y = snapshot._first_dock_dwelled_y
        self._dock_candidate_y = snapshot._dock_candidate_y
        self._dock_dwell_steps = snapshot._dock_dwell_steps
        return self._masked_history.copy()


class DoorwayLeader:
    """Guide a compliant partner using wall geometry and the local dock vector."""

    def __init__(self, turn_sign: float = 1.0, delay_decisions: int = 0) -> None:
        if turn_sign not in (-1.0, 1.0) or delay_decisions < 0:
            raise ValueError("expected a turn sign of ±1 and a nonnegative delay")
        self.turn_sign = turn_sign
        self.delay_decisions = delay_decisions
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._decisions = 0
        self._exiting = False
        self._dock_aligned = False

    def act(
        self, obs_4frame: Observation, deterministic: bool = True
    ) -> NDArray[np.float64]:
        self._decisions += 1
        if self._decisions <= self.delay_decisions:
            return np.zeros(3)
        frame = np.asarray(obs_4frame, dtype=np.float64)[-1]
        if frame[35] <= 0.5:
            return np.zeros(3)
        c, s = frame[36], -frame[37]
        yaw = np.arctan2(s, c)
        rotation = np.array(((c, -s), (s, c)))
        x = frame[38] * POSITION_SCALE + ARENA_X_BOUNDS[0]
        y = frame[44] * POSITION_SCALE + ARENA_Y_BOUNDS[0]

        self._exiting |= x >= 2.23
        if self._exiting:
            yaw_error = -yaw
            self._dock_aligned |= abs(yaw) < 0.30
            error = rotation @ frame[32:34] * POSITION_SCALE
            vx, vy = np.clip(3.1 * error, -SPEED_SCALE, SPEED_SCALE)
            # Hold the lane while unwinding so the rear end clears the boxes.
            if not self._dock_aligned:
                vx, vy = min(vx, 0.32), 0.0
        else:
            turn_progress = np.clip((x - 0.05) / 0.19, 0.0, 1.0)
            yaw_error = self.turn_sign * np.pi / 2 * turn_progress - yaw
            vx = SPEED_SCALE
            if x > 0.60 and abs(yaw_error) > 0.65:
                vx = np.clip(3.8 * (0.94 - x), 0.0, SPEED_SCALE)
            vy = np.clip(-2.5 * y, -0.30, 0.30)

        local_velocity = rotation.T @ (vx, vy)
        # A push across the Bar can oppose the turn depending on the leader's end.
        if 0.17 < x < 1.4 and local_velocity[0] * frame[1] * yaw_error > 0:
            local_velocity[0] *= max(0.08, 1.0 - 0.55 * abs(yaw_error))

        # Yield to high wrist torque while damping the Bar near the desired heading.
        moment = frame[28]
        compliance = 0.43 * moment + np.sign(moment) * 2.8 * max(
            0.0, abs(moment) - 0.57
        )
        damping = 0.42 if abs(yaw_error) < 0.60 else 0.18
        yaw_rate = (
            np.clip(3.2 * yaw_error, -0.98, 0.98) + compliance - damping * frame[22]
        )
        return np.clip(
            (
                *(local_velocity / SPEED_SCALE),
                yaw_rate / YAW_RATE_SCALE,
            ),
            -1.0,
            1.0,
        )


class DelayedDoorwayLeader(DoorwayLeader):
    def __init__(self, turn_sign: float = 1.0, delay_decisions: int = 15) -> None:
        super().__init__(turn_sign, delay_decisions)


@dataclass(frozen=True)
class MotorStiffnessStats:
    samples: int
    mean: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class DoorwayMatchResult:
    outcome: Outcome
    decision_steps: int
    passed_doorway: bool
    docked: bool
    peak_wrist_force: float
    p95_wrist_force: float
    peak_wrist_moment: float
    info_mode: InformationMode
    goal_y: float
    doorway_width: float
    swapped: bool
    trace_path: Path | None
    motor_stiffness: dict[str, dict[str, MotorStiffnessStats]] = field(
        default_factory=dict
    )


def run_doorway_match(
    env: HiddenGoalDoorway,
    actor_a: Actor,
    actor_b: Actor,
    *,
    seed: int | None = None,
    swapped: bool = False,
    deterministic: bool = True,
    reset_options: Mapping[str, Any] | None = None,
    dual_obs_for_raw: tuple[bool, bool] = (False, False),
    trace_path: str | Path | None = None,
    trace_stride: int = 5,
) -> DoorwayMatchResult:
    """Play one episode. Raw-observation flags follow actor identity across end swaps."""
    if actor_a is actor_b:
        raise ValueError("each end requires its own Actor instance")
    if trace_stride < 1:
        raise ValueError("trace_stride must be positive")
    path = None if trace_path is None else Path(trace_path)
    obs = env.reset(seed, **(reset_options or {}))
    seeds = np.random.SeedSequence(seed).spawn(2)
    actor_a.reset(int(seeds[0].generate_state(1)[0]))
    actor_b.reset(int(seeds[1].generate_state(1)[0]))
    movers = (actor_b, actor_a) if swapped else (actor_a, actor_b)
    use_raw = dual_obs_for_raw[::-1] if swapped else dual_obs_for_raw
    frames = [] if path is None else [trajectory_frame(env.telemetry())]
    samples: dict[str, dict[str, list[float]]] = {}

    outcome = None
    while outcome is None:
        raw = env.raw_observation() if any(use_raw) else obs
        actions = [
            actor.act((raw if use_raw[i] else obs)[i], deterministic=deterministic)
            for i, actor in enumerate(movers)
        ]
        obs, outcome, info = env.step(actions)
        for end, action in enumerate(actions):
            if np.size(action) == 4:
                actor_name = ("actor_a", "actor_b")[end ^ int(swapped)]
                role = _GOAL_SOURCES[env.info_mode][end]
                role = "informed" if role == "true" else role
                samples.setdefault(actor_name, {}).setdefault(role, []).append(
                    float(info.motor_stiffness[end])
                )
        if path is not None and (
            env.decision_steps % trace_stride == 0 or outcome is not None
        ):
            frames.append(trajectory_frame(info))

    if path is not None:
        write_trajectory(
            path,
            frames,
            outcome=outcome,
            seed=seed,
            swapped=swapped,
            pillar_offset=info.pillar_offset,
            obstacles=env.obstacles,
            stride=trace_stride * DECISION_REPEAT,
            goal_center=env.goal_center,
        )
    return DoorwayMatchResult(
        outcome,
        env.decision_steps,
        env.passed_doorway,
        outcome == "success",
        env.peak_wrist_force,
        env.p95_wrist_force,
        env.peak_wrist_moment,
        env.info_mode,
        env.goal_y,
        env.doorway_width,
        swapped,
        path,
        {
            actor: {
                role: MotorStiffnessStats(
                    len(values), sum(values) / len(values), min(values), max(values)
                )
                for role, values in by_role.items()
            }
            for actor, by_role in samples.items()
        },
    )
