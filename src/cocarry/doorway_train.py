"""Shared-actor training for Hidden-Goal Doorway.

Workers own simulation and reward. The learner process owns both actors' inference,
with only the learner's sampled actions and log probabilities entering PPO.
"""

import copy
import fcntl
import json
import multiprocessing as mp
import os
import time
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, get_args

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn

from cocarry.doorway import (
    DECISION_REPEAT,
    DEFAULT_MAX_DECISION_STEPS,
    DOORWAY_DOCK_X,
    DOORWAY_DOCK_YS,
    DOORWAY_X,
    HiddenGoalDoorway,
    InformationMode,
    doorway_width_for_progress,
    mirror_doorway_observation,
)
from cocarry.env import (
    DETACH_FORCE,
    DETACH_MOMENT,
    FRAME_SIZE,
    HISTORY_FRAMES,
    Observation,
    Outcome,
)
from cocarry.roles import MOTOR_ACTION_MIRROR
from cocarry.train import _log_probability

Arm = Literal["plain", "memory", "memory_stiffness"]
PartnerKind = Literal["current", "mirror", "snapshot"]
_MODES = get_args(InformationMode)
_PARTNERS = get_args(PartnerKind)
_FAILURES = ("detach", "collision", "drop")
_LOG_STD_BOUNDS = (-2.0, -0.5)
_ACTION_SIZE = 3
_ACTION_SIZES = {"plain": 3, "memory": 3, "memory_stiffness": 4}
_MAX_DELAY = 4
CRITIC_OBS_DIM = (
    2 * FRAME_SIZE + 2 + len(_MODES) + 1 + 2 + len(_PARTNERS) + 2 * _ACTION_SIZE
)
_DEFAULT_ACTION_RATE_COST = 0.001


@dataclass(frozen=True)
class DoorwayTrainConfig:
    arm: Arm = "memory"
    seed: int = 0
    total_steps: int = 3_000_000
    num_envs: int = 32
    workers: int = 4
    device: Literal["cpu", "cuda"] = "cpu"
    max_decision_steps: int = DEFAULT_MAX_DECISION_STEPS
    rollout_decisions: int = 64
    bptt_chunk: int = 32
    minibatch_size: int = 512
    epochs: int = 4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    lr: float = 3e-4
    clip_ratio: float = 0.2
    entropy_coef: float = 0.002
    snapshot_interval: int = 250_000
    snapshot_capacity: int = 4
    snapshot_warmup: int = 800_000
    max_updates: int | None = None
    checkpoint_interval: int = 200_000
    collision_cost: float = 5.0
    action_rate_cost: float = _DEFAULT_ACTION_RATE_COST
    fixed_width: float | None = None
    clean_self_play: bool = False
    goal_reset_mix: float = 0.0
    both_informed_frac: float | None = None
    goal_obs_gain: float = 1.0
    soft_collision_cost: float | None = None
    fail_clawback: bool = True
    proximity_radius: float = 0.35
    # Open-floor goals anywhere: progress = straight-line distance (the doorway
    # path assumes the goal lies beyond DOORWAY_X).
    straight_line_progress: bool = False
    # One-Post Floor: round post radius (None = no post slot) and goal hold length
    # in physics Steps (None = the env default, 10 = 0.2 s).
    post_radius: float | None = None
    goal_dwell_steps: int | None = None
    # One-Post Floor reward options (default off = the legacy reward):
    # route_progress: progress measured along the shortest route around the post (obstacle slot 2);
    # trip_progress: potential = 1 - distance / (this episode's start distance), so every trip is
    # worth the same and there is no dead zone far from the goal (not clipped below 0; a failure then
    # takes back only progress actually earned).
    route_progress: bool = False
    trip_progress: bool = False
    # route_progress: the route keeps the Bar centre at post radius + this (m).
    route_margin: float = 0.30
    # route_progress: cap the route radius per episode at min(|goal - post|, |start - post|) - 0.05, so the
    # start and the goal are always outside the disk and the potential is 0 at the goal (One-Post S6).
    route_clamp: bool = False
    # route_progress: the route radius follows the carried body (Bar + both Movers, a stadium of half-length
    # 0.54 + 0.14 and radius 0.14) toward the post: post radius + 0.10 + the body's half-extent in the
    # direction of the post (0.14 lengthwise .. 0.68 side-on), with the route_clamp cap. route_margin unused.
    route_body: bool = False
    # route_progress: like route_body, but the size is the body's half-width ACROSS the travel direction (Bar centre
    # -> goal): post radius + 0.10 + 0.14 (lengthwise toward the goal) .. 0.68 (side-on), with the route_clamp cap.
    route_width: bool = False
    # Discounted potential shaping 2 * (gamma * next - current) with next = 0 on termination
    # (Ng et al. 1999), gamma = this value (set it to the learner's discount). None = the legacy
    # undiscounted 2 * (next - current), which pays for gaining progress early and giving it back later.
    shaping_gamma: float | None = None
    # One-Post clearance term (None = off): the potential loses clearance_weight x
    # onepost.clearance_cost(Mover bodies and Bar vs post and walls, band = this many metres).
    clearance_band: float | None = None
    clearance_weight: float = 1.0
    # Clearance terms against the post (False with --no-post: the post is parked off the floor).
    clearance_post: bool = True
    # The time limit is a real end for the learner (sb3_pair --timeout-terminal): with shaping_gamma
    # the shaping then closes at potential 0 on a timeout too.
    timeout_terminal: bool = False
    # One-Post Floor: inner wall faces ((x0, x1), (y0, y1)); None = the legacy arena.
    arena_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None
    obs_norm: bool = False
    init_from: str | None = None
    init_optimizer: bool = False
    train_both_ends: bool = False
    success_radius: float | None = None

    @property
    def action_size(self) -> int:
        return _ACTION_SIZES[self.arm]

    def __post_init__(self) -> None:
        if self.arm not in get_args(Arm) or self.device not in ("cpu", "cuda"):
            raise ValueError(
                "expected plain, memory or memory_stiffness on cpu or cuda"
            )
        if not 1 <= self.workers <= self.num_envs:
            raise ValueError("workers must be between 1 and num_envs")
        if not (np.isfinite(self.route_margin) and self.route_margin >= 0):
            raise ValueError("route_margin must be finite and >= 0")
        if (self.route_clamp or self.route_body or self.route_width) and not self.route_progress:
            raise ValueError("route_clamp, route_body and route_width need route_progress")
        if self.route_body and self.route_width:
            raise ValueError("route_body and route_width are alternatives")
        if self.clearance_band is not None and not (
            np.isfinite(self.clearance_band) and self.clearance_band > 0
            and np.isfinite(self.clearance_weight) and self.clearance_weight >= 0
        ):
            raise ValueError("clearance_band must be > 0 and clearance_weight >= 0")
        if self.clearance_band is not None and (self.arena_bounds is None or self.post_radius is None):
            raise ValueError("clearance_band needs arena_bounds and a post slot (One-Post Floor)")
        if self.shaping_gamma is not None and not 0 < self.shaping_gamma <= 1:
            raise ValueError("shaping_gamma must be in (0, 1]")
        if self.goal_dwell_steps is not None and not (
            isinstance(self.goal_dwell_steps, (int, np.integer)) and self.goal_dwell_steps >= 1
        ):
            raise ValueError("goal_dwell_steps must be a positive integer")
        sizes = (
            self.total_steps,
            self.max_decision_steps,
            self.rollout_decisions,
            self.bptt_chunk,
            self.minibatch_size,
            self.epochs,
            self.snapshot_interval,
            self.snapshot_capacity,
            self.checkpoint_interval,
        )
        if self.seed < 0 or any(size < 1 for size in sizes):
            raise ValueError("expected positive training sizes and a nonnegative seed")
        if self.snapshot_warmup < 0 or (
            self.max_updates is not None and self.max_updates < 1
        ):
            raise ValueError(
                "expected a nonnegative snapshot warmup and a positive update limit"
            )
        if not (
            0 < self.gamma <= 1
            and 0 <= self.gae_lambda <= 1
            and self.lr > 0
            and 0 < self.clip_ratio < 1
            and self.entropy_coef >= 0
        ):
            raise ValueError("invalid PPO hyperparameters")
        if self.train_both_ends and not self.clean_self_play:
            raise ValueError("train_both_ends requires clean_self_play")
        if not np.isfinite(self.collision_cost) or self.collision_cost < 0:
            raise ValueError("collision cost must be finite and nonnegative")
        if not np.isfinite(self.action_rate_cost) or self.action_rate_cost < 0:
            raise ValueError("action-rate cost must be finite and nonnegative")
        if self.fixed_width is not None and (
            not np.isfinite(self.fixed_width) or self.fixed_width <= 0
        ):
            raise ValueError("fixed width must be finite and positive")
        if not 0 <= self.goal_reset_mix <= 1:
            raise ValueError("goal reset mix must be between zero and one")
        if self.soft_collision_cost is not None and not (
            np.isfinite(self.soft_collision_cost) and self.soft_collision_cost >= 0
        ):
            raise ValueError("soft collision cost must be finite and nonnegative")
        if self.both_informed_frac is not None and not 0 <= self.both_informed_frac <= 1:
            raise ValueError("both-informed fraction must be between zero and one")


class ActorCore(nn.Module):
    """Shared weights, with per-Mover state passed in by its caller."""

    def __init__(
        self, arm: Arm, goal_obs_gain: float = 1.0, obs_norm: bool = False
    ) -> None:
        super().__init__()
        if arm not in get_args(Arm):
            raise ValueError(f"unknown doorway arm {arm!r}")
        self.arm = arm
        self.action_size = _ACTION_SIZES[arm]
        self.hidden_size = 128 if arm != "plain" else 0
        if self.hidden_size:
            self.encoder = nn.Sequential(
                nn.Linear(FRAME_SIZE + self.action_size, 128), nn.Tanh()
            )
            self.recurrent = nn.GRUCell(128, self.hidden_size)
        else:
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(HISTORY_FRAMES * FRAME_SIZE, 128),
                nn.Tanh(),
                nn.Linear(128, 128),
                nn.Tanh(),
            )
        self.action_head = nn.Linear(128, self.action_size)
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.zeros_(self.action_head.bias)
        if arm == "memory_stiffness":
            with torch.no_grad():
                self.action_head.bias[3] = np.arctanh(0.9)
        self.log_std = nn.Parameter(torch.full((self.action_size,), -1.0))
        # Actor-side gain on the shown dock vector (frame slots 32:34); masking keeps
        # blind slots at zero, so the gain never reveals a hidden dock.
        self.register_buffer("goal_obs_gain", torch.tensor(float(goal_obs_gain)))
        # Optional running per-input normalization of the actor's frame inputs. The
        # trainer updates the statistics only between PPO updates, so rollout and
        # replay always see the same normalization.
        self.register_buffer("obs_norm", torch.tensor(float(obs_norm)))
        self.register_buffer("obs_mean", torch.zeros(FRAME_SIZE))
        self.register_buffer("obs_var", torch.ones(FRAME_SIZE))
        self.register_buffer("obs_count", torch.tensor(0.0))

    @torch.no_grad()
    def update_obs_stats(self, frames: Tensor) -> None:
        frames = frames.reshape(-1, FRAME_SIZE).to(self.obs_mean)
        n = frames.shape[0]
        if n == 0:
            return
        mean, var = frames.mean(0), frames.var(0, unbiased=False)
        total = self.obs_count + n
        delta = mean - self.obs_mean
        self.obs_var.copy_(
            (self.obs_var * self.obs_count + var * n + delta.square() * self.obs_count * n / total)
            / total
        )
        self.obs_mean.add_(delta * n / total)
        self.obs_count.copy_(total)

    def _normalize(self, obs: Tensor) -> Tensor:
        if float(self.obs_norm) == 0.0:
            return obs
        std = self.obs_var.sqrt().clamp_min(1e-2)
        return ((obs - self.obs_mean) / std).clamp(-10.0, 10.0)

    def _scale_goal(self, obs: Tensor) -> Tensor:
        if float(self.goal_obs_gain) == 1.0:
            return obs
        obs = obs.clone()
        obs[..., 32:34] = obs[..., 32:34] * self.goal_obs_gain
        return obs

    def load_state_dict(self, state, strict: bool = True, assign: bool = False):
        state = dict(state)
        state.setdefault("goal_obs_gain", torch.tensor(1.0))
        state.setdefault("obs_norm", torch.tensor(0.0))
        state.setdefault("obs_mean", torch.zeros(FRAME_SIZE))
        state.setdefault("obs_var", torch.ones(FRAME_SIZE))
        state.setdefault("obs_count", torch.tensor(0.0))
        return super().load_state_dict(state, strict=strict, assign=assign)

    def forward(
        self, obs: Tensor, prev_action: Tensor, h: Tensor | None
    ) -> tuple[Tensor, Tensor | None]:
        obs = self._normalize(self._scale_goal(obs))
        if self.hidden_size:
            encoded = self.encoder(torch.cat((obs[:, -1], prev_action), dim=-1))
            h = self.recurrent(encoded, h)
            return self.action_head(h).tanh(), h
        return self.action_head(self.encoder(obs)).tanh(), None

    def bounded_log_std(self) -> Tensor:
        return self.log_std.clamp(*_LOG_STD_BOUNDS)

    def initial_state(self, batch: int) -> Tensor | None:
        return (
            self.log_std.new_zeros((batch, self.hidden_size))
            if self.hidden_size
            else None
        )


def _sample(mean: Tensor, log_std: Tensor, generator: torch.Generator) -> Tensor:
    noise = torch.randn(mean.shape, dtype=mean.dtype, generator=generator).to(
        mean.device
    )
    return mean + log_std.exp() * noise


class DoorwayActor:
    """Deployment actor with its own recurrent state, previous action and RNG."""

    # Eval-only diagnostic: when > 0, deterministic calls instead sample with the
    # trained noise scaled by this factor (1.0 = training noise).
    noise_scale: float = 0.0

    def __init__(self, core: ActorCore) -> None:
        self.core = core
        self.reset(0)

    def reset(self, seed: int) -> None:
        self.h = self.core.initial_state(1)
        self.prev_action = self.core.log_std.new_zeros((1, self.core.action_size))
        self._generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def act(
        self, obs_4frame: Observation, deterministic: bool = True
    ) -> NDArray[np.float32]:
        obs = torch.as_tensor(
            obs_4frame, dtype=torch.float32, device=self.prev_action.device
        )
        mean, self.h = self.core(obs[None], self.prev_action, self.h)
        log_std = self.core.bounded_log_std()
        if deterministic and self.noise_scale > 0:
            log_std = log_std + float(np.log(self.noise_scale))
            deterministic = False
        raw = mean if deterministic else _sample(mean, log_std, self._generator)
        self.prev_action = raw.clamp(-1, 1)
        return self.prev_action[0].cpu().numpy().copy()


def export_doorway_actor(
    path: str | Path, core: ActorCore, config: DoorwayTrainConfig
) -> Path:
    """Write weights that can be loaded independently of the training checkpoint."""
    path = Path(path)
    _atomic_torch_save(
        {"arm": core.arm, "config": asdict(config), "actor": core.state_dict()}, path
    )
    return path


def load_doorway_actor(path: str | Path, *, device: str = "cpu") -> DoorwayActor:
    data = torch.load(path, map_location="cpu", weights_only=True)
    with torch.random.fork_rng(devices=[]):
        core = ActorCore(data["arm"])
    core.load_state_dict(data["actor"])
    return DoorwayActor(core.to(device).eval())


class PrivilegedCritic(nn.Module):
    def __init__(self, action_size: int = _ACTION_SIZE) -> None:
        super().__init__()
        observation_size = CRITIC_OBS_DIM + 2 * (action_size - _ACTION_SIZE)
        self.net = nn.Sequential(
            nn.Linear(observation_size, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )

    def forward(self, obs: Tensor) -> Tensor:
        return self.net(obs).squeeze(-1)


def doorway_distance(position, goal, width: float) -> float:
    """Shortest path through the usable doorway opening to a dock beyond it.

    The path joins continuously at the crossing for positions inside the slit.
    """
    x, y = position
    gx, gy = goal
    if x >= DOORWAY_X:
        return float(np.hypot(gx - x, gy - y))
    half_width = max(width / 2 - 0.08, 0.05)
    crossing_y = y + (gy - y) * (DOORWAY_X - x) / (gx - x)
    slit_y = np.clip(crossing_y, -half_width, half_width)
    return float(
        np.hypot(DOORWAY_X - x, slit_y - y) + np.hypot(gx - DOORWAY_X, gy - slit_y)
    )


def doorway_potential(
    position, goal, width: float, proximity_radius: float = 0.35,
    straight_line: bool = False, *, distance: float | None = None,
    scale: float | None = None,
) -> float:
    """Progress potential. `distance` overrides the route length; `scale` (One-Post trip
    progress) replaces the fixed 4.5 m and drops the clip at 0."""
    proximity = 1 - np.linalg.norm(np.subtract(position, goal)) / proximity_radius
    if distance is None:
        distance = (
            float(np.linalg.norm(np.subtract(position, goal)))
            if straight_line
            else doorway_distance(position, goal, width)
        )
    if scale is not None:
        return float(min(1 - distance / scale, 1.0) + max(0.0, proximity))
    progress = 1 - distance / 4.5
    return float(np.clip(progress, 0, 1) + max(0.0, proximity))


def doorway_reward(
    potential: float,
    next_potential: float,
    outcome: Outcome | None,
    wrist_force: NDArray,
    wrist_moment: NDArray,
    actions: NDArray,
    previous_actions: NDArray,
    physics_steps: int = DECISION_REPEAT,
    *,
    collision_cost: float = 5.0,
    fail_clawback: bool = True,
    action_rate_cost: float = _DEFAULT_ACTION_RATE_COST,
    shaping_gamma: float | None = None,
    clearance: float = 0.0,
    next_clearance: float = 0.0,
    timeout_terminal: bool = False,
) -> float:
    """Score a joint decision using the wrapper's peak load over its physics Steps."""
    terminal_reward = 0.0
    if outcome in _FAILURES:
        # Default: failure drops the potential to zero (claws back earned progress). With an
        # unclipped (trip) potential below zero, a failure never pays: min(0, potential).
        next_potential = min(0.0, potential) if fail_clawback else potential
        terminal_reward = -collision_cost if outcome == "collision" else -5.0
    elif outcome == "success":
        next_potential, terminal_reward = potential, 15.0
    elif outcome == "wrong_side":
        # sb3_pair --side-told: passed the post on the side not told. The episode ends with the potential held
        # (the side route jumps exactly there, cocarry.sidetold) and no bonus; PairEnv adds the time-left cost.
        next_potential = potential
    excess_force = np.maximum(wrist_force / DETACH_FORCE - 0.35, 0)
    excess_moment = np.maximum(wrist_moment / DETACH_MOMENT - 0.35, 0)
    load_cost = (
        0.05
        * physics_steps
        * (excess_force @ excess_force + excess_moment @ excess_moment)
    )
    rate_cost = (
        action_rate_cost * np.square(actions[:, :3] - previous_actions[:, :3]).sum()
    )
    if shaping_gamma is None:
        shaping = 2 * (next_potential - potential)
    else:
        # terminal states (success or failure) are absorbing with potential 0; a timeout is
        # not terminal here (the learner bootstraps), so it keeps the real next potential.
        terminal = outcome in _FAILURES or outcome in ("success", "wrong_side") or (
            outcome == "timeout" and timeout_terminal)
        end = 0.0 if terminal else next_potential
        shaping = 2 * (shaping_gamma * end - potential)
    # Clearance (One-Post, separate from progress so it never changes the failure clawback):
    # closing in costs, moving away refunds; an episode end neither charges nor refunds it.
    if outcome in _FAILURES or outcome in ("success", "wrong_side"):
        next_clearance = clearance
    shaping += 2 * (next_clearance - clearance)
    return float(
        shaping
        - 0.005
        + terminal_reward
        - load_cost
        - rate_cost
    )


@dataclass(frozen=True)
class PartnerTransform:
    kind: PartnerKind
    effort: float
    delay: int
    snapshot: int | None = None

    def apply(self, action: NDArray, fifo: deque) -> NDArray:
        """Map the partner's clipped local command to its executed physical command."""
        if self.kind == "mirror":
            action = action * MOTOR_ACTION_MIRROR[: action.size]
        command = action.copy()
        command[:3] *= self.effort
        fifo.append(command)
        return fifo.popleft()


@dataclass(frozen=True)
class _Scene:
    obs: Observation
    raw: Observation
    mode: InformationMode
    width: float
    commands: NDArray[np.float32]
    goal_region_start: bool = False
    initial_goal_distance: float | None = None


def critic_observation(
    scene: _Scene, learner_end: int, partner: PartnerTransform
) -> Observation:
    """Order as raw frames, true relative dock, mode, width, transform, commands.

    Frames and executed commands put the learner first. Raw indices 32:34 hold
    the true dock in Bar axes, already divided by the shared position scale.
    The stiffness arm appends its two executed stiffness commands within the
    per-Mover action vectors. The three-action critic keeps its original shape.
    """
    order = [learner_end, 1 - learner_end]
    return np.concatenate(
        (
            scene.raw[order].ravel(),
            scene.raw[learner_end, 32:34],
            [scene.mode == mode for mode in _MODES],
            [
                scene.width,
                partner.effort,
                partner.delay / _MAX_DELAY,
            ],
            [partner.kind == kind for kind in _PARTNERS],
            scene.commands[order].ravel(),
        ),
        dtype=np.float32,
    )


@dataclass(frozen=True)
class _Transition:
    scene: _Scene
    timeout_scene: _Scene | None
    reward: float
    outcome: Outcome | None
    physics_steps: int
    passed: bool
    bar_x: float


class _PhysicsLane:
    def __init__(
        self, seed: np.random.SeedSequence, config: DoorwayTrainConfig
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.env = HiddenGoalDoorway(
            max_decision_steps=config.max_decision_steps,
            post_radius=config.post_radius,
            arena_bounds=config.arena_bounds,
        )
        if config.goal_dwell_steps is not None:
            self.env.env.goal_dwell_steps = config.goal_dwell_steps
        self.action_size = config.action_size
        self.collision_cost = config.collision_cost
        self.action_rate_cost = config.action_rate_cost
        self.goal_reset_mix = config.goal_reset_mix
        self.both_informed_frac = config.both_informed_frac
        self.fail_clawback = config.fail_clawback
        self.proximity_radius = config.proximity_radius
        self.straight_line_progress = config.straight_line_progress
        self.route_progress = config.route_progress
        self.trip_progress = config.trip_progress
        self.route_margin = config.route_margin
        self.route_clamp = config.route_clamp or config.route_body or config.route_width
        self.route_body, self.route_width = config.route_body, config.route_width
        self.route_cap = np.inf  # this episode's route radius cap (route_clamp)
        # side-told One-Post episodes (sb3_pair --side-told): unit vector from the post centre toward the side
        # NOT to take; route_progress then measures the route around the other side (set per episode by PairEnv)
        self.route_side = None
        self.shaping_gamma = config.shaping_gamma
        self.clearance_band = config.clearance_band
        self.clearance_weight = config.clearance_weight
        self.clearance_post = config.clearance_post
        self.timeout_terminal = config.timeout_terminal
        self.clearance = 0.0
        self.arena_bounds = config.arena_bounds
        self.trip_scale: float | None = None
        self.soft_collision_cost = config.soft_collision_cost
        if config.success_radius is not None:
            self.env.env.goal_radius = config.success_radius
        if self.soft_collision_cost is not None:
            self.env.env.soft_collisions = True
        self.soft_hits = 0

    def _route_radius(self, bar_xy, yaw) -> float:
        """The route disk radius: post radius + margin, or + 0.10 + the body's extent toward the post
        (route_body), capped at this episode's route_cap."""
        post = self.env.env.obstacles[2]
        if self.route_body:
            from cocarry.onepost import body_extent_toward

            radius = post.radius + 0.10 + body_extent_toward(bar_xy, yaw, post.center)
        elif self.route_width:
            from cocarry.onepost import body_halfwidth_across

            radius = post.radius + 0.10 + body_halfwidth_across(bar_xy, yaw, self.env.goal_center)
        else:
            radius = post.radius + self.route_margin
        return float(min(radius, self.route_cap))

    def _route_length(self, bar_xy, yaw=None) -> float | None:
        """One-Post options: route length to the goal (around the post if route_progress)."""
        if self.route_progress:
            from cocarry.onepost import route_distance

            post = self.env.env.obstacles[2]
            if (self.route_body or self.route_width) and yaw is None:
                raise ValueError("route_body / route_width need the Bar yaw")
            if self.route_side is not None:
                from cocarry.sidetold import route_distance_side

                return route_distance_side(
                    bar_xy, self.env.goal_center, post.center, self._route_radius(bar_xy, yaw), self.route_side
                )
            return route_distance(
                bar_xy, self.env.goal_center, post.center, self._route_radius(bar_xy, yaw)
            )
        if self.trip_progress:
            return float(np.linalg.norm(bar_xy - self.env.goal_center))
        return None

    def _potential(self, bar_xy, width: float, yaw=None) -> float:
        distance = self._route_length(bar_xy, yaw)
        return doorway_potential(
            bar_xy, self.env.goal_center, width, self.proximity_radius,
            self.straight_line_progress, distance=distance,
            scale=self.trip_scale if self.trip_progress else None,
        )

    def _clearance(self) -> float:
        """Clearance potential (<= 0): minus weight x onepost.clearance_cost; 0 when off."""
        if self.clearance_band is None:
            return 0.0
        from cocarry.onepost import clearance_cost

        post = self.env.env.obstacles[2]
        info = self.env.telemetry()
        return -self.clearance_weight * clearance_cost(
            info.mover_poses, info.bar_pose,
            post.center if self.clearance_post else None, post.radius,
            self.arena_bounds, self.clearance_band,
        )

    def _scene(self, obs: Observation) -> _Scene:
        return _Scene(
            obs,
            self.env.raw_observation()[:, -1].copy(),
            self.env.info_mode,
            self.env.doorway_width,
            self.commands,
            self.goal_region_start,
            self.initial_goal_distance,
        )

    def reset(self, width: float) -> _Scene:
        seed = int(self.rng.integers(2**32))
        pose = None
        if self.goal_reset_mix:
            # Separate start sampling from the environment's target and visibility draws.
            rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
            if rng.random() < self.goal_reset_mix:
                anchor_y = float(rng.choice(DOORWAY_DOCK_YS))
                distance = np.sqrt(rng.uniform(0.18**2, 0.55**2))
                angle = rng.uniform(0, 2 * np.pi)
                pose = (
                    DOORWAY_DOCK_X + distance * np.cos(angle),
                    anchor_y + distance * np.sin(angle),
                    np.deg2rad(rng.uniform(-5, 5)),
                )
        options = {}
        if self.both_informed_frac is not None:
            # Training-only Information Mode schedule; a separate stream from the scene draws.
            rng = np.random.default_rng(np.random.SeedSequence([seed, 2]))
            if rng.random() < self.both_informed_frac:
                options["info_mode"] = "both"
            else:
                options["info_mode"] = ("informed_minus", "informed_plus")[
                    int(rng.integers(2))
                ]
        obs = self.env.reset(seed, doorway_width=width, bar_pose=pose, **options)
        self.goal_region_start = pose is not None
        bar_pose = self.env.telemetry().bar_pose
        bar_xy, bar_yaw = bar_pose[:2], float(bar_pose[2])
        self.route_cap = np.inf
        if self.route_clamp:
            post = self.env.env.obstacles[2]
            self.route_cap = float(min(np.linalg.norm(np.asarray(self.env.goal_center) - post.center),
                                       np.linalg.norm(bar_xy - post.center)) - 0.05)
        self.initial_goal_distance = (
            float(np.linalg.norm(bar_xy - self.env.goal_center))
            if self.goal_region_start
            else None
        )
        self.commands = np.zeros((2, self.action_size), dtype=np.float32)
        if self.action_size == 4:
            self.commands[:, 3] = 1.0
        # trip progress: scale = this episode's start route length (at least 0.25 m)
        self.trip_scale = max(self._route_length(bar_xy, bar_yaw), 0.25) if self.trip_progress else None
        self.potential = self._potential(bar_xy, width, bar_yaw)
        self.clearance = self._clearance()
        self.physics_steps = 0
        self.soft_hits = 0
        return self._scene(obs)

    def step(self, actions: NDArray, width: float) -> _Transition:
        obs, outcome, info = self.env.step(actions)
        bar_xy = info.bar_pose[:2]
        potential = self._potential(bar_xy, self.env.doorway_width, float(info.bar_pose[2]))
        clearance = self._clearance()
        physics_steps = info.step_count - self.physics_steps
        reward = doorway_reward(
            self.potential,
            potential,
            outcome,
            info.peak_wrist_force_norms,
            info.peak_wrist_moment_norms,
            actions,
            self.commands,
            physics_steps,
            collision_cost=self.collision_cost,
            fail_clawback=self.fail_clawback,
            action_rate_cost=self.action_rate_cost,
            shaping_gamma=self.shaping_gamma,
            clearance=self.clearance,
            next_clearance=clearance,
            timeout_terminal=self.timeout_terminal,
        )
        if self.soft_collision_cost is not None:
            hits = self.env.env.soft_collision_steps
            # Training-only contact cost: charged per decision with a collision event.
            reward -= self.soft_collision_cost * float(hits > self.soft_hits)
            self.soft_hits = hits
        self.commands = actions.copy()
        self.potential, self.physics_steps = potential, info.step_count
        self.clearance = clearance
        passed = not self.goal_region_start and self.env.passed_doorway
        final = self._scene(obs)
        scene = final if outcome is None else self.reset(width)
        return _Transition(
            scene,
            final if outcome == "timeout" else None,
            reward,
            outcome,
            physics_steps,
            passed,
            float(bar_xy[0]),
        )

    def get_state(self) -> tuple:
        return (
            self.env.save_state(),
            self.rng.bit_generator.state,
            self.commands,
            self.potential,
            self.physics_steps,
            self.goal_region_start,
            self.initial_goal_distance,
            self.trip_scale,
            self.soft_hits,
            self.clearance,
            self.route_cap,
        )

    def set_state(self, state: tuple) -> _Scene:
        snapshot, rng, self.commands, self.potential, self.physics_steps, *start = state
        self.goal_region_start = start[0] if start else False
        self.initial_goal_distance = start[1] if len(start) > 1 else None
        self.clearance = start[4] if len(start) > 4 else 0.0
        if len(start) > 5:
            self.route_cap = start[5]
        elif self.route_clamp:
            raise ValueError("route_clamp snapshot lacks route_cap (saved by older code)")
        else:
            self.route_cap = np.inf
        if len(start) > 2:
            self.trip_scale, self.soft_hits = start[2], start[3]
        elif self.trip_progress:
            raise ValueError("trip_progress snapshot lacks trip_scale (saved by older code)")
        else:
            self.trip_scale, self.soft_hits = None, 0
        self.rng.bit_generator.state = rng
        return self._scene(self.env.restore_state(snapshot))


def _serve_physics(connection, seeds, config: DoorwayTrainConfig) -> None:
    lanes = [_PhysicsLane(seed, config) for seed in seeds]
    commands = {
        "reset": _PhysicsLane.reset,
        "step": _PhysicsLane.step,
        "get_state": _PhysicsLane.get_state,
        "set_state": _PhysicsLane.set_state,
    }
    with connection:
        while True:
            try:
                command, arguments = connection.recv()
            except EOFError:
                break
            try:
                results = [
                    commands[command](lane, *args)
                    for lane, args in zip(lanes, arguments, strict=True)
                ]
            except (ValueError, RuntimeError) as error:
                connection.send((False, error))
                break
            connection.send((True, results))


class DoorwayWorkers:
    """Spawned CPU physics workers with a stable global ordering of lanes."""

    def __init__(self, config: DoorwayTrainConfig) -> None:
        self.config = config
        self.size = config.num_envs
        self._workers = []

    def __enter__(self):
        ctx = mp.get_context("spawn")
        seeds = np.random.SeedSequence([self.config.seed, 0]).spawn(self.size)
        splits = np.array_split(np.arange(self.size), self.config.workers)
        previous = os.environ.get("OMP_NUM_THREADS")
        os.environ["OMP_NUM_THREADS"] = "1"
        try:
            for indices in splits:
                parent, child = ctx.Pipe()
                process = ctx.Process(
                    target=_serve_physics,
                    args=(
                        child,
                        [seeds[i] for i in indices],
                        self.config,
                    ),
                    daemon=True,
                )
                with child:
                    try:
                        process.start()
                    except BaseException:
                        parent.close()
                        raise
                self._workers.append((parent, process, indices))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        finally:
            if previous is None:
                os.environ.pop("OMP_NUM_THREADS", None)
            else:
                os.environ["OMP_NUM_THREADS"] = previous
        return self

    def __exit__(self, *exc) -> None:
        for connection, _, _ in self._workers:
            connection.close()
        for _, process, _ in self._workers:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()
        self._workers.clear()

    def _request(self, command: str, arguments: list[tuple]) -> list:
        if not self._workers:
            raise RuntimeError("doorway physics workers are closed")
        if len(arguments) != self.size:
            raise ValueError(f"{command} requires one argument tuple per doorway lane")
        for connection, _, indices in self._workers:
            connection.send((command, [arguments[i] for i in indices]))
        output = []
        for connection, process, _ in self._workers:
            try:
                ok, response = connection.recv()
            except EOFError as error:
                raise RuntimeError(
                    f"doorway physics worker {process.pid} exited during {command}"
                ) from error
            if not ok:
                raise RuntimeError(
                    f"doorway physics worker {process.pid} failed {command}"
                ) from response
            output.extend(response)
        return output

    def reset(self, width: float) -> list[_Scene]:
        return self._request("reset", [(width,)] * self.size)

    def step(self, actions: NDArray, width: float) -> list[_Transition]:
        return self._request("step", [(action, width) for action in actions])

    def get_state(self) -> list[tuple]:
        return self._request("get_state", [()] * self.size)

    def set_state(self, states: list[tuple]) -> list[_Scene]:
        return self._request("set_state", [(state,) for state in states])


@dataclass
class _PartnerLane:
    learner_end: int
    transform: PartnerTransform
    fifo: deque


@dataclass(frozen=True)
class _Decision:
    obs: Tensor
    previous: Tensor
    raw_action: Tensor
    log_prob: Tensor
    value: Tensor
    critic_obs: Tensor
    reward: Tensor
    done: Tensor
    timeout_bootstrap: Tensor


@dataclass(frozen=True)
class _Rollout:
    data: _Decision
    h0: Tensor | None
    next_value: Tensor


class _Trainer:
    def __init__(self, config: DoorwayTrainConfig, workers: DoorwayWorkers) -> None:
        self.config = config
        self.workers = workers
        self.device = torch.device(config.device)
        torch.random.default_generator.manual_seed(config.seed)
        self.actor = ActorCore(config.arm, config.goal_obs_gain, config.obs_norm).to(
            self.device
        )
        self.critic = PrivilegedCritic(config.action_size).to(self.device)
        if config.init_from:
            # Warm start (curriculum): copy weights from an earlier run's resume.pt or actor.
            start = torch.load(config.init_from, map_location="cpu", weights_only=False)
            self.actor.load_state_dict(start["actor"])
            if "critic" in start:
                self.critic.load_state_dict(start["critic"])
        self.optimizer = torch.optim.Adam(
            [{"params": self.actor.parameters()}, {"params": self.critic.parameters()}],
            lr=config.lr,
        )
        if config.init_from and config.init_optimizer:
            # Diagnostic: also restore Adam moments; keep this run's learning rate.
            self.optimizer.load_state_dict(start["optimizer"])
            for group in self.optimizer.param_groups:
                group["lr"] = config.lr
        self.learner_rng = torch.Generator().manual_seed(config.seed)
        self.partner_rng = torch.Generator().manual_seed(config.seed + 1)
        self.shuffle_rng = torch.Generator().manual_seed(config.seed + 2)
        self.lane_rngs = [
            np.random.default_rng(seed)
            for seed in np.random.SeedSequence([config.seed, 1]).spawn(config.num_envs)
        ]
        self.steps = self.decisions = self.updates = 0
        self.outcomes = Counter()
        self.passed_episodes = 0
        self.goal_region_episodes = 0
        self.terminal_bar_x_sum = Counter()
        self.episode_returns = np.zeros(config.num_envs)
        self.episode_max_x = np.zeros(config.num_envs)
        self.window_episodes: list[tuple[Outcome, bool | None, float, float]] = []
        self.window_conditions: dict[tuple[float, str, bool], Counter] = defaultdict(
            Counter
        )
        self.max_abs_action = 0.0
        self.ring: deque[int] = deque(maxlen=config.snapshot_capacity)
        self.snapshots: dict[int, ActorCore] = {}
        self.next_snapshot = max(config.snapshot_warmup, config.snapshot_interval)
        self.lanes = [self._draw_partner(i) for i in range(config.num_envs)]
        self.previous = self.actor.log_std.new_zeros(
            (config.num_envs, config.action_size)
        )
        self.partner_previous = self.previous.clone()
        self.hidden = self.actor.initial_state(config.num_envs)
        self.partner_hidden = self.actor.initial_state(config.num_envs)
        self.scenes: list[_Scene] = []

    def start(self) -> None:
        self.scenes = self.workers.reset(self.reset_width())

    def reset_width(self) -> float:
        if self.config.fixed_width is not None:
            return self.config.fixed_width
        return doorway_width_for_progress(self.steps / self.config.total_steps)

    def _draw_partner(self, lane: int) -> _PartnerLane:
        rng = self.lane_rngs[lane]
        end = int(rng.integers(2))
        if self.config.clean_self_play:
            return _PartnerLane(end, PartnerTransform("current", 1.0, 0), deque())
        kind = rng.choice(_PARTNERS, p=(0.6, 0.2, 0.2)).item()
        if kind == "snapshot" and not self.ring:
            kind = "current"
        snapshot = int(rng.choice(tuple(self.ring))) if kind == "snapshot" else None
        if kind == "current" and rng.random() < 0.5:
            effort, delay = 1.0, 0
        else:
            effort = float(rng.uniform(0.65, 1.0))
            delay = int(rng.integers(_MAX_DELAY + 1))
        pending = np.zeros((delay, self.config.action_size), dtype=np.float32)
        if self.config.action_size == 4:
            pending[:, 3] = 1.0
        fifo = deque(pending)
        return _PartnerLane(end, PartnerTransform(kind, effort, delay, snapshot), fifo)

    def _actor_input(self, values) -> Tensor:
        return torch.as_tensor(np.stack(values), device=self.device)

    def _critic_input(self) -> Tensor:
        return self._actor_input(
            [
                critic_observation(scene, lane.learner_end, lane.transform)
                for scene, lane in zip(self.scenes, self.lanes, strict=True)
            ]
        )

    @torch.no_grad()
    def _partner_commands(self) -> NDArray[np.float32]:
        groups = defaultdict(list)
        for i, lane in enumerate(self.lanes):
            groups[(lane.transform.kind, lane.transform.snapshot)].append(i)

        partner = np.empty(
            (self.config.num_envs, self.config.action_size), dtype=np.float32
        )
        for (kind, snapshot), indices in groups.items():
            obs = np.stack(
                [self.scenes[i].obs[1 - self.lanes[i].learner_end] for i in indices]
            )
            if kind == "mirror":
                obs = mirror_doorway_observation(obs)
            core = self.snapshots[snapshot] if snapshot is not None else self.actor
            state = (
                None if self.partner_hidden is None else self.partner_hidden[indices]
            )
            obs_tensor = torch.as_tensor(obs, device=self.device)
            previous_before = self.partner_previous[indices].clone()
            mean, hidden = core(obs_tensor, previous_before, state)
            raw = _sample(mean, core.bounded_log_std(), self.partner_rng)
            clipped = raw.clamp(-1, 1)
            if self.config.train_both_ends:
                # Clean self-play has one group covering every lane in order.
                self._partner_record = (
                    obs_tensor,
                    previous_before,
                    raw,
                    _log_probability(raw, mean, core.bounded_log_std()),
                )
            if hidden is not None:
                self.partner_hidden[indices] = hidden
            # Previous policy output stays in the partner's own (possibly mirrored) axes.
            self.partner_previous[indices] = clipped
            for i, action in zip(indices, clipped.cpu().numpy(), strict=True):
                lane = self.lanes[i]
                partner[i] = lane.transform.apply(action, lane.fifo)
        return partner

    @torch.no_grad()
    def decision(self) -> _Decision:
        ends = [lane.learner_end for lane in self.lanes]
        obs = self._actor_input(
            [scene.obs[end] for scene, end in zip(self.scenes, ends, strict=True)]
        )
        previous = self.previous
        critic_obs = self._critic_input()
        value = self.critic(critic_obs)
        mean, self.hidden = self.actor(obs, previous, self.hidden)
        log_std = self.actor.bounded_log_std()
        raw_action = _sample(mean, log_std, self.learner_rng)
        log_prob = _log_probability(raw_action, mean, log_std)
        executed = raw_action.clamp(-1, 1)
        partner = self._partner_commands()
        joint = np.empty(
            (self.config.num_envs, 2, self.config.action_size), dtype=np.float32
        )
        lanes = np.arange(self.config.num_envs)
        joint[lanes, ends] = executed.cpu().numpy()
        joint[lanes, 1 - np.asarray(ends)] = partner
        self.max_abs_action = max(self.max_abs_action, float(np.abs(joint).max()))
        prior_scenes = self.scenes
        transitions = self.workers.step(joint, self.reset_width())
        self.scenes = [transition.scene for transition in transitions]
        self.steps += sum(transition.physics_steps for transition in transitions)
        self.decisions += len(transitions)

        rewards = value.new_tensor([transition.reward for transition in transitions])
        bootstrap = torch.zeros_like(rewards)
        done = torch.tensor(
            [transition.outcome is not None for transition in transitions],
            device=self.device,
        )
        timeouts = [
            i
            for i, transition in enumerate(transitions)
            if transition.timeout_scene is not None
        ]
        if timeouts:
            final = self._actor_input(
                [
                    critic_observation(
                        transitions[i].timeout_scene, ends[i], self.lanes[i].transform
                    )
                    for i in timeouts
                ]
            )
            bootstrap[timeouts] = self.config.gamma * self.critic(final)
        self.previous = executed.masked_fill(done[:, None], 0)
        self.partner_previous.masked_fill_(done[:, None], 0)
        if self.hidden is not None:
            self.hidden = self.hidden.masked_fill(done[:, None], 0)
            self.partner_hidden.masked_fill_(done[:, None], 0)
        for i, transition in enumerate(transitions):
            self.episode_returns[i] += transition.reward
            self.episode_max_x[i] = max(self.episode_max_x[i], transition.bar_x)
            if transition.outcome is not None:
                transform = self.lanes[i].transform
                condition = transform.kind
                if condition == "current" and (transform.effort != 1 or transform.delay):
                    condition = "current_transformed"
                prior = prior_scenes[i]
                counts = self.window_conditions[
                    prior.width, condition, prior.goal_region_start
                ]
                counts[transition.outcome] += 1
                if not prior.goal_region_start:
                    counts["passage"] += int(transition.passed)
                if prior.initial_goal_distance is not None:
                    counts["measured_goal_distances"] += 1
                    counts["within_055m_of_goal"] += int(
                        prior.initial_goal_distance <= 0.55
                    )
                    counts["sum_goal_distances_m"] += prior.initial_goal_distance
                self.outcomes[transition.outcome] += 1
                self.terminal_bar_x_sum[transition.outcome] += transition.bar_x
                self.passed_episodes += int(transition.passed)
                self.goal_region_episodes += int(prior.goal_region_start)
                self.window_episodes.append(
                    (
                        transition.outcome,
                        None if prior.goal_region_start else transition.passed,
                        float(self.episode_returns[i]),
                        float(self.episode_max_x[i]),
                    )
                )
                self.episode_returns[i] = self.episode_max_x[i] = 0
                self.lanes[i] = self._draw_partner(i)
        if self.config.train_both_ends:
            # Both Movers' actions enter the update as extra lanes that share the
            # team reward, done flags and the learner-ordered critic baseline.
            p_obs, p_previous, p_raw, p_log_prob = self._partner_record
            return _Decision(
                torch.cat((obs, p_obs)),
                torch.cat((previous, p_previous)),
                torch.cat((raw_action, p_raw)),
                torch.cat((log_prob, p_log_prob)),
                torch.cat((value, value)),
                torch.cat((critic_obs, critic_obs)),
                torch.cat((rewards, rewards)),
                torch.cat((done, done)),
                torch.cat((bootstrap, bootstrap)),
            )
        return _Decision(
            obs,
            previous,
            raw_action,
            log_prob,
            value,
            critic_obs,
            rewards,
            done,
            bootstrap,
        )

    @torch.no_grad()
    def collect(self, rows: int) -> _Rollout:
        decisions, chunk_starts = [], []
        for step in range(rows):
            if self.hidden is not None and step % self.config.bptt_chunk == 0:
                chunk_starts.append(
                    torch.cat((self.hidden, self.partner_hidden))
                    if self.config.train_both_ends
                    else self.hidden
                )
            decisions.append(self.decision())
        data = _Decision(
            **{
                name: torch.stack([getattr(row, name) for row in decisions])
                for name in _Decision.__dataclass_fields__
            }
        )
        h0 = torch.stack(chunk_starts) if chunk_starts else None
        next_value = self.critic(self._critic_input())
        if self.config.train_both_ends:
            next_value = torch.cat((next_value, next_value))
        return _Rollout(data, h0, next_value)

    def update(self, rollout: _Rollout) -> dict[str, float | int]:
        config = self.config
        data = rollout.data
        advantages = _advantages(rollout, config)
        returns = advantages + data.value
        advantages = (advantages - advantages.mean()) / advantages.std(
            unbiased=False
        ).clamp_min(1e-8)
        metrics = torch.zeros(4, device=self.device)
        batches = 0
        ratio_error = 0.0
        resets_in_first_batch = 0
        kl_sum, clip_sum, kl_last = 0.0, 0.0, 0.0
        for epoch in range(config.epochs):
            for times, lanes in _minibatches(rollout, config, self.shuffle_rng):
                log_prob = _replay_log_prob(
                    self.actor, rollout, times, lanes, config.bptt_chunk
                )
                ratio = (log_prob - data.log_prob[times, lanes]).exp()
                if epoch == 0 and batches == 0:
                    ratio_error = float((ratio - 1).abs().max().detach())
                    if not ratio_error < 1e-5:
                        raise RuntimeError(
                            f"PPO first minibatch ratio differs from one by {ratio_error:.8g}"
                        )
                    if times.ndim == 2:
                        resets_in_first_batch = int(data.done[times[:-1], lanes].sum())
                advantage = advantages[times, lanes]
                with torch.no_grad():
                    # Diagnostic only: approximate KL(old || new) and clip fraction.
                    log_ratio = log_prob - data.log_prob[times, lanes]
                    kl_last = float(((ratio - 1) - log_ratio).mean())
                    kl_sum += kl_last
                    clip_sum += float(
                        ((ratio - 1).abs() > config.clip_ratio).float().mean()
                    )
                policy_loss = -torch.minimum(
                    ratio * advantage,
                    ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
                    * advantage,
                ).mean()
                value_loss = (
                    (self.critic(data.critic_obs[times, lanes]) - returns[times, lanes])
                    .square()
                    .mean()
                )
                entropy = (
                    self.actor.bounded_log_std() + 0.5 * np.log(2 * np.pi * np.e)
                ).sum()
                loss = policy_loss + 0.5 * value_loss - config.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                actor_norm = nn.utils.clip_grad_norm_(
                    self.actor.parameters(), 0.5, error_if_nonfinite=True
                )
                critic_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(), 0.5, error_if_nonfinite=True
                )
                self.optimizer.step()
                with torch.no_grad():
                    self.actor.log_std.clamp_(*_LOG_STD_BOUNDS)
                    metrics += torch.stack(
                        (
                            policy_loss,
                            value_loss,
                            entropy,
                            torch.maximum(actor_norm, critic_norm),
                        )
                    )
                batches += 1

        if config.obs_norm:
            self.actor.update_obs_stats(data.obs[..., -1, :])
        self.updates += 1
        self._refresh_snapshots()
        return {
            **dict(
                zip(
                    ("policy_loss", "value_loss", "entropy", "gradient_norm"),
                    (metrics / batches).tolist(),
                    strict=True,
                )
            ),
            "ppo_ratio_max_error": ratio_error,
            "approx_kl_mean": kl_sum / max(batches, 1),
            "approx_kl_last": kl_last,
            "clip_fraction": clip_sum / max(batches, 1),
            "first_minibatch_mid_chunk_resets": resets_in_first_batch,
            "mean_decision_reward": data.reward.mean().item(),
        }

    def _refresh_snapshots(self) -> None:
        if self.config.clean_self_play:
            return
        if self.steps >= self.next_snapshot:
            self.snapshots[self.steps] = (
                copy.deepcopy(self.actor).eval().requires_grad_(False)
            )
            self.ring.append(self.steps)
            interval = self.config.snapshot_interval
            self.next_snapshot += (
                (self.steps - self.next_snapshot) // interval + 1
            ) * interval
        # An episode already using an older reference keeps it until that episode ends.
        active = set(self.ring) | {lane.transform.snapshot for lane in self.lanes}
        self.snapshots = {
            key: weights for key, weights in self.snapshots.items() if key in active
        }

    def checkpoint(self, metrics: dict, elapsed: float) -> dict:
        return {
            "version": 1,
            "config": asdict(self.config),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "learner_rng": self.learner_rng.get_state(),
            "partner_rng": self.partner_rng.get_state(),
            "shuffle_rng": self.shuffle_rng.get_state(),
            "lane_rngs": [rng.bit_generator.state for rng in self.lane_rngs],
            "worker_states": self.workers.get_state(),
            "lanes": self.lanes,
            "hidden": self.hidden,
            "partner_hidden": self.partner_hidden,
            "previous": self.previous,
            "partner_previous": self.partner_previous,
            "steps": self.steps,
            "decisions": self.decisions,
            "updates": self.updates,
            "progress": self.steps / self.config.total_steps,
            "ring": list(self.ring),
            "next_snapshot": self.next_snapshot,
            "snapshots": {
                key: core.state_dict() for key, core in self.snapshots.items()
            },
            "outcomes": self.outcomes,
            "passed_episodes": self.passed_episodes,
            "goal_region_episodes": self.goal_region_episodes,
            "terminal_bar_x_sum": self.terminal_bar_x_sum,
            "episode_returns": self.episode_returns,
            "episode_max_x": self.episode_max_x,
            "window_episodes": self.window_episodes,
            "window_conditions": dict(self.window_conditions),
            "max_abs_action": self.max_abs_action,
            "metrics": metrics,
            "elapsed": elapsed,
        }

    def restore(self, checkpoint: dict) -> None:
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        torch.set_rng_state(checkpoint["torch_rng"])
        self.learner_rng.set_state(checkpoint["learner_rng"])
        self.partner_rng.set_state(checkpoint["partner_rng"])
        self.shuffle_rng.set_state(checkpoint["shuffle_rng"])
        for rng, state in zip(self.lane_rngs, checkpoint["lane_rngs"], strict=True):
            rng.bit_generator.state = state
        self.scenes = self.workers.set_state(checkpoint["worker_states"])
        self.lanes = checkpoint["lanes"]
        for name in ("hidden", "partner_hidden", "previous", "partner_previous"):
            tensor = checkpoint[name]
            setattr(self, name, tensor.to(self.device) if tensor is not None else None)
        self.steps, self.decisions, self.updates = (
            checkpoint["steps"],
            checkpoint["decisions"],
            checkpoint["updates"],
        )
        self.ring.clear()
        self.ring.extend(checkpoint["ring"])
        self.next_snapshot = checkpoint["next_snapshot"]
        self.snapshots.clear()
        for key, state in checkpoint["snapshots"].items():
            core = copy.deepcopy(self.actor).eval().requires_grad_(False)
            core.load_state_dict(state)
            self.snapshots[key] = core
        self.outcomes = checkpoint["outcomes"]
        self.passed_episodes = checkpoint["passed_episodes"]
        self.goal_region_episodes = checkpoint.get("goal_region_episodes", 0)
        self.terminal_bar_x_sum = checkpoint["terminal_bar_x_sum"]
        self.episode_returns = checkpoint["episode_returns"]
        self.episode_max_x = checkpoint["episode_max_x"]
        self.window_episodes = checkpoint["window_episodes"]
        self.window_conditions = defaultdict(
            Counter,
            {
                (*key, False) if len(key) == 2 else key: counts
                for key, counts in checkpoint.get("window_conditions", {}).items()
            },
        )
        self.max_abs_action = checkpoint["max_abs_action"]


@torch.no_grad()
def _advantages(rollout: _Rollout, config: DoorwayTrainConfig) -> Tensor:
    data = rollout.data
    advantages = torch.empty_like(data.value)
    next_value = rollout.next_value
    accrued = torch.zeros_like(next_value)
    for row in reversed(range(len(advantages))):
        discount = config.gamma * ~data.done[row]
        delta = (
            data.reward[row]
            + data.timeout_bootstrap[row]
            + discount * next_value
            - data.value[row]
        )
        accrued = delta + discount * config.gae_lambda * accrued
        advantages[row] = accrued
        next_value = data.value[row]
    return advantages


def _minibatches(
    rollout: _Rollout, config: DoorwayTrainConfig, generator: torch.Generator
):
    rows, lanes = rollout.data.log_prob.shape
    device = rollout.data.log_prob.device
    # Both-end training doubles the lanes; scale batches to keep the optimizer
    # step count per update unchanged.
    minibatch_size = config.minibatch_size * (2 if config.train_both_ends else 1)
    if rollout.h0 is None:
        for batch in torch.randperm(rows * lanes, generator=generator).split(
            minibatch_size
        ):
            indices = batch.to(device)
            yield indices // lanes, indices % lanes
        return

    chunk = config.bptt_chunk
    full, remainder = divmod(rows, chunk)
    # Batch whole chunks of equal length, including an unpadded final partial chunk.
    for first, count, length in (
        (0, full, chunk),
        (full, int(remainder > 0), remainder),
    ):
        if not count:
            continue
        shuffled = torch.randperm(count * lanes, generator=generator)
        for batch in shuffled.split(max(1, minibatch_size // length)):
            indices = batch.to(device)
            starts = (first + indices // lanes) * chunk
            yield (
                starts[None] + torch.arange(length, device=device)[:, None],
                indices % lanes,
            )


def _replay_log_prob(
    actor: ActorCore, rollout: _Rollout, times: Tensor, lanes: Tensor, chunk: int
) -> Tensor:
    data = rollout.data
    log_std = actor.bounded_log_std()
    obs, raw = data.obs[times, lanes], data.raw_action[times, lanes]
    if times.ndim == 1:
        mean, _ = actor(obs, data.previous[times, lanes], None)
        return _log_probability(raw, mean, log_std)

    h = rollout.h0[times[0] // chunk, lanes]
    previous = data.previous[times[0], lanes]
    dones = data.done[times, lanes]
    log_probs = []
    for row in range(len(times)):
        mean, h = actor(obs[row], previous, h)
        log_probs.append(_log_probability(raw[row], mean, log_std))
        reset = dones[row, :, None]
        h = h.masked_fill(reset, 0)
        previous = raw[row].clamp(-1, 1).masked_fill(reset, 0)
    return torch.stack(log_probs)


def _atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _write_metrics(path: Path, metrics: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


@dataclass(frozen=True)
class DoorwayTrainingResult:
    actor_path: Path
    resume_path: Path
    metrics: dict


def train_doorway(
    config: DoorwayTrainConfig, output_dir: str | Path, *, fresh: bool = False
) -> DoorwayTrainingResult:
    """Train locally or on a worker machine, resuming from an atomic update boundary.

    Only open resume checkpoints written by this trainer from a trusted run directory.
    """
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    with (path / "pid").open("a+") as pid_file:
        try:
            fcntl.flock(pid_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another trainer is using {path}") from error
        checkpoint = _read_resume(path / "resume.pt", config, fresh)
        pid_file.seek(0)
        pid_file.truncate()
        pid_file.write(f"{os.getpid()}\n")
        pid_file.flush()
        return _train_with_workers(config, path, checkpoint)


def _read_resume(path: Path, config: DoorwayTrainConfig, fresh: bool) -> dict | None:
    if fresh or not path.exists():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    saved_config = {
        "collision_cost": 5.0,
        "action_rate_cost": _DEFAULT_ACTION_RATE_COST,
        "fixed_width": None,
        "clean_self_play": False,
        "goal_reset_mix": 0.0,
        "both_informed_frac": None,
        "goal_obs_gain": 1.0,
        "soft_collision_cost": None,
        "fail_clawback": True,
        "proximity_radius": 0.35,
        "obs_norm": False,
        "init_from": None,
        "init_optimizer": False,
        "train_both_ends": False,
        "success_radius": None,
        "straight_line_progress": False,
        "post_radius": None,
        "goal_dwell_steps": None,
        "route_progress": False,
        "trip_progress": False,
        "route_margin": 0.30,
        "route_clamp": False,
        "route_body": False,
        "route_width": False,
        "shaping_gamma": None,
        "clearance_band": None,
        "clearance_weight": 1.0,
        "clearance_post": True,
        "timeout_terminal": False,
        "arena_bounds": None,
        **checkpoint["config"],
    }
    if checkpoint["version"] != 1 or saved_config != asdict(config):
        raise ValueError(
            "resume checkpoint configuration mismatch; use the original config or --fresh"
        )
    return checkpoint


def _train_with_workers(
    config: DoorwayTrainConfig, path: Path, checkpoint: dict | None
) -> DoorwayTrainingResult:
    resume = path / "resume.pt"
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), DoorwayWorkers(config) as workers:
            trainer = _Trainer(config, workers)
            if checkpoint is None:
                trainer.start()
            else:
                trainer.restore(checkpoint)
            return _run_training(trainer, path, resume, checkpoint)
    finally:
        torch.set_num_threads(threads)


def _run_training(trainer: _Trainer, path: Path, resume: Path, checkpoint: dict | None):
    config = trainer.config
    elapsed = 0.0 if checkpoint is None else checkpoint["elapsed"]
    metrics = {} if checkpoint is None else checkpoint["metrics"]
    journal = path / "metrics.jsonl"
    _prepare_journal(journal, trainer.updates, metrics.get("latest_update"))
    total_decisions = (config.total_steps + DECISION_REPEAT - 1) // DECISION_REPEAT

    def finished() -> bool:
        return trainer.decisions >= total_decisions or (
            config.max_updates is not None and trainer.updates >= config.max_updates
        )

    start = time.perf_counter()
    while not finished():
        save_at = (
            trainer.steps // config.checkpoint_interval + 1
        ) * config.checkpoint_interval
        update = trainer.update(trainer.collect(config.rollout_decisions))
        seconds = elapsed + time.perf_counter() - start
        cumulative = _training_metrics(trainer, seconds)
        record = {
            **update,
            **_episode_window(trainer),
            **{
                name: cumulative[name]
                for name in (
                    "steps",
                    "decisions",
                    "updates",
                    "progress",
                    "doorway_width",
                    "log_std",
                    "mean_log_std",
                    "elapsed_seconds",
                )
            },
            "rollout_decisions": config.rollout_decisions,
        }
        if trainer.steps >= save_at or finished():
            metrics = {**update, **cumulative, "latest_update": record}
            export_doorway_actor(
                path / f"actor_{trainer.steps}.pt", trainer.actor, config
            )
            _atomic_torch_save(trainer.checkpoint(metrics, seconds), resume)
            _write_metrics(path / "metrics.json", metrics)
        with journal.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    _write_metrics(path / "metrics.json", metrics)
    return DoorwayTrainingResult(path / f"actor_{trainer.steps}.pt", resume, metrics)


def _prepare_journal(path: Path, updates: int, latest_update: dict | None) -> None:
    """Discard uncommitted rows on resume and recover the checkpoint's last row."""
    committed = []
    if updates and path.exists():
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                break
            if record["updates"] > updates:
                break
            committed.append(line)
    if latest_update is not None and (
        not committed or json.loads(committed[-1])["updates"] < updates
    ):
        committed.append(json.dumps(latest_update, allow_nan=False))
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("".join(f"{line}\n" for line in committed))
    os.replace(temporary, path)


def _episode_window(trainer: _Trainer) -> dict:
    episodes = trainer.window_episodes
    outcomes = Counter(outcome for outcome, _, _, _ in episodes)
    count = len(episodes)
    passages = [passed for _, passed, _, _ in episodes if passed is not None]
    conditions = []
    for (width, partner, goal_region), counts in sorted(trainer.window_conditions.items()):
        condition_counts = dict(counts)
        recorded = condition_counts.pop("measured_goal_distances", 0)
        near = condition_counts.pop("within_055m_of_goal", 0)
        distance_sum = condition_counts.pop("sum_goal_distances_m", 0)
        condition = {
            "width": width,
            "partner": partner,
            "start": "goal_region" if goal_region else "standard",
            "counts": condition_counts,
        }
        if recorded:
            condition["initial_goal_distance"] = {
                "episodes": recorded,
                "within_055m": near,
                "mean_m": distance_sum / recorded,
            }
        conditions.append(condition)
    summary = {
        "episodes": count,
        "outcomes": dict(outcomes),
        "episode_conditions": conditions,
        "mean_return": sum(reward for _, _, reward, _ in episodes) / count
        if count
        else None,
        "mean_max_bar_x": sum(x for _, _, _, x in episodes) / count if count else None,
        "passage_rate": sum(passages) / len(passages) if passages else None,
        **{
            f"{label}_rate": outcomes[outcome] / count if count else None
            for label, outcome in (
                ("docking", "success"),
                ("drop", "drop"),
                ("detach", "detach"),
                ("timeout", "timeout"),
                ("collision", "collision"),
            )
        },
    }
    episodes.clear()
    trainer.window_conditions.clear()
    return summary


def _training_metrics(trainer: _Trainer, elapsed: float) -> dict:
    episodes = sum(trainer.outcomes.values())
    log_std = trainer.actor.log_std.detach().tolist()
    progress = trainer.steps / trainer.config.total_steps
    return {
        "config": asdict(trainer.config),
        "steps": trainer.steps,
        "decisions": trainer.decisions,
        "updates": trainer.updates,
        "elapsed_seconds": elapsed,
        "steps_per_second": trainer.steps / elapsed,
        "decisions_per_second": trainer.decisions / elapsed,
        "log_std": log_std,
        "mean_log_std": sum(log_std) / len(log_std),
        "max_abs_executed_action": trainer.max_abs_action,
        "progress": progress,
        "doorway_width": trainer.reset_width(),
        "outcomes": dict(trainer.outcomes),
        "passage_rate": trainer.passed_episodes / max(1, episodes - trainer.goal_region_episodes),
        "docking_rate": trainer.outcomes["success"] / max(1, episodes),
        "detach_rate": trainer.outcomes["detach"] / max(1, episodes),
        "drop_rate": trainer.outcomes["drop"] / max(1, episodes),
        "timeout_rate": trainer.outcomes["timeout"] / max(1, episodes),
        "mean_terminal_bar_x": {
            outcome: trainer.terminal_bar_x_sum[outcome] / count
            for outcome, count in trainer.outcomes.items()
        },
    }


def benchmark_doorway(config: DoorwayTrainConfig, decisions: int) -> dict:
    """Measure the rollout path, including both actor inferences and the critic."""
    if decisions < 1:
        raise ValueError("decisions must be positive")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), DoorwayWorkers(config) as workers:
            trainer = _Trainer(config, workers)
            trainer.start()
            trainer.decision()  # warm up inference and worker pipes outside the timer
            first_steps, first_decisions = trainer.steps, trainer.decisions
            start = time.perf_counter()
            for _ in range(decisions):
                trainer.decision()
            elapsed = time.perf_counter() - start
            steps, count = (
                trainer.steps - first_steps,
                trainer.decisions - first_decisions,
            )
    finally:
        torch.set_num_threads(threads)
    return {
        "workers": config.workers,
        "lanes": config.num_envs,
        "arm": config.arm,
        "decisions": count,
        "steps": steps,
        "elapsed_seconds": elapsed,
        "decisions_per_second": count / elapsed,
        "steps_per_second": steps / elapsed,
    }
