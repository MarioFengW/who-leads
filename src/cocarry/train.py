"""CPU independent PPO for two Movers learning from the same team reward."""

import copy
import json
import math
import multiprocessing as mp
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from cocarry._disturbances import EpisodeDisturbances
from cocarry.certify import PRE_PILLAR_X, task1_start
from cocarry.env import (
    BAR_HALF_LENGTH,
    BAR_HALF_WIDTH,
    FRAME_SIZE,
    GRASP_OFFSET,
    HISTORY_FRAMES,
    MOVER_RADIUS,
    PILLAR_OFFSETS,
    POSITION_SCALE,
    SPEED_SCALE,
    YAW_RATE_SCALE,
    CarryingEnv,
    EnvSnapshot,
    Observation,
    ObstacleSlot,
    Outcome,
)
from cocarry.oracle import oracle_warm_starts

_MAX_LOG_STD = 0.5
_GOAL_BUMP = 0.2  # metres
_MIN_LOG_STD = -2.0
_AUX_SIZE = 9
_AUX_WEIGHT = 0.1
_AUX_IGNORE = -100
_ACTION_SIZE = 3
_TERMINAL_BONUS = {"success": 10.0, "detach": -5.0, "collision": -5.0, "drop": -5.0}
_WARM_START_STEPS = 100_000
_START_KINDS = ("north", "south", "full", "pre_pillar")
_PROGRESS_SAMPLES = 32
_REVERSE_WINDOW_START = _PROGRESS_SAMPLES - 4
_REVERSE_WINDOW_STEP = 4
_REVERSE_HISTORY = 100
_REVERSE_ADVANCE_RATE = 0.6
_FIRST_CHECKPOINT = 400_000
_LAST_CHECKPOINT = 800_000
_EXTENSION_MIN_STEPS_PER_SECOND = 450


@dataclass(frozen=True)
class IPPOConfig:
    """IPPO settings. total_steps counts joint simulator Steps.

    Enable perturbations for Coverage, and also yield_auxiliary for Yield.
    reverse_curriculum replaces the spec's 100k-Step warm-start phase with a
    whole-run reverse curriculum (a recorded spec deviation, off by default).
    progress_only_shaping drops gamma from the shaping term and the terminal
    potential jump on non-success outcomes (also a spec deviation, off by default).
    Trainer fixes: squash_mean bounds the policy mean with tanh so a saturated
    command still has a gradient back into range; max_log_std lowers the noise
    cap; action_repeat holds each decision for that many Steps (decisions at
    50/action_repeat Hz, gamma and GAE per decision); exact_shaping uses the
    nonnegative potential 1 + phi with gamma, so standing still costs and every
    terminal ends at potential 0; truncate_timeouts bootstraps a timeout from
    the value of its final observation instead of treating it as terminal.
    pre_pillar moves the primary start to the centered approach to the Pillar
    and samples warm starts downstream of it. short_goal moves the goal disk
    closer to the Pillar. Both apply to all arms.
    """

    seed: int = 0
    total_steps: int = 400_000
    num_envs: int = 8
    workers: int = 1
    rollout_steps: int = 128
    max_episode_steps: int = 1500
    gamma: float = 0.99
    gae_lambda: float = 0.95
    learning_rate: float = 3e-4
    epochs: int = 4
    minibatch_size: int = 256
    clip_ratio: float = 0.2
    entropy_coef: float = 0.01
    perturbations: bool = False
    yield_auxiliary: bool = False
    reverse_curriculum: bool = False
    progress_only_shaping: bool = False
    pre_pillar: bool = False
    short_goal: bool = False
    # Trainer fixes (opt-in spec deviations, all off by default; apply to every arm).
    squash_mean: bool = False
    max_log_std: float = _MAX_LOG_STD
    action_repeat: int = 1
    exact_shaping: bool = False
    truncate_timeouts: bool = False
    shaping_scale: float = 2.0
    goal_shaping: float = 0.0
    # Yield auxiliary horizon in policy decisions: the label is the partner's mean
    # Bar-frame motion over the next `yield_horizon` decisions (1 = next decision, spec).
    yield_horizon: int = 1
    # Retest fixes (opt-in; defaults reproduce the spec):
    # "relative" = partner motion relative to the moving Bar (spec); "arena" = the partner's
    # own velocity projected on arena axes (route direction), plus its absolute yaw rate.
    yield_target: str = "relative"
    # 1 = the env's 4 consecutive 20 ms frames (spec); k > 1 = the last 4 decision frames
    # spaced action_repeat Steps apart (requires k == action_repeat).
    history_stride: int = 1
    # Replace Coverage drags with command hijacks: one Mover is driven sideways in arena
    # y for 0.5-1.0 s, a real disagreement the partner must yield to or resist.
    command_hijack: bool = False

    def __post_init__(self) -> None:
        if (
            min(
                self.total_steps,
                self.num_envs,
                self.rollout_steps,
                self.max_episode_steps,
                self.epochs,
                self.minibatch_size,
            )
            < 1
        ):
            raise ValueError("Step budgets, env count, epochs and minibatch size must be positive")
        if not 1 <= self.workers <= min(self.num_envs, 4):
            raise ValueError("workers must be between 1 and min(num_envs, 4)")
        if not 0 < self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma and gae_lambda must be probabilities with positive gamma")
        if self.total_steps > _LAST_CHECKPOINT:
            raise ValueError("the maximum budget is 800,000 Steps")
        if self.yield_auxiliary and not self.perturbations:
            raise ValueError("Yield requires the Coverage perturbations")
        if self.action_repeat < 1:
            raise ValueError("action_repeat must be positive")
        if self.yield_horizon < 1:
            raise ValueError("yield_horizon must be positive")
        if self.yield_target not in ("relative", "arena"):
            raise ValueError("yield_target must be 'relative' or 'arena'")
        if self.history_stride not in (1, self.action_repeat):
            raise ValueError("history_stride must be 1 or equal to action_repeat")
        if self.command_hijack and not self.perturbations:
            raise ValueError("command_hijack replaces Coverage drags and needs perturbations")
        if not _MIN_LOG_STD <= self.max_log_std <= _MAX_LOG_STD:
            raise ValueError("max_log_std must lie within the spec clamp")
        if self.goal_shaping < 0:
            raise ValueError("goal_shaping must be nonnegative")
        if self.shaping_scale < 0:
            raise ValueError("shaping_scale must be nonnegative")
        if self.exact_shaping and self.progress_only_shaping:
            raise ValueError("choose one shaping variant")


def _backbone() -> nn.Sequential:
    return nn.Sequential(
        nn.Flatten(start_dim=1),
        nn.Linear(HISTORY_FRAMES * FRAME_SIZE, 64),
        nn.Tanh(),
        nn.Linear(64, 64),
        nn.Tanh(),
    )


class _Policy(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = _backbone()
        self.action_head = nn.Linear(64 + _AUX_SIZE, _ACTION_SIZE)
        self.critic = nn.Sequential(_backbone(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((_ACTION_SIZE,), -1.0))
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.zeros_(self.action_head.bias)
        self.auxiliary: nn.Linear | None = None
        self.squash_mean = False
        self.max_log_std = _MAX_LOG_STD

    def mean(self, obs: Tensor) -> Tensor:
        return self.mean_and_auxiliary(obs)[0]

    def mean_and_auxiliary(self, obs: Tensor) -> tuple[Tensor, Tensor | None]:
        hidden = self.actor(obs)
        logits = None
        if self.auxiliary is None:
            probabilities = hidden.new_zeros((len(hidden), _AUX_SIZE))
        else:
            logits = self.auxiliary(hidden).reshape(len(hidden), 3, 3)
            probabilities = logits.softmax(dim=-1).flatten(1)
        mean = self.action_head(torch.cat((hidden, probabilities), dim=-1))
        return (mean.tanh() if self.squash_mean else mean), logits

    def value(self, obs: Tensor) -> Tensor:
        return self.critic(obs).squeeze(-1)

    def bounded_log_std(self) -> Tensor:
        return self.log_std.clamp(_MIN_LOG_STD, self.max_log_std)


def _policy_pair(
    yield_auxiliary: bool, squash_mean: bool = False, max_log_std: float = _MAX_LOG_STD
) -> tuple[_Policy, _Policy]:
    first, second = _Policy(), _Policy()
    if yield_auxiliary:
        # Seed-matched arms initialize the shared layers identically.
        first.auxiliary = nn.Linear(64, _AUX_SIZE)
        second.auxiliary = nn.Linear(64, _AUX_SIZE)
    for policy in (first, second):
        policy.squash_mean = squash_mean
        policy.max_log_std = max_log_std
        with torch.no_grad():
            policy.log_std.clamp_(_MIN_LOG_STD, max_log_std)
    return first, second


def _config_policy_pair(config: "IPPOConfig") -> tuple[_Policy, _Policy]:
    return _policy_pair(config.yield_auxiliary, config.squash_mean, config.max_log_std)


class LearnedActor:
    """One checkpoint policy implementing the local Actor contract on CPU."""

    def __init__(self, policy: _Policy, action_repeat: int = 1, spaced: bool = False) -> None:
        self._policy = policy.eval()
        self._rng = torch.Generator().manual_seed(0)
        self._repeat = action_repeat
        self._held: NDArray[np.float32] | None = None
        self._since = 0
        self._spaced = spaced
        self._frames: NDArray[np.float32] | None = None

    def reset(self, seed: int) -> None:
        self._rng.manual_seed(seed)
        self._held = None
        self._since = 0
        self._frames = None

    @torch.no_grad()
    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float32]:
        # With action_repeat > 1, decide on the first Step and every repeat Steps
        # after it, exactly as in training, and hold the command in between.
        if self._held is not None and self._since < self._repeat:
            self._since += 1
            return self._held.copy()
        if self._spaced:
            # Decision-spaced history, built exactly as the training lanes build it.
            latest = np.asarray(obs_4frame, dtype=np.float32)[-1]
            if self._frames is None:
                self._frames = np.repeat(latest[None], HISTORY_FRAMES, axis=0)
            else:
                self._frames = np.concatenate((self._frames[1:], latest[None]), axis=0)
            obs_4frame = self._frames
        obs = torch.as_tensor(obs_4frame, dtype=torch.float32)
        action = self._policy.mean(obs.unsqueeze(0))[0]
        if not deterministic:
            noise = torch.randn(action.shape, generator=self._rng)
            action = action + self._policy.bounded_log_std().exp() * noise
        self._held = action.clamp(-1, 1).numpy()
        self._since = 1
        return self._held.copy()


@dataclass(frozen=True)
class TrainingResult:
    """One stage's Own-Pair, deterministic metrics and measured training rate."""

    steps: int
    steps_per_second: float
    metrics: dict
    checkpoint: Path
    metrics_path: Path
    actors: tuple[LearnedActor, LearnedActor]


def load_actors(checkpoint: str | Path) -> tuple[LearnedActor, LearnedActor]:
    """Load the two independently trained policies in persistent A, B order."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["schema_version"] != 1:
        raise ValueError("unsupported IPPO checkpoint version")
    config = payload["config"]
    with torch.random.fork_rng(devices=[]):
        first, second = _policy_pair(
            config.get("yield_auxiliary", False),
            config.get("squash_mean", False),
            config.get("max_log_std", _MAX_LOG_STD),
        )
    first.load_state_dict(payload["actors"][0])
    second.load_state_dict(payload["actors"][1])
    repeat = config.get("action_repeat", 1)
    spaced = config.get("history_stride", 1) > 1
    return LearnedActor(first, repeat, spaced), LearnedActor(second, repeat, spaced)


@dataclass(frozen=True)
class _WarmStart:
    snapshot: EnvSnapshot
    obs: Observation
    reset_options: dict


_WarmStartBank = dict[tuple[str, float], tuple[_WarmStart, ...]]
# The flag marks a terminal Step that ended an episode begun from a warm start.
# The last item is the final observation of a truncated (timeout) episode, to
# bootstrap from, or None.
# The final int is the number of simulator Steps the decision actually ran.
_Transition = tuple[Observation, float, Outcome | None, bool, Observation | None, int]


def _progress_fractions() -> list[float]:
    # The Oracle terminates after entering the goal disk. Sample the approach
    # uniformly up to the near edge of that disk.
    return ((np.arange(_PROGRESS_SAMPLES) + 0.5) / _PROGRESS_SAMPLES * 0.98).tolist()


@lru_cache(maxsize=4)
def _oracle_poses(pre_pillar: bool, short_goal: bool) -> dict[tuple[str, float], list[dict]]:
    oracle_env = CarryingEnv(short_goal=short_goal)
    start_x = PRE_PILLAR_X if pre_pillar else 0.0
    progress = _progress_fractions()
    return {
        (route, offset): oracle_warm_starts(
            oracle_env,
            route,
            pillar_offset=offset,
            progress=progress,
            bar_pose=(start_x, offset if pre_pillar else 0.0, 0.0),
        )
        for route in ("north", "south")
        for offset in PILLAR_OFFSETS
    }


def _warm_starts(config: IPPOConfig) -> _WarmStartBank:
    settled_env = CarryingEnv(max_steps=config.max_episode_steps, short_goal=config.short_goal)
    bank = {}
    for key, poses in _oracle_poses(config.pre_pillar, config.short_goal).items():
        starts = []
        for pose in poses:
            obs = settled_env.reset(0, **pose)
            starts.append(_WarmStart(settled_env.save_state(), obs, pose))
        bank[key] = tuple(starts)
    return bank


class _Task1Potential:
    """Shortest translational path around a conservative swept-body envelope.

    Inflate the Pillar bounds by the level, yaw-zero Bar/Mover footprint plus
    1 cm. The rectangle's four corners define the North and South geodesics.
    This models fixed-heading translation for shaping, independent of the
    actual controller's yaw, compliance and swept-body collision checks.
    """

    def __init__(self, pillar: ObstacleSlot, offset: float, goal: tuple[float, float]) -> None:
        radius = pillar.radius + 0.01
        half_x = radius + max(BAR_HALF_WIDTH, MOVER_RADIUS)
        half_y = radius + max(BAR_HALF_LENGTH, GRASP_OFFSET + MOVER_RADIUS)
        self.left = pillar.center[0] - half_x
        self.right = pillar.center[0] + half_x
        self.south = offset - half_y
        self.north = offset + half_y
        self.goal = goal
        self.corners = []
        for y in (self.south, self.north):
            remaining = math.dist((self.right, y), goal)
            self.corners.append((self.left, y, self.right - self.left + remaining))
            self.corners.append((self.right, y, remaining))

    def _clear(self, x: float, y: float, end_x: float, end_y: float) -> bool:
        # A boundary segment is clear. Only intersection with the open box blocks it.
        low, high = 0.0, 1.0
        for start, end, lower, upper in (
            (x, end_x, self.left, self.right),
            (y, end_y, self.south, self.north),
        ):
            delta = end - start
            if delta == 0:
                if not lower < start < upper:
                    return True
            else:
                a, b = (lower - start) / delta, (upper - start) / delta
                low, high = max(low, min(a, b)), min(high, max(a, b))
                if low >= high:
                    return True
        return False

    def _distance(self, x: float, y: float) -> float:
        if self._clear(x, y, *self.goal):
            return math.dist((x, y), self.goal)
        return min(
            math.hypot(cx - x, cy - y) + remaining
            for cx, cy, remaining in self.corners
            if self._clear(x, y, cx, cy)
        )

    def __call__(self, x: float, y: float) -> float:
        if self.left < x < self.right and self.south < y < self.north:
            # The conservative envelope may also contain collision-free rotated
            # poses. Score those by the cost of exiting to a feasible route.
            distance = min(
                math.hypot(x - ex, y - ey) + self._distance(ex, ey)
                for ex, ey in ((self.left, y), (self.right, y), (x, self.south), (x, self.north))
            )
        else:
            distance = self._distance(x, y)
        return -min(distance / 8.0, 1.0)


class ReverseCurriculum:
    """Progress window over the Oracle warm-start bank, opened from the goal end.

    Warm starts sample progress indices in [window_start, 32). Each time more
    than 60% of the latest 100 finished warm-start episodes succeed, the
    window start moves 4 samples back toward the full start and the history
    clears. Index 0 is the earliest bank pose, next to the full start.
    """

    def __init__(self) -> None:
        self.window_start = _REVERSE_WINDOW_START
        self.moves: list[dict] = []
        self._recent: deque[bool] = deque(maxlen=_REVERSE_HISTORY)
        self.warm_episodes = 0
        self.warm_successes = 0

    def record(self, success: bool, steps: int) -> None:
        self.warm_episodes += 1
        self.warm_successes += success
        self._recent.append(success)
        if (
            self.window_start > 0
            and len(self._recent) == _REVERSE_HISTORY
            and sum(self._recent) > _REVERSE_ADVANCE_RATE * _REVERSE_HISTORY
        ):
            self.window_start = max(0, self.window_start - _REVERSE_WINDOW_STEP)
            self.moves.append({"steps": steps, "window_start": self.window_start})
            self._recent.clear()

    def metrics(self) -> dict:
        return {
            "window_start": self.window_start,
            "window_start_progress": _progress_fractions()[self.window_start],
            "recent_warm_episodes": len(self._recent),
            "recent_warm_success_rate": sum(self._recent) / max(len(self._recent), 1),
            "window_moves": list(self.moves),
            "warm_episodes": self.warm_episodes,
            "warm_successes": self.warm_successes,
        }


class _Lane:
    def __init__(
        self, config: IPPOConfig, seed: np.random.SeedSequence, warm_starts: _WarmStartBank
    ) -> None:
        self.env = CarryingEnv(max_steps=config.max_episode_steps, short_goal=config.short_goal)
        self.rng = np.random.default_rng(seed)
        self.swapped = False
        self.counts: Counter[str] = Counter()
        self.disturbances = (
            EpisodeDisturbances(seed.spawn(1)[0], self.counts, hijack=config.command_hijack)
            if config.perturbations
            else None
        )
        self.warm_starts = warm_starts
        self.start_block: list[tuple[str, _WarmStart | None]] = []
        self.potentials = {
            offset: _Task1Potential(self.env.obstacles[0], offset, self.env.goal_center)
            for offset in PILLAR_OFFSETS
        }
        self.gamma = config.gamma
        self.reverse = config.reverse_curriculum
        self.progress_only = config.progress_only_shaping
        self.pre_pillar = config.pre_pillar
        self.exact = config.exact_shaping
        self.truncate = config.truncate_timeouts
        self.repeat = config.action_repeat
        self.shaping_scale = config.shaping_scale
        self.goal_shaping = config.goal_shaping
        self.window_start = _REVERSE_WINDOW_START
        self.warm = False
        self.spaced = config.history_stride > 1
        self._decision_frames: NDArray[np.float32] | None = None

    def _view(self, obs: Observation, fresh: bool) -> Observation:
        """Policy-facing history: env frames, or the last 4 decision frames when spaced."""
        if not self.spaced:
            return obs
        latest = np.asarray(obs)[:, -1]
        if fresh or self._decision_frames is None:
            self._decision_frames = np.repeat(latest[:, None], HISTORY_FRAMES, axis=1)
        else:
            self._decision_frames = np.concatenate(
                (self._decision_frames[:, 1:], latest[:, None]), axis=1
            )
        return self._decision_frames.copy()

    def _next_reverse_start(self) -> tuple[str, _WarmStart | None]:
        if not self.start_block:
            offset = float(self.rng.choice(PILLAR_OFFSETS))
            progress = int(self.rng.integers(self.window_start, _PROGRESS_SAMPLES))
            self.start_block = [
                ("full", None),
                ("full", None),
                ("north", self.warm_starts["north", offset][progress]),
                ("south", self.warm_starts["south", -offset][progress]),
            ]
            self.rng.shuffle(self.start_block)
        return self.start_block.pop()

    def _next_warm_start(self) -> tuple[str, _WarmStart | None]:
        if not self.start_block:
            self.start_block = [("full", None), ("full", None)]
            for _ in range(3):
                offset = float(self.rng.choice(PILLAR_OFFSETS))
                progress = int(self.rng.integers(_PROGRESS_SAMPLES))
                self.start_block.append(("north", self.warm_starts["north", offset][progress]))
                self.start_block.append(("south", self.warm_starts["south", -offset][progress]))
            self.rng.shuffle(self.start_block)
        return self.start_block.pop()

    def reset(self, steps: int) -> Observation:
        self.swapped = bool(self.rng.integers(2))
        if self.reverse:
            kind, start = self._next_reverse_start()
        elif steps < _WARM_START_STEPS:
            kind, start = self._next_warm_start()
        else:
            kind, start = "full", None
        self.warm = start is not None
        pre_pillar = start is None and self.pre_pillar
        self.counts["pre_pillar" if pre_pillar else kind] += 1
        scene_seed = int(self.rng.integers(2**32)) if start is None else None
        if pre_pillar:
            options = task1_start(scene_seed, None, pre_pillar=True)
        else:
            options = {} if start is None else start.reset_options
        if self.disturbances is not None:
            obs = self.disturbances.reset(
                self.env, scene_seed, options, already_jittered=pre_pillar
            )
        elif start is None:
            obs = self.env.reset(scene_seed, **options)
        else:
            self.env.restore_state(start.snapshot)
            obs = start.obs
        info = self.env.telemetry()
        self.potential = self.potentials[info.pillar_offset]
        self.phi = self._phi(info)
        obs = self._view(obs, fresh=True)
        return obs[::-1] if self.swapped else obs

    def _phi(self, info) -> float:
        x, y = map(float, info.bar_pose[:2])
        phi = self.potential(x, y)
        if self.goal_shaping:
            # A sharp bump within about 0.2 m of the goal center guides the final
            # docking into the 8 cm disk, where the 1/8-per-metre geodesic term is flat.
            gx, gy = self.env.goal_center
            phi += self.goal_shaping * math.exp(-((x - gx) ** 2 + (y - gy) ** 2) / _GOAL_BUMP**2)
        return 1.0 + phi if self.exact else phi

    def step(self, actions: NDArray[np.float32], steps: int, window_start: int) -> _Transition:
        """Run one decision: hold the actions for action_repeat Steps or until the episode ends.

        Step rewards are summed within the decision; shaping applies once per decision.
        """
        self.window_start = window_start
        arena_actions = actions[::-1] if self.swapped else actions
        reward = 0.0
        executed = 0
        for _ in range(self.repeat):
            executed += 1
            held = arena_actions
            if self.disturbances is not None:
                held = self.disturbances.before_step(self.env, held)
            obs, outcome, info = self.env.step(held)
            # Keep the same effort cost on the requested twists across all playbooks.
            reward += -0.004 - 0.001 * float(np.square(actions).mean())
            reward += _TERMINAL_BONUS.get(outcome, 0)
            if outcome is not None:
                break
        truncated = outcome == "timeout" and self.truncate
        if outcome is None or truncated:
            next_phi = self._phi(info)
        elif self.progress_only and outcome != "success":
            next_phi = self.phi  # failures and timeouts end without a potential jump
        else:
            next_phi = 0.0
        shaping_gamma = 1.0 if self.progress_only else self.gamma
        reward += self.shaping_scale * (shaping_gamma * next_phi - self.phi)
        self.phi = next_phi
        obs = self._view(obs, fresh=False)
        if outcome is not None:
            warm = self.warm
            # Copy the policy-ordered view: a reversed view cannot become a tensor.
            final = np.ascontiguousarray(obs[::-1] if self.swapped else obs) if truncated else None
            return self.reset(steps), reward, outcome, warm, final, executed
        return (obs[::-1] if self.swapped else obs), reward, outcome, False, None, executed


class _LocalEnvs:
    def __init__(
        self, config: IPPOConfig, seeds: list[np.random.SeedSequence], warm_starts: _WarmStartBank
    ) -> None:
        self.lanes = [_Lane(config, seed, warm_starts) for seed in seeds]

    def reset(self) -> list[Observation]:
        return [lane.reset(0) for lane in self.lanes]

    def step(
        self, actions: NDArray[np.float32], steps: int, window_start: int
    ) -> list[_Transition]:
        return [
            self.lanes[i].step(action, steps + (i + 1) * self.lanes[i].repeat, window_start)
            for i, action in enumerate(actions)
        ]

    def counts(self) -> Counter[str]:
        return sum((lane.counts for lane in self.lanes), Counter())


def _serve_envs(
    connection: Connection,
    config: IPPOConfig,
    seeds: list[np.random.SeedSequence],
    warm_starts: _WarmStartBank,
) -> None:
    with connection:
        envs = _LocalEnvs(config, seeds, warm_starts)
        methods = {"reset": envs.reset, "step": envs.step, "counts": envs.counts}
        while True:
            try:
                method, args = connection.recv()
            except EOFError:
                return
            connection.send(methods[method](*args))


class _ParallelEnvs:
    def __init__(self, connections: list[Connection], widths: list[int], repeat: int = 1) -> None:
        self.connections = connections
        self.widths = widths
        self.repeat = repeat

    def reset(self) -> list[Observation]:
        for connection in self.connections:
            connection.send(("reset", ()))
        return [obs for connection in self.connections for obs in connection.recv()]

    def step(
        self, actions: NDArray[np.float32], steps: int, window_start: int
    ) -> list[_Transition]:
        pending = []
        start = 0
        for connection, width in zip(self.connections, self.widths, strict=True):
            batch = actions[start : start + width]
            if len(batch) == 0:
                break
            connection.send(("step", (batch, steps + start * self.repeat, window_start)))
            pending.append(connection)
            start += width
        return [transition for connection in pending for transition in connection.recv()]

    def counts(self) -> Counter[str]:
        for connection in self.connections:
            connection.send(("counts", ()))
        return sum((connection.recv() for connection in self.connections), Counter())


@contextmanager
def _environments(config: IPPOConfig) -> Iterator[_LocalEnvs | _ParallelEnvs]:
    warm_starts = _warm_starts(config)
    seeds = np.random.SeedSequence(config.seed).spawn(config.num_envs)
    if config.workers == 1:
        yield _LocalEnvs(config, seeds, warm_starts)
        return

    context = mp.get_context("spawn")
    connections, processes, widths = [], [], []
    start = 0
    try:
        for i in range(config.workers):
            width = config.num_envs // config.workers + (i < config.num_envs % config.workers)
            parent, child = context.Pipe()
            connections.append(parent)
            with child:
                args = (child, config, seeds[start : start + width], warm_starts)
                process = context.Process(target=_serve_envs, args=args, daemon=True)
                process.start()
            processes.append(process)
            widths.append(width)
            start += width
        yield _ParallelEnvs(connections, widths, config.action_repeat)
    finally:
        for connection in connections:
            connection.close()
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
            process.close()


def _log_probability(actions: Tensor, means: Tensor, log_std: Tensor) -> Tensor:
    residual = (actions - means) * (-log_std).exp()
    return (-0.5 * residual.square() - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)


def _partner_motion_classes(frames: Tensor) -> Tensor:
    return _motion_classes(_partner_motion(frames))


def _motion_classes(motion: Tensor) -> Tensor:
    deadband = motion.new_tensor((0.02, 0.02, 0.05))
    return 1 + (motion > deadband).long() - (motion < -deadband).long()


def _partner_arena_motion(frames: Tensor) -> Tensor:
    # Partner planar velocity in arena axes (recovered from the wall normals, which the
    # frame stores as arena unit vectors in Bar axes) and its absolute yaw rate.
    velocity = frames[..., 11:13] * SPEED_SCALE
    arena_x = (velocity * frames[..., 36:38]).sum(-1)
    arena_y = (velocity * frames[..., 42:44]).sum(-1)
    yaw = frames[..., 13] * YAW_RATE_SCALE
    return torch.stack((arena_x, arena_y, yaw), dim=-1)


def _partner_motion(frames: Tensor) -> Tensor:
    # Take the time derivative of the partner pose in the moving Bar frame.
    partner_position = frames[..., 7:9] * POSITION_SCALE
    pitch = frames[..., 16] * math.pi
    bar_yaw_rate = (frames[..., 22] + frames[..., 20] * pitch.tan()) * YAW_RATE_SCALE
    frame_rotation = bar_yaw_rate[..., None] * torch.stack(
        (-partner_position[..., 1], partner_position[..., 0]), dim=-1
    )
    xy = (frames[..., 11:13] - frames[..., 17:19]) * SPEED_SCALE - frame_rotation
    yaw = frames[..., 13] * YAW_RATE_SCALE - bar_yaw_rate
    return torch.cat((xy, yaw[..., None]), dim=-1)


def _horizon_targets(motion: Tensor, invalid: Tensor, horizon: int) -> Tensor:
    """Classes of the mean motion over rows t..t+horizon-1, ignored when the window
    leaves the rollout or crosses an episode end before its last row."""
    rows = len(motion)
    targets = torch.full((*motion.shape[:-1], 3), _AUX_IGNORE, dtype=torch.long)
    for t in range(rows - horizon + 1):
        window = slice(t, t + horizon)
        classes = _motion_classes(motion[window].mean(0))
        # Any episode end inside the window mixes in frames from the next episode.
        bad = invalid[window].any(0)
        targets[t] = classes.masked_fill(bad[:, None, None], _AUX_IGNORE)
    return targets


@dataclass
class _Rollout:
    obs: Tensor
    actions: Tensor
    log_probs: Tensor
    values: Tensor
    rewards: Tensor
    dones: Tensor
    next_obs: NDArray[np.float32]
    outcomes: Counter[Outcome]
    auxiliary_targets: Tensor | None
    # gamma * V(final obs) per policy for truncated episodes, else 0.
    bootstrap: Tensor | None = None
    # Simulator Steps actually run (a held decision stops early when its episode ends).
    sim_steps: int = 0


@torch.no_grad()
def _collect(
    policies: tuple[_Policy, _Policy],
    envs: _LocalEnvs | _ParallelEnvs,
    obs: NDArray[np.float32],
    steps: int,
    count: int,
    generator: torch.Generator,
    curriculum: ReverseCurriculum | None = None,
    *,
    action_repeat: int = 1,
    gamma: float = 0.99,
    yield_horizon: int = 1,
    yield_target: str = "relative",
) -> _Rollout:
    """Collect count decisions starting at joint Step `steps`; returns the Steps actually run."""
    num_envs = len(obs)
    rows = math.ceil(count / num_envs)
    observations = torch.empty((rows, *obs.shape), dtype=torch.float32)
    actions = torch.empty((rows, num_envs, 2, _ACTION_SIZE))
    log_probs = torch.empty((rows, num_envs, 2))
    values = torch.empty_like(log_probs)
    rewards = torch.zeros((rows, num_envs))
    dones = torch.zeros((rows, num_envs), dtype=torch.bool)
    bootstrap = torch.zeros((rows, num_envs, 2))
    sim_steps = 0
    targets = (
        torch.empty((rows, num_envs, 2, 3), dtype=torch.long)
        if policies[0].auxiliary is not None
        else None
    )
    motion = torch.zeros((rows, num_envs, 2, 3)) if targets is not None else None
    invalid = torch.ones((rows, num_envs), dtype=torch.bool)
    outcomes = Counter()
    for row in range(rows):
        active = min(num_envs, count - row * num_envs)
        obs_tensor = observations[row]
        obs_tensor.copy_(torch.from_numpy(obs))
        for i, policy in enumerate(policies):
            local_obs = obs_tensor[:active, i]
            mean = policy.mean(local_obs)
            log_std = policy.bounded_log_std()
            raw = mean + log_std.exp() * torch.randn(mean.shape, generator=generator)
            actions[row, :active, i] = raw
            log_probs[row, :active, i] = _log_probability(raw, mean, log_std)
            values[row, :active, i] = policy.value(local_obs)

        # Score the raw Gaussian sample in PPO, and send its clipped twist to physics.
        clipped = actions[row, :active].clamp(-1, 1).numpy()
        window_start = _REVERSE_WINDOW_START if curriculum is None else curriculum.window_start
        row_steps = steps + sim_steps  # simulator Steps actually run so far
        transitions = envs.step(clipped, row_steps, window_start)
        for lane, (next_obs, reward, outcome, warm, final, executed) in enumerate(transitions):
            sim_steps += executed
            obs[lane] = next_obs
            rewards[row, lane] = reward
            if final is not None:
                final_tensor = torch.as_tensor(final, dtype=torch.float32)
                for i, policy in enumerate(policies):
                    bootstrap[row, lane, i] = gamma * policy.value(final_tensor[None, i])[0]
            if warm and curriculum is not None:
                curriculum.record(outcome == "success", row_steps + (lane + 1) * action_repeat)
            if outcome is not None:
                outcomes[outcome] += 1
                dones[row, lane] = True
        if targets is not None:
            frames = torch.from_numpy(obs[:active, :, -1])
            if yield_target == "arena":
                motion[row, :active] = _partner_arena_motion(frames)
                invalid[row, :active] = dones[row, :active]
            elif yield_horizon == 1:
                classes = _partner_motion_classes(frames)
                targets[row, :active] = classes.masked_fill(
                    dones[row, :active, None, None], _AUX_IGNORE
                )
            else:
                motion[row, :active] = _partner_motion(frames)
                invalid[row, :active] = dones[row, :active]
    if targets is not None and (yield_horizon > 1 or yield_target == "arena"):
        targets.copy_(_horizon_targets(motion, invalid, yield_horizon))

    return _Rollout(
        observations,
        actions,
        log_probs,
        values,
        rewards,
        dones,
        obs,
        outcomes,
        targets,
        bootstrap,
        sim_steps,
    )


@torch.no_grad()
def _advantages(
    policies: tuple[_Policy, _Policy], rollout: _Rollout, count: int, config: IPPOConfig
) -> Tensor:
    next_obs = torch.from_numpy(rollout.next_obs)
    next_value = torch.stack([policy.value(next_obs[:, i]) for i, policy in enumerate(policies)], 1)
    advantages = torch.empty_like(rollout.values)
    gae = torch.zeros_like(next_value)
    for row in reversed(range(len(advantages))):
        active = min(config.num_envs, count - row * config.num_envs)
        discount = config.gamma * (~rollout.dones[row, :active, None])
        value = rollout.values[row, :active]
        reward = rollout.rewards[row, :active, None]
        if rollout.bootstrap is not None:
            reward = reward + rollout.bootstrap[row, :active]
        delta = reward + discount * next_value[:active] - value
        gae[:active] = delta + discount * config.gae_lambda * gae[:active]
        advantages[row, :active] = gae[:active]
        next_value[:active] = value
    return advantages


def decision_count(config: IPPOConfig, remaining_steps: int) -> int:
    """Decisions in the next rollout, given the joint Steps left before a target.

    With action_repeat > 1 a held decision can end early, so a stage cannot land
    on its target exactly. Every rollout is then full size and the last one may
    overshoot the target by less than one rollout; see stage_label.
    """
    full = config.rollout_steps * config.num_envs
    if config.action_repeat > 1:
        return full
    return min(full, remaining_steps)


def stage_label(config: IPPOConfig, steps: int, target: int) -> int:
    """The Step count that names a stage's checkpoint and metrics files.

    With action_repeat > 1 this is the nominal target; the metrics record the
    simulator Steps actually run as sim_steps. Otherwise it equals steps.
    """
    return target if config.action_repeat > 1 else steps


def collect(
    config: IPPOConfig,
    policies: tuple[_Policy, _Policy],
    envs: _LocalEnvs | _ParallelEnvs,
    obs: NDArray[np.float32],
    steps: int,
    count: int,
    generator: torch.Generator,
    curriculum: ReverseCurriculum | None = None,
) -> _Rollout:
    return _collect(
        policies,
        envs,
        obs,
        steps,
        count,
        generator,
        curriculum,
        action_repeat=config.action_repeat,
        gamma=config.gamma,
        yield_horizon=config.yield_horizon,
        yield_target=config.yield_target,
    )


def _update(
    policies: tuple[_Policy, _Policy],
    optimizer: torch.optim.Optimizer,
    rollout: _Rollout,
    count: int,
    config: IPPOConfig,
    generator: torch.Generator,
) -> dict[str, float]:
    advantages = _advantages(policies, rollout, count, config).flatten(0, 1)[:count]
    returns = advantages + rollout.values.flatten(0, 1)[:count]
    advantages = (advantages - advantages.mean(0)) / advantages.std(0, unbiased=False).clamp_min(
        1e-8
    )
    obs = rollout.obs.flatten(0, 1)[:count]
    actions = rollout.actions.flatten(0, 1)[:count]
    old_log_probs = rollout.log_probs.flatten(0, 1)[:count]
    targets = rollout.auxiliary_targets
    if targets is not None:
        targets = targets.flatten(0, 1)[:count]
    totals = torch.zeros(5)
    batches = 0
    for _ in range(config.epochs):
        for indices in torch.randperm(count, generator=generator).split(config.minibatch_size):
            actor_losses, value_losses, entropies, auxiliary_losses = [], [], [], []
            for i, policy in enumerate(policies):
                local = obs[indices, i]
                log_std = policy.bounded_log_std()
                mean, logits = policy.mean_and_auxiliary(local)
                log_probs = _log_probability(actions[indices, i], mean, log_std)
                ratio = (log_probs - old_log_probs[indices, i]).exp()
                clipped = ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio)
                adv = advantages[indices, i]
                actor_losses.append(-torch.minimum(ratio * adv, clipped * adv).mean())
                value_losses.append((policy.value(local) - returns[indices, i]).square().mean())
                entropies.append((log_std + 0.5 * math.log(2 * math.pi * math.e)).sum())
                if targets is not None and logits is not None:
                    labels = targets[indices, i].flatten()
                    summed = F.cross_entropy(
                        logits.flatten(0, 1), labels, ignore_index=_AUX_IGNORE, reduction="sum"
                    )
                    auxiliary_losses.append(summed / (labels != _AUX_IGNORE).sum().clamp_min(1))

            actor_loss, value_loss, entropy = (
                torch.stack(parts).mean() for parts in (actor_losses, value_losses, entropies)
            )
            loss = actor_loss + 0.5 * value_loss - config.entropy_coef * entropy
            auxiliary_loss = loss.new_zeros(())
            if auxiliary_losses:
                auxiliary_loss = torch.stack(auxiliary_losses).mean()
                loss = loss + _AUX_WEIGHT * auxiliary_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norms = [
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
                for policy in policies
            ]
            optimizer.step()
            with torch.no_grad():
                for policy in policies:
                    policy.log_std.clamp_(_MIN_LOG_STD, policy.max_log_std)
                totals += torch.stack(
                    (actor_loss, value_loss, entropy, torch.stack(norms).max(), auxiliary_loss)
                )
            batches += 1

    metrics = dict(
        zip(
            ("policy_loss", "value_loss", "entropy", "gradient_norm"),
            (totals[:4] / batches).tolist(),
            strict=True,
        )
    )
    if targets is not None:
        metrics["auxiliary_loss"] = float(totals[4] / batches)
    return metrics


def train_ippo(
    config: IPPOConfig,
    output_dir: str | Path,
    *,
    score_own_pair: Callable[[TrainingResult], float] | None = None,
) -> TrainingResult:
    """Train an Own-Pair and write checkpoints and JSON metrics to output_dir.

    At 400k Steps, export before calling score_own_pair, if supplied. The
    callback evaluates held-out starts and returns the success fraction.
    Requests beyond 400k continue with the same optimizer only if the score
    is below 0.75 and training measured at least 450 joint Steps/s. Callers
    choose the budget within their run deadline. Multiprocess callers should
    use the usual multiprocessing __main__ guard.
    """
    if config.total_steps > _FIRST_CHECKPOINT and score_own_pair is None:
        raise ValueError(
            "a held-out Own-Pair scorer is required to request more than 400,000 Steps"
        )
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), _environments(config) as envs:
            return _train(config, Path(output_dir), envs, score_own_pair)
    finally:
        torch.set_num_threads(threads)


def _train(
    config: IPPOConfig,
    output_dir: Path,
    envs: _LocalEnvs | _ParallelEnvs,
    score_own_pair: Callable[[TrainingResult], float] | None,
) -> TrainingResult:
    torch.random.default_generator.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    first, second = _config_policy_pair(config)
    policies = (first, second)
    optimizer = torch.optim.Adam(
        [*first.parameters(), *second.parameters()], lr=config.learning_rate
    )
    obs = np.stack(envs.reset())
    curriculum = ReverseCurriculum() if config.reverse_curriculum else None
    steps = 0
    outcomes = Counter()
    total_reward = 0.0
    elapsed = 0.0
    targets = [min(config.total_steps, _FIRST_CHECKPOINT)]
    if config.total_steps > _FIRST_CHECKPOINT:
        targets.append(config.total_steps)
    for target in targets:
        start = time.perf_counter()
        while steps < target:
            count = decision_count(config, target - steps)
            rollout = collect(config, policies, envs, obs, steps, count, generator, curriculum)
            metrics = _update(policies, optimizer, rollout, count, config, generator)
            outcomes.update(rollout.outcomes)
            total_reward += rollout.rewards.sum().item()
            steps += rollout.sim_steps
        elapsed += time.perf_counter() - start
        counts = envs.counts()
        starts = {kind: counts.pop(kind) for kind in _START_KINDS if kind in counts}
        result = _export(
            output_dir,
            config,
            policies,
            stage_label(config, steps, target),
            steps / elapsed,
            {
                **metrics,
                "sim_steps": steps,
                "outcomes": dict(outcomes),
                "mean_step_reward": total_reward / steps,
                "starts": starts,
                "log_std": [policy.log_std.detach().tolist() for policy in policies],
                "policy": {
                    "observation_shape": [HISTORY_FRAMES, FRAME_SIZE],
                    "action_head_shape": list(first.action_head.weight.shape),
                    "parameters_per_actor": sum(p.numel() for p in first.parameters()),
                },
                **({"disturbances": dict(counts)} if config.perturbations else {}),
                **({"curriculum": curriculum.metrics()} if curriculum is not None else {}),
            },
        )
        if target == _FIRST_CHECKPOINT and score_own_pair is not None:
            success = float(score_own_pair(result))
            if not 0 <= success <= 1:
                raise ValueError("score_own_pair must return a success fraction in [0, 1]")
            result.metrics["own_pair_success"] = success
            _write_metrics(
                result.metrics_path, config, steps, result.steps_per_second, result.metrics
            )
            if success >= 0.75 or result.steps_per_second < _EXTENSION_MIN_STEPS_PER_SECOND:
                break
    return result


def _export(
    output_dir: Path,
    config: IPPOConfig,
    policies: tuple[_Policy, _Policy],
    steps: int,
    steps_per_second: float,
    metrics: dict,
) -> TrainingResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / f"checkpoint_{steps}.pt"
    metrics_path = output_dir / f"metrics_{steps}.json"
    torch.save(
        {
            "schema_version": 1,
            "config": asdict(config),
            "actors": [policy.state_dict() for policy in policies],
        },
        checkpoint,
    )
    _write_metrics(metrics_path, config, steps, steps_per_second, metrics)
    first, second = policies
    repeat = config.action_repeat
    actors = (
        LearnedActor(copy.deepcopy(first), repeat, config.history_stride > 1),
        LearnedActor(copy.deepcopy(second), repeat, config.history_stride > 1),
    )
    return TrainingResult(steps, steps_per_second, metrics, checkpoint, metrics_path, actors)


def _write_metrics(
    path: Path, config: IPPOConfig, steps: int, steps_per_second: float, metrics: dict
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "config": asdict(config),
                "steps": steps,
                "steps_per_second": steps_per_second,
                "metrics": metrics,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
