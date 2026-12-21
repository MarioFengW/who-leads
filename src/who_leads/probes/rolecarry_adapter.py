"""Self-contained loader and mirror adapter for Ryan's ``rolecarry-actor-v1`` checkpoints.

Mirrors the exact observation builder and deterministic ``expected_action`` policy from
``origin/uuuu9923/zsc-carry @ 731de3d`` (``src/who_leads/rolecarry/{policy.py,features.py}``)
without creating ``src/who_leads/rolecarry/``, so ``feat/tidycarry-il-probes`` stays conflict-free
with ``uuuu9923/zsc-carry``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_scene
from who_leads.envs.tidycarry.obs import (
    N_NEAREST,
    OBS_DIM,
    POS_SCALE,
    SLOT_SIZE,
    ObsSpace,
    RobotView,
    observe_views,
    robot_view,
)
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene
from who_leads.types import CarryState

ACT_DIM = 3
ROLECARRY_FORMAT = "rolecarry-actor-v1"


def _mlp(inp: int, out: int, hidden: int = 256, out_gain: float = 1.0) -> nn.Sequential:
    layers = [
        nn.Linear(inp, hidden),
        nn.Tanh(),
        nn.Linear(hidden, hidden),
        nn.Tanh(),
        nn.Linear(hidden, out),
    ]
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, out_gain if i == len(layers) - 1 else np.sqrt(2))
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*layers)


class RoleCarryActor(nn.Module):
    """Gaussian MLP policy matching ``rolecarry-actor-v1`` state_dict keys."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int = ACT_DIM,
        hidden: int = 256,
        log_std_init: float = -0.5,
        aux_dim: int = 0,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.aux_dim = aux_dim
        self.mu = _mlp(obs_dim, act_dim, hidden, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))
        if aux_dim > 0:
            self.role_head = nn.Linear(hidden, aux_dim)
            nn.init.orthogonal_(self.role_head.weight, 0.01)
            nn.init.zeros_(self.role_head.bias)

    def role_logits(self, obs: torch.Tensor) -> torch.Tensor:
        return self.role_head(self.mu[:-1](obs))

    @torch.no_grad()
    def role(self, obs: torch.Tensor) -> torch.Tensor | None:
        return torch.sigmoid(self.role_logits(obs)) if self.aux_dim > 0 else None

    def dist(self, obs: torch.Tensor) -> Normal:
        mu = self.mu(obs)
        return Normal(mu, self.log_std.exp().expand_as(mu))

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        d = self.dist(obs)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1)

    @torch.no_grad()
    def expected_action(self, obs: torch.Tensor) -> torch.Tensor:
        """E[clip(a, -1, 1)] for a ~ N(mu, std)."""
        d = self.dist(obs)
        mu, sd = d.mean, d.stddev
        n = Normal(torch.zeros_like(mu), torch.ones_like(mu))
        lo, hi = (-1.0 - mu) / sd, (1.0 - mu) / sd
        p_lo, p_hi = n.cdf(lo), n.cdf(hi)
        f_lo, f_hi = n.log_prob(lo).exp(), n.log_prob(hi).exp()
        return mu * (p_hi - p_lo) + sd * (f_lo - f_hi) - p_lo + (1.0 - p_hi)


@dataclass(frozen=True)
class RoleCarryFeatureConfig:
    history: int = 10
    stride: int = 3
    tau_fast: float = 1.0
    tau_slow: float = 3.0
    rays: int = 0
    ray_max: float = 2.0

    @property
    def obs_dim(self) -> int:
        return OBS_DIM + 6 * self.history + 7 + self.rays

    def to_dict(self) -> dict:
        return asdict(self)


def slot_rays(base: np.ndarray, n: int, ray_max: float, params: Params) -> np.ndarray:
    """Range sensor from reference obstacle slots (matches ``rolecarry.features.slot_rays``)."""
    th = 2 * np.pi * np.arange(n) / n
    u = np.stack((np.cos(th), np.sin(th)), 1)
    slots = base[29 : 29 + N_NEAREST * SLOT_SIZE].reshape(N_NEAREST, SLOT_SIZE)
    slots = slots[slots[:, 0] > 0.5]
    hit = np.full(n, np.inf)
    for present, is_box, cx, cy, hx, hy, c2, s2 in slots:
        del present
        c = np.array((cx, cy)) * POS_SCALE
        h = np.array((hx, hy)) * POS_SCALE
        if is_box > 0.5:
            yaw = 0.5 * np.arctan2(s2, c2)
            cs, sn = np.cos(yaw), np.sin(yaw)
            rot = np.array(((cs, sn), (-sn, cs)))
            o = rot @ (-c)
            ul = u @ rot.T
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h - o) / ul
                t2 = (h - o) / ul
            lo = np.where(
                np.abs(ul) < 1e-9, np.where(np.abs(o) <= h, -np.inf, np.inf), np.minimum(t1, t2)
            )
            hi = np.where(
                np.abs(ul) < 1e-9, np.where(np.abs(o) <= h, np.inf, -np.inf), np.maximum(t1, t2)
            )
            tmin, tmax = lo.max(1), hi.min(1)
            t = np.where(tmax >= np.maximum(tmin, 0.0), np.maximum(tmin, 0.0), np.inf)
        else:
            r = h[0]
            b = u @ (-c)
            cc = c @ c - r * r
            disc = b * b - cc
            t = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            t = np.where(cc <= 0, 0.0, np.where(t >= 0, t, np.inf))
        hit = np.minimum(hit, t)
    hl, hw = params.base_length / 2, params.base_width / 2
    with np.errstate(divide="ignore"):
        edge = np.minimum(hl / np.abs(u[:, 0]), hw / np.abs(u[:, 1]))
    return np.clip((hit - edge) / ray_max, 0.0, 1.0).astype(np.float32)


class RoleCarryFeatureBuilder:
    """Stateful per-robot observation builder matching ``rolecarry.features.FeatureBuilder``."""

    def __init__(
        self,
        params: Params | None = None,
        config: RoleCarryFeatureConfig | None = None,
    ):
        self.params = params or Params()
        self.config = config or RoleCarryFeatureConfig()
        self.space: ObsSpace | None = None
        dt = self.params.decision_dt
        self._a_fast = 1.0 - np.exp(-dt / self.config.tau_fast)
        self._a_slow = 1.0 - np.exp(-dt / self.config.tau_slow)
        self.reset(None)

    def reset(self, scene: Scene | None) -> None:
        self.space = ObsSpace.from_scene(scene) if scene is not None else None
        c = self.config
        self._ring = np.zeros((c.history * c.stride, 6), dtype=np.float32)
        self._t = 0
        self._fast = np.zeros(2)
        self._slow = np.zeros(2)
        self._slow_norm = 0.0
        self._mz = np.zeros(2)

    def own_bar_wrench(self, view: RobotView) -> np.ndarray:
        rot = view.bar_mat.T
        f = rot @ view.wrench[:3] / self.params.detach_force
        m = rot @ view.wrench[3:] / self.params.detach_moment
        return np.concatenate((f, m))

    def observe(self, view: RobotView) -> np.ndarray:
        if self.space is None:
            raise RuntimeError("call reset(scene) before observe()")
        c = self.config
        base = observe_views([view], self.space, self.params)[0]
        w = self.own_bar_wrench(view)
        self._ring = np.roll(self._ring, 1, axis=0)
        self._ring[0] = w
        if self._t == 0:
            self._ring[:] = w
            self._fast[:] = w[:2]
            self._slow[:] = w[:2]
            self._slow_norm = float(np.hypot(*w[:2]))
            self._mz[:] = w[5]
        else:
            self._fast += self._a_fast * (w[:2] - self._fast)
            self._slow += self._a_slow * (w[:2] - self._slow)
            self._slow_norm += self._a_slow * (float(np.hypot(*w[:2])) - self._slow_norm)
            self._mz[0] += self._a_fast * (w[5] - self._mz[0])
            self._mz[1] += self._a_slow * (w[5] - self._mz[1])
        self._t += 1
        hist = self._ring[:: c.stride][: c.history].reshape(-1)
        traces = np.array((*self._fast, *self._slow, self._slow_norm, *self._mz), dtype=np.float32)
        parts = [base, hist, traces]
        if c.rays > 0:
            parts.append(slot_rays(base, c.rays, c.ray_max, self.params))
        return np.concatenate(parts).astype(np.float32)


def mirror_robot_view(view: RobotView, arena_h: float) -> RobotView:
    """Reflect a ``RobotView`` across the arena horizontal midline ``y = arena_h / 2``."""
    pose = np.array([view.pose[0], arena_h - view.pose[1], -view.pose[2]], dtype=float)
    vel = np.array([view.vel[0], -view.vel[1], -view.vel[2]], dtype=float)
    wrench = np.array(
        [
            view.wrench[0],
            -view.wrench[1],
            view.wrench[2],
            -view.wrench[3],
            view.wrench[4],
            -view.wrench[5],
        ],
        dtype=float,
    )
    bar_pos = np.array([view.bar_pos[0], arena_h - view.bar_pos[1], view.bar_pos[2]], dtype=float)
    # Reflect world y and preserve right-handed bar frame (col1 = up x toward_partner)
    diag = np.diag([1.0, -1.0, 1.0])
    bar_mat = diag @ view.bar_mat @ diag
    bar_lin_vel = np.array(
        [view.bar_lin_vel[0], -view.bar_lin_vel[1], view.bar_lin_vel[2]], dtype=float
    )
    bar_ang_vel = np.array(
        [-view.bar_ang_vel[0], view.bar_ang_vel[1], -view.bar_ang_vel[2]], dtype=float
    )
    goal = np.array([view.goal[0], arena_h - view.goal[1]], dtype=float)
    return RobotView(
        pose=pose,
        vel=vel,
        wrench=wrench,
        bar_pos=bar_pos,
        bar_mat=bar_mat,
        bar_lin_vel=bar_lin_vel,
        bar_ang_vel=bar_ang_vel,
        goal=goal,
    )


def load_rolecarry_actor(
    path: str | Path, device: str = "cpu"
) -> tuple[RoleCarryActor, RoleCarryFeatureConfig, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != ROLECARRY_FORMAT:
        raise ValueError(f"{path}: expected format {ROLECARRY_FORMAT!r}, got {ck.get('format')!r}")
    a = ck["actor"]
    actor = RoleCarryActor(a["obs_dim"], a["act_dim"], a["hidden"], aux_dim=a["aux_dim"])
    actor.load_state_dict(a["state_dict"])
    actor.eval()
    return actor, RoleCarryFeatureConfig(**ck["features"]), ck


class RoleCarryFocalPolicy:
    """Adapter exposing a ``rolecarry-actor-v1`` checkpoint as ``FocalPolicy`` and pair actor."""

    def __init__(
        self,
        ckpt_path: str | Path,
        env_holder: list[TidyCarryEnv],
        device: str = "cpu",
        deterministic: bool = True,
        raw_mean: bool = False,
        mirrored: bool = False,
    ):
        self.ckpt_path = Path(ckpt_path)
        self.env_holder = env_holder
        self.dev = torch.device(device)
        self.actor, self.feature_config, self.ck = load_rolecarry_actor(
            self.ckpt_path, device=device
        )
        self.actor.to(self.dev).eval()
        self.params = env_holder[0].params if env_holder else Params()
        self.features = RoleCarryFeatureBuilder(self.params, self.feature_config)
        self.deterministic = deterministic
        self.raw_mean = raw_mean
        self.mirrored = mirrored
        self.action_repeat = max(1, int(self.ck.get("action_repeat", 1)))
        self._held: np.ndarray | None = None
        self._age = 0
        self._reset_done = False
        self.last_obs: np.ndarray | None = None
        self.role_trace: list[float] = []

    def reset_for_scene(self, scene: Scene) -> None:
        sc = mirror_scene(scene) if self.mirrored else scene
        self.features.reset(sc)
        self._held = None
        self._age = 0
        self._reset_done = True
        self.last_obs = None
        self.role_trace = []

    def reset_for_seed(self, seed: int) -> None:
        del seed
        self._reset_done = False
        self._held = None
        self._age = 0
        self.last_obs = None
        self.role_trace = []

    @torch.no_grad()
    def act_view(self, view: RobotView, arena_h: float | None = None) -> np.ndarray:
        if self.mirrored:
            if arena_h is None:
                raise ValueError("arena_h is required when mirrored=True")
            view = mirror_robot_view(view, arena_h)
        obs = self.features.observe(view)
        if self._held is not None and self._age < self.action_repeat:
            self._age += 1
            return self._held
        self.last_obs = obs
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.dev).unsqueeze(0)
        if self.actor.aux_dim > 0:
            r = self.actor.role(x)
            if r is not None:
                self.role_trace.append(float(r[0, 0].cpu().item()))
        if self.deterministic and not self.raw_mean:
            a = self.actor.expected_action(x)
        else:
            a, _ = self.actor.act(x, self.deterministic)
        act = a[0].cpu().numpy().astype(float).clip(-1.0, 1.0)
        if self.mirrored:
            act = mirror_action(act).astype(float)
        self._held = act
        self._age = 1
        return act

    def act_env(self, env: TidyCarryEnv, seat: int) -> np.ndarray:
        if not self._reset_done or env.decisions == 0:
            self.reset_for_scene(env.scene)
        view = robot_view(env.raw_state(), seat)
        return self.act_view(view, arena_h=float(env.scene.arena[1]))

    def act(self, state: CarryState) -> np.ndarray:
        env = self.env_holder[0]
        if not self._reset_done or state.step == 0:
            self.reset_for_scene(env.scene)
        view = robot_view(env.raw_state(), 0)
        return self.act_view(view, arena_h=float(env.scene.arena[1]))
