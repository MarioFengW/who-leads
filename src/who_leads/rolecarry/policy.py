"""Networks, checkpoints and the exchange agent (spec v3 section 6: "torch actor + how to build its
observation").

    agent = RoleCarryAgent.load("runs/rolecarry/R1_s1/ckpt_0300.pt")
    agent.reset(env.scene)                      # every episode
    a = agent.act(robot_view(env.raw_state(), seat))   # (vx, vy, turn) for that seat, own bar frame

`robot_view` (who_leads.envs.tidycarry.obs) is the only input: the agent cannot see the partner. A
checkpoint is a plain dict (torch.save) with the actor's weights and everything needed to rebuild
its observation, so it loads without this repo's trainer.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from who_leads.envs.tidycarry.obs import RobotView
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene
from who_leads.rolecarry.features import FeatureBuilder, FeatureConfig

ACT_DIM = 3
FORMAT = "rolecarry-actor-v1"


def mlp(inp: int, out: int, hidden: int = 256, out_gain: float = 1.0) -> nn.Sequential:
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


class Actor(nn.Module):
    """Gaussian MLP policy, state-independent log-std; optional partner-role head (a, e) on the
    shared torso (2D v7 'plan A')."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int = ACT_DIM,
        hidden: int = 256,
        log_std_init: float = -0.5,
        aux_dim: int = 0,
    ):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden, self.aux_dim = obs_dim, act_dim, hidden, aux_dim
        self.mu = mlp(obs_dim, act_dim, hidden, out_gain=0.01)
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
        """E[clip(a, -1, 1)] for a ~ N(mu, std): the mean of the command the env executes in
        training. With a wide std it is smaller than clip(mu) wherever mu is near a bound."""
        d = self.dist(obs)
        mu, sd = d.mean, d.stddev
        n = Normal(torch.zeros_like(mu), torch.ones_like(mu))
        lo, hi = (-1.0 - mu) / sd, (1.0 - mu) / sd
        p_lo, p_hi = n.cdf(lo), n.cdf(hi)
        f_lo, f_hi = n.log_prob(lo).exp(), n.log_prob(hi).exp()
        return mu * (p_hi - p_lo) + sd * (f_lo - f_hi) - p_lo + (1.0 - p_hi)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 256):
        super().__init__()
        self.v = mlp(in_dim, 1, hidden, out_gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.v(x).squeeze(-1)


def save_checkpoint(path: str | Path, actor: Actor, feature_config: FeatureConfig, **extra) -> None:
    """Atomic save of a checkpoint dict (extra: critic state, optimiser, args, iteration...)."""
    path = Path(path)
    ck = {
        "format": FORMAT,
        "actor": {
            "state_dict": actor.state_dict(),
            "obs_dim": actor.obs_dim,
            "act_dim": actor.act_dim,
            "hidden": actor.hidden,
            "aux_dim": actor.aux_dim,
        },
        "features": feature_config.to_dict(),
        **extra,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    tmp.replace(path)


def load_actor(path: str | Path, device: str = "cpu") -> tuple[Actor, FeatureConfig, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck.get("format") != FORMAT:
        raise ValueError(f"{path}: not a {FORMAT} checkpoint")
    a = ck["actor"]
    actor = Actor(a["obs_dim"], a["act_dim"], a["hidden"], aux_dim=a["aux_dim"])
    actor.load_state_dict(a["state_dict"])
    actor.eval()
    return actor, FeatureConfig(**ck["features"]), ck


class RoleCarryAgent:
    """A trained actor in one seat: builds its own observation from `robot_view` and keeps its
    memory.

    Deterministic mode acts the expected executed action E[clip(a, -1, 1)]
    (`Actor.expected_action`), the average of what the policy did in training; `raw_mean=True` acts
    clip(mu) instead (the behaviour before Dec 19, which over-pulls where mu is near a bound)."""

    def __init__(
        self,
        actor: Actor,
        feature_config: FeatureConfig,
        params: Params | None = None,
        deterministic: bool = True,
        action_repeat: int = 1,
        raw_mean: bool = False,
    ):
        self.actor = actor.eval()
        self.features = FeatureBuilder(params, feature_config)
        self.deterministic = deterministic
        self.raw_mean = raw_mean
        self.last_obs: np.ndarray | None = None
        #  hold each action for k decisions, as in training (the observation is still built every
        # decision, so the force history is the same)
        self.action_repeat = max(1, int(action_repeat))
        self._held: np.ndarray | None = None
        self._age = 0

    @classmethod
    def load(
        cls,
        path: str | Path,
        params: Params | None = None,
        deterministic: bool = True,
        raw_mean: bool = False,
    ):
        actor, fc, ck = load_actor(path)
        return cls(actor, fc, params, deterministic, int(ck.get("action_repeat", 1)), raw_mean)

    def reset(self, scene: Scene) -> None:
        self.features.reset(scene)
        self._held, self._age = None, 0

    @torch.no_grad()
    def act(self, view: RobotView) -> np.ndarray:
        obs = self.features.observe(view)
        if self._held is not None and self._age < self.action_repeat:
            self._age += 1
            return self._held
        self.last_obs = obs
        x = torch.as_tensor(obs).unsqueeze(0)
        if self.deterministic and not self.raw_mean:
            a = self.actor.expected_action(x)
        else:
            a, _ = self.actor.act(x, self.deterministic)
        self._held, self._age = a[0].numpy().astype(float).clip(-1.0, 1.0), 1
        return self._held

    @torch.no_grad()
    def role(self) -> np.ndarray | None:
        """The role head's estimate of the partner's (authority, effort) at the last act(); None
        without a head. For display (the demo's role panel), never fed back."""
        if self.last_obs is None or self.actor.aux_dim == 0:
            return None
        return self.actor.role(torch.as_tensor(self.last_obs).unsqueeze(0))[0].numpy()
