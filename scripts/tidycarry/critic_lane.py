"""--critic-lane of train_ppo.py (team proposal B2): a critic that knows the lane.

With the flag, every learner input row the lanes hand to PPO is the actor's input (observation,
time left, Reader windows: policy_obs_dim numbers, unchanged) followed by PRIV_DIM privileged
numbers that only the value network reads (who_leads.envs.tidycarry.critic):
- lane kind, one-hot over LANE_KINDS: self, self-mirror (a self-play trip with one seat through
  the mirror; both seats of that trip get it), pool, pool-mirror (the pool partner plays through
  the mirror), scripted;
- scripted style, one-hot over partners.STYLES (all zero in self and pool lanes);
- the scripted partner's drawn compliance (0 in self and pool lanes);
- the obstacle sight range of the learner's own seat, then of the other seat, as metres / 4,
  capped at 8 m; "none" (no limit) counts as 8 m (2.0). The trip's ranges: --sight-ranges and
  --sight-pairs draws, else --obstacle-range for both.
Without the flag nothing is added: rows, draws and records are what they were.

The numbers go through the run's normalizer like the rest of the row; the actor never reads them
(its feature extractor takes the first policy_obs_dim numbers), so the actor's input, weights and
saved shape are those of a run without the flag.

Files: every model a run writes under the usual names (checkpoints/model_<N>_steps.zip with
vecnormalize_<N>_steps.pkl, model.zip with vecnormalize.pkl) is the plain policy over the actor's
input (`Export`): the same actor weights (and guess head), a normalizer of the actor's inputs only,
the critic's first layer without the privileged columns (the value at the normalized mean of the
privileged numbers, 0; nobody acts on the value). Those files load as pool partners, in val_eval,
cross_eval and as --init-from sources exactly like any other run's. The full training model (the
critic with its privileged columns) is kept beside them in critic_lane/ under the same names, for
the record; --init-from refuses those (their normalizer is wider than their cmd.txt says).

Warm start with --critic-lane: the source's actor and critic weights as usual (warm.py), the
critic's privileged columns start at zero, their normalizer entries at mean 0 / var 1 with the
source's count.
"""

from __future__ import annotations

import math
import pickle
from pathlib import Path

import numpy as np
from reader import policy_obs_dim

from who_leads.envs.tidycarry.partners import STYLES

LANE_KINDS = ("self", "self-mirror", "pool", "pool-mirror", "scripted")
RANGE_CAP = 8.0  # m: a longer range (or none) is encoded as this
RANGE_SCALE = 4.0  # m per unit
PRIV_DIM = len(LANE_KINDS) + len(STYLES) + 1 + 2


def on(a) -> bool:
    return bool(getattr(a, "critic_lane", False))


def learner_obs_dim(a) -> int:
    """Width of a learner input row as PPO sees it: the actor's input, plus PRIV_DIM with
    --critic-lane, plus teacher.extra_dim with --teacher-input / --teacher (C2)."""
    from teacher import extra_dim

    return policy_obs_dim(a.reader, a.reader_long) + (PRIV_DIM if on(a) else 0) + extra_dim(a)


def ev_by_lane_kind(a, values: np.ndarray, returns: np.ndarray) -> dict:
    """Health check of B2 (every run, with the flag or not): explained variance of the value per
    lane kind of train_ppo.lane_kind (self, pool, scripted), over one rollout's (T, seats) values
    and returns; seats in the vec env's order (each lane's learner seats in turn). 1 - var(returns
    - values) / var(returns); None for a kind with no seats or no variance."""
    from lanes import lane_kind

    kinds = np.array([k for lane in range(a.lanes)
                      for k in [lane_kind(a, lane)] * (1 if lane_kind(a, lane) != "self" else 2)])
    out = {}
    for k in ("self", "pool", "scripted"):
        cols = kinds == k
        if not cols.any():
            continue
        y, v = returns[:, cols].ravel(), values[:, cols].ravel()
        var = float(np.var(y))
        out[k] = None if var == 0 else 1.0 - float(np.var(y - v)) / var
    return out


def _range(r) -> float:
    r = math.inf if r is None else float(r)
    return min(r, RANGE_CAP) / RANGE_SCALE


def lane_kind_of_trip(ln) -> str:
    """The trip's lane kind (LANE_KINDS) of a lanes.Lane after its draws (Lane._pick)."""
    if not ln.partners:
        return "self" if ln.flip is None else "self-mirror"
    if ln.scripted:
        return "scripted"
    return "pool-mirror" if ln.mirrored else "pool"


def privileged(ln) -> np.ndarray:
    """(learner seats, PRIV_DIM) float32: the privileged numbers of each learner row of a
    lanes.Lane's current trip (rows in the order of Lane._mine: the one learner seat of a partner
    lane, else seats 0 and 1)."""
    out = np.zeros(PRIV_DIM, np.float32)
    out[LANE_KINDS.index(lane_kind_of_trip(ln))] = 1.0
    k = len(LANE_KINDS)
    if ln.scripted:
        partner = ln.partner[1]
        out[k + STYLES.index(partner.style)] = 1.0
        out[k + len(STYLES)] = partner.compliance
    r = ln.env.params.obstacle_range
    ranges = tuple(r) if isinstance(r, (tuple, list)) else (r, r)
    seats = (ln.seat,) if ln.partners else (0, 1)
    rows = np.tile(out, (len(seats), 1))
    for i, s in enumerate(seats):
        rows[i, -2], rows[i, -1] = _range(ranges[s]), _range(ranges[1 - s])
    return rows


def policy_class(base):
    """The --critic-lane class of a plain policy class (ActorCriticPolicy, GuessPolicy,
    GuessFeedPolicy) or of SB3's "MlpPolicy"."""
    from stable_baselines3.common.policies import ActorCriticPolicy

    from who_leads.envs.tidycarry.critic import BASE_OF

    base = ActorCriticPolicy if base == "MlpPolicy" else base
    for cls, b in BASE_OF.items():
        if b is base:
            return cls
    raise SystemExit(f"--critic-lane: no lane-aware critic for policy {base!r}")


def widen_normalizer(rms, extra: int):
    """A RunningMeanStd with `extra` more inputs at the end (mean 0, var 1, same count)."""
    from stable_baselines3.common.running_mean_std import RunningMeanStd

    out = RunningMeanStd(shape=(len(rms.mean) + extra,))
    out.mean[:len(rms.mean)], out.var[:len(rms.var)] = rms.mean, rms.var
    out.count = rms.count
    return out


class Export:
    """Writes the plain (actor-input) model and normalizer of a --critic-lane training model.

    `plain`: a PPO of the base policy class over the actor's input, built once (under a forked
    torch generator, so building it draws nothing from the training's stream)."""

    def __init__(self, model, venv, args):
        import gymnasium as gym
        import torch
        from stable_baselines3 import PPO

        from who_leads.envs.tidycarry.critic import BASE_OF

        self.model, self.venv = model, venv
        self.dim = policy_obs_dim(args.reader, args.reader_long)
        base = BASE_OF[type(model.policy)]
        kwargs = {k: v for k, v in model.policy_kwargs.items()
                  if k not in ("actor_dim", "critic_dim", "advisor")}
        space = gym.spaces.Box(-np.inf, np.inf, (self.dim,), np.float32)

        class Spaces(gym.Env):
            observation_space, action_space = space, model.action_space

        with torch.random.fork_rng(devices=[]):
            self.plain = PPO(base, Spaces(), n_steps=2, batch_size=2, gamma=model.gamma,
                             policy_kwargs=kwargs, device="cpu", verbose=0)

    def actor_state(self) -> dict:
        """The training policy's weights in the plain policy's shapes: everything as it is, a
        first layer wider than the actor's input without its extra columns (the critic's
        privileged ones), and no head the plain class lacks (the C2 student's advisor_net)."""
        sd = self.model.policy.state_dict()
        out = {}
        for key, ref in self.plain.policy.state_dict().items():
            v = sd[key]
            if v.shape != ref.shape and v.dim() == 2 and v.shape[0] == ref.shape[0]:
                v = v[:, :ref.shape[1]]
            out[key] = v
        return out

    def sync(self):
        """The plain model (current weights) and the plain normalizer."""
        self.plain.policy.load_state_dict(self.actor_state())
        self.plain.num_timesteps = self.model.num_timesteps
        return self.plain, self.plain_normalizer()

    def plain_normalizer(self):
        """A copy of the training VecNormalize for the actor's inputs only (no venv)."""
        import gymnasium as gym
        from stable_baselines3.common.running_mean_std import RunningMeanStd
        from stable_baselines3.common.vec_env import VecNormalize

        v = self.venv
        norm = VecNormalize.__new__(VecNormalize)
        norm.__setstate__(v.__getstate__())
        rms = RunningMeanStd(shape=(self.dim,))
        rms.mean, rms.var = v.obs_rms.mean[:self.dim].copy(), v.obs_rms.var[:self.dim].copy()
        rms.count = v.obs_rms.count
        norm.obs_rms = rms
        norm.observation_space = gym.spaces.Box(-np.inf, np.inf, (self.dim,), np.float32)
        if isinstance(getattr(norm, "old_obs", None), np.ndarray):
            norm.old_obs = norm.old_obs[..., :self.dim].copy()
        norm.class_attributes, norm.returns = {}, None
        return norm

    def save(self, model_path: Path, norm_path: Path) -> None:
        """The plain pair at the usual names, the full training pair in critic_lane/ beside the
        run folder's model files (same names)."""
        model_path, norm_path = Path(model_path), Path(norm_path)
        run = model_path.parent.parent if model_path.parent.name == "checkpoints" \
            else model_path.parent
        full = run / "critic_lane"
        full.mkdir(exist_ok=True)
        self.model.save(full / model_path.name)
        self.venv.save(str(full / norm_path.name))
        plain, norm = self.sync()
        plain.save(model_path)
        with open(norm_path, "wb") as f:
            pickle.dump(norm, f)
