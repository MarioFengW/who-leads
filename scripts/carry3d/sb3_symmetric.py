"""Mirror-equivariant PPO policy for sb3_pair --symmetric (Open Floor).

M is the Open Floor left/right (arena y) mirror that `@mirror` uses in sb3_stranger_eval.py:
- observation M_o: `cocarry.doorway.mirror_doorway_observation` on each of the Mover's own
  frames (index permutation + sign flip per 120-number frame; it is an involution);
- action M_a: twist (vx, vy, w) -> (vx, -vy, -w) (sign flips only, no swapped components).
In the world the mirror also swaps the Bar ends, but each Mover's policy sees only its own
frames and both ends share one network, so the per-Mover constraint is all that is needed.

The policy symmetrizes the raw networks f (actor mean) and g (critic):
    mean(o) = 0.5 * (f(o) + M_a f(M_o o)),   V(o) = 0.5 * (g(o) + g(M_o o)),
so mean(M_o o) = M_a mean(o) and V(M_o o) = V(o) exactly for any weights. The action log-std is
tied across components that M_a swaps (none here: sign flips leave a std unchanged).

The policy acts on NORMALIZED observations, so the normalizer must commute with M_o:
norm(M_o o) = M_o norm(o) iff mean[i] = sign[i] * mean[idx[i]] and var[i] = var[idx[i]].
`mirror_normalizer` makes VecNormalize's running statistics update on each batch together with
its mirror image (the statistics of the mirror-augmented stream), then projects them onto that
symmetric set to remove float round-off. Saved files hold a plain RunningMeanStd, so any loader
reads them; the statistics in them are already mirror-consistent.
"""
import copyreg

import numpy as np
import torch as th
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy, BaseModel
from stable_baselines3.common.running_mean_std import RunningMeanStd

from cocarry.doorway import _MIRROR_INDEX, _MIRROR_SIGN
from cocarry.env import FRAME_SIZE

ACTION_INDEX = np.array((0, 1, 2))  # M_a swaps no components
ACTION_SIGN = np.array((1.0, -1.0, -1.0), np.float32)  # same as sb3_stranger_eval @mirror


def obs_mirror(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """(index, sign) of M_o on a Mover's own observation of `dim` = frames x FRAME_SIZE numbers:
    mirrored[i] = sign[i] * obs[index[i]], frame by frame (as `@mirror` reshapes to frames)."""
    if dim % FRAME_SIZE:
        raise ValueError(f"symmetric: observation width {dim} is not whole {FRAME_SIZE}-number frames")
    frames = dim // FRAME_SIZE
    index = np.concatenate([f * FRAME_SIZE + _MIRROR_INDEX for f in range(frames)])
    sign = np.tile(_MIRROR_SIGN, frames).astype(np.float32)
    return index, sign


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    index, sign = obs_mirror(obs.shape[-1])
    return np.asarray(obs, np.float32)[..., index] * sign


# --- normalizer ---------------------------------------------------------------------------------

class MirrorRunningMeanStd(RunningMeanStd):
    """RunningMeanStd fed each batch together with its mirror image; stats kept mirror-consistent.
    Pickles as a plain RunningMeanStd (no import of this module needed to load)."""

    def __init__(self, base: RunningMeanStd, index=None, sign=None):
        super().__init__(shape=base.mean.shape)
        self.mean, self.var, self.count = base.mean.copy(), base.var.copy(), float(base.count)
        # (index, sign) default: obs_mirror (whole frames); sb3_mirror_aug passes its own (time-left column too)
        self.index, self.sign = obs_mirror(self.mean.shape[0]) if index is None else (np.asarray(index),
                                                                                      np.asarray(sign, np.float32))
        self.project()

    def project(self) -> None:
        """Replace the stats by those of the 50/50 mixture of x and M x (exact for any stats;
        the between-means term is ~0 when the stats are already mirror-consistent)."""
        mirrored_mean = self.sign * self.mean[self.index]
        self.var = 0.5 * (self.var + self.var[self.index]) + 0.25 * (self.mean - mirrored_mean) ** 2
        self.mean = 0.5 * (self.mean + mirrored_mean)

    def update(self, arr: np.ndarray) -> None:
        arr = np.asarray(arr)
        super().update(np.concatenate([arr, arr[:, self.index] * self.sign]))
        self.project()

    def __reduce_ex__(self, protocol):
        state = {k: v for k, v in self.__dict__.items() if k not in ("index", "sign")}
        return copyreg._reconstructor, (RunningMeanStd, object, None), state


def mirror_normalizer(venv) -> None:
    """Make a VecNormalize's observation statistics mirror-consistent from now on (in place)."""
    if not isinstance(venv.obs_rms, MirrorRunningMeanStd):
        venv.obs_rms = MirrorRunningMeanStd(venv.obs_rms)


# --- policy -------------------------------------------------------------------------------------

class SymmetricActorCriticPolicy(ActorCriticPolicy):
    """MlpPolicy whose action mean is mirror-equivariant and whose value is mirror-invariant."""

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
        if not isinstance(self.action_dist, DiagGaussianDistribution):
            raise ValueError("symmetric policy needs a diagonal Gaussian action (no gSDE)")
        if action_space.shape != (3,):
            raise ValueError(f"symmetric policy expects the 3-number twist action, got {action_space.shape}")
        oi, os_ = obs_mirror(int(np.prod(observation_space.shape)))
        self.register_buffer("obs_index", th.as_tensor(oi, dtype=th.long), persistent=False)
        self.register_buffer("obs_sign", th.as_tensor(os_), persistent=False)
        self.register_buffer("act_index", th.as_tensor(ACTION_INDEX, dtype=th.long), persistent=False)
        self.register_buffer("act_sign", th.as_tensor(ACTION_SIGN), persistent=False)

    def _both(self, obs):
        obs = obs.float()
        return th.cat([obs, obs[:, self.obs_index] * self.obs_sign])

    def _mean(self, obs):
        n = obs.shape[0]
        x = BaseModel.extract_features(self, self._both(obs), self.pi_features_extractor)
        m = self.action_net(self.mlp_extractor.forward_actor(x))
        return 0.5 * (m[:n] + m[n:][:, self.act_index] * self.act_sign)

    def _value(self, obs):
        n = obs.shape[0]
        x = BaseModel.extract_features(self, self._both(obs), self.vf_features_extractor)
        v = self.value_net(self.mlp_extractor.forward_critic(x))
        return 0.5 * (v[:n] + v[n:])

    def tied_log_std(self):
        return 0.5 * (self.log_std + self.log_std[self.act_index])

    def _dist(self, obs):
        return self.action_dist.proba_distribution(self._mean(obs), self.tied_log_std())

    def forward(self, obs, deterministic=False):
        dist = self._dist(obs)
        actions = dist.get_actions(deterministic=deterministic)
        log_prob = dist.log_prob(actions)
        return actions.reshape((-1, *self.action_space.shape)), self._value(obs), log_prob

    def evaluate_actions(self, obs, actions):
        dist = self._dist(obs)
        return self._value(obs), dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        return self._dist(obs)

    def predict_values(self, obs):
        return self._value(obs)
