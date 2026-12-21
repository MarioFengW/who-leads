"""train_ppo --fast-collect: Stable-Baselines3's rollout collection (`OnPolicyAlgorithm.
collect_rollouts`, SB3 2.9) with its Python overhead taken out, the same numbers.

Every floating-point result is made by the same torch or numpy operation, on the same tensors
(same batch shape, dtype and order) as in SB3, so nothing rounds differently, and the torch global
random stream is drawn by the same call (`torch.empty(shape).normal_()`, what `Normal.rsample`
does). What is left out is only plumbing:

- the env step and the second half of the forward pass overlap: the actions go to the lanes as
  soon as they are sampled, and the critic and the log-probabilities are computed while the lanes
  step (they need nothing from the step and draw no random number);
- the policy forward without `nn.Module` calls and without `torch.distributions.Normal`: the
  layers as `F.linear` / `torch.tanh` / `F.relu`, the sample and the log-probability written out
  as `Normal.rsample` and `Normal.log_prob` compute them; what depends on the standard deviation
  alone (`ones_like(mean) * log_std.exp()`, its square and log) once per rollout, by the same
  operations on a tensor of the same shape (log_std only moves in the update); torch's argument
  validation reduced to the two cases it can refuse here (a deviation <= 0, checked once per
  rollout; a NaN action, checked per step), both raised through `Normal` itself;
- `extract_features` (for a flat Box observation it is `obs.float()` and an identity flatten);
- VecNormalize's `deepcopy` of every observation batch before normalising it (the normalisation
  makes a new array anyway); loops over all seats where only ended trips matter;
- `RolloutBuffer.add`'s intermediate copies (`np.array(x)`, `tensor.clone()`);
- the GAE loop at the end of a rollout: its non-recursive part (the TD errors and the discount
  factors per row) is computed for all rows at once with the same elementwise float32 operations;
  only `last = delta + c * last` stays a loop over steps.

The callback sees what SB3 shows it: `update_locals(locals())` with SB3's names, `on_step()`
after each env step with `num_timesteps` already advanced, `on_rollout_start/_end` at the same
places. `_update_info_buffer`, the timeout bootstrap of truncated trips (one row at a time through
`predict_values`, as SB3 does) and VecNormalize's statistics run in SB3's order.

`install(model)` makes the model use it, only for the exact layout written out here (PPO or a
subclass that keeps SB3's `collect_rollouts`; ActorCriticPolicy / GuessPolicy / GuessFeedPolicy
with a flatten extractor shared by actor and critic, MLPs of Linear + Tanh/ReLU, a diagonal
Gaussian without squashing or gSDE; a flat float32 Box observation; a VecNormalize vec env with
one RunningMeanStd; CPU). Anything else keeps SB3's own loop, with a printed note; the check is
repeated at every rollout. tests/test_tidycarry_fast_collect.py compares both loops bit for bit.
"""

from __future__ import annotations

import contextlib
import math

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.torch_layers import FlattenExtractor, MlpExtractor
from stable_baselines3.common.vec_env import VecNormalize
from torch import nn

from who_leads.envs.tidycarry.guess import GuessFeed, GuessFeedPolicy, GuessPolicy

LOG_SQRT_2PI = math.log(math.sqrt(2 * math.pi))  # the constant of Normal.log_prob
ACTIVATIONS = {nn.Tanh: th.tanh, nn.ReLU: F.relu}  # nn.Tanh.forward / nn.ReLU.forward
_noted: set = set()  # fallback reasons already printed


def _layers(seq) -> list | None:
    """An MlpExtractor network (nn.Sequential of Linear, activation, Linear, activation, ...) as
    [(weight, bias, activation function), ...], or None if it is anything else."""
    if type(seq) is not nn.Sequential or len(seq) % 2:
        return None
    mods = list(seq)
    out = []
    for lin, act in zip(mods[::2], mods[1::2], strict=True):
        if type(lin) is not nn.Linear or type(act) not in ACTIVATIONS:
            return None
        out.append((lin.weight, lin.bias, ACTIVATIONS[type(act)]))
    return out


def why_not(model, env=None) -> str | None:
    """None when the fast loop reproduces SB3's for this model and vec env, else the reason."""
    env = model.env if env is None else env
    pol = getattr(model, "policy", None)
    if type(model).collect_rollouts not in (OnPolicyAlgorithm.collect_rollouts,
                                            FastCollect.collect_rollouts):
        return "the algorithm has its own collect_rollouts"
    if getattr(model, "use_sde", False):
        return "gSDE"
    if type(pol) not in (ActorCriticPolicy, GuessPolicy, GuessFeedPolicy):
        return f"policy class {type(pol).__name__}"
    if model.device.type != "cpu":
        return f"device {model.device}"
    if not pol.share_features_extractor or type(pol.features_extractor) is not FlattenExtractor:
        return "features extractor"
    if type(pol.mlp_extractor) is not MlpExtractor:
        return "mlp extractor"
    if any(_layers(net) is None for net in (pol.mlp_extractor.policy_net,
                                             pol.mlp_extractor.value_net)):
        return "MLP layers"
    if type(pol.action_net) is not nn.Linear or type(pol.value_net) is not nn.Linear:
        return "action or value head"
    if type(pol.action_dist) is not DiagGaussianDistribution or pol.squash_output:
        return "action distribution"
    if type(pol) is GuessFeedPolicy and (type(pol.guess_net) is not nn.Linear
                                         or type(pol.guess_feed_net) is not GuessFeed):
        return "guess feed layers"
    obs_space, act_space = pol.observation_space, pol.action_space
    if not (type(obs_space) is spaces.Box and len(obs_space.shape) == 1
            and obs_space.dtype == np.float32):
        return "observation space"
    if not (type(act_space) is spaces.Box and len(act_space.shape) == 1):
        return "action space"
    if type(env) is not VecNormalize or type(env.obs_rms) is not RunningMeanStd:
        return "vec env is not a plain VecNormalize"
    if type(model.rollout_buffer) is not RolloutBuffer:
        return "rollout buffer"
    return None


class FastCollect(OnPolicyAlgorithm):
    """Mixin: `install` puts it in front of the model's class."""

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps: int) -> bool:
        reason = why_not(self, env)
        if reason is not None:
            note(reason)
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        return collect(self, env, callback, rollout_buffer, n_rollout_steps)


def note(reason: str) -> None:
    if reason not in _noted:
        _noted.add(reason)
        print(f"--fast-collect: {reason}; using Stable-Baselines3's collect_rollouts", flush=True)


_classes: dict = {}


def install(model) -> bool:
    """Make `model` collect with `collect` (its class gets FastCollect in front: saved models and
    every other method stay the same). False, with a printed note, when it does not fit."""
    reason = why_not(model)
    if reason is not None:
        note(reason)
        return False
    base = type(model)
    if not issubclass(base, FastCollect):
        if base not in _classes:
            _classes[base] = type(base.__name__, (FastCollect, base), {})
        model.__class__ = _classes[base]
    return True


class _Forward:
    """`ActorCriticPolicy.forward(obs)` (and GuessFeedPolicy's action mean) with the policy's own
    weights, built at the start of each rollout. The standard deviation does not change during a
    rollout (log_std only moves in the update), so what Normal computes from it alone (the
    broadcast deviation, its square and log) is computed here once, by the same operations on a
    tensor of the same shape, and reused every step."""

    def __init__(self, pol, n_envs: int):
        self.pol = pol
        self.actor = _layers(pol.mlp_extractor.policy_net)
        self.critic = _layers(pol.mlp_extractor.value_net)
        self.value, self.action = pol.value_net, pol.action_net
        self.feed = type(pol) is GuessFeedPolicy
        self.shape = (-1, *pol.action_space.shape)
        with th.no_grad():
            # DiagGaussianDistribution.proba_distribution: ones_like(mean) * log_std.exp()
            mean_like = th.empty((n_envs, pol.action_space.shape[0]), dtype=pol.log_std.dtype)
            std = th.ones_like(mean_like) * pol.log_std.exp()
            self.scale = std
            self.two_var = 2 * std**2  # Normal.log_prob: var = scale ** 2, then 2 * var
            self.log_scale = std.log()
        # torch's argument validation (on unless switched off): Normal refuses a NaN mean or a
        # deviation <= 0, log_prob a NaN action; the deviation is checked here, once
        self.validate = th.distributions.Distribution._validate_args
        if self.validate and not bool((std > 0).all()):
            th.distributions.Normal(th.zeros_like(std), std)  # raises SB3's error

    def __call__(self, obs: th.Tensor):
        actions, rest = self.act(obs)
        return (actions, *rest())

    def act(self, obs: th.Tensor):
        """The half of the forward pass the env step waits for: the sampled actions, shaped for
        the env, and `rest`, a function that returns (values, log_prob). `rest` draws no random
        number and changes nothing, so it gives the same tensors whether it runs before the env
        step (as in SB3) or while the lanes are stepping."""
        features = obs.float()  # preprocess_obs of a Box; Flatten of (N, D) is the same tensor
        latent_pi = features
        for w, b, act in self.actor:
            latent_pi = act(F.linear(latent_pi, w, b))
        if self.feed:  # GuessFeedPolicy._get_action_dist_from_latent
            pol = self.pol
            g = F.linear(latent_pi, pol.guess_net.weight, pol.guess_net.bias).detach()
            feed = g @ pol.guess_feed_net.weight.T
            mean = F.linear(latent_pi, self.action.weight, self.action.bias) + feed
        else:
            mean = F.linear(latent_pi, self.action.weight, self.action.bias)
        scale = self.scale
        # Normal.rsample
        eps = th.empty(mean.shape, dtype=mean.dtype, device=mean.device).normal_()
        actions = mean + eps * scale
        if self.validate and np.isnan(actions.numpy()).any():  # a NaN mean: a NaN action
            th.distributions.Normal(mean, scale).log_prob(actions)  # raises SB3's error

        def rest():
            latent_vf = features
            for w, b, act in self.critic:
                latent_vf = act(F.linear(latent_vf, w, b))
            values = F.linear(latent_vf, self.value.weight, self.value.bias)
            # Normal.log_prob, then sum_independent_dims
            log_prob = (-((actions - mean) ** 2) / self.two_var - self.log_scale
                        - LOG_SQRT_2PI).sum(dim=1)
            return values, log_prob

        return actions.reshape(self.shape), rest


def _step_wait(venv: VecNormalize):
    """VecNormalize.step_wait(), without the deepcopy before normalising and with the
    terminal-observation loop over ended seats only."""
    obs, rewards, dones, infos = venv.venv.step_wait()
    venv.old_obs = obs
    venv.old_reward = rewards
    if venv.training and venv.norm_obs:
        venv.obs_rms.update(obs)
    if venv.norm_obs:
        obs = venv._normalize_obs(obs, venv.obs_rms).astype(np.float32)
    else:
        obs = obs.copy()
    if venv.training:
        venv._update_reward(rewards)
    rewards = venv.normalize_reward(rewards)
    for idx in np.flatnonzero(dones):
        if "terminal_observation" in infos[idx]:
            infos[idx]["terminal_observation"] = venv.normalize_obs(
                infos[idx]["terminal_observation"])
    venv.returns[dones] = 0
    return obs, rewards, dones, infos


def returns_and_advantage(buf: RolloutBuffer, last_values: th.Tensor, dones: np.ndarray) -> None:
    """RolloutBuffer.compute_returns_and_advantage, the same float32 operations per element: the
    TD errors and the factors gamma * lambda * (1 - start) of every step at once, then the
    recursion over steps."""
    last_values = last_values.clone().cpu().numpy().flatten()
    T = buf.buffer_size
    next_non_terminal = np.empty_like(buf.episode_starts)
    next_non_terminal[:-1] = 1.0 - buf.episode_starts[1:]
    next_non_terminal[-1] = 1.0 - dones.astype(np.float32)
    next_values = np.empty_like(buf.values)
    next_values[:-1] = buf.values[1:]
    next_values[-1] = last_values
    delta = buf.rewards + buf.gamma * next_values * next_non_terminal - buf.values
    factor = buf.gamma * buf.gae_lambda * next_non_terminal
    last_gae_lam = 0
    for step in range(T - 1, -1, -1):
        last_gae_lam = delta[step] + factor[step] * last_gae_lam
        buf.advantages[step] = last_gae_lam
    buf.returns = buf.advantages + buf.values


def collect(self, env, callback, rollout_buffer: RolloutBuffer, n_rollout_steps: int) -> bool:
    """OnPolicyAlgorithm.collect_rollouts (SB3 2.9) for the layout `why_not` accepts. The local
    names are SB3's, so `callback.update_locals(locals())` shows the callback the same values."""
    assert self._last_obs is not None, "No previous observation was provided"
    self.policy.set_training_mode(False)

    n_steps = 0
    rollout_buffer.reset()
    callback.on_rollout_start()
    forward = _Forward(self.policy, env.num_envs)
    low, high = self.action_space.low, self.action_space.high
    buf = rollout_buffer

    while n_steps < n_rollout_steps:
        with th.no_grad():
            obs_tensor = th.as_tensor(self._last_obs, device=self.device)
            actions, rest = forward.act(obs_tensor)
        actions = actions.numpy()
        clipped_actions = np.clip(actions, low, high)

        # the lanes start now; the critic and the log-probabilities (nothing the actions depend
        # on, no random draw) are computed while they step: the same numbers, off the lanes' wait
        env.venv.step_async(clipped_actions)  # VecNormalize.step_async only passes them on
        try:
            with th.no_grad():
                values, log_probs = rest()
        except BaseException:  # no decision is left half done: a later reset or step would
            with contextlib.suppress(Exception):  # read its answers as its own
                env.venv.step_wait()
            raise
        new_obs, rewards, dones, infos = _step_wait(env)

        self.num_timesteps += env.num_envs

        callback.update_locals(locals())
        if not callback.on_step():
            return False

        # _update_info_buffer: only non-empty info dicts can hold "episode" or "is_success"
        for idx, info in enumerate(infos):
            if info:
                maybe_ep_info = info.get("episode")
                maybe_is_success = info.get("is_success")
                if maybe_ep_info is not None:
                    self.ep_info_buffer.extend([maybe_ep_info])
                if maybe_is_success is not None and dones[idx]:
                    self.ep_success_buffer.append(maybe_is_success)
        n_steps += 1

        # timeout bootstrap (SB3 GitHub issue #633), one row at a time as in SB3
        for idx in np.flatnonzero(dones):
            if (infos[idx].get("terminal_observation") is not None
                    and infos[idx].get("TimeLimit.truncated", False)):
                terminal_obs = self.policy.obs_to_tensor(infos[idx]["terminal_observation"])[0]
                with th.no_grad():
                    terminal_value = self.policy.predict_values(terminal_obs)[0]
                rewards[idx] += self.gamma * terminal_value

        # RolloutBuffer.add
        pos = buf.pos
        buf.observations[pos] = self._last_obs
        buf.actions[pos] = actions.reshape((buf.n_envs, buf.action_dim))
        buf.rewards[pos] = rewards
        buf.episode_starts[pos] = self._last_episode_starts
        buf.values[pos] = values.numpy().reshape(-1)
        buf.log_probs[pos] = log_probs.numpy()
        buf.pos += 1
        if buf.pos == buf.buffer_size:
            buf.full = True

        self._last_obs = new_obs
        self._last_episode_starts = dones

    with th.no_grad():
        values = self.policy.predict_values(th.as_tensor(new_obs, device=self.device))

    returns_and_advantage(rollout_buffer, last_values=values, dones=dones)

    callback.update_locals(locals())

    callback.on_rollout_end()

    return True
