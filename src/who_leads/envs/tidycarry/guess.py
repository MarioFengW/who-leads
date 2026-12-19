"""Guess head (RUN-PLAN Stage 2, "guess ahead"): the learner also predicts where its partner is
about to push.

Target: the partner's mean executed action (forward, left, turn) over the next `ahead` decisions
(default 25 = 1 s), seen in the learner's own bar frame (through the mirror when its seat plays
mirrored), cut at the end of the trip. The partner is only known through the bar: the target is a
training signal, never an input.

The head is one linear layer on the actor's last hidden layer, so learning to guess shapes the
features the policy acts on. After each normal PPO update, `GuessPPO` runs `epochs` passes of
mean-squared guess loss (times `coef`) over the rollout through the policy's own optimizer (an
auxiliary phase, as in phasic policy gradient). As in phasic policy gradient, the phase also pays
`clone` x KL(policy before the phase || policy now): without it the guess loss drags the actor
layers and the robot forgets how to carry (Dec 19: every --guess-coef run fell to ~0 training
success within 1-2M steps while the same runs without the guess rose to ~40%). Rows whose 1 s
window runs past the end of the rollout without the trip ending have no full target and are
skipped. Logged per update: guess/loss, guess/r2 (1 - loss / variance of the targets: 0 = no
better than always guessing the mean) and guess/kl (how far the phase moved the policy).

A model saved with GuessPolicy loads anywhere this module is importable; acting ignores the head.
"""

from __future__ import annotations

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from torch import nn


def window_targets(acts: np.ndarray, dones: np.ndarray,
                   ahead: int) -> tuple[np.ndarray, np.ndarray]:
    """acts: (T, N, 3) partner actions per step, dones: (T, N) trip ended after that step.
    Returns targets (T, N, 3) = mean of acts[t : t + ahead] stopping after the first done, and a
    (T, N) mask: True when the window is full or the trip ended inside it."""
    if ahead < 1:
        raise ValueError(f"ahead must be >= 1 decision, got {ahead}")
    T, N = dones.shape
    total = np.zeros((T, N, acts.shape[2]), np.float64)
    count = np.zeros((T, N), int)
    alive = np.ones((T, N), bool)
    for k in range(min(ahead, T)):  # every window's step t + k at once, in the order of time
        live = alive[:T - k]  # the windows that still reach step t + k of the rollout
        np.add(total[:T - k], acts[k:], out=total[:T - k], where=live[..., None])
        count[:T - k] += live
        live &= ~dones[k:]
    mask = ~alive | (count == ahead)
    return (total / np.maximum(count, 1)[..., None]).astype(np.float32), mask


class GuessPolicy(ActorCriticPolicy):
    """MlpPolicy plus `guess_net`: actor latent -> the partner's next-second action."""

    def _build_mlp_extractor(self) -> None:
        super()._build_mlp_extractor()
        self.guess_net = nn.Linear(self.mlp_extractor.latent_dim_pi, 3)

    def guess(self, obs: th.Tensor) -> th.Tensor:
        features = self.extract_features(obs, self.pi_features_extractor)
        return self.guess_net(self.mlp_extractor.forward_actor(features))


class GuessPPO(PPO):
    """PPO with an auxiliary guess phase after each update. `guess_log` returns the vec env's log of
    (partner actions (N, 3), dones (N,)) for the rollout just collected, oldest first."""

    def __init__(self, *args, guess_coef: float = 1.0, guess_ahead: int = 25,
                 guess_epochs: int | None = None, guess_log=None, guess_clone: float = 1.0,
                 **kwargs):
        self.guess_coef, self.guess_ahead, self.guess_clone = guess_coef, guess_ahead, guess_clone
        self.guess_epochs, self.guess_log = guess_epochs, guess_log
        super().__init__(*args, **kwargs)

    def _kl(self, obs: th.Tensor, old_mean: th.Tensor, old_std: th.Tensor) -> th.Tensor:
        """Mean KL(policy before the phase || policy now) over `obs` (diagonal Gaussians)."""
        new = self.policy.get_distribution(obs).distribution
        old = th.distributions.Normal(old_mean, old_std)
        return th.distributions.kl_divergence(old, new).sum(dim=1).mean()

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), "guess_log"]  # a live view of the vec env

    def train(self) -> None:
        super().train()
        if self.guess_log is not None and self.guess_coef > 0:
            self.train_guess()

    def train_guess(self) -> dict:
        log = list(self.guess_log())
        buf = self.rollout_buffer
        if len(log) != buf.buffer_size:
            raise RuntimeError(f"guess log has {len(log)} steps, rollout {buf.buffer_size}")
        acts = np.stack([x[0] for x in log]).astype(np.float32)
        dones = np.stack([x[1] for x in log]).astype(bool)
        tgt, mask = window_targets(acts, dones, self.guess_ahead)
        if buf.generator_ready:  # PPO's update flattened the buffer env-major: (N * T, obs)
            tgt, mask = tgt.swapaxes(0, 1), mask.swapaxes(0, 1)
        obs = buf.observations.reshape(-1, buf.observations.shape[-1])[mask.reshape(-1)]
        tgt = tgt.reshape(-1, 3)[mask.reshape(-1)]
        if len(tgt) == 0:
            return {}
        obs_t = th.as_tensor(obs, device=self.device)
        tgt_t = th.as_tensor(tgt, device=self.device)
        var = float(tgt_t.var(dim=0, unbiased=False).sum()) + 1e-8
        with th.no_grad():  # the policy before this phase: the clone term holds it there
            old = self.policy.get_distribution(obs_t).distribution
            old_mean, old_std = old.mean.clone(), old.stddev.clone()
        self.policy.set_training_mode(True)
        n_epochs = self.guess_epochs or self.n_epochs
        for _ in range(n_epochs):
            for idx in th.randperm(len(tgt_t), device=self.device).split(self.batch_size):
                loss = ((self.policy.guess(obs_t[idx]) - tgt_t[idx]) ** 2).sum(dim=1).mean()
                total = self.guess_coef * loss
                if self.guess_clone:
                    total = total + self.guess_clone * self._kl(obs_t[idx], old_mean[idx],
                                                                old_std[idx])
                self.policy.optimizer.zero_grad()
                total.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
        with th.no_grad():
            final = float(((self.policy.guess(obs_t) - tgt_t) ** 2).sum(dim=1).mean())
            kl = float(self._kl(obs_t, old_mean, old_std))
        out = {"guess/loss": final, "guess/r2": 1.0 - final / var, "guess/rows": len(tgt),
               "guess/kl": kl}
        for k, v in out.items():
            self.logger.record(k, v)
        return out
