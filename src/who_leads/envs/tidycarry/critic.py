"""Critic that knows the lane (train_ppo --critic-lane, team proposal B2): an actor-critic policy
whose value network sees more than its actor.

The policy's input row is the actor's input (the first `actor_dim` numbers: observation, time
left, Reader windows) followed by privileged numbers only the critic reads (lane kind, scripted
style and compliance, sight ranges; scripts/tidycarry/critic_lane.py). The actor's path is the
one of the base policy on the first `actor_dim` numbers; the critic's first layer takes the whole
row (asymmetric actor-critic with the actor's input kept in the critic, Baisero and Amato 2022).

Only the training run uses these classes: the model files a run writes for everyone else
(checkpoints, model.zip) are the plain base policy over the actor's input (critic_lane.export),
so the robot loads as a pool partner and in every evaluation as before.

The C2 student (train_ppo --teacher, scripts/tidycarry/teacher.py) uses the same classes with
critic_dim = actor_dim (its critic reads only the actor's input too; the extra columns are for the
teacher) and advisor=True (advisor_net, a linear head on the actor latent).
"""

from __future__ import annotations

import torch as th
from stable_baselines3.common.policies import ActorCriticPolicy, BaseModel
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, MlpExtractor
from torch import nn

from who_leads.envs.tidycarry.guess import GuessFeedPolicy, GuessPolicy


class ActorSlice(BaseFeaturesExtractor):
    """The actor's features: the first `actor_dim` numbers of the (flat) input row."""

    def __init__(self, observation_space, actor_dim: int):
        super().__init__(observation_space, actor_dim)
        self.actor_dim = actor_dim

    def forward(self, obs: th.Tensor) -> th.Tensor:
        return obs.flatten(1)[:, :self.actor_dim]


class CriticLaneMixin:
    """Put before an ActorCriticPolicy subclass. Its own feature extractors (not shared): the
    actor's is ActorSlice, the critic's the plain flatten of the whole row; the actor network
    (and any guess head on it) is the base class's on actor_dim inputs, the critic network the
    same architecture on all inputs."""

    def __init__(self, *args, actor_dim: int, critic_dim: int | None = None,
                 advisor: bool = False, **kwargs):
        self.actor_dim = int(actor_dim)
        self.critic_dim = None if critic_dim is None else int(critic_dim)
        self.advisor = bool(advisor)
        kwargs["share_features_extractor"] = False
        super().__init__(*args, **kwargs)

    def _build_mlp_extractor(self) -> None:
        full = self.vf_features_extractor.features_dim
        if not 0 < self.actor_dim <= full:
            raise ValueError(f"actor_dim {self.actor_dim} must be in 1..{full}")
        self.pi_features_extractor = ActorSlice(self.observation_space, self.actor_dim)
        self.features_extractor = self.pi_features_extractor
        self.features_dim = self.actor_dim
        if self.critic_dim is not None:  # the critic also reads only a prefix (C2 student)
            if not 0 < self.critic_dim <= full:
                raise ValueError(f"critic_dim {self.critic_dim} must be in 1..{full}")
            self.vf_features_extractor = ActorSlice(self.observation_space, self.critic_dim)
            full = self.critic_dim
        super()._build_mlp_extractor()  # actor (and critic) on actor_dim inputs, guess head
        critic = MlpExtractor(full, net_arch=self.net_arch, activation_fn=self.activation_fn,
                              device=self.device)
        self.mlp_extractor.value_net = critic.value_net  # the critic on its inputs
        if self.advisor:  # C2 student: the ADVISOR head, actor latent -> teacher's action mean
            self.advisor_net = nn.Linear(self.mlp_extractor.latent_dim_pi,
                                         self.action_space.shape[0])

    def extract_features(self, obs, features_extractor=None):
        """With an extractor given (the guess head asks for the actor's): that extractor's
        features only, as with a shared extractor; without: (actor's, critic's)."""
        if features_extractor is not None:
            return BaseModel.extract_features(self, obs, features_extractor)
        return super().extract_features(obs)

    def _get_constructor_parameters(self) -> dict:
        return {**super()._get_constructor_parameters(), "actor_dim": self.actor_dim,
                "critic_dim": self.critic_dim, "advisor": self.advisor}


class CriticLanePolicy(CriticLaneMixin, ActorCriticPolicy):
    """MlpPolicy with the lane-aware critic."""


class CriticLaneGuessPolicy(CriticLaneMixin, GuessPolicy):
    """GuessPolicy (guess head on the actor) with the lane-aware critic."""


class CriticLaneGuessFeedPolicy(CriticLaneMixin, GuessFeedPolicy):
    """GuessFeedPolicy with the lane-aware critic."""


# the plain class each one exports to (critic_lane.export)
BASE_OF = {CriticLanePolicy: ActorCriticPolicy, CriticLaneGuessPolicy: GuessPolicy,
           CriticLaneGuessFeedPolicy: GuessFeedPolicy}
