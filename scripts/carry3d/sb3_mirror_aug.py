"""Left/right mirror augmentation of the PPO data for sb3_pair --mirror-aug (One-Post).

Method: "PPO-DA" of Mittal et al. 2024, "Symmetry considerations for learning task symmetric robot
policies" (also Abdolhosseini et al. 2019). Every PPO minibatch (o, a, A, R) is extended with its mirror
copy (M_o o, M_a a, A, R): same advantage and return; the old log-prob of the mirrored sample is
log pi_old(M_a a | M_o o), computed once per rollout with the policy as it was before this update (in
`train`, before the first epoch), so the PPO ratio of the mirrored sample starts at
pi_new / pi_old on the mirrored pair. Everything else is SB3 PPO.train unchanged (clipping, advantage
normalization per minibatch, value and entropy terms, target_kl, gradient clipping); each gradient step
therefore averages over 2 x batch_size samples. The saved model is a plain PPO model.

Which reflection. The task is to reflect the whole scene across the start->goal line. Every number a
Mover sees is in the Bar frame (x across the Bar, the usual direction of travel; y along the Bar, the
minus_end Mover at y = -0.54 m). Any reflection S of the world (across any line) maps a Bar with yaw psi to
one with yaw 2*theta - psi, and a point at Bar-frame (u, v) to Bar-frame (u, -v) of the reflected Bar
(S R(psi) = R(2 theta - psi) diag(1, -1)). So, whatever the line, the per-Mover map is the same Bar-frame
y-flip, and it exchanges the Bar ends: the Mover at v = -0.54 lands at v = +0.54, so robot A's mirrored view
is the view robot B has in the mirrored scene (one shared policy, so that is fine; the advantage is the
team's). The only numbers that depend on which line: the four walls and the two parked doorway boxes
(the room). Reflecting across the start->goal line puts the room at a rotated place that is not the One-Post
room; reflecting across the room's own centre line y = 0 (ONEPOST_ARENA y in (-4, 4), boxes at y = +-4.5+)
keeps the room in place. The two reflections differ by a rigid motion of the whole world, which leaves
every Bar-frame number unchanged except for which physical wall/box each slot names. So we use the room's
centre-line mirror, the `@mirror` map already used by the evaluators:
  M_o = cocarry.doorway.mirror_doorway_observation on every frame (its _MIRROR_INDEX/_MIRROR_SIGN: the y
        component of every Bar-frame vector and the sin of every relative angle flip sign, walls 2 and 3
        (y0, y1) swap, obstacle slots 0 and 1 (the parked boxes) swap, slot 2 (post) and spare slots 3-7 keep
        their place with their y offset (+3) and sin (+8) flipped). Slots 3/4 (--post-goal-frame lateral
        offset at +3; --lookahead gaps symmetric, +3/+8 always 0) need no extra rule. History frames are
        mapped frame by frame; a trailing time-left number (--time-obs) is unchanged.
        (roles.mirror_observation's wall table is wrong for these frames, lesson 0058; not used.)
  M_a = (vx, vy, w) -> (vx, -vy, -w).
Both are sign flips plus a permutation, so M M = identity. The passing side (left/right of the direction of
travel) flips under it, which is the point: data for one side becomes data for the other. The env physics,
the reward terms (progress, route around the post, clearance to the symmetric walls, collisions) and the
observation noise (i.i.d. Gaussian) are mirror-symmetric, so the mirrored sample is a sample of the same task.
tests/test_onepost.py checks M against physically mirrored rollouts (3 BLOCKED scenes with slanted start->goal
lines, --post-goal-frame and --lookahead on, noise off, 1115 decisions to the episode ends: largest difference
between robot e's observation in the mirrored scene and M_o of robot 1-e's in the original 9e-13, rewards and
outcomes equal; MuJoCo is mirror-exact here).

The policy acts on normalized observations, and the buffer stores them; mirroring a normalized sample is
exact only if the normalizer commutes with M_o, so the observation statistics are made mirror-consistent
(sb3_symmetric.MirrorRunningMeanStd: each batch is added together with its mirror image).
"""
import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.type_aliases import RolloutBufferSamples

from cocarry.doorway import _MIRROR_INDEX, _MIRROR_SIGN
from cocarry.env import FRAME_SIZE

ACTION_SIGN = np.array((1.0, -1.0, -1.0), np.float32)  # M_a: (vx, vy, w) -> (vx, -vy, -w)


def obs_mirror(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """(index, sign) of M_o on one Mover's observation row of `dim` = frames x FRAME_SIZE (+ 1 time left):
    mirrored[i] = sign[i] * row[index[i]]."""
    frames, extra = divmod(dim, FRAME_SIZE)
    if extra not in (0, 1) or frames < 1:
        raise ValueError(f"mirror-aug: observation width {dim} is not whole {FRAME_SIZE}-number frames (+ time left)")
    index = np.concatenate([f * FRAME_SIZE + _MIRROR_INDEX for f in range(frames)] + [np.arange(frames * FRAME_SIZE, dim)])
    sign = np.concatenate([np.tile(_MIRROR_SIGN, frames), np.ones(extra)]).astype(np.float32)
    return index, sign


def mirror_obs(obs) -> np.ndarray:
    index, sign = obs_mirror(np.shape(obs)[-1])
    return np.asarray(obs, np.float32)[..., index] * sign


def mirror_act(actions) -> np.ndarray:
    return np.asarray(actions, np.float32) * ACTION_SIGN


def mirror_normalizer(venv) -> None:
    """Make a VecNormalize's observation statistics mirror-consistent from now on (in place)."""
    from sb3_symmetric import MirrorRunningMeanStd

    if not isinstance(venv.obs_rms, MirrorRunningMeanStd):
        venv.obs_rms = MirrorRunningMeanStd(venv.obs_rms, *obs_mirror(venv.obs_rms.mean.shape[0]))


class _AugmentedBuffer:
    """Stands in for the rollout buffer during one `train`: `get` yields each minibatch followed by its mirror
    copy (one tensor batch); every other attribute is the real buffer's."""

    def __init__(self, buf, mirror):
        self._buf, self._mirror = buf, mirror

    def __getattr__(self, name):
        return getattr(self._buf, name)

    def get(self, batch_size=None):
        buf = self._buf
        n = buf.buffer_size * buf.n_envs
        indices = np.random.permutation(n)  # the same draw as RolloutBuffer.get
        if batch_size is None:
            batch_size = n
        for start in range(0, n, batch_size):
            idx = indices[start:start + batch_size]
            s = buf._get_samples(idx)
            t = th.as_tensor(idx, device=s.observations.device)
            m = RolloutBufferSamples(self._mirror["obs"][t], self._mirror["act"][t], self._mirror["values"][t],
                                     self._mirror["log_prob"][t], s.advantages, s.returns)
            yield RolloutBufferSamples(*(th.cat([x, y]) for x, y in zip(s, m)))


class MirrorAugPPO(PPO):
    """SB3 PPO whose update also trains on the mirror copy of every sample (module docstring)."""

    mirror_chunk = 8192  # samples per no-grad pass when recomputing the mirrored old log-probs

    def _mirror_rollout(self) -> dict:
        buf = self.rollout_buffer
        if not buf.generator_ready:  # flatten (n_steps, n_envs, ...) -> (n, ...) as RolloutBuffer.get does
            for name in ("observations", "actions", "values", "log_probs", "advantages", "returns"):
                buf.__dict__[name] = buf.swap_and_flatten(buf.__dict__[name])
            buf.generator_ready = True
        obs = th.as_tensor(mirror_obs(buf.observations), device=self.device)
        act = th.as_tensor(mirror_act(buf.actions), device=self.device)
        values, log_probs = [], []
        self.policy.set_training_mode(False)
        with th.no_grad():
            for k in range(0, len(obs), self.mirror_chunk):
                v, lp, _ = self.policy.evaluate_actions(obs[k:k + self.mirror_chunk], act[k:k + self.mirror_chunk])
                values.append(v.flatten())
                log_probs.append(lp.flatten())
        return {"obs": obs, "act": act, "values": th.cat(values), "log_prob": th.cat(log_probs)}

    def train(self) -> None:
        if not isinstance(self.action_space, gym.spaces.Box) or self.action_space.shape != (3,):
            raise ValueError("mirror-aug expects the 3-number twist action")
        buf = self.rollout_buffer
        self.rollout_buffer = _AugmentedBuffer(buf, self._mirror_rollout())
        try:
            super().train()
        finally:
            self.rollout_buffer = buf
