"""Role-mix Playbook pieces: a per-Mover observation mirror and a compliant BarFollower.

The mirror maps one Mover's frame to the frame the *same* policy would see after a y-mirror
of the world (which also swaps the Bar ends). It was derived from paired mirrored rollouts
(`env.mirror_reset_options` + `env.mirror_actions`) and is checked by tests on fresh scenes.
Wall-normal entries use exact identities between the four wall half-planes.
"""

import numpy as np
from numpy.typing import NDArray

from cocarry.env import FRAME_SIZE, SPEED_SCALE, Observation

_NEGATED = (1, 3, 5, 6, 8, 10, 12, 13, 15, 18, 20, 22, 24, 26, 28, 30, 31, 33, 37, 39, 45, 46, 51)
_SOURCES = {39: 36, 40: 37, 42: 37, 43: 36, 44: 47, 45: 37, 46: 36, 47: 44}

MIRROR_INDEX = np.arange(FRAME_SIZE)
for _k, _j in _SOURCES.items():
    MIRROR_INDEX[_k] = _j
MIRROR_SIGN = np.ones(FRAME_SIZE, dtype=np.float32)
MIRROR_SIGN[list(_NEGATED)] = -1.0
# Bar-frame twist (v_x, v_y, omega) reflected across arena y.
ACTION_MIRROR = np.array((1.0, -1.0, -1.0), dtype=np.float32)
MOTOR_ACTION_MIRROR = np.array((1.0, -1.0, -1.0, 1.0), dtype=np.float32)


def mirror_observation(obs: NDArray) -> NDArray[np.float32]:
    """Mirror one Mover's (..., FRAME_SIZE) observation frames."""
    obs = np.asarray(obs, dtype=np.float32)
    return obs[..., MIRROR_INDEX] * MIRROR_SIGN


class MirroredActor:
    """Wrap an Actor so it plays in the y-mirrored world (Other-Play partner)."""

    def __init__(self, actor) -> None:
        self.actor = actor

    def reset(self, seed: int) -> None:
        self.actor.reset(seed)

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float32]:
        action = np.asarray(self.actor.act(mirror_observation(obs_4frame), deterministic), dtype=np.float32)
        return action * MOTOR_ACTION_MIRROR[:action.size]


# Inverse nominal servo gain, uncapped up to the full speed range.
_LINEAR_ADMITTANCE = 1 / 200  # (m/s)/N
_YAW_ADMITTANCE = 1 / 6  # (rad/s)/(N m)


class BarFollower:
    """A passive, compliant partner: copy the Bar's twist and give way to the wrist load.

    It never chooses a route; a learner paired with it must lead (and dock).
    """

    def __init__(self, gain: float = 1.0) -> None:
        self.gain = gain

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float64]:
        from cocarry.env import DETACH_FORCE, DETACH_MOMENT, YAW_RATE_SCALE

        frame = np.asarray(obs_4frame, dtype=np.float64)[-1]
        bar_velocity = frame[17:19]  # Bar planar velocity in Bar axes / SPEED_SCALE
        bar_yaw_rate = frame[22]  # / YAW_RATE_SCALE
        force = frame[23:25] * DETACH_FORCE
        moment = frame[28] * DETACH_MOMENT
        action = np.empty(3)
        action[:2] = bar_velocity + self.gain * _LINEAR_ADMITTANCE * force / SPEED_SCALE
        action[2] = bar_yaw_rate + self.gain * _YAW_ADMITTANCE * moment / YAW_RATE_SCALE
        return np.clip(action, -1.0, 1.0)
