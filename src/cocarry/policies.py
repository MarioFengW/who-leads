"""Policies sharing the carrying environment's local observation and action contract."""

from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cocarry.env import DETACH_FORCE, Observation


class Actor(Protocol):
    """One Mover policy, reusable for either Bar end."""

    def reset(self, seed: int) -> None:
        """Start an episode with a private seed."""
        ...

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> ArrayLike:
        """Map (4, 120) oldest-first local observations to a normalized (3,) twist."""
        ...


class StraightAhead:
    """Smoke-test actor that drives down the Bar-frame x axis."""

    def reset(self, seed: int) -> None:
        pass

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float64]:
        return np.array((1.0, 0.0, 0.0))


class ProportionalLoadBrake:
    """Diagnostic `N + Proportional Load Brake` comparator for the Partner-Pulse probe only.

    It scales the whole inner action by `1 - |F_xy| / stop_force_n`, using the
    planar part of the own wrist force from the latest frame and clipping at
    zero. Gravity preload is vertical, so a level carry passes through unchanged.
    The brake ignores load direction. It slows down symmetrically and never steers.
    Under ADR-0002 it must never wrap a learned arm outside this probe.
    """

    def __init__(self, inner: Actor, *, stop_force_n: float = 0.5 * DETACH_FORCE) -> None:
        self.inner = inner
        self.stop_force_n = stop_force_n

    def reset(self, seed: int) -> None:
        self.inner.reset(seed)

    def act(self, obs_4frame: Observation, deterministic: bool = True) -> NDArray[np.float64]:
        action = np.asarray(self.inner.act(obs_4frame, deterministic), dtype=np.float64)
        planar = DETACH_FORCE * float(np.hypot(*obs_4frame[-1, 23:25]))
        return max(0.0, 1.0 - planar / self.stop_force_n) * action
