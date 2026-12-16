"""Side-told One-Post training (sb3_pair --side-told) and its evaluation (scripts/carry3d/sidetold_eval.py).

In a side-told episode a play z (pass the post on the LEFT or on the RIGHT, as seen travelling start -> goal:
the convention of onepost.line_frame / onepost.passing_side) is told to one Mover (or both). The other Mover
has to find z through the Bar. z is one number in a spare input slot: +1 left, -1 right, 0 = not told.

Input slot: obstacle slot 5 of each 120-number frame (93:102; slots 3 and 4 are --post-goal-frame /
--lookahead), its y entry SIDE_INDEX = 96. The y-mirror (cocarry.doorway._MIRROR_INDEX / _MIRROR_SIGN) keeps
slot 5 in place and flips the sign of its y entry, so a mirrored observation carries -z: the mirror swaps
left and right of travel. The rest of slot 5 (present flag included) stays 0.

Normalisation: the slot's running mean and variance are pinned to 0 and 1 in every frame (PinnedSlotRMS), so
the network sees z as given (+1 / -1) and an untold Mover reads exactly 0 whatever the told share and the
left/right balance so far.

Route shaping: with z, progress is measured along the route around the post on side z (route_distance_side):
the shortest path from the Bar centre to the goal around the post's route disk that does not cross the ray
from the post centre toward side -z, perpendicular to the start->goal line. Its one jump is on that ray, i.e.
where a pair passes the post on the wrong side (the moment training ends the episode as wrong_side).
"""

from __future__ import annotations

import copyreg

import numpy as np
from stable_baselines3.common.running_mean_std import RunningMeanStd

from cocarry.onepost import line_frame

FRAME_SIZE = 120
SIDE_INDEX = 96  # obstacle slot 5 (93:102), its y entry (index 3 of the slot)
SIDES = {"left": 1.0, "right": -1.0}
BOTH_TOLD_SHARE = 0.25  # within side-told episodes: both Movers told the same z; otherwise one, random end
TIME_COST = 0.005  # per env decision (cocarry.doorway_train.doorway_reward)


def side_name(z: float) -> str | None:
    return "left" if z > 0 else "right" if z < 0 else None


def side_index(width: int) -> np.ndarray:
    """Indices of SIDE_INDEX in every whole frame of a width-wide observation row (a trailing time-left
    column, if any, is not a frame)."""
    return np.arange(width // FRAME_SIZE) * FRAME_SIZE + SIDE_INDEX


def write_side(latest: np.ndarray, z: float, told) -> None:
    """In place: newest frames (2, FRAME_SIZE) get z at SIDE_INDEX for told Movers, 0 for the others."""
    latest[:, SIDE_INDEX] = 0.0
    for i in range(2):
        if told[i]:
            latest[i, SIDE_INDEX] = z


def draw(rng: np.random.Generator, frac: float):
    """(z, told) for one BLOCKED training scene: with probability frac z = +-1 (50/50) told to both Movers
    (BOTH_TOLD_SHARE) or to one random end; else (0, (False, False))."""
    if rng.random() >= frac:
        return 0.0, (False, False)
    z = (1.0, -1.0)[int(rng.integers(2))]
    if rng.random() < BOTH_TOLD_SHARE:
        return z, (True, True)
    end = int(rng.integers(2))
    return z, (end == 0, end == 1)


def barrier_direction(scene, z: float) -> np.ndarray:
    """Unit vector from the post centre toward side -z of the start->goal line (the side not to take)."""
    s, g = np.asarray(scene.start, float), np.asarray(scene.goal, float)
    u = (g - s) / np.linalg.norm(g - s)
    n_left = np.array([-u[1], u[0]])
    return -float(np.sign(z)) * n_left


def route_distance_side(p, g, center, radius, barrier) -> float:
    """Length from p to g around the disk (center, radius) without crossing the ray from the center along
    `barrier` (unit vector): the route on the other side. Same tangent + arc + tangent geometry and the same
    inside-the-disk handling as onepost.route_distance, with the angle swept around the center measured the
    way that does not cross the ray (0 .. 2 pi instead of 0 .. pi). min over the two barriers equals
    onepost.route_distance away from the rays."""
    if not (np.isfinite(radius) and radius > 0):
        raise ValueError("route_distance_side radius must be finite and > 0")
    p, g, c, b = (np.asarray(v, float) for v in (p, g, center, barrier))
    vp, vg = p - c, g - c
    rp, rg = float(np.linalg.norm(vp)), float(np.linalg.norm(vg))
    if rp < 1e-9:
        vp, rp = np.array([1.0, 0.0]), 0.0
    if rg < 1e-9:
        vg, rg = np.array([1.0, 0.0]), 0.0
    dp, dg = max(rp, radius), max(rg, radius)
    ap, ag = np.arccos(radius / dp), np.arccos(radius / dg)

    def phi(v):  # angle from the barrier ray, counter-clockwise, in [0, 2 pi)
        return float(np.arctan2(b[0] * v[1] - b[1] * v[0], b @ v) % (2 * np.pi))

    angle = abs(phi(vg) - phi(vp))
    depth = (radius - rp if rp < radius else 0.0) + (radius - rg if rg < radius else 0.0)
    if angle <= ap + ag:
        q = c + vp / np.linalg.norm(vp) * dp
        h = c + vg / np.linalg.norm(vg) * dg
        return float(depth + np.linalg.norm(h - q))
    tangents = np.sqrt(dp**2 - radius**2) + np.sqrt(dg**2 - radius**2)
    return float(depth + tangents + radius * (angle - ap - ag))


def crossing_side(scene, bar_xy) -> str | None:
    """'left' / 'right' if the Bar centre is at or past the post along the start->goal line (the side is
    that of the Bar centre against the post centre, as onepost.passing_side judges the first such point);
    None while it is still before the post."""
    along, lat = line_frame(scene, np.asarray([bar_xy, scene.post], float))
    if along[0] < along[1]:
        return None
    return "left" if lat[0] > lat[1] else "right"


class PinnedSlotRMS(RunningMeanStd):
    """Observation statistics whose entries at `index` are held at mean 0, variance 1 (raw value passes
    through VecNormalize). Wraps any RunningMeanStd (plain, or sb3_symmetric / sb3_mirror_aug's mirror
    version: the pinned values are mirror-consistent, the slot maps to itself). Pickles as a plain
    RunningMeanStd, so every loader reads saved files without this module."""

    def __init__(self, inner, index):  # no RunningMeanStd.__init__: mean / var / count live in `inner`
        self.inner, self.index = inner, np.asarray(index)
        self.pin()

    def pin(self) -> None:
        self.inner.mean[self.index] = 0.0
        self.inner.var[self.index] = 1.0

    def update(self, arr) -> None:
        self.inner.update(arr)
        self.pin()

    mean = property(lambda s: s.inner.mean, lambda s, v: setattr(s.inner, "mean", v))
    var = property(lambda s: s.inner.var, lambda s, v: setattr(s.inner, "var", v))
    count = property(lambda s: s.inner.count, lambda s, v: setattr(s.inner, "count", v))

    def __reduce_ex__(self, protocol):
        state = {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}
        return copyreg._reconstructor, (RunningMeanStd, object, None), state


def pin_normalizer(venv) -> None:
    """Pin the side slot of every frame in a VecNormalize's observation statistics (in place)."""
    if not isinstance(venv.obs_rms, PinnedSlotRMS):
        venv.obs_rms = PinnedSlotRMS(venv.obs_rms, side_index(venv.obs_rms.mean.shape[0]))
