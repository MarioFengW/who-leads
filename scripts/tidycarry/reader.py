"""The Reader of train_ppo.py (--reader, --reader-long): a memory of the robot's own touch channel
as extra input, and the learner's input width and mirror with it."""

from __future__ import annotations

import numpy as np

from who_leads.envs.tidycarry.mirror import ACTION_SIGN, OBS_SIGN, mirror_obs
from who_leads.envs.tidycarry.obs import OBS_DIM

TOUCH = np.r_[2:5, 14:26]  # obs.py: own velocity, bar linear + angular velocity, own wrist wrench
TOUCH_DIM = len(TOUCH) + 3  # + own last action
TOUCH_SIGN = np.concatenate((OBS_SIGN[TOUCH], ACTION_SIGN))  # the mirror of one touch row
READER_WIDTH = 5  # decisions per short window (0.2 s)
LONG_WIDTH = 25  # decisions per long window (1 s)


class Reader:
    """--reader W [--reader-long L]: a memory of the touch channel (the Reader, RUN-PLAN Stage 2)
    as extra input. Each robot gets the mean of its own touch channel (own velocity, bar motion,
    own wrist force and torque, own last action) over each of the last W short windows of
    READER_WIDTH decisions (W = 5: the last 1 s), then over each of the last L long windows of
    LONG_WIDTH decisions (L = 5: the last 5 s, 1 s per window), most recent first. Averaging tells
    a sustained push from a short bump; the long windows hold a push that lasts seconds. Zero at
    the start of a trip. Only own-frame quantities, so seat symmetry holds."""

    def __init__(self, windows: int, width: int = READER_WIDTH, long: int = 0,
                 long_width: int = LONG_WIDTH):
        self.windows, self.width, self.long, self.long_width = windows, width, long, long_width
        self.buf = np.zeros((max(windows * width, long * long_width, 1), 2, TOUCH_DIM), np.float32)

    @property
    def n_windows(self) -> int:
        return self.windows + self.long

    @property
    def dim(self) -> int:
        return self.n_windows * TOUCH_DIM

    def reset(self) -> None:
        self.buf[:] = 0.0

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        """env_obs: (2, OBS_DIM) after the decision; act: (2, 3) the actions just executed."""
        self.buf = np.roll(self.buf, 1, axis=0)
        self.buf[0] = np.concatenate((env_obs[:, TOUCH], np.clip(act, -1.0, 1.0)), axis=1)

    def _means(self, n: int, width: int) -> np.ndarray:  # (2, n * TOUCH_DIM)
        w = self.buf[:n * width].reshape(n, width, 2, TOUCH_DIM).mean(axis=1)
        return w.transpose(1, 0, 2).reshape(2, -1)

    def features(self) -> np.ndarray:
        return np.concatenate((self._means(self.windows, self.width),
                               self._means(self.long, self.long_width)), axis=1)

    def obs(self, base: np.ndarray) -> np.ndarray:
        return np.concatenate((base, self.features()), axis=1)


def make_reader(cfg) -> Reader | None:
    """The Reader a run's config asks for (dict or argparse namespace), or None."""
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    w, long = int(cfg.get("reader") or 0), int(cfg.get("reader_long") or 0)
    return Reader(w, long=long) if (w or long) else None


def policy_obs_dim(reader: int, reader_long: int = 0) -> int:
    return OBS_DIM + 1 + (reader + reader_long) * TOUCH_DIM


def mirror_policy_obs(x: np.ndarray) -> np.ndarray:
    """Mirror a learner input row (base observation, time left, Reader windows): what the same
    robot would see in the mirrored world. The Reader holds window means of own-frame touch rows,
    so each window mirrors like one touch row."""
    out = mirror_obs(x)
    n = (out.shape[-1] - OBS_DIM - 1) // TOUCH_DIM
    out[..., OBS_DIM + 1:] *= np.tile(TOUCH_SIGN, n)
    return out
