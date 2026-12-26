"""The rolecarry policy's observation: the shared reference observation plus short-term memory of
the own wrist force (zsc-carry v7: force history and force traces, re-timed for 25 Hz decisions).

Built only from `robot_view(raw, i)` (who_leads.envs.tidycarry.obs), which holds the robot's own
base state, its own *sensed* wrist wrench (with the spec's noise), the bar, the goal and the
obstacle map. Nothing about the partner, its intent, role or route, and no subgoal (spec v3 section
4; tests/test_rolecarry_features.py checks it). Because every term is in the robot's own frames, the
two seats see the same thing under a 180 degree turn of the world, so one policy can sit in either
seat.

Layout (obs_dim = 93 + 6 * history + 7):
    0-92     the reference observation (obs.py: own heading and velocity, bar pose and velocity, own
    wrist
             wrench, goal, the 8 nearest obstacles within 4 m), unchanged
    93-...   force history: the own sensed wrench (force / detach_force, torque / detach_moment) in
    the own
             bar frame (x toward the partner's end, y left, z up), `history` samples, `stride`
             decisions apart, newest first (default 10 x 3 = the last 1.2 s; 2D v7: 10 steps of 0.1
             s)
    last 7   force traces (2D v7 `obs_intent`, same time constants in seconds): exponential averages
    of the
             horizontal force in the own bar frame with tau 1 s (x, y) and 3 s (x, y), the 3 s
             average of its norm, and of the vertical torque with tau 1 s and 3 s
    + rays   optional (`rays` > 0, off by default): a range sensor computed from the 8 obstacle
             slots above (nothing new: the same walls and obstacles, recoded). `rays` directions
             evenly spaced in the own frame from +x; each = the free distance from the edge of the
             own base footprint to the first wall or obstacle along that direction, / ray_max,
             capped at 1 (1 = nothing within ray_max). An MLP finds a clearance in front of the
             base hard to compute from centres and half sizes sorted by distance; this hands it
             over directly (Dec 20 night: the actor's action barely depends on the slots when an
             obstacle is close; results/rolecarry/diag/SUMMARY.md section J)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from who_leads.envs.tidycarry.obs import (
    N_NEAREST,
    OBS_DIM,
    POS_SCALE,
    SLOT_SIZE,
    ObsSpace,
    RobotView,
    observe_views,
)
from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene


@dataclass(frozen=True)
class FeatureConfig:
    history: int = 10  # samples of the force history
    stride: int = 3  # decisions between history samples
    tau_fast: float = 1.0  # s
    tau_slow: float = 3.0  # s
    rays: int = 0  # range-sensor directions computed from the obstacle slots (0 = off)
    ray_max: float = 2.0  # m

    @property
    def obs_dim(self) -> int:
        return OBS_DIM + 6 * self.history + 7 + self.rays

    def to_dict(self) -> dict:
        return asdict(self)


class FeatureBuilder:
    """Stateful observation builder for ONE robot. Call `reset(scene)` at every episode start, then
    `observe(view)` once per decision (it advances the memory)."""

    def __init__(self, params: Params | None = None, config: FeatureConfig | None = None):
        self.params = params or Params()
        self.config = config or FeatureConfig()
        self.space: ObsSpace | None = None
        dt = self.params.decision_dt
        self._a_fast = 1.0 - np.exp(-dt / self.config.tau_fast)
        self._a_slow = 1.0 - np.exp(-dt / self.config.tau_slow)
        self.reset(None)

    @property
    def obs_dim(self) -> int:
        return self.config.obs_dim

    def reset(self, scene: Scene | None) -> None:
        self.space = ObsSpace.from_scene(scene) if scene is not None else None
        c = self.config
        self._ring = np.zeros((c.history * c.stride, 6), dtype=np.float32)
        self._t = 0
        self._fast = np.zeros(2)
        self._slow = np.zeros(2)
        self._slow_norm = 0.0
        self._mz = np.zeros(2)

    def own_bar_wrench(self, view: RobotView) -> np.ndarray:
        """(6,) sensed wrench in the own bar frame, normalised by the detach limits."""
        rot = view.bar_mat.T  # world -> own bar frame
        f = rot @ view.wrench[:3] / self.params.detach_force
        m = rot @ view.wrench[3:] / self.params.detach_moment
        return np.concatenate((f, m))

    def observe(self, view: RobotView) -> np.ndarray:
        if self.space is None:
            raise RuntimeError("call reset(scene) before observe()")
        c = self.config
        base = observe_views([view], self.space, self.params)[0]
        w = self.own_bar_wrench(view)
        self._ring = np.roll(self._ring, 1, axis=0)
        self._ring[0] = w
        if self._t == 0:  # first decision of the episode: fill the memory with the resting wrench
            self._ring[:] = w
            self._fast[:] = w[:2]
            self._slow[:] = w[:2]
            self._slow_norm = float(np.hypot(*w[:2]))
            self._mz[:] = w[5]
        else:
            self._fast += self._a_fast * (w[:2] - self._fast)
            self._slow += self._a_slow * (w[:2] - self._slow)
            self._slow_norm += self._a_slow * (float(np.hypot(*w[:2])) - self._slow_norm)
            self._mz[0] += self._a_fast * (w[5] - self._mz[0])
            self._mz[1] += self._a_slow * (w[5] - self._mz[1])
        self._t += 1
        hist = self._ring[:: c.stride][: c.history].reshape(-1)
        traces = np.array((*self._fast, *self._slow, self._slow_norm, *self._mz), dtype=np.float32)
        parts = [base, hist, traces]
        if c.rays > 0:
            parts.append(slot_rays(base, c.rays, c.ray_max, self.params))
        return np.concatenate(parts).astype(np.float32)


def slot_rays(base: np.ndarray, n: int, ray_max: float, params: Params) -> np.ndarray:
    """(n,) range sensor from the reference observation's obstacle slots (obs.py layout), own
    frame: for each direction the free distance from the own base footprint's edge to the first
    slot shape along the ray from the base centre, / ray_max, in [0, 1]."""
    th = 2 * np.pi * np.arange(n) / n
    u = np.stack((np.cos(th), np.sin(th)), 1)  # (n, 2)
    slots = base[29 : 29 + N_NEAREST * SLOT_SIZE].reshape(N_NEAREST, SLOT_SIZE)
    slots = slots[slots[:, 0] > 0.5]
    hit = np.full(n, np.inf)
    for present, is_box, cx, cy, hx, hy, c2, s2 in slots:
        del present
        c = np.array((cx, cy)) * POS_SCALE
        h = np.array((hx, hy)) * POS_SCALE
        if is_box > 0.5:
            yaw = 0.5 * np.arctan2(s2, c2)
            cs, sn = np.cos(yaw), np.sin(yaw)
            rot = np.array(((cs, sn), (-sn, cs)))  # own frame -> box frame
            o = rot @ (-c)
            ul = u @ rot.T  # (n, 2)
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (-h - o) / ul
                t2 = (h - o) / ul
            lo = np.where(
                np.abs(ul) < 1e-9, np.where(np.abs(o) <= h, -np.inf, np.inf), np.minimum(t1, t2)
            )
            hi = np.where(
                np.abs(ul) < 1e-9, np.where(np.abs(o) <= h, np.inf, -np.inf), np.maximum(t1, t2)
            )
            tmin, tmax = lo.max(1), hi.min(1)
            t = np.where(tmax >= np.maximum(tmin, 0.0), np.maximum(tmin, 0.0), np.inf)
        else:  # cylinder: the half sizes are its radius
            r = h[0]
            b = u @ (-c)
            cc = c @ c - r * r
            disc = b * b - cc
            t = np.where(disc >= 0, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
            t = np.where(cc <= 0, 0.0, np.where(t >= 0, t, np.inf))
        hit = np.minimum(hit, t)
    hl, hw = params.base_length / 2, params.base_width / 2
    with np.errstate(divide="ignore"):
        edge = np.minimum(hl / np.abs(u[:, 0]), hw / np.abs(u[:, 1]))
    return np.clip((hit - edge) / ray_max, 0.0, 1.0).astype(np.float32)
