"""ProbeTidyCarry: TidyCarryEnv behind the ProbeableCarryEnv contract (docs/env-contract.md).

Robot 0 is the focal robot. The partner (robot 1) is replaced by the probe: its wrist lets go of
the bar (its weld is switched off, its base stays where it is and no longer collides), and the
probe's world-frame force is applied to the bar at the partner's grasp point every substep.
A scripted hand also holds that end up: a vertical spring-damper with the wrist's z stiffness and
damping, plus the end's share of the bar weight, so the bar does not fall at the partner end. It
applies no moment, so the bar can turn freely about that end.

Forces reported per step (StepRecord.forces, world frame, N, averaged over the decision's
substeps): row 0 = the focal wrist's force on the bar (from its force sensor), row 1 = the
probe's force plus the vertical hold. All three axes are kept; the vertical part is mostly the
bar's weight, so score with `metric_axes` (the floor plane): heading, yield, conflict and work
on this env are planar questions. `evaluate_probe_pair(..., axes=env.metric_axes)`.

Probe strength: the partner end is free to swing in the floor plane, so a sideways probe force F
at the partner grasp twists the focal wrist by about F x 1.6 m. The focal grip lets go above
3.8 N·m (2.4 N statically, about 1.2 N with the swing's overshoot). Stronger sideways pushes
measure detachment, not authority; `scripts/probe_demo.py` uses 1 N here.

StepRecord.dt is the time the decision actually integrated: decision_dt (0.04 s), or less on the
decision where the episode ended (detach, drop and collision stop at the substep they happen).
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from who_leads.envs.tidycarry.env import TidyCarryEnv
from who_leads.envs.tidycarry.params import Params
from who_leads.types import CarryState, StepRecord


class ProbeTidyCarry:
    def __init__(self, task: str = "T1", params: Params | None = None):
        self.env = TidyCarryEnv(task, params)
        self.dt = self.env.params.decision_dt  # nominal; StepRecord.dt holds the actual duration
        self.metric_axes = (0, 1)  # score in the floor plane (x, y)
        self._probe_force = np.zeros(3)
        self._sums = np.zeros((2, 3))
        self._count = 0

    def reset(self, seed: int) -> CarryState:
        env = self.env
        env.reset(seed=seed)
        m, d = env.model, env.data
        d.eq_active[m.equality("robot1_grip").id] = 0  # partner lets go
        base = m.geom("robot1_base").id
        m.geom_contype[base] = m.geom_conaffinity[base] = 0
        self._plus_site = m.site("bar_plus").id
        p = env.params
        self._hold_height = p.grasp_height - p.rest_force / p.wrist_k[2]
        env.substep_hook = self._apply_probe
        self._probe_force[:] = 0.0
        return self._state()

    def _apply_probe(self, env: TidyCarryEnv) -> None:
        m, d, p = env.model, env.data, env.params
        point = d.site_xpos[self._plus_site]
        vel = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self._plus_site, vel, 0)
        force = self._probe_force.copy()
        force[2] += (p.rest_force + p.wrist_k[2] * (self._hold_height - point[2])
                     - p.wrist_d[2] * vel[5])
        bar = env._bar_body
        d.xfrc_applied[bar, :3] = force
        d.xfrc_applied[bar, 3:] = np.cross(point - d.xipos[bar], force)
        self._sums[1] += force
        self._sums[0] += env.wrenches()[0, :3]
        self._count += 1

    def step(self, focal_action, probe_force) -> tuple[CarryState, StepRecord, bool]:
        self._probe_force[:] = np.asarray(probe_force, dtype=float)
        self._sums[:] = 0.0
        self._count = 0
        actions = np.zeros((2, 3))
        actions[0] = focal_action
        _, _, terminated, truncated, info = self.env.step(actions)
        forces = self._sums / max(self._count, 1)
        state = self._state()
        record = StepRecord(forces=forces, object_velocity=state.object_velocity,
                            dt=self.env.step_dt)
        return state, record, bool(terminated or truncated)

    def _state(self) -> CarryState:
        raw = self.env.raw_state()
        return CarryState(
            step=self.env.decisions,
            object_position=raw["bar_pos"],
            object_velocity=raw["bar_vel"][:3].copy(),
            observation=self.env.observe(raw)[0],
        )


class RigidHeadingFocal:
    """Rigid baseline for the env-contract probe check: carries the bar at a fixed world heading
    (the bar's long axis at step 0) and ignores the partner. Robot 0 only; reads its heading and
    the bar axis from the reference observation (features 0-1 and 8-9)."""

    def __init__(self, speed: float = 0.8):
        self.speed = speed
        self._heading: float | None = None

    def act(self, state: CarryState) -> np.ndarray:
        o = state.observation
        axis = math.atan2(o[1], o[0]) + math.atan2(o[9], o[8])  # bar axis, world
        if self._heading is None or state.step == 0:
            self._heading = axis
        rel = self._heading - axis  # the heading in the robot's own bar frame
        return np.array([self.speed * math.cos(rel), self.speed * math.sin(rel), 0.0])


class FollowBarFocal(RigidHeadingFocal):
    """Compliant baseline: like RigidHeadingFocal, but once the bar centre moves faster than
    `min_speed` it turns its heading toward the bar's motion (a `gain` share of the gap per
    decision), so a partner who pushes the bar somewhere else gets its way."""

    def __init__(self, speed: float = 0.8, gain: float = 0.3, min_speed: float = 0.05):
        super().__init__(speed)
        self.gain = gain
        self.min_speed = min_speed

    def act(self, state: CarryState) -> np.ndarray:
        o = state.observation
        axis = math.atan2(o[1], o[0]) + math.atan2(o[9], o[8])
        if self._heading is None or state.step == 0:
            self._heading = axis
        vx, vy = state.object_velocity[:2]
        if math.hypot(vx, vy) > self.min_speed:
            gap = math.atan2(vy, vx) - self._heading
            self._heading += self.gain * math.atan2(math.sin(gap), math.cos(gap))
        rel = self._heading - axis
        return np.array([self.speed * math.cos(rel), self.speed * math.sin(rel), 0.0])
