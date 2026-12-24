"""One learner + one scripted partner on one TidyCarry env: the episode loop shared by the trainer's
workers and the evaluator, and the rolecarry reward (2D v7 recipe re-timed and re-scaled;
docs/rolecarry/RECIPE.md).

The reward is ours alone (the spec shares no reward; TidyCarryEnv returns 0). Per decision of dt =
0.04 s:

    progress     (field(prev bar) - field(bar)) / LENGTH_SCALE on the partner's *intent field* (the
    route it
                 leads, or yielded to; the shortest route otherwise), clipped to +-(1.25 |bar step|
                 + 3 mm) (2D field_v2 + shaping clip 1.25); the baseline resets when the field
                 changes (no jump)
                 With drag_pay > 0 (PLAN Dec 22, P5F) this also holds while the partner drags, i.e.
                 leads off its route: progress = drag_pay x the bar's step along the partner's plan
                 direction. By default (0) the way to the goal is paid even then.
    final pay    + final_pay (phi' - phi) while the partner does not lead, phi = max(0, 1 - d/1 m),
                 d = straight distance from the bar centre to the goal: the last metre pays
                 final_pay more in total, for the bar's movement, not for the command. Off by
                 default (PLAN Dec 23, P5H).
    success      + success on the success decision
    time         - time_per_s dt
    contact      - contact_per_s dt on decisions with any contact
    failure      - fail on detach / drop / collision (new in 3D: these end the episode)
    strain       - strain_per_s dt |own horizontal wrist force| / detach_force   (2D: internal-force
    penalty)
    yield        - yield_penalty each time the partner gives up its route because it was blocked
    against      - against_penalty each decision passed opposite to the side the partner was leading
    role tug     - role_tug_per_s dt ramp relu(-a . plan) while the partner leads: a = the learner's
    commanded
                 bar velocity (world, fraction of max speed), plan = the partner's plan direction,
                 ramp from 0 to 1 between role_tug_delay and role_tug_delay + role_tug_ramp seconds
                 of leading (so a short initial resistance is free: "resist a little, then yield")
    role idle    - role_idle_per_s dt ramp relu(role_idle_speed s - a . g) while the partner does
                 not lead (the mirror of the role tug: "wait a little, then take over"): s =
                 slow_near_obstacles (the scripted drivers' speed rule, 0.4-1), g = the unit
                 direction of the progress term's field (the shortest route when the partner does
                 not lead), ramp from 0 to 1 between role_idle_delay and role_idle_delay +
                 role_idle_ramp seconds without a leading partner; off within role_idle_goal_m of
                 the goal (stopping to hold is not idling). Off by default (PLAN Dec 21 00:20).
                 With role_idle_final = 1 the final stretch follows the scripted leader's own rule
                 instead of the cut-off: within GOAL_SLOW (1 m) of the goal g points straight at
                 the goal and the target is scaled by d / GOAL_SLOW; off within GOAL_HOLD (0.08 m)
                 (PLAN Dec 21 04:40).
    hold         + hold_potential (phi' - phi), phi = min(time held still at the goal,
                 success_hold) / success_hold (the env's time_in_goal), phi' = 0 on the terminal
                 decision: a
                 potential-based shaping of the success rule's 2 s hold (off by default)

Critic input (`g`): the learner's obs, the partner's privileged features and last command, and with
`critic_goal` four more numbers the success rule depends on: the bar centre to the goal in the own
bar frame (/ POS_SCALE), that distance capped at 1 m, and time_in_goal / success_hold.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from who_leads.envs.tidycarry import Params, TidyCarryEnv
from who_leads.envs.tidycarry.obs import POS_SCALE, ObsSpace, robot_view
from who_leads.envs.tidycarry.scene import Scene
from who_leads.rolecarry.features import FeatureBuilder, FeatureConfig
from who_leads.rolecarry.partners import (
    GOAL_HOLD,
    GOAL_SLOW,
    LENGTH_SCALE,
    PRIV_DIM,
    RolePartner,
    slow_near_obstacles,
)
from who_leads.rolecarry.routes import DecisionTracker, RouteMap

FAIL_OUTCOMES = ("detach", "drop", "collision")


@dataclass(frozen=True)
class RewardConfig:
    progress_per_m: float = 1.0 / LENGTH_SCALE
    shaping_clip: float = 1.25
    shaping_slack_m: float = 0.003
    success: float = 2.0
    time_per_s: float = 0.01
    contact_per_s: float = 0.1
    fail: float = 1.0
    strain_per_s: float = 0.05
    strain_margin_per_s: float = 0.0
    strain_margin_start: float = 0.65
    yield_penalty: float = 1.0
    against_penalty: float = 1.0
    role_tug_per_s: float = 0.2
    role_tug_delay: float = 1.0
    role_tug_ramp: float = 2.0
    hold_potential: float = 0.0
    proximity_per_s: float = 0.0
    proximity_margin: float = 0.2
    role_idle_per_s: float = 0.0
    role_idle_speed: float = 0.75
    role_idle_delay: float = 1.0
    role_idle_ramp: float = 2.0
    role_idle_goal_m: float = 1.0
    role_idle_final: float = 0.0  # 1 = scripted leader's final-stretch rule (see docstring)
    drag_pay: float = 0.0  # > 0: progress along the partner's direction while it drags
    final_pay: float = 0.0  # > 0: extra pay for the last metre while the partner does not lead

    def to_dict(self) -> dict:
        return asdict(self)


GOAL_PRIV_DIM = 4


def g_dim(obs_dim: int, critic_goal: bool = False) -> int:
    """Critic input: learner obs + partner privileged features + the partner's last world command
    (3) + with critic_goal the bar-centre goal terms (GOAL_PRIV_DIM)."""
    return obs_dim + PRIV_DIM + 3 + (GOAL_PRIV_DIM if critic_goal else 0)


def own_frame(view) -> np.ndarray:
    """(2, 2): rows = the robot's own bar frame axes (x toward the partner, y left) in the world
    plane."""
    x = np.asarray(view.bar_mat[:2, 0], float)
    y = np.asarray(view.bar_mat[:2, 1], float)
    return np.stack((x / max(np.hypot(*x), 1e-9), y / max(np.hypot(*y), 1e-9)))


def _footprint(params: Params) -> np.ndarray:
    """(m,) complex points on the edge of a base footprint, base frame."""
    hl, hw = params.base_length / 2, params.base_width / 2
    s = np.linspace(-1.0, 1.0, 5)
    return np.concatenate((hl + 1j * hw * s, -hl + 1j * hw * s, hl * s + 1j * hw, hl * s - 1j * hw))


def pair_clearance(raw: dict, space: ObsSpace, params: Params) -> float:
    """Smallest distance from the two base footprints and the bar's centre line to any wall or
    obstacle (m; negative when inside)."""
    pts = [_footprint(params) * np.exp(1j * yaw) + (x + 1j * y) for x, y, yaw in raw["robot_pose"]]
    c = complex(*raw["bar_pos"][:2])
    ax = complex(*raw["bar_mat"][:2, 0])
    pts.append(c + ax * np.linspace(-params.bar_length / 2, params.bar_length / 2, 9))
    return float(space.distances(np.concatenate(pts)).min())


class CarryEpisode:
    """Learner seat + scripted partner + reward bookkeeping on one env.

    reset(scene, routes, seat) -> obs; step(learner action) -> (obs, reward, terminated, truncated,
    info). `g()` gives the critic input for the current obs; `role_target()` the partner's (a, e)
    label."""

    def __init__(
        self,
        partner: RolePartner,
        params: Params | None = None,
        reward: RewardConfig | None = None,
        features: FeatureConfig | None = None,
        record: bool = False,
        critic_goal: bool = False,
    ):
        self.params = params or Params()
        self.env = TidyCarryEnv("T1", self.params, record=record)
        self.partner = partner
        self.reward_cfg = reward or RewardConfig()
        self.features = FeatureBuilder(self.params, features)
        self.obs: np.ndarray | None = None
        self.critic_goal = critic_goal

    @property
    def obs_dim(self) -> int:
        return self.features.obs_dim

    def reset(self, scene: Scene, routes: RouteMap, seat: int) -> np.ndarray:
        self.seat, self.routes = seat, routes
        self.tracker = DecisionTracker(routes)
        self.env.task = scene.task
        _, info = self.env.reset(scene=scene)
        raw = self.env.raw_state()
        self.tracker.update(raw["bar_pos"])
        self.partner.reset(routes, self.tracker, 1 - seat)
        self.features.reset(scene)
        self.space = ObsSpace.from_scene(scene) if self.reward_cfg.proximity_per_s else None
        self.view = robot_view(raw, seat)
        self.pview = robot_view(raw, 1 - seat)
        self.obs = self.features.observe(self.view)
        self._fid = None
        self._prev_geo = 0.0
        self._prev_bar = np.asarray(raw["bar_pos"][:2], float)
        self.partner_cmd = np.zeros(3)
        self.time_in_goal = 0.0
        self.stats = dict(
            ret=0.0,
            progress=0.0,
            tug=0.0,
            strain=0.0,
            strain_margin=0.0,
            yields=0,
            against=0,
            flips=0,
            lead_s=0.0,
            role_tug=0.0,
            role_idle=0.0,
            decisions=0,
        )
        self.prev_partner_yields = 0
        self._idle_t = 0.0  # s since the partner last led
        return self.obs

    def g(self) -> np.ndarray:
        frame = own_frame(self.view)
        cmd = np.concatenate((frame @ self.partner.last_cmd[:2], self.partner.last_cmd[2:]))
        parts = [self.obs, self.partner.priv(frame), cmd]
        if self.critic_goal:
            d = np.asarray(self.view.goal, float) - np.asarray(self.view.bar_pos[:2], float)
            dist = float(np.hypot(*d))
            parts.append(
                np.array(
                    (
                        *(frame @ d / POS_SCALE),
                        min(dist, 1.0),
                        min(self.time_in_goal, self.params.success_hold) / self.params.success_hold,
                    )
                )
            )
        return np.concatenate(parts).astype(np.float32)

    def role_target(self) -> np.ndarray:
        return self.partner.role_target().astype(np.float32)

    def step(self, action) -> tuple[np.ndarray, float, bool, bool, dict]:
        cfg, p = self.reward_cfg, self.params
        dt = p.decision_dt
        a_learner = np.clip(np.asarray(action, float), -1.0, 1.0)
        a_partner = self.partner.act(self.pview)
        lead_before = self.partner.leading()
        plan = self.partner.plan_dir.copy()
        lead_t = self.partner.lead_t
        side_before, j_before = self.partner.side, self.tracker.current
        intent_before = self.partner.has_intent and j_before >= 0
        actions = np.zeros((2, 3))
        actions[self.seat] = a_learner
        actions[1 - self.seat] = a_partner
        _, _, term, trunc, info = self.env.step(actions)
        raw = self.env.raw_state()
        bar = np.asarray(raw["bar_pos"][:2], float)
        passed = self.tracker.update(raw["bar_pos"])
        self.view = robot_view(raw, self.seat)
        self.pview = robot_view(raw, 1 - self.seat)

        # --- reward ------------------------------------------------------------------------------
        r = 0.0
        fid = self.partner.shaping_fid
        geo = self.routes.value(bar, fid)
        if fid != self._fid:  # new target route: reset the baseline
            self._prev_geo, self._fid = geo, fid
        dphi = self._prev_geo - geo
        if cfg.drag_pay > 0.0 and lead_before and self.partner.drifting:
            dphi = cfg.drag_pay * float((bar - self._prev_bar) @ plan)
        lim = cfg.shaping_clip * float(np.hypot(*(bar - self._prev_bar))) + cfg.shaping_slack_m
        dphi = max(min(dphi, lim), -lim)
        r += cfg.progress_per_m * dphi
        if cfg.final_pay > 0.0 and not lead_before:
            goal = self.routes.scene.goal
            r += cfg.final_pay * (
                max(0.0, 1.0 - math.dist(bar, goal))
                - max(0.0, 1.0 - math.dist(self._prev_bar, goal))
            )
        self._prev_geo, self._prev_bar = geo, bar
        outcome = info["outcome"]
        if outcome == "success":
            r += cfg.success
        if outcome in FAIL_OUTCOMES:
            r -= cfg.fail
        hold = p.success_hold
        tig = float(info.get("time_in_goal", 0.0))
        if cfg.hold_potential:
            phi_old = min(self.time_in_goal, hold) / hold
            phi_new = 0.0 if term else min(tig, hold) / hold
            r += cfg.hold_potential * (phi_new - phi_old)
        self.time_in_goal = tig
        r -= cfg.time_per_s * dt
        if self.space is not None:
            clr = pair_clearance(raw, self.space, p)
            r -= cfg.proximity_per_s * dt * max(0.0, 1.0 - clr / cfg.proximity_margin)
        if info["bumped"]:
            r -= cfg.contact_per_s * dt
        f_h = float(np.hypot(*info["wrench"][self.seat, :2]))
        strain = f_h / p.detach_force
        r -= cfg.strain_per_s * dt * strain
        strain_margin = 0.0
        if cfg.strain_margin_per_s > 0.0:
            peak_w = info.get("peak_wrench_norm")
            f3 = (
                float(peak_w[self.seat, 0])
                if peak_w is not None
                else float(np.linalg.norm(info["wrench"][self.seat, :3]))
            )
            span_m = max(1.0 - cfg.strain_margin_start, 1e-6)
            excess = max(0.0, (f3 / p.detach_force - cfg.strain_margin_start) / span_m)
            strain_margin = excess * excess
            r -= cfg.strain_margin_per_s * dt * strain_margin
        forced = self.partner.n_yield - self.prev_partner_yields
        self.prev_partner_yields = self.partner.n_yield
        r -= cfg.yield_penalty * forced
        against = sum(
            1
            for j in passed
            if intent_before and j == j_before and self.tracker.sides[j] != side_before
        )
        r -= cfg.against_penalty * against
        a_world = self._learner_world_cmd(a_learner)
        tug = 0.0
        if lead_before and cfg.role_tug_per_s > 0:
            ramp = min(max((lead_t - cfg.role_tug_delay) / max(cfg.role_tug_ramp, 1e-9), 0.0), 1.0)
            tug = max(0.0, -float(a_world @ plan)) * ramp
            r -= cfg.role_tug_per_s * dt * tug
        self._idle_t = 0.0 if lead_before else self._idle_t + dt
        idle = 0.0
        d_goal = math.dist(bar, self.routes.scene.goal)
        final = cfg.role_idle_final > 0
        if (
            cfg.role_idle_per_s > 0
            and not lead_before
            and (d_goal >= GOAL_HOLD if final else d_goal >= cfg.role_idle_goal_m)
        ):
            span = max(cfg.role_idle_ramp, 1e-9)
            ramp = min(max((self._idle_t - cfg.role_idle_delay) / span, 0.0), 1.0)
            g_dir = self.routes.direction(bar, fid)
            target = cfg.role_idle_speed * slow_near_obstacles(self.routes, bar)
            final_scale = 1.0
            if final and d_goal < GOAL_SLOW:  # as the scripted leader: straight in, slowing down
                g_dir = np.subtract(self.routes.scene.goal, bar) / d_goal
                target = cfg.role_idle_speed * d_goal / GOAL_SLOW
                final_scale = cfg.role_idle_final
            idle = max(0.0, target - float(a_world @ g_dir)) * ramp * final_scale
            r -= cfg.role_idle_per_s * dt * idle

        #  --- bookkeeping
        # ---------------------------------------------------------------------------
        s = self.stats
        s["ret"] += r
        s["progress"] += dphi
        s["tug"] += max(0.0, -float(a_world @ self.partner.last_cmd[:2]))
        s["strain"] += strain
        s["strain_margin"] += strain_margin
        s["yields"] += forced
        s["against"] += against
        s["flips"] = self.partner.n_flip
        s["lead_s"] += dt if lead_before else 0.0
        s["role_tug"] += tug
        s["role_idle"] += idle
        s["decisions"] += 1
        self.obs = self.features.observe(self.view)
        info = dict(
            info,
            seat=self.seat,
            learner_world_cmd=a_world,
            partner_world_cmd=self.partner.last_cmd,
            plan_dir=plan,
            partner_leading=lead_before,
            partner_lead_t=lead_t,
        )
        return self.obs, r, bool(term), bool(trunc), info

    def _learner_world_cmd(self, a: np.ndarray) -> np.ndarray:
        """The learner's commanded bar velocity in the world plane (fraction of max speed)."""
        frame = own_frame(self.view)
        return a[0] * frame[0] + a[1] * frame[1]

    def episode_summary(self, info: dict) -> dict:
        s = dict(self.stats)
        n = max(s["decisions"], 1)
        return {
            "task": self.env.scene.task,
            "outcome": info["outcome"],
            "success": info["outcome"] == "success",
            "time": info["time"],
            "return": s["ret"],
            "touch_count": info["touch_count"],
            "collision_count": info["collision_count"],
            "contact_time": info["contact_time"],
            "tug": s["tug"] / n,
            "strain": s["strain"] / n,
            "strain_margin": s["strain_margin"] / n,
            "yields": s["yields"],
            "against": s["against"],
            "flips": s["flips"],
            "lead_share": s["lead_s"] / max(info["time"], 1e-9),
            "role_tug": s["role_tug"] / n,
            "role_idle": s["role_idle"] / n,
            "decisions_passed": int((self.tracker.sides != 0).sum()),
            "n_decisions": self.routes.n_decisions,
            "seat": self.seat,
        }


def nan_if_empty(x) -> float:
    return float(np.mean(x)) if len(x) else math.nan
