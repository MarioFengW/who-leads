"""Evaluation episodes and metrics (2D zsc-carry g5b_role_eval / g5b_adapt_eval,
docs/rolecarry/EVAL.md).

Always on the spec's rules (Params() defaults: collisions end the episode, wrist noise, 4 m obstacle
range) and on fixed test scenes (`test_scenes(task, n, key)`): key 0 is the team's official test set
(final numbers only); key 1 is ours for validation / checkpoint selection. Training never sees
either (bank seeds are far below the test seeds).

An episode puts a *subject* (anything with reset(scene) / act(view)) in `seat` and a partner in the
other seat: either another agent (`partner_agent`) or a scripted EvalRolePartner (`role`), which
also provides the labels the role metrics need (leading, plan direction, time leading, role target).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from who_leads.envs.tidycarry import Params, TidyCarryEnv
from who_leads.envs.tidycarry.obs import robot_view
from who_leads.envs.tidycarry.replay import make_replay
from who_leads.envs.tidycarry.scene import Scene
from who_leads.rolecarry.partners import (
    ASSIST,
    EFFICIENT,
    HESIT,
    LEADER,
    PASSIVE,
    STEER,
    TESTING,
    VAL_TIERS,
    EvalRolePartner,
)
from who_leads.rolecarry.routes import DecisionTracker, RouteMap

# E1 fixed roles and E2 switches (2D names)
FIXED = {
    "leader_eff": (LEADER, EFFICIENT, None),
    "leader_test": (LEADER, TESTING, None),
    "steer_cont": (STEER, TESTING, "cont"),
    "steer_tap": (STEER, TESTING, "tap"),
    "assist": (ASSIST, EFFICIENT, None),
    "passive": (PASSIVE, EFFICIENT, None),
    "hesit": (HESIT, EFFICIENT, None),
    # one-axis names (the "axis" pool): leaders of different strength, and a follower
    "leader_strong": (LEADER, TESTING, "strong"),
    "leader_weak": (STEER, TESTING, "cont"),
    "leader_tap": (STEER, TESTING, "tap"),
    "follower": (PASSIVE, EFFICIENT, None),
}
SWITCH = (
    "leader>passive",
    "passive>leader",
    "leader>steer",
    "steer>passive",
    "assist>leader",
    "leader>assist",
    "leader>mind",
    "leader>follower",
    "follower>leader",
)
# the default role sets of the one-axis evaluation, and of the 2D four-cell evaluation
AXIS_FIXED = ("leader_strong", "leader_weak", "leader_tap", "follower", "hesit")
AXIS_SWITCH = ("leader>follower", "follower>leader", "leader>mind")
QUAD_FIXED = ("leader_eff", "leader_test", "steer_cont", "steer_tap", "assist", "passive", "hesit")
QUAD_SWITCH = SWITCH[:7]
NAME2FAM = {
    "leader": LEADER,
    "steer": STEER,
    "assist": ASSIST,
    "passive": PASSIVE,
    "follower": PASSIVE,
    "hesit": HESIT,
}
WINDOWS = ((0.0, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, math.inf))  # s since the partner began leading
FOLLOW_VARIANTS = {"base": {}, "weak": {"gain": 0.6}, "tap_slow": {"tap": (0.35, (1.5, 3.0))}}


@dataclass
class RoleScenario:
    fam_a: int
    route: int
    style_a: str | None = None
    fam_b: int | str | None = None
    style_b: str | None = None
    t_switch: tuple[float, float] = (15.0, 35.0)  # s (2D: steps 150-350)


def scenario(name: str) -> RoleScenario:
    if name in FIXED:
        f, r, s = FIXED[name]
        return RoleScenario(f, r, s)
    a, b = name.split(">")
    return RoleScenario(
        NAME2FAM[a],
        TESTING if a != "passive" else EFFICIENT,
        "tap" if a == "steer" else None,
        "mind" if b == "mind" else NAME2FAM[b],
        "tap" if b == "steer" else None,
    )


def run_episode(
    scene: Scene,
    routes: RouteMap,
    seat: int,
    subject,
    *,
    partner_agent=None,
    role: RoleScenario | None = None,
    tier: str = "train",
    rng_seed: int = 0,
    forced_sides: dict[int, float] | None = None,
    partner_overrides: dict | None = None,
    record: bool = False,
    agents_names=("subject", "partner"),
    leader_ctl: str = "v7",
) -> dict:
    """One evaluation episode; returns the metrics dict (and the replay if `record`)."""
    p = Params()
    env = TidyCarryEnv(scene.task, p, record=record)
    env.reset(scene=scene)
    raw = env.raw_state()
    tracker = DecisionTracker(routes)
    tracker.update(raw["bar_pos"])
    rng = np.random.default_rng([rng_seed, 31])
    scripted = None
    if partner_agent is None:
        scripted = EvalRolePartner(rng, p, tier, leader_ctl=leader_ctl)
        scripted.reset(routes, tracker, 1 - seat)
        r = role or scenario("leader_eff")
        t_sw = math.inf if r.fam_b is None else float(rng.uniform(*r.t_switch))
        t_back = math.inf
        if r.fam_b is not None and tier in VAL_TIERS:
            t_back = t_sw + float(rng.uniform(1.5, 3.0))
        if r.fam_b is not None and tier == "test":
            t_back = t_sw + float(rng.uniform(0.5, 1.5))
        scripted.setup(
            r.fam_a,
            r.route,
            r.style_a,
            r.fam_b,
            t_sw,
            r.style_b,
            t_back,
            forced_sides=forced_sides,
            **(partner_overrides or {}),
        )
    else:
        partner_agent.reset(scene)
    subject.reset(scene)
    m = _Metrics(p, routes)
    out = None
    head = hasattr(subject, "role") and getattr(getattr(subject, "actor", None), "aux_dim", 0) > 0
    while True:
        sv, pv = robot_view(raw, seat), robot_view(raw, 1 - seat)
        a_s = subject.act(sv)
        if scripted is not None:
            a_p = scripted.act(pv)
        else:
            a_p = partner_agent.act(pv)
        actions = np.zeros((2, 3))
        actions[seat], actions[1 - seat] = a_s, a_p
        prev_bar = np.asarray(raw["bar_pos"][:2], float).copy()
        _, _, term, trunc, info = env.step(actions)
        raw = env.raw_state()
        tracker.update(raw["bar_pos"])
        m.update(sv, pv, a_s, a_p, prev_bar, raw, info, scripted, subject.role() if head else None)
        if term or trunc:
            out = m.summary(info, scripted, tracker, seat)
            break
    if record:
        out["replay"] = make_replay(env, agents_names if seat == 0 else agents_names[::-1])
    return out


def world_cmd(view, a) -> np.ndarray:
    x, y = view.bar_mat[:2, 0], view.bar_mat[:2, 1]
    return float(a[0]) * x + float(a[1]) * y


class _Metrics:
    """Per-episode accumulators (2D Quality + role metrics)."""

    def __init__(self, params: Params, routes: RouteMap):
        self.p, self.routes = params, routes
        self.n = 0
        self.tug = self.tug_frac = self.strain = self.path = self.jerk = self.jitter = 0.0
        self.w_s = self.w_p = 0.0
        self.dis = self.fol = self.gb = self.gbn = 0.0
        self.res = np.zeros(len(WINDOWS))
        self.cnt = np.zeros(len(WINDOWS))
        self.head_err, self.head_n = np.zeros(2), 0
        self.lat = self.head_lat = math.nan
        self.run = 0
        self.prev_v = None
        self.prev_a = None

    def update(self, sv, pv, a_s, a_p, prev_bar, raw, info, scripted, r_hat):
        p = self.p
        dt = info["step_dt"]
        ws, wp = world_cmd(sv, a_s), world_cmd(pv, a_p)
        bar = np.asarray(raw["bar_pos"][:2], float)
        v = (bar - prev_bar) / max(dt, 1e-9) / p.max_speed  # bar velocity, fraction of max speed
        self.n += 1
        self.tug += max(0.0, -float(ws @ wp))
        both = np.hypot(*ws) > 0.2 and np.hypot(*wp) > 0.2
        cos = float(ws @ wp) / max(float(np.hypot(*ws) * np.hypot(*wp)), 1e-9)
        self.tug_frac += float(both and cos < -0.5)
        self.strain += (
            float(np.hypot(*info["wrench"][0, :2]) + np.hypot(*info["wrench"][1, :2])) / 2
        )
        self.path += float(np.hypot(*(bar - prev_bar)))
        if self.prev_v is not None:
            self.jerk += float(np.hypot(*(v - self.prev_v)))
        if self.prev_a is not None:
            self.jitter += float(np.linalg.norm(np.asarray(a_s) - self.prev_a))
        self.prev_v, self.prev_a = v, np.asarray(a_s, float)
        self.w_s += max(0.0, float(ws @ v))
        self.w_p += max(0.0, float(wp @ v))
        if scripted is None:
            return
        gdir = self.routes.direction(bar, 0)
        plan = scripted.plan_dir
        lead = scripted.leading() and float(np.hypot(*plan)) > 0.5
        vn = v / max(float(np.hypot(*v)), 1e-9)
        moving = float(np.hypot(*v)) > 0.02
        differ = lead and float(plan @ gdir) < 0.707
        follows = moving and float(vn @ plan) > float(vn @ gdir)
        self.dis += float(differ and moving)
        self.fol += float(differ and follows)
        if lead and follows:
            self.gb += float(ws @ gdir)
            self.gbn += 1
        if lead:
            resist = max(0.0, -float(ws @ plan))
            for k, (lo, hi) in enumerate(WINDOWS):
                if lo < scripted.lead_t <= hi:
                    self.res[k] += resist
                    self.cnt[k] += 1
        tgt = scripted.role_target()
        if r_hat is not None:
            r_hat = np.asarray(r_hat)
            err = np.zeros(2)
            err[: len(r_hat)] = np.abs(r_hat - tgt[: len(r_hat)])
            self.head_err += err
            self.head_n += 1
        fam_b = getattr(scripted, "fam_b", None)
        if fam_b is not None and getattr(scripted, "switched", False) and math.isnan(self.lat):
            fb = LEADER if fam_b == "mind" else fam_b
            if fb in (LEADER, STEER):
                ok = float(vn @ plan) > 0.7 and moving
            elif fb == PASSIVE:
                ok = float(ws @ gdir) > 0.5
            else:
                ok = float(ws @ gdir) > 0.3
            self.run = self.run + 1 if ok else 0
            need = max(1, round(0.5 / p.decision_dt))  # 2D: 5 steps = 0.5 s
            if self.run >= need:
                self.lat = scripted.t - scripted.t_switch - need * p.decision_dt
        if (
            r_hat is not None
            and fam_b is not None
            and getattr(scripted, "switched", False)
            and math.isnan(self.head_lat)
            and abs(float(r_hat[0]) - tgt[0]) < 0.25
        ):
            self.head_lat = scripted.t - scripted.t_switch

    def summary(self, info, scripted, tracker: DecisionTracker, seat: int) -> dict:
        n = max(self.n, 1)
        geo0 = self.routes.start_cost
        out = {
            "outcome": info["outcome"],
            "success": info["outcome"] == "success",
            "time": info["time"],
            "touch_count": info["touch_count"],
            "collision_count": info["collision_count"],
            "contact_time": info["contact_time"],
            "seat": seat,
            "tug": self.tug / n,
            "tug_frac": self.tug_frac / n,
            "strain_n": self.strain / n,
            "jerk": self.jerk / n,
            "jitter": self.jitter / n,
            "path_ratio": self.path / geo0
            if info["outcome"] == "success" and geo0 > 0
            else math.nan,
            "effort_share": self.w_s / max(self.w_s + self.w_p, 1e-9),
            "sides": tracker.sides.tolist(),
        }
        if scripted is not None:
            out.update(
                dis=self.dis,
                fol=self.fol,
                gb=self.gb,
                gbn=self.gbn,
                res=self.res.tolist(),
                cnt=self.cnt.tolist(),
                latency=self.lat,
                head_latency=self.head_lat,
                head_err=(self.head_err / max(self.head_n, 1)).tolist() if self.head_n else None,
                partner_yields=scripted.n_yield,
            )
        return out


def aggregate(eps: list[dict]) -> dict:
    """Mean metrics over episodes (role metrics pooled over steps as in 2D)."""

    def mean(key, only_success=False):
        xs = [
            e[key]
            for e in eps
            if (not only_success or e["success"])
            and e.get(key) is not None
            and not (isinstance(e[key], float) and math.isnan(e[key]))
        ]
        return round(float(np.mean(xs)), 4) if xs else None

    out = {"n": len(eps)}
    for o in ("success", "detach", "collision", "drop", "timeout"):
        out[o] = round(float(np.mean([e["outcome"] == o for e in eps])), 4) if eps else None
    out.update(
        time_success=mean("time", True),
        touch_count=mean("touch_count"),
        contact_time=mean("contact_time"),
        tug=mean("tug"),
        tug_frac=mean("tug_frac"),
        strain_n=mean("strain_n"),
        jerk=mean("jerk"),
        jitter=mean("jitter"),
        path_ratio=mean("path_ratio", True),
        effort_share=mean("effort_share"),
    )
    if eps and "dis" in eps[0]:
        dis = sum(e["dis"] for e in eps)
        gbn = sum(e["gbn"] for e in eps)
        out["partner_auth"] = round(sum(e["fol"] for e in eps) / dis, 4) if dis > 0 else None
        out["goal_bias"] = round(sum(e["gb"] for e in eps) / gbn, 4) if gbn > 0 else None
        res = np.sum([e["res"] for e in eps], 0)
        cnt = np.sum([e["cnt"] for e in eps], 0)
        out["resist_by_lead_time"] = [
            round(float(r / c), 4) if c > 0 else None for r, c in zip(res, cnt, strict=True)
        ]
        lats = [e["latency"] for e in eps if not math.isnan(e["latency"])]
        out["latency_median_s"] = round(float(np.median(lats)), 3) if lats else None
        out["latency_found"] = round(len(lats) / len(eps), 4)
        heads = [e["head_err"] for e in eps if e.get("head_err") is not None]
        if heads:
            out["head_mae"] = [round(float(x), 4) for x in np.mean(heads, 0)]
            hl = [e["head_latency"] for e in eps if not math.isnan(e["head_latency"])]
            out["head_latency_median_s"] = round(float(np.median(hl)), 3) if hl else None
    return out


def follow_pair_outcome(sides_a: list[float], sides_b: list[float], j: int, side_a: float) -> str:
    """Paired follow test at decision j: episode a insisted on side_a, episode b on -side_a."""
    sa, sb = sides_a[j], sides_b[j]
    if sa == 0 or sb == 0:
        return "stuck"
    if sa == side_a and sb == -side_a:
        return "follow"
    if sa == sb:
        return "ignore"
    return "anti"
