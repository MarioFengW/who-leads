"""Scripted partners on the 2D role map, ported from zsc-carry's `HumanPlayer` / `RolePlayer` (v7)
to the TidyCarry robot: one partner drives one robot through its velocity actions.

Role map (docs/rolecarry/RECIPE.md): a partner's *authority* a (how much it decides the direction)
and *effort* e (how much of the carrying it does) are drawn independently, so neither the force it
puts in nor any one scripted type tells the learner who leads. Every episode is a sequence of role
*segments*:

  family   share  a        e / how the effort shows                       behaviour (mode)
  LEADER   0.30   0.6-1    intent speed 0.6-1.0                           lead its route; a >= 0.8
  never yields,
                                                                          else yields after 2-6 s
                                                                          blocked
  STEER    0.20   0.6-1    half: steady slow intent 0.15-0.5; half: full  lead, same routes /
  patience
                           speed taps, period 0.4-1.2 s, on 15-50 %
  ASSIST   0.15   0-0.3    follows the bar's motion at speed 0.6-1.0      follow, never takes over
  PASSIVE  0.20   0        no intent (only gives way to the bar's pull)   stall; half take over (->
  LEADER)
                                                                          after 5-25 s, half never
  HESIT    0.15   0.3-0.6  0.3-1.0, push / pause                          hesitate; yields after
  0.5-2 s

Routes of leading families: efficient (the shorter side at each decision) 40 %, testing (a random
side at every decision, may need doubling back) 40 %, off-goal drag 20 % (one of 5 directions in the
trip frame for 4-20 s, then half carry on, half go silent). Changes of mind: 25 % of leading
decisions flip the side at a geometric phase PRE / MID / POST (the evaluation's definitions, scaled
to metres). Switches: at every new decision 50 % re-draw the role; every segment lasts 3-60 s
(log-uniform), then 70 % re-draw the family, 30 % keep it and change their mind. 20 % of episodes
keep one role throughout.

What changed for the 3D robot (each choice is listed in docs/rolecarry/PORTING.md):
- Actions are velocities, not forces, and the wrists tolerate about 2 cm of disagreement, so a
  partner drives through a Driver (driver.py): its *wish* (a key press = intent speed x one of 8
  world directions, like arrow keys on a top-down view) is smoothed, then mixed with following the
  bar: command = (1 - c) x smoothed wish + c x the bar's velocity + a small correction toward the
  bar's pull. c is drawn per family (LEADER 0.05-0.3, STEER 0.3-0.8, ASSIST 0.6-1, PASSIVE 0.85-1,
  HESIT 0.3-0.7; 1 after a yield). A partner that presses no key "goes with the bar" (its wish is
  the bar's velocity), except PASSIVE, whose wish is to stand still: a heavy, lazy follower, the 3D
  version of the 2D dead weight (a velocity servo that never gives way would be a wall: 65 N > the
  22 N grip). Reaction delay and wrong keys apply to the wish, not to the following (a robot
  reflex).
- A leader also turns the bar toward its direction of travel (lengthwise, the narrow way through
  gaps); a follower follows the bar's turning.
- Times are in seconds (2D steps were 0.1 s); lengths are scaled by LENGTH_SCALE = 3.6 (bar 1.8 m /
  rod 0.5).

Partners are map-aware scripts (they read the route fields and the bar's world state); they are not
the policy under test, so this is allowed. The labels (role_target, leading, plan_dir, lead_t, priv)
are for training only: the critic, the role head's targets and the reward.
"""

from __future__ import annotations

import math

import numpy as np

from who_leads.envs.tidycarry.obs import RobotView
from who_leads.envs.tidycarry.params import Params
from who_leads.rolecarry.driver import Driver
from who_leads.rolecarry.routes import DecisionTracker, RouteMap

LEAD, FOLLOW, HES, STALL = range(4)
LEADER, STEER, ASSIST, PASSIVE, HESIT = range(5)
FAM_NAMES = ("leader", "steer", "assist", "passive", "hesit")
FAM_P = (0.30, 0.20, 0.15, 0.20, 0.15)  # "quad" pool (2D v7, the four role-map cells + hesitant)
# Pools (`RolePartner(pool=...)`):
#   "axis"   one axis, who decides: leaders 0.5 (half strong: intent 0.6-1 steady; half weak: steady
#            0.15-0.5 or full-speed taps on 15-50 %), followers 0.35 (lazy followers, half take over
#            after 5-25 s), hesitant 0.15. Leaders vary in how strongly they show their intent.
#   "binary" the control: leaders always at full strength, steady; followers and hesitant as in
#            "axis".
#   "quad"   the 2D v7 pool (FAM_P over leader / steer / assist / passive / hesitant).
POOLS = ("axis", "binary", "quad", "passive", "leaders")  # last two: diagnostics only
# How a leading partner turns its route into a wish (`RolePartner(leader_ctl=...)`):
#   "v7"  as ported from 2D: the wish is one of 8 key directions (nearest to the route direction)
#         and the final stretch after the last decision goes straight at the goal.
#   "geo" geo's controller (agents.RouteAgent, Dec 20 decision 16:05): the wish follows the route
#         direction continuously and goes straight at the goal only within GOAL_SLOW of it. The
#         role variables stay as they are: which route / side (the intent), intent speed and taps
#         (strength), following share c, patience and the timing of switches. Reason: the leader
#         bisection of Dec 19 (SUMMARY D) found the 8-key wish to be the largest controller cost
#         (a key can point 22.5 degrees off the route next to an obstacle), a modelling artefact,
#         not part of a role.
LEADER_CTLS = ("v7", "geo")
POOL_LEAD, POOL_FOLLOW, POOL_HES = 0.5, 0.35, 0.15
EFFICIENT, TESTING, DRAG = range(3)
ROUTE_P = (0.4, 0.4, 0.2)
INF = math.inf
LENGTH_SCALE = 3.6  # 3D metres per 2D unit (bar 1.8 m / rod 0.5)
#  off-goal drag directions in the trip frame (lateral r, along u): right, left, back, back-left,
# back-right
DRIFT_DIRS = ((1.0, 0.0), (-1.0, 0.0), (0.0, -1.0), (-0.7071, -0.7071), (0.7071, -0.7071))
STUCK_SPEED = 0.15  # m/s of progress along the own route below which a leader counts as blocked
MOVING_SPEED = 0.10  # m/s of bar speed above which a follower sees motion
VEL_TAU = 0.28  # s, follower's velocity average (2D: 0.7 decay per 0.1 s step)
PRESS_EVERY = 0.1  # s, a hesitant partner redraws press / no press at this period
#  lengthwise alignment of a leading script (turn per rad of error, cap). Off: with a follower that
# only
#  follows, a one-sided turn lags and swings the follower's end into posts (tuning notes in
# PORTING.md)
ALIGN_GAIN, ALIGN_MAX = 0.0, 0.4
DRAG_STOP_AHEAD = 0.10  # m along the drag at which drag_stop tests "is it leading closer?"
CLEAR_FULL = 0.6  # m of clearance from which a scripted driver goes full speed
GOAL_SLOW, GOAL_HOLD = (
    1.0,
    0.08,
)  # m: a leader slows down within GOAL_SLOW of the goal, stops within GOAL_HOLD
PRIV_DIM = 18

KEY_DIRS = np.array([(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)])

# per-family following share c (new in 3D, see Driver)
COMPLIANCE = {
    LEADER: (0.05, 0.3),
    STEER: (0.3, 0.8),
    ASSIST: (0.6, 1.0),
    PASSIVE: (0.85, 1.0),
    HESIT: (0.3, 0.7),
}

#  training style (2D BASE, re-timed): delay 0-5 steps -> 0-0.5 s; wrong keys 0.02 per 0.1 s step ->
# 0.2 / s,
# each 1-3 steps -> 0.1-0.3 s; hesitation period 6-15 steps -> 0.6-1.5 s, duty 0.5
TRAIN_STYLE = dict(
    delay=(0.0, 0.5),
    noise_rate=0.2,
    noise_len=(0.1, 0.3),
    hes_period=(0.6, 1.5),
    hes_duty=0.5,
    keys=True,
)


def slow_near_obstacles(routes: RouteMap, bar_xy) -> float:
    """Speed factor of a scripted driver: 0.4 at the edge of the free cells, 1 from CLEAR_FULL m
    inside."""
    return float(np.clip(0.4 + 0.6 * routes.clearance(bar_xy) / CLEAR_FULL, 0.4, 1.0))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else np.zeros(2)


class RolePartner:
    """One scripted partner (one env, one seat). `reset(...)` at the episode start, then once per
    decision `act(view)` -> the robot's action (vx, vy, turn) in its own bar frame.

    The caller updates the shared DecisionTracker with the bar position before calling act()."""

    def __init__(
        self,
        rng: np.random.Generator,
        params: Params | None = None,
        p_single: float = 0.2,
        dwell: tuple[float, float] = (3.0, 60.0),
        p_redraw_dec: float = 0.5,
        p_mind: float = 0.25,
        pool: str = "axis",
        style: dict | None = None,
        p_dead_end: float = 0.0,
        dead_end_after: tuple[float, float] = (0.0, 20.0),
        leader_ctl: str = "v7",
        p_takeover: float = 0.5,
        p_orient: float = 0.0,
        smooth_switch: bool = False,
        p_drag_takeover: float = 0.0,
        drag_stop: float = 0.0,
    ):
        self.rng = rng
        if leader_ctl not in LEADER_CTLS:
            raise ValueError(f"leader_ctl must be one of {LEADER_CTLS}")
        self.leader_ctl = leader_ctl
        #  2D v7b (open fix, off by default): in p_dead_end of the episodes the partner turns
        # passive at a
        #  time drawn from dead_end_after (s) and stays passive to the end (no takeover, no more
        # switches)
        self.p_dead_end, self.dead_end_after = p_dead_end, dead_end_after
        #  share of passive partners that take the lead after 5-25 s (0.5 = the 2D pool; 0 = no
        # rescue for a learner that waits, PLAN Dec 21 00:20)
        self.p_takeover = p_takeover
        #  Phase-3 partner realism flags (all off by default so legacy behaviour is bit-for-bit
        # identical; PLAN Dec 21 17:31)
        self.p_orient = p_orient
        self.smooth_switch = smooth_switch
        self.p_drag_takeover = p_drag_takeover
        #  P5G (PLAN Dec 23 12:16): a drag ends once the bar's clearance is below drag_stop (m) and
        # the drag leads closer to the obstacle, as a person who sees it would stop (0 = off)
        self.drag_stop = drag_stop
        if pool not in POOLS:
            raise ValueError(f"pool must be one of {POOLS}")
        self.pool = pool
        self.params = params or Params()
        self.dt = self.params.decision_dt
        self.p_single, self.dwell, self.p_redraw_dec, self.p_mind = (
            p_single,
            dwell,
            p_redraw_dec,
            p_mind,
        )
        self.style = dict(TRAIN_STYLE, **(style or {}))

    # ------------------------------------------------------------------ helpers
    def _u(self, lo: float, hi: float) -> float:
        return float(lo + (hi - lo) * self.rng.random())

    def _sign(self) -> float:
        return -1.0 if self.rng.random() < 0.5 else 1.0

    def _steps(self, seconds: float) -> int:
        return max(0, int(round(seconds / self.dt)))

    def _trip(self, v) -> np.ndarray:
        """Trip-frame (lateral, along) vector -> world."""
        return v[0] * self.routes.r + v[1] * self.routes.u

    # ------------------------------------------------------------------ episode
    def reset(self, routes: RouteMap, tracker: DecisionTracker, seat: int) -> None:
        self.routes, self.tracker, self.seat = routes, tracker, seat
        st = self.style
        self.t = 0.0
        self.delay = self._steps(self._u(*st["delay"]))
        self.buf = [None] * (self.delay + 1)  # (wish velocity, wish turn, pressing), newest first
        self.driver = Driver(self.params)
        self.noise_left = 0.0
        self.noise_dir = np.zeros(2)
        self.cur_j = -2
        self.mode, self.side, self.has_intent = FOLLOW, 1.0, False
        self.counter, self.idle, self.hes_t = 0.0, 0.0, 0.0
        self.prev_geo, self.started = 0.0, False
        self.vel_ema = np.zeros(2)
        self.omega_ema = 0.0
        self.hes_press, self.hes_left = False, 0
        self.n_yield, self.n_flip = 0, 0
        self.lead_t = 0.0
        self.plan_dir = np.zeros(2)
        self.shaping_fid = 0
        self.patience, self.impatience = INF, INF
        self.hes_period = self._u(*st["hes_period"])
        self.hes_duty = st["hes_duty"]
        self.tap, self.tap_period, self.tap_ph = 0.0, 1.0, self._u(0, 100)
        self.drift_t0, self.drift_len, self.drift_dir, self.drift_silent = (
            INF,
            0.0,
            np.zeros(2),
            False,
        )
        self.drifting, self.silent = False, False
        self.fam, self.ra, self.re, self.gain, self.comp = PASSIVE, 0.0, 0.0, 1.0, 0.5
        self.route, self.seg_end, self.takeover_t = EFFICIENT, INF, INF
        self.single = self.rng.random() < self.p_single
        self.t_dead = (
            self._u(*self.dead_end_after)
            if self.p_dead_end > 0 and self.rng.random() < self.p_dead_end
            else INF
        )
        self.dead = False
        self.init_role = True
        self.mind_j, self.mind_phase, self.mind_p0, self.mind_side0, self.flipped = (
            -9,
            1,
            math.nan,
            1.0,
            False,
        )
        self.last_cmd = np.zeros(3)  # last world command (vx, vy as fractions of max speed, turn)
        self._last_bar_xy = np.asarray(routes.scene.start_center, float)
        self._bar_frac = np.zeros(2)
        self._bar_turn = 0.0
        self._cbuf: list[float] = []
        self.braking = False
        self.brake_left = 0.0
        self.orienting = False
        self.orient_gain = 0.0
        self.orient_front = False
        self._drag_switch = False

    # ------------------------------------------------------------------ roles
    def _draw_family(self) -> int:
        if self.pool == "quad":
            return int(self.rng.choice(5, p=FAM_P))
        if self.pool == "passive":  # diagnostic: the learner always leads a passive partner
            return PASSIVE
        if self.pool == "leaders":  # diagnostic: the learner always follows (axis leader strengths)
            return self._draw_leader()
        x = self.rng.random()
        if x < POOL_LEAD:
            return self._draw_leader()
        return PASSIVE if x < POOL_LEAD + POOL_FOLLOW else HESIT

    def _draw_leader(self) -> int:
        """A leading family for takeovers and the "axis" draw: strong (LEADER) or weak (STEER) in
        "axis"; always LEADER in "binary" and in "quad" (as in 2D, where a passive partner took over
        as LEADER)."""
        if self.pool in ("binary", "quad"):
            return LEADER
        return LEADER if self.rng.random() < 0.5 else STEER

    def _set_role(self, fam: int | None = None) -> None:
        mid_ep = self.t > 0.0
        was_nonlead = not self.leading()
        if fam is None:
            fam = self._draw_family()
        lead_f = fam in (LEADER, STEER)
        ra = (
            self._u(0.6, 1.0)
            if lead_f
            else self._u(0.0, 0.3)
            if fam == ASSIST
            else self._u(0.3, 0.6)
            if fam == HESIT
            else 0.0
        )
        re = (
            self._u(0.15, 0.5)
            if fam == STEER
            else self._u(0.3, 1.0)
            if fam == HESIT
            else 0.0
            if fam == PASSIVE
            else self._u(0.6, 1.0)
        )
        tap_style = fam == STEER and self.rng.random() < 0.5
        if fam == LEADER and self.pool == "binary":
            re = 1.0  # the control: every leader at full strength
        self.gain = 1.0 if tap_style else max(re, 0.05)
        self.tap = re if tap_style else 0.0
        self.tap_period = self._u(0.4, 1.2)
        self.patience = (
            (INF if ra >= 0.8 else self._u(2.0, 6.0))
            if lead_f
            else self._u(0.5, 2.0)
            if fam == HESIT
            else INF
        )
        self.impatience = INF
        self.takeover_t = (
            self.t + self._u(5.0, 25.0)
            if fam == PASSIVE and self.pool != "passive" and self.rng.random() < self.p_takeover
            else INF
        )
        self.mode = LEAD if lead_f else FOLLOW if fam == ASSIST else HES if fam == HESIT else STALL
        lo, hi = COMPLIANCE[fam]
        if fam == LEADER and ra >= 0.8:
            hi = min(hi, 0.15)
        self.comp = self._u(lo, hi)
        self.fam, self.ra, self.re = fam, ra, re
        if self.p_drag_takeover > 0.0 and mid_ep and was_nonlead and lead_f:
            if self.rng.random() < self.p_drag_takeover:
                self.route = DRAG
            else:
                self.route = EFFICIENT if self.rng.random() < 0.5 else TESTING
            self._drag_switch = self.route == DRAG
        else:
            self.route = int(self.rng.choice(3, p=ROUTE_P))
            self._drag_switch = False
        if self.p_orient > 0.0:
            self.orienting = lead_f and self.rng.random() < self.p_orient
            if self.orienting:
                self.orient_gain = self._u(0.3, 0.7)
                self.orient_front = self.rng.random() < 0.7
            else:
                self.orient_gain, self.orient_front = 0.0, False
        if self.smooth_switch and mid_ep:
            self.driver.v = self._bar_frac.copy()
            self.driver.turn = self._bar_turn
        dw = math.exp(self._u(math.log(self.dwell[0]), math.log(self.dwell[1])))
        self.seg_end = INF if self.single else self.t + dw
        self.counter = self.idle = self.hes_t = self.lead_t = 0.0
        self.mind_j = -9
        self.drift_t0, self.drift_silent = INF, False
        self._set_plan()

    def _short_side(self, j: int) -> float:
        c = self.routes.dec_cost[j]
        return -1.0 if c[0] <= c[1] else 1.0

    def _set_plan(self) -> None:
        """Side / drag / change of mind for the current decision, from the route type."""
        j = self.cur_j
        dec = j >= 0
        lead = self.mode in (LEAD, HES)
        side = self._short_side(j) if dec and self.route == EFFICIENT else self._sign()
        self.side = side if dec else 1.0
        self.has_intent = self.mode == LEAD and dec
        drag = lead and self.mode == LEAD and self.route == DRAG
        if drag:
            self.drift_t0 = self.t
            if self._drag_switch:
                self.drift_len = self._u(4.0, 12.0)
                fwd = _unit(np.asarray(self.routes.direction(self._last_bar_xy, 0), float))
                if float(np.hypot(*fwd)) < 0.5:
                    fwd = self.routes.u
                ang = self._sign() * self._u(math.pi / 4.0, math.pi)
                ca, sa = math.cos(ang), math.sin(ang)
                self.drift_dir = np.array((ca * fwd[0] - sa * fwd[1], sa * fwd[0] + ca * fwd[1]))
            else:
                self.drift_len = self._u(4.0, 20.0)
                self.drift_dir = self._trip(DRIFT_DIRS[int(self.rng.integers(len(DRIFT_DIRS)))])
            self.drift_silent = self.rng.random() < 0.5
        else:
            self.drift_t0, self.drift_silent = INF, False
        mind = self.mode == LEAD and dec and not drag and self.rng.random() < self.p_mind
        self.mind_j = j if mind else -9
        self.mind_phase = int(self.rng.integers(1, 4))
        self.mind_p0, self.flipped = math.nan, False
        self.lead_t = 0.0

    def _new_decision(self, j: int) -> None:
        self.counter = self.idle = self.hes_t = 0.0
        self.cur_j = j
        if self.init_role:
            self.init_role = False
            self._set_role()
        elif not self.single and not self.dead and self.rng.random() < self.p_redraw_dec:
            self._set_role()
        else:
            self._set_plan()

    def _timed_switches(self) -> None:
        if self.dead:
            return
        if self.braking:
            self.brake_left -= self.dt
            if self.brake_left <= 0.0:
                self.braking = False
                if self.rng.random() < 0.5:
                    self._set_role(self._draw_leader())
                else:
                    self._set_role(PASSIVE)
                    self.takeover_t = INF
            return
        if self.t >= self.t_dead and not self.init_role:
            self.dead = True
            self.single = True
            self._set_role(PASSIVE)
            self.takeover_t = self.seg_end = INF
            return
        if self.t >= self.seg_end and not self.init_role:
            if self.rng.random() < 0.3 and self.mode == LEAD and self.cur_j >= 0:
                self.side = -self.side  # same role, change of mind
                self.counter, self.lead_t = 0.0, 0.0
                dw = math.exp(self._u(math.log(self.dwell[0]), math.log(self.dwell[1])))
                self.seg_end = self.t + dw
            else:
                self._set_role()
        if self.t >= self.takeover_t and self.fam == PASSIVE:
            if self.smooth_switch and self.rng.random() < 0.10:
                self.braking = True
                self.brake_left = self._u(0.8, 2.0)
                self.takeover_t = INF
                self.driver.v = self._bar_frac.copy()
                self.driver.turn = self._bar_turn
                self.lead_t = 0.0
            else:
                self._set_role(self._draw_leader())

    def _geometric_mind(self, bar_xy) -> None:
        j = self.cur_j
        if not (self.mind_j == j and j >= 0 and not self.flipped and self.mode == LEAD):
            return
        p, lat_raw, need, along = self.tracker.geometry(j, bar_xy, self.params)
        if math.isnan(self.mind_p0):
            self.mind_p0, self.mind_side0 = p, self.side
        lat = lat_raw * self.mind_side0
        s = LENGTH_SCALE
        if self.mind_phase == 1:
            trig = p >= -0.45 * s and self.mind_p0 < -0.55 * s
        elif self.mind_phase == 2:
            trig = lat >= 0.5 * need and p < 0
        else:
            trig = p >= 0.05 * s and along < 0
        if trig:
            self.side = -self.side
            self.flipped = True
            self.counter, self.lead_t = 0.0, 0.0
            self.n_flip += 1

    # ------------------------------------------------------------------ acting
    def _quant(self, d: np.ndarray) -> np.ndarray:
        if float(np.hypot(*d)) < 1e-9:
            return np.zeros(2)
        if not self.style["keys"]:
            return _unit(d)
        return KEY_DIRS[int(np.argmax(KEY_DIRS @ d))]

    def _stop_drag(self, bar_xy: np.ndarray) -> None:
        """End a running drag that is leading the bar into an obstacle; what follows is what follows
        any drag (passive or leading the route)."""
        rel = self.t - self.drift_t0
        if 0 <= rel < self.drift_len:
            c = self.routes.clearance(bar_xy)
            ahead = self.routes.clearance(bar_xy + DRAG_STOP_AHEAD * self.drift_dir)
            if c < self.drag_stop and ahead < c:
                self.drift_len = rel

    def intent(
        self, view: RobotView, bar_xy: np.ndarray, bar_v: np.ndarray
    ) -> tuple[np.ndarray, float, bool]:
        """The partner's wish this decision: (world velocity as a fraction of max speed, turn,
        pressing). Not pressing = no key held: the robot goes with the bar. Updates the mode machine
        (patience, yields, takeovers)."""
        routes, tr = self.routes, self.tracker
        if self.drag_stop > 0.0:
            self._stop_drag(bar_xy)
        j = tr.current
        if j != self.cur_j:
            self._new_decision(j)
        rel_d = self.t - self.drift_t0
        self.drifting = 0 <= rel_d < self.drift_len
        self.silent = self.drift_silent and rel_d >= self.drift_len
        frozen = self.drifting or self.silent
        fid = routes.field_id(j if self.has_intent else -1, self.side)
        geo = routes.value(bar_xy, fid)
        stuck = self.started and (self.prev_geo - geo) < STUCK_SPEED * self.dt
        self.prev_geo, self.started = geo, True
        if self.mode == LEAD:
            self.counter = (
                self.counter + self.dt
                if stuck and not frozen
                else max(self.counter - 2 * self.dt, 0.0)
            )
            if self.counter > self.patience and j >= 0:  # yield: adopt the bar's lean and follow
                rel = bar_xy - tr.centers[j]
                lean = float(np.sign(rel @ routes.r)) or self.side
                self.side, self.mode, self.has_intent = lean, FOLLOW, True
                self.n_yield += 1
                self.counter = 0.0
                self.comp = 1.0
        a = 1.0 - math.exp(-self.dt / VEL_TAU)
        self.vel_ema += a * (bar_v[:2] - self.vel_ema)
        self.omega_ema += a * (float(view.bar_ang_vel[2]) - self.omega_ema)
        moving = float(np.hypot(*self.vel_ema)) > MOVING_SPEED
        if self.mode == FOLLOW:
            self.idle = self.idle + self.dt if not moving and not frozen else 0.0
            if self.idle > self.impatience:
                self.side = self._short_side(j) if j >= 0 else 1.0
                self.mode, self.has_intent, self.idle = LEAD, j >= 0, 0.0
        fid = routes.field_id(j if self.has_intent else -1, self.side)
        self.shaping_fid = routes.field_id(-1, 1.0) if frozen else fid

        u, turn, pressing = np.zeros(2), 0.0, False
        if self.braking:
            return np.zeros(2), 0.0, True
        if self.mode == LEAD:
            d = routes.direction(bar_xy, fid)
            geo_ctl = self.leader_ctl == "geo"
            u, pressing = (_unit(np.asarray(d, float)) if geo_ctl else self._quant(d)), True
            turn = self._align_turn(view, d, bar_xy)
            u = u * slow_near_obstacles(routes, bar_xy)
            dist = math.dist(bar_xy, routes.scene.goal)
            # final stretch: slow down into the goal and hold the bar still there ("geo": follow
            # the route until GOAL_SLOW from the goal, as RouteAgent)
            if j < 0 and (not geo_ctl or dist < GOAL_SLOW):
                u = _unit(np.asarray(routes.scene.goal) - bar_xy) * min(1.0, dist / GOAL_SLOW)
                if dist < GOAL_HOLD:
                    u, turn = np.zeros(2), 0.0
        elif self.mode == FOLLOW and moving and self.fam == ASSIST:
            u, pressing = self._quant(self.vel_ema), True  # pushes along the bar's motion (effort)
            turn = float(np.clip(self.omega_ema / self.params.yaw_rate_cap, -1, 1))
        elif self.mode == HES:
            self.hes_t += self.dt
            if self.hes_left <= 0:
                self.hes_press = self.rng.random() < self.hes_duty
                self.hes_left = max(1, self._steps(PRESS_EVERY))
            self.hes_left -= 1
            hs = self.side if int(self.hes_t // self.hes_period) % 2 == 0 else -self.side
            if self.hes_press:
                d = routes.direction(bar_xy, routes.field_id(j if j >= 0 else -1, hs))
                u, pressing = self._quant(d), True
                turn = self._align_turn(view, d, bar_xy)
        elif self.mode == STALL:
            pressing = True  # passive: wishes to stand still (and follows by its share c)
        # wrong keys
        if self.noise_left <= 0 and self.rng.random() < self.style["noise_rate"] * self.dt:
            self.noise_left = self._u(*self.style["noise_len"])
            self.noise_dir = KEY_DIRS[int(self.rng.integers(8))]
        if self.noise_left > 0:
            u, turn, pressing = self.noise_dir.copy(), 0.0, True
            self.noise_left -= self.dt
        if self.drifting:
            if self._drag_switch:
                d_drag = (
                    _unit(self.drift_dir)
                    if self.leader_ctl == "geo"
                    else self._quant(self.drift_dir)
                )
                u, turn, pressing = d_drag * slow_near_obstacles(routes, bar_xy), 0.0, True
            else:
                u, turn, pressing = self._quant(self.drift_dir), 0.0, True
        if self.silent:
            u, turn, pressing = np.zeros(2), 0.0, True
        if self.tap > 0:
            on = ((self.t + self.tap_ph) % self.tap_period) < self.tap * self.tap_period
            if not on:
                u, turn, pressing = np.zeros(2), 0.0, False
        return u * self.gain, turn * max(self.gain, 0.3), pressing

    def _align_turn(
        self, view: RobotView, d: np.ndarray, bar_xy: np.ndarray | None = None
    ) -> float:
        """Turn the bar toward lengthwise along d (or own-end-in-front when orienting in open
        space)."""
        if float(np.hypot(*d)) < 1e-9:
            return 0.0
        axis = view.bar_mat[:2, 0]
        if self.orienting and bar_xy is not None:
            slow = slow_near_obstacles(self.routes, bar_xy)
            open_f = float(np.clip((slow - 0.85) / 0.15, 0.0, 1.0))
            if open_f <= 0.0:
                return 0.0
            if self.orient_front:
                err = _wrap(math.atan2(-d[1], -d[0]) - math.atan2(axis[1], axis[0]))
            else:
                err = _wrap(2 * (math.atan2(d[1], d[0]) - math.atan2(axis[1], axis[0]))) / 2
            return float(np.clip(self.orient_gain * open_f * err, -ALIGN_MAX, ALIGN_MAX))
        err = _wrap(2 * (math.atan2(d[1], d[0]) - math.atan2(axis[1], axis[0]))) / 2
        return float(np.clip(ALIGN_GAIN * err, -ALIGN_MAX, ALIGN_MAX))

    def follow_share(self) -> float:
        """c of the Driver: 1 once the partner follows (after a yield), else its family's draw."""
        if self.braking:
            c = 0.20
        elif self.smooth_switch and self.silent:
            c = 0.90
        elif self.mode == FOLLOW and self.fam != ASSIST:
            c = 1.0
        else:
            c = self.comp
        if self.smooth_switch:
            self._cbuf = [c] + self._cbuf[: self.delay]
            return self._cbuf[-1]
        return c

    def act(self, view: RobotView) -> np.ndarray:
        bar_xy = np.asarray(view.bar_pos[:2], float)
        bar_v = np.asarray(view.bar_lin_vel[:2], float)
        self._last_bar_xy = bar_xy
        self._bar_frac = bar_v / self.params.max_speed
        self._bar_turn = float(view.bar_ang_vel[2]) / self.params.yaw_rate_cap
        self._timed_switches()
        self._geometric_mind(bar_xy)
        was_lead = self.mode == LEAD
        u, turn, pressing = self.intent(view, bar_xy, bar_v)
        if was_lead and self.mode == FOLLOW:
            self.ra = 0.2
        u, turn, pressing = self._styled(u, turn, pressing, bar_xy)
        # reaction delay on the wish (not on the following reflex)
        self.buf = [(u, turn, pressing)] + self.buf[:-1]
        delayed = self.buf[self.delay]
        du, dturn, dpress = delayed if delayed is not None else (np.zeros(2), 0.0, False)
        if not dpress:  # no key held: go with the bar
            du, dturn = self.driver.bar_motion(view)
        action = self.driver.step(view, du, dturn, self.follow_share())
        x = np.asarray(view.bar_mat[:2, 0], float)
        x = x / max(float(np.hypot(*x)), 1e-9)
        y = np.array((-x[1], x[0]))
        self.last_cmd = np.array((*(action[0] * x + action[1] * y), action[2]))
        # labels (training only)
        if self.leading():
            if self.braking:
                d = -_unit(bar_v) if float(np.hypot(*bar_v)) > 0.05 else np.zeros(2)
            elif self.drifting:
                d = self.drift_dir
            else:
                d = self.routes.direction(bar_xy, self.shaping_fid)
            self.plan_dir = _unit(np.asarray(d, float))
            self.lead_t += self.dt
        else:
            self.plan_dir = np.zeros(2)
            self.lead_t = 0.0
        self.t += self.dt
        return action

    def _styled(
        self, u: np.ndarray, turn: float, pressing: bool, bar_xy: np.ndarray
    ) -> tuple[np.ndarray, float, bool]:
        """Hook for the evaluation tiers (EvalRolePartner)."""
        return u, turn, pressing

    # ------------------------------------------------------------------ labels (training only)
    def leading(self) -> bool:
        return self.braking or ((self.mode == LEAD or self.drifting) and not self.silent)

    def role_target(self) -> np.ndarray:
        if self.braking:
            return np.array((0.8, 0.8))
        if self.silent:
            return np.zeros(2)
        return np.array((self.ra, self.re))

    def priv(self, frame: np.ndarray) -> np.ndarray:
        """Privileged features for the critic, (PRIV_DIM,). `frame` (2, 2): rows = the learner's own
        bar frame axes in the world, so the vectors are in the learner's frame (seat-symmetric)."""
        mode = np.zeros(4)
        mode[STALL if self.silent else self.mode] = 1.0
        j = self.cur_j
        if j >= 0:
            rel = frame @ (self.routes.center(j) - self._last_bar_xy)
        else:
            rel = np.zeros(2)
        pat = min(self.patience, 6.0) / 6.0
        cnt = min(self.counter / min(max(self.patience, self.dt), 6.0), 2.0)
        never = 1.0 if self.impatience == INF else 0.0
        imp = min(self.impatience, 25.0) / 25.0
        return np.concatenate(
            (
                mode,
                (float(self.has_intent), self.side * self.has_intent, pat, cnt),
                rel / 5.0,
                (float(j >= 0), never, imp, float(self.drifting)),
                self.role_target(),
                (float(self.leading()), self.comp),
            )
        ).astype(np.float32)


# -------------------------------------------------------------------------------------------------
# evaluation partners: a fixed scenario, three tiers of style (docs/rolecarry/EVAL.md)
# -------------------------------------------------------------------------------------------------

TIERS = ("train", "val", "val2", "test")
#  "val2" (PLAN Dec 20 16:35) = "val", except that the +-35 degree offset on a leader's wish fades
#  near obstacles (full in the open, none at the edge of the free cells): imprecise intent, not a
#  leader that steers into posts.
VAL_TIERS = ("val", "val2")


class EvalRolePartner(RolePartner):
    """RolePartner with a fixed scenario: role A (and route) from the start, optionally role B at
    t_switch (and back to A at t_back for the fast-switch tiers); no random switches or changes of
    mind; leaders never yield (persistent intent). `forced_sides` {decision j: side} fixes a
    leader's side per decision (the paired follow test)."""

    def __init__(self, rng, params=None, tier: str = "train", leader_ctl: str = "v7"):
        if tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}")
        style = dict(noise_rate=0.0)
        if tier in VAL_TIERS:
            style["delay"] = (0.7, 0.9)
        else:
            style["delay"] = (0.2, 0.4)
        super().__init__(
            rng,
            params,
            p_single=1.0,
            p_redraw_dec=0.0,
            p_mind=0.0,
            style=style,
            leader_ctl=leader_ctl,
        )
        self.tier = tier

    def setup(
        self,
        fam_a: int,
        route: int,
        style_a: str | None = None,
        fam_b: int | str | None = None,
        t_switch: float = INF,
        style_b: str | None = None,
        t_back: float = INF,
        forced_sides: dict[int, float] | None = None,
        gain: float | None = None,
        tap: tuple[float, tuple[float, float]] | None = None,
    ) -> None:
        """Call after reset(). fam_b = "mind" flips the side at t_switch instead of changing role.
        `gain` / `tap` override the intent speed / (share on, period range in s) of every role (the
        held-out 'weak' and 'tap_slow' variants of the follow test)."""
        self.fam_a, self.route_a, self.style_a = fam_a, route, style_a
        self.fam_b, self.style_b = fam_b, style_b
        self.t_switch, self.t_back = t_switch, t_back
        self.switched = self.switched_back = False
        self.forced_sides = dict(forced_sides or {})
        self.gain_override, self.tap_override = gain, tap
        self.rot = self._sign() * math.radians(35) if self.tier in VAL_TIERS else 0.0
        self.cont_dir = self.tier in VAL_TIERS and self.rng.random() < 0.5
        self.burst_on, self.burst_left = True, 0.0
        self.seg_t0 = 0.0

    def _apply_style(self, fam: int, style: str | None) -> None:
        self.route = self.route_a
        self.seg_end, self.takeover_t = INF, INF
        if fam in (LEADER, STEER):
            self.patience = INF
        if style == "strong":
            self.re, self.gain, self.tap = 1.0, 1.0, 0.0
        if fam == STEER:
            self.re = 0.3
            if style == "tap":
                lo_hi = (1.5, 3.0) if self.tier in VAL_TIERS else (0.4, 1.2)
                self.tap = 0.35 if self.tier in VAL_TIERS else 0.3
                self.tap_period = self._u(*lo_hi)
                self.gain = 1.0
            else:
                self.tap, self.gain = 0.0, 0.3
        if self.gain_override is not None:
            self.gain = self.gain_override
        if self.tap_override is not None:
            self.tap = self.tap_override[0]
            self.tap_period = self._u(*self.tap_override[1])
        self.seg_t0 = self.t
        self._set_plan()
        self.mind_j = -9

    def _set_plan(self) -> None:
        super()._set_plan()
        j = self.cur_j
        if j in getattr(self, "forced_sides", {}):
            self.side = float(self.forced_sides[j])
        self.drift_t0, self.drift_silent = INF, False
        self.mind_j = -9

    def _new_decision(self, j: int) -> None:
        self.counter = self.idle = self.hes_t = 0.0
        self.cur_j = j
        if self.init_role:
            self.init_role = False
            self._set_role(self.fam_a)
            self._apply_style(self.fam_a, self.style_a)
        else:
            self._set_plan()

    def _timed_switches(self) -> None:
        if self.fam_b is None or self.init_role:
            return
        if self.t >= self.t_switch and not self.switched:
            self.switched = True
            if self.fam_b == "mind":
                if self.cur_j >= 0:
                    self.side = -self.side
                self.counter, self.lead_t = 0.0, 0.0
            else:
                self._set_role(self.fam_b)
                self._apply_style(self.fam_b, self.style_b)
        if (
            self.t >= self.t_back
            and self.switched
            and not self.switched_back
            and self.fam_b != "mind"
        ):
            self.switched_back = True
            self._set_role(self.fam_a)
            self._apply_style(self.fam_a, self.style_a)

    def _styled(self, u, turn, pressing, bar_xy):
        if self.tier in VAL_TIERS:
            if self.cont_dir and self.mode == LEAD and float(np.hypot(*u)) > 0:
                d = self.routes.direction(bar_xy, self.shaping_fid)
                u = d * float(np.hypot(*u))
            rot = self.rot
            if self.tier == "val2":  # the offset fades to 0 at the edge of the free cells
                rot *= (slow_near_obstacles(self.routes, bar_xy) - 0.4) / 0.6
            c, s = math.cos(rot), math.sin(rot)
            u = np.array((c * u[0] - s * u[1], s * u[0] + c * u[1]))
        if self.tier == "test":
            self.burst_left -= self.dt
            if self.burst_left <= 0:
                self.burst_on = not self.burst_on
                self.burst_left = self._u(0.3, 3.0)
            fade = 1.0 - 0.8 * min(max((self.t - self.seg_t0) / 5.0, 0.0), 1.0)
            u, turn = u * fade, turn * fade
            if not self.burst_on and self.mode != STALL:
                u, turn, pressing = np.zeros(2), 0.0, False
        return u, turn, pressing
