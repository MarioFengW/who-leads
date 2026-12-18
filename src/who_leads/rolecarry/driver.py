"""How a scripted robot turns a wish into TidyCarry actions without tearing the bar out of the
wrists.

Why this is needed: the wrists are stiff (1200 N/m) and let go at 22 N, so the two grasp points must
agree to within about 2 cm, and a velocity mismatch of 0.1 m/s detaches in about 0.2 s. Each robot
also ramps its command at 0.5 m/s^2. A script that commands full speed at once, or turns faster than
its grasp-speed cap allows (the base keeps turning while the bar is slowed: the arm reaches its 120
degree limit), tears the bar out even when both robots want the same thing.

A Driver therefore:
1. smooths the wish: the commanded intent changes at most ACCEL (0.25 m/s^2, half the robot's ramp)
   and TURN_ACCEL per second, so a partner reacting one decision late can keep up;
2. mixes in following: command = (1 - c) x smoothed intent + c x the bar's own velocity (and yaw
   rate) + ADMITTANCE x the bar's horizontal pull on the own robot. c = 1 is a pure follower. The
   bar-velocity term is the feed-forward that lets a follower keep up; the force term only corrects
   position errors. Its gain is kept low enough (1200 N/m x 1/150 x 0.04 s = 0.16) to be stable at
   25 Hz;
3. keeps the bar rigid: |v| + lever x |turn| <= 1 (fractions of the caps), so the grasp speed never
   saturates and both ends stay consistent;
4. keeps the arm from winding up: the turn command is also the base's yaw rate, so a base that turns
   faster than the bar twists the arm toward its 120 degree limit. Past WIND_DEADBAND of base-vs-bar
   yaw (own proprioception: base yaw minus own bar yaw) the turn is corrected back with WIND_GAIN.
Output: the action (vx, vy, turn) in the robot's own bar frame.
"""

from __future__ import annotations

import math

import numpy as np

from who_leads.envs.tidycarry.obs import RobotView
from who_leads.envs.tidycarry.params import Params

ACCEL = 0.25  # m/s^2 of the smoothed intent
TURN_ACCEL = 0.8  # rad/s^2
ADMITTANCE = 1.0 / 150.0  # fraction of max speed per N of horizontal pull (0.0033 m/s per N)
F_DEADBAND = 1.0  # N (the sensed force has 0.5 N of noise per axis)
WIND_DEADBAND = 1.0  # rad of base-vs-bar yaw left alone
WIND_GAIN = 1.0  # turn (fraction of the cap) per rad beyond the deadband


class Driver:
    def __init__(self, params: Params | None = None):
        self.params = params or Params()
        p = self.params
        dt = p.decision_dt
        self.dv = ACCEL * dt / p.max_speed  # per decision, fraction of max speed
        self.dturn = TURN_ACCEL * dt / p.yaw_rate_cap
        self.lever = (
            p.grasp_offset * p.yaw_rate_cap / p.max_speed
        )  # grasp speed per unit turn, fraction
        self.reset()

    def reset(self) -> None:
        self.v = np.zeros(2)  # smoothed intent (world, fraction of max speed)
        self.turn = 0.0

    def bar_motion(self, view: RobotView) -> tuple[np.ndarray, float]:
        p = self.params
        return (
            np.asarray(view.bar_lin_vel[:2], float) / p.max_speed,
            float(view.bar_ang_vel[2]) / p.yaw_rate_cap,
        )

    def pull(self, view: RobotView) -> np.ndarray:
        """Correction toward the bar's horizontal pull on the own robot (fraction of max speed)."""
        f = -np.asarray(view.wrench[:2], float)
        n = float(np.hypot(*f))
        if n <= F_DEADBAND:
            return np.zeros(2)
        return f / n * (n - F_DEADBAND) * ADMITTANCE

    def step(
        self, view: RobotView, wish_v, wish_turn: float, c: float, admittance: float = 1.0
    ) -> np.ndarray:
        """wish_v: world velocity (fraction of max speed), wish_turn: bar yaw rate (fraction of the
        cap), c: following share in [0, 1]; admittance scales the force correction."""
        wish_v = np.asarray(wish_v, float)
        dv = wish_v - self.v
        n = float(np.hypot(*dv))
        if n > self.dv:
            dv *= self.dv / n
        self.v = self.v + dv
        self.turn += float(np.clip(wish_turn - self.turn, -self.dturn, self.dturn))
        bar_v, bar_w = self.bar_motion(view)
        v = (1 - c) * self.v + c * bar_v + admittance * self.pull(view)
        turn = (1 - c) * self.turn + c * bar_w
        wind = wrist_yaw(view)
        if abs(wind) > WIND_DEADBAND:
            turn -= WIND_GAIN * (wind - math.copysign(WIND_DEADBAND, wind))
        return to_action(view, v, turn, self.lever)


def wrist_yaw(view: RobotView) -> float:
    """Base yaw minus the own bar frame's yaw (0 at reset: each robot faces its partner)."""
    x = view.bar_mat[:2, 0]
    a = float(view.pose[2]) - math.atan2(float(x[1]), float(x[0]))
    return (a + math.pi) % (2 * math.pi) - math.pi


def to_action(view: RobotView, v: np.ndarray, turn: float, lever: float) -> np.ndarray:
    """World (v, turn) -> own bar frame action, scaled so that |v| + lever |turn| <= 1."""
    s = float(np.hypot(*v)) + lever * abs(turn)
    if s > 1.0:
        v, turn = v / s, turn / s
    x = np.asarray(view.bar_mat[:2, 0], float)
    x = x / max(float(np.hypot(*x)), 1e-9)  # the env uses the bar's yaw only
    y = np.array((-x[1], x[0]))
    return np.array((float(v @ x), float(v @ y), float(np.clip(turn, -1.0, 1.0))))
