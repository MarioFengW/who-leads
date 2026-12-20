"""The team reward of train_ppo.py (see its docstring) and the clearance shaping (--r-clear)."""

from __future__ import annotations

import numpy as np

from who_leads.envs.tidycarry.env import TidyCarryEnv

STOP_SPEED = 0.05  # m/s, same as Params.success_speed
BASE_REACH = 0.37  # m, base centre to corner (0.54 x 0.50 base)


def clearance_potential(env: TidyCarryEnv, k: float, dist: float) -> float:
    """-k * sum of max(0, dist - gap) over both bases and the bar, gap = distance to the nearest
    obstacle surface (cylinders; boxes approximated by their bounding circle)."""
    obstacles = env.scene.obstacles
    if not k or not obstacles:
        return 0.0
    raw = env.raw_state()
    c = np.array([o.center for o in obstacles], float)
    r = np.array([o.radius if o.type == "cylinder" else float(np.hypot(*o.half[:2]))
                  for o in obstacles])
    pen = 0.0
    for x, y, _ in raw["robot_pose"]:
        gap = (np.hypot(c[:, 0] - x, c[:, 1] - y) - r).min() - BASE_REACH
        pen += max(0.0, dist - gap)
    half = env.params.bar_length / 2
    mid, ax = raw["bar_pos"][:2], raw["bar_mat"][:2, 0]
    a, b = mid - half * ax, mid + half * ax
    ab = b - a
    t = np.clip(((c - a) @ ab) / (ab @ ab), 0, 1)
    gap = (np.linalg.norm(a + t[:, None] * ab - c, axis=1) - r).min()
    pen += max(0.0, dist - gap)
    return -k * pen


class Reward:
    def __init__(self, a):
        self.progress, self.hold, self.bump = a.r_progress, a.r_hold, a.r_bump
        self.success, self.fail = a.r_success, a.r_fail
        self.strain, self.strain_start = a.r_strain, a.strain_start
        self.idle, self.idle_speed = a.r_idle, a.idle_speed
        self.spin, self.spin_radius = a.r_spin, a.spin_radius

    def __call__(self, prev_dist: float, info: dict, radius: float, scale: float = 1.0) -> float:
        """scale multiplies the punishments (bump, strain, fail): --penalty-ramp."""
        r = self.progress * (prev_dist - info["goal_distance"])
        vx, vy = info["bar_lin_vel"][:2]
        speed2 = vx * vx + vy * vy
        if info["goal_distance"] <= radius and speed2 <= STOP_SPEED**2:
            r += self.hold
        elif self.idle and info["goal_distance"] > radius and speed2 <= self.idle_speed**2:
            r -= self.idle
        if self.spin and info["goal_distance"] < self.spin_radius:  # turning the bar near the goal
            r -= scale * self.spin * abs(float(info["bar_ang_vel"][2]))
        if info["bumped"]:
            r -= self.bump * scale
        if self.strain:
            lim_f, lim_m = info["detach_limits"]
            peak = info["peak_wrench_norm"]  # (2, 2): |F|, |M| per wrist this decision
            load = float(max(peak[:, 0].max() / lim_f, peak[:, 1].max() / lim_m))
            over = (load - self.strain_start) / (1 - self.strain_start)
            r -= scale * self.strain * max(0.0, over)
        if info["outcome"] == "success":
            r += self.success
        elif info["outcome"] in ("detach", "drop", "collision"):  # collision: --contact-ends
            r -= self.fail * scale
        return r


class Rest:
    """--r-rest C: pay for coming to rest at the goal (AUDIT-SPEC F: pairs that reach the goal but
    time out with the bar still moving).

    A rest decision: the bar centre within success_radius of the goal (the success rule's position
    test) and its xy speed at most --rest-speed V (default 0.05 m/s = Params.success_speed, the
    success rule's speed test), at the end of a decision that did not end the trip, or ended it in
    success (a decision ending in detach, drop, collision or timeout never pays). With the default
    V a rest decision is exactly one the env adds to its success hold. `run` counts consecutive
    rest decisions; C is paid for a decision only when `run` beats the longest run of this trip so
    far (`best`): the candidate record is min(run, need), need = success_hold / decision_dt (50),
    and it may reach need only on the decision whose outcome is success (elsewhere it is capped at
    need - 1). The success decision, too, pays only if its candidate beats `best`.

    Why it cannot be farmed: the pay is a record, not a rate. A trip earns at most need * C in all
    (each run length 1..need is paid once per trip), however long it lingers, circles slowly or
    stops and starts inside the goal, and a trip without success at most (need - 1) * C, for any V
    (with V above 0.05 a run can reach 50 without the env's hold moving). Keep (need - 1) * C well
    below --r-success so stopping short of success is never the better deal (default C = 0: off;
    e.g. C = 0.05 gives at most 2.45 against 10). --r-hold already pays every decision that meets
    the success condition; this term differs by being capped per trip."""

    def __init__(self, a, params):
        self.c = float(getattr(a, "r_rest", 0.0) or 0.0)
        self.speed = float(getattr(a, "rest_speed", params.success_speed))
        self.need = max(1, round(params.success_hold / params.decision_dt))
        self.reset()

    def reset(self) -> None:
        self.run, self.best, self.total = 0, 0, 0.0

    def __call__(self, info: dict, radius: float) -> float:
        vx, vy = info["bar_lin_vel"][:2]
        outcome = info["outcome"]
        rest = (outcome in (None, "success")
                and info["goal_distance"] <= radius and vx * vx + vy * vy <= self.speed**2)
        self.run = self.run + 1 if rest else 0
        if not rest:
            return 0.0
        # a record only: the run, capped; only the success decision may reach the cap
        candidate = min(self.run, self.need if outcome == "success" else self.need - 1)
        if candidate <= self.best:
            return 0.0
        self.best = candidate
        self.total += self.c
        return self.c
