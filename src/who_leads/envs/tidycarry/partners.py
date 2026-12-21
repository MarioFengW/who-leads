"""Scripted practice partners for one seat of TidyCarry (IDEAS.md part 2, RUN-PLAN Stage 2 step 1).

Each partner drives its own end from what the simulator knows (it may cheat: it reads the goal and
the obstacles from the scene) and from the force it feels in its own wrist. Its command mixes two
wishes with a compliance c in [0, 1], drawn per trip:

    v = (1 - c) * v_own + c * v_follow
    v_own    : toward its own target at its own speed (round a blocking obstacle on its own side)
    v_follow : the bar's current velocity plus the felt force / FOLLOW_FORCE * max_speed
               (go where it is pulled; c = 1 is a pure follower)

so firmness = 1 - c: how much of its own wish survives a pull. Styles:

    easy     c = 1: goes wherever the bar is pushed, never starts anything
    firm     the true goal, round the post on a side drawn per trip, c in [0, 0.3]
    wrong    a wrong spot 2-3.5 m beside the goal, c in [0.2, 0.5] (an insisting robot wins)
    mild     like firm with c in [0.1, 0.4], but gives up (becomes easy) once pulled against its
             wish for a drawn 0.3-1.5 s
    changer  like firm, but switches side once, at a drawn 2-8 s, if the obstacle is still at
             least SWITCH_AHEAD m ahead then (on a clear trip it acts like firm)
    parker   like firm (true goal, post side drawn per trip) with c in [0.05, 0.35], but heads for
             a spot drawn inside the goal circle (at most PARK_SPOT m from the goal, uniform over
             that disc), brakes linearly over a drawn 0.3-1.0 m before it (instead of
             SLOW_RADIUS) and, once within STOP_RADIUS of the spot, wants to stand still for the
             rest of the trip (its own wish is 0; it still gives way to a pull by c). It teaches
             a partner that stops at the goal; it is not in val_suite's scripted group.
    offby    a reasonable firm partner whose goal is off: like firm (post side drawn per trip),
             but heads for a spot a drawn 0.3-2.0 m from the goal in a direction drawn uniformly
             round it (clipped inside the arena with wrong's 1.5 m margin), c in [0.1, 0.5]
             (a little softer than firm), and like mild it gives up (becomes easy) once pulled
             against its wish for a drawn 0.5-2.0 s. It insists at first, but a partner that keeps
             pulling steadily toward the true goal wins, so insisting pays in proportion to its
             error. It replaces wrong (2-3.5 m off and hardly winnable) in training mixes; it is
             not in val_suite's scripted group.
    deform   bends its path under a steady pull (who-leads PROPOSAL B5): heads for the true goal
             ignoring the post (no detour), c in [0.1, 0.3]. With n the perpendicular to the
             direction bar centre -> goal and f = felt force . n, it keeps a sideways bias
             b <- clip(exp(-dt / DEFORM_TAU) b + DEFORM_GAIN e dt, -DEFORM_CAP, DEFORM_CAP) m/s,
             e = sign(f) min(DEFORM_SAT, max(0, |f| - DEFORM_DEAD)) N, and adds b n to its own
             velocity before the follow mix (own speed capped at its drawn speed, then the usual
             braking taper and stop radius). A steady 10 N pull gives about 0.2 m/s sideways after
             0.8 s: every bit of steady, grip-safe pull bends its path a little (dense credit for
             insisting, where offby's give-up is a cliff). It never gives up. Not in val_suite's
             scripted group. `bias_replay` (preflight only) replaces b by a recorded trace.

Partners are tools for practice and for probing; the learner never sees which style it has.
Actions follow TidyCarryEnv.step: (forward, left, turn) in the robot's own bar frame, in [-1, 1].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

STYLES = ("easy", "firm", "wrong", "mild", "changer", "parker", "offby", "deform")
FOLLOW_FORCE = 8.0  # N of felt horizontal force that asks for full speed
CLEARANCE = 1.0  # m: an obstacle within this of the straight path (plus its size) blocks it
SIDE_OFFSET = 1.2  # m beyond the obstacle's size: where the detour point sits
SLOW_RADIUS = 1.0  # m: slow down linearly inside this distance of the final target
STOP_RADIUS = 0.05  # m
TWIST_GAIN = 2.0  # turn command per rad of wrist twist (base yaw minus the bar's direction)
TURN_GAIN = 1.0  # turn command per rad between the bar and the carry direction (own wish)
PASS_BY = 1.5  # m the bar centre must be past an obstacle before turning for the target
SWITCH_AHEAD = 3.0  # m: a changer still switches side while the obstacle is this far ahead
GIVE_UP_FORCE = 3.0  # N of felt force against its own wish that counts as being resisted
# parker: between firm (0-0.3) and mild (0.1-0.4), each end halfway: it must lead firmly enough to
# bring the bar to its own spot (as firm does), yet give a little more than firm, since once parked
# a learner that pulls on would otherwise meet a wall and lose its grip rather than learn to stop.
# offby: a little softer than firm (0-0.3), a "sub-firm" partner; it leads when nobody pulls, and
# its give-up (OFF_GIVE_UP) is what lets a steady pull toward the true goal win.
COMPLIANCE = {"easy": (1.0, 1.0), "firm": (0.0, 0.3), "wrong": (0.2, 0.5), "mild": (0.1, 0.4),
              "changer": (0.0, 0.3), "parker": (0.05, 0.35), "offby": (0.1, 0.5),
              "deform": (0.1, 0.3)}
# parker: the spot is at most this far from the goal (m); 0.15 = 60% of Params.success_radius
# (0.25), so a bar centre a few cm off the spot is still inside the success circle
PARK_SPOT = 0.15
PARK_BRAKE = (0.3, 1.0)  # m: parker's braking distance is drawn from this range
OFF_RANGE = (0.3, 2.0)  # m: offby's spot is this far from the goal (drawn uniformly, before clip)
OFF_GIVE_UP = (0.5, 2.0)  # s of being pulled against its wish before offby gives up
ARENA_MARGIN = 1.5  # m: wrong's and offby's spots stay this far inside the arena walls
DEFORM_TAU = 1.5  # s: deform's sideways bias decays with this time constant
DEFORM_GAIN = 0.045  # m/s of bias per N of effective pull per s
DEFORM_DEAD = 3.0  # N: sideways pull up to this is ignored (light signals and noise)
DEFORM_SAT = 11.0  # N of effective pull at most (pulls above 14 N count as 14)
DEFORM_CAP = 0.35  # m/s: |bias| at most


def _blocker(scene, c: np.ndarray, g: np.ndarray):
    """(centre, size) of the nearest obstacle ahead whose size + CLEARANCE reaches the straight
    segment c -> g, or None."""
    d = g - c
    length = float(np.hypot(*d))
    if length < 1e-6:
        return None
    u = d / length
    best = None
    for s in scene.obstacles:
        p = np.asarray(s.center, float)
        size = s.radius if s.type == "cylinder" else float(np.hypot(*s.half))
        t = float((p - c) @ u)
        lateral = abs(float(u[0] * (p - c)[1] - u[1] * (p - c)[0]))
        if 0.0 < t < length and lateral < size + CLEARANCE and (best is None or t < best[0]):
            best = (t, p, size)
    return None if best is None else best[1:]


@dataclass
class Scripted:
    style: str
    seat: int = 1
    # drawn per trip by reset()
    compliance: float = 1.0
    speed: float = 0.3
    side: int = 1
    switch_at: float = math.inf
    give_up_after: float = math.inf
    wrong_spot: np.ndarray | None = None
    park_spot: np.ndarray | None = None  # parker only (drawn per trip)
    off_spot: np.ndarray | None = None  # offby only (drawn per trip)
    bias: float = 0.0  # deform only: sideways bias b (m/s) along n
    bias_trace: list | None = None  # deform only: b after each decision of this trip
    bias_replay: np.ndarray | None = None  # deform only, preflight: use these b, not the felt pull
    brake: float = SLOW_RADIUS
    parked: bool = False
    resisted: float = 0.0
    gave_up: bool = False
    switched: bool = False
    detour: tuple | None = None
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.style not in STYLES:
            raise ValueError(f"style must be one of {STYLES}, got {self.style!r}")

    def reset(self, env, seat: int, rng: np.random.Generator) -> None:
        """Draw this trip's personality. Call after env.reset()."""
        self.seat = seat
        lo, hi = COMPLIANCE[self.style]
        self.compliance = float(rng.uniform(lo, hi))
        self.speed = float(rng.uniform(0.25, 0.4))
        self.side = int(rng.choice((-1, 1)))
        self.switch_at = float(rng.uniform(2.0, 8.0)) if self.style == "changer" else math.inf
        self.give_up_after = float(rng.uniform(0.3, 1.5)) if self.style == "mild" else math.inf
        self.resisted, self.gave_up, self.switched, self.detour = 0.0, False, False, None
        self.wrong_spot = None
        if self.style == "wrong":
            sc = env.scene
            g, c = np.asarray(sc.goal, float), np.asarray(sc.start_center, float)
            u = (g - c) / max(1e-6, float(np.hypot(*(g - c))))
            n = np.array((-u[1], u[0])) * self.side
            w, h = sc.arena
            spot = g + n * rng.uniform(2.0, 3.5)
            self.wrong_spot = np.clip(spot, (ARENA_MARGIN, ARENA_MARGIN),
                                      (w - ARENA_MARGIN, h - ARENA_MARGIN))
        self.info = {"style": self.style, "compliance": round(self.compliance, 3),
                     "speed": round(self.speed, 3), "side": self.side}
        # parker's draws come after every other style's, and only for parker, so the other styles
        # draw exactly what they drew before parker existed
        self.park_spot, self.brake, self.parked = None, SLOW_RADIUS, False
        if self.style == "parker":
            self.brake = float(rng.uniform(*PARK_BRAKE))
            r = PARK_SPOT * math.sqrt(float(rng.uniform(0.0, 1.0)))  # uniform over the disc
            ang = float(rng.uniform(-math.pi, math.pi))
            self.park_spot = np.asarray(env.scene.goal, float) + r * np.array(
                (math.cos(ang), math.sin(ang)))
            self.info.update(brake=round(self.brake, 3), spot_offset=round(r, 3))
        # offby's draws come after parker's, and only for offby (same reason)
        self.off_spot = None
        if self.style == "offby":
            r = float(rng.uniform(*OFF_RANGE))
            ang = float(rng.uniform(-math.pi, math.pi))
            self.give_up_after = float(rng.uniform(*OFF_GIVE_UP))
            g = np.asarray(env.scene.goal, float)
            w, h = env.scene.arena
            self.off_spot = np.clip(g + r * np.array((math.cos(ang), math.sin(ang))),
                                    (ARENA_MARGIN, ARENA_MARGIN),
                                    (w - ARENA_MARGIN, h - ARENA_MARGIN))
            self.info.update(offset=round(float(np.hypot(*(self.off_spot - g))), 3),
                             offset_drawn=round(r, 3), give_up_after=round(self.give_up_after, 3))
        # deform draws nothing of its own (its bias starts at 0), so every style draws as before
        self.bias, self.bias_trace = 0.0, ([] if self.style == "deform" else None)

    def target(self, env, c: np.ndarray) -> tuple[np.ndarray, bool]:
        """(point to head for now, whether it is the final target). A blocking obstacle starts a
        detour on the own side: head for a point beside it that slides forward with the bar, until
        the bar centre is PASS_BY m past it, so the rear robot clears it too. A changer's switch
        flips the side only while the obstacle is still SWITCH_AHEAD m ahead."""
        g = (self.wrong_spot if self.wrong_spot is not None
             else self.park_spot if self.park_spot is not None
             else self.off_spot if self.off_spot is not None
             else np.asarray(env.scene.goal, float))
        if self.detour is None and self.style != "deform":  # deform ignores the post
            b = _blocker(env.scene, c, g)
            if b is not None:
                p, size = b
                u = (g - c) / float(np.hypot(*(g - c)))
                self.detour = (p, size, u, np.array((-u[1], u[0])))
        if self.detour is None:
            return g, True
        p, size, u, n = self.detour
        along = float((c - p) @ u)
        if along > PASS_BY:
            self.detour = None
            return g, True
        side = self.side
        if env.time >= self.switch_at:
            if along < -SWITCH_AHEAD and not self.switched:
                self.switched = True
                self.info["switched_at"] = round(env.time, 2)
            side = -self.side if self.switched else self.side
        return p + side * n * (size + SIDE_OFFSET) + u * max(0.0, along + 1.0), False

    def _deform(self, felt: np.ndarray, d: np.ndarray, dist: float, speed: float,
                dt: float) -> np.ndarray:
        """deform's own velocity: update the bias b from the felt sideways pull (or take it from
        bias_replay), then head for the goal with b n added, capped at its drawn speed, with the
        braking taper (speed / self.speed) and stop radius of the other styles."""
        if dist > 1e-9:
            u = d / dist
            n = np.array((-u[1], u[0]))
            f = float(felt @ n)
            e = math.copysign(min(DEFORM_SAT, max(0.0, abs(f) - DEFORM_DEAD)), f)
        else:  # on the goal: no direction, the bias only decays
            n, e = np.zeros(2), 0.0
        if self.bias_replay is not None:
            k = len(self.bias_trace)
            self.bias = float(self.bias_replay[k]) if k < len(self.bias_replay) else 0.0
        else:
            self.bias = float(np.clip(math.exp(-dt / DEFORM_TAU) * self.bias
                                      + DEFORM_GAIN * e * dt, -DEFORM_CAP, DEFORM_CAP))
        self.bias_trace.append(self.bias)
        if dist <= STOP_RADIUS:
            return np.zeros(2)
        w = d / dist * self.speed + self.bias * n
        norm = float(np.hypot(*w))
        if norm > self.speed:
            w = w * (self.speed / norm)
        return w * (speed / self.speed)

    def act(self, env) -> np.ndarray:
        raw = env.raw_state()
        p, i = env.params, self.seat
        c = raw["bar_pos"][:2]
        bar_v = raw["bar_vel"][:2]
        felt = -np.asarray(raw["wrench_sensed"][i][:2])  # the bar's pull on this wrist
        tgt, final = self.target(env, c)
        d = tgt - c
        dist = float(np.hypot(*d))
        speed = self.speed * (min(1.0, dist / self.brake) if final else 1.0)
        if self.park_spot is not None and final and dist <= STOP_RADIUS and not self.parked:
            self.parked = True  # parker: from now on its own wish is to stand still
            self.info["parked_at"] = round(env.time, 2)
        own = d / dist * speed if dist > STOP_RADIUS and not self.parked else np.zeros(2)
        if self.style == "deform":
            own = self._deform(felt, d, dist, speed, p.decision_dt)
        if self.style in ("mild", "offby") and not self.gave_up and dist > STOP_RADIUS:
            against = float(felt @ (d / dist)) < -GIVE_UP_FORCE
            self.resisted = self.resisted + p.decision_dt if against else 0.0
            if self.resisted >= self.give_up_after:
                self.gave_up = True
                self.info["gave_up_at"] = round(env.time, 2)
        k = 1.0 if self.gave_up else self.compliance
        follow = bar_v + felt / FOLLOW_FORCE * p.max_speed
        v = (1.0 - k) * own + k * follow
        # turn: own wish = carry the bar lengthwise along v (not on the final approach); follower =
        # turn with the bar. Both keep the own base square to the bar (undo wrist twist), or the
        # wrist winds up to its limit and lets go.
        bar_yaw = env.bar_yaw()
        th = bar_yaw + (math.pi if i == 1 else 0.0)  # this robot's action frame
        turn_follow = float(raw["bar_angvel_world"][2]) / p.yaw_rate_cap
        turn_own = 0.0
        if float(np.hypot(*own)) > 0.1 and not (final and dist < SLOW_RADIUS):
            err = (math.atan2(own[1], own[0]) - bar_yaw + math.pi / 2) % math.pi - math.pi / 2
            turn_own = TURN_GAIN * err
        twist = (float(raw["robot_pose"][i][2]) - th + math.pi) % (2 * math.pi) - math.pi
        turn = (1.0 - k) * turn_own + k * turn_follow - TWIST_GAIN * twist
        cos, sin = math.cos(th), math.sin(th)
        ax = (v[0] * cos + v[1] * sin) / p.max_speed
        ay = (-v[0] * sin + v[1] * cos) / p.max_speed
        return np.clip(np.array((ax, ay, turn), np.float32), -1.0, 1.0)
