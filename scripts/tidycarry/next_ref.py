"""next_ref.py OUT.json --kind T8 [--key 8] [--n 64] [--known-range R] [--margins 0.25,0.15,0.1,0.05]

A planner-driven reference pair (t148-next research tool; evaluation only): is a scene solvable
by two robots under the spec's servo, speed, grip and time limits at all?

Both robots are driven by ONE controller that knows the scene (not a learned robot and not a
partner for anything: a measuring stick). It plans a route for the rigid pair with the scene's
own route search (scene.route) at the largest clearance margin of --margins that has a route,
shortens it with exact swept-move checks (scene.transition_clear), and tracks it with a
feedforward + feedback bar twist that both robots ask for (so they never pull against each other).

--known-range R (metres): the planner only knows the obstacles whose surface has been within R
of either base centre so far (the robots' own sensing rule with R = 4), and plans again from the
current pose whenever a new one appears: a check of whether the 4 m sensing range is enough.
Without it the planner knows the whole scene from the start.

Per trip: outcome, time, the margin of the route, number of plans, the smallest true gap.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from analyze_run import describe, phase  # noqa: E402
from reward import ShapeSet, bar_outline, body_footprints  # noqa: E402
from train_ppo import eval_scenes, task_of  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.obs import POS_SCALE, ObsSpace  # noqa: E402
from who_leads.envs.tidycarry.params import Params  # noqa: E402
from who_leads.envs.tidycarry.scene import (  # noqa: E402
    ROUTE_MARGIN,
    pair_hits,
    route,
    transition_clear,
)

LEVER = 0.80  # m, grasp offset: a bar yaw rate w moves a grasp point at LEVER * w


def wrap_pi(a: float) -> float:
    """a folded into (-pi/2, pi/2]: the pair is the same turned by pi."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def plan(scene, params, margins):
    """(poses, margin) of the shortened route at the largest margin that has one, or (None, None).
    Poses (x, y, yaw) with yaw unwrapped from the start yaw."""
    for m in margins:
        if pair_hits(scene, scene.start_center, scene.start_yaw, scene.walls + scene.obstacles,
                     margin=m, params=params):
            continue
        r = route(scene, params, m)
        if r is None:
            continue
        poses = list(r[1])
        short = [poses[0]]
        i = 0
        while i < len(poses) - 1:  # greedy: the farthest pose reachable by one checked move
            j = len(poses) - 1
            while j > i + 1 and not transition_clear(scene, poses[i], poses[j], params, m):
                j -= 1
            short.append(poses[j])
            i = j
        out = [short[0]]
        for x, y, yaw in short[1:]:
            out.append((x, y, out[-1][2] + wrap_pi(yaw - out[-1][2])))
        return out, m
    return None, None


class Tracker:
    """Tracks a list of poses: a point moves along the path at a speed that respects the grasp
    speed cap, slows before every vertex and waits when the pair lags; the bar twist asked for is
    the point's velocity plus a pull toward it."""

    def __init__(self, poses, v_max=0.42, v_corner=0.05, accel=0.25, kp=2.5, kyaw=2.5,
                 wait=0.06, slew=0.30, last=None, v0=0.0):
        self.p = np.array(poses, float)
        d = np.diff(self.p, axis=0)
        # a segment's length in grasp-point metres: translation plus the arc of the turn
        self.len = np.hypot(d[:, 0], d[:, 1]) + LEVER * np.abs(d[:, 2])
        self.len = np.maximum(self.len, 1e-6)
        self.k, self.s = 0, 0.0
        self.v_max, self.v_corner, self.accel = v_max, v_corner, accel
        self.kp, self.kyaw, self.wait = kp, kyaw, wait
        self.v = v0
        # the twist asked for changes by at most `slew` m/s^2 at the grasp points (the servo's own
        # ramp is 0.5 m/s^2 per robot: a faster change makes the two robots ramp differently and
        # the stiff wrists, 22 N at 1.8 cm, let go)
        self.slew = slew
        self.last = np.zeros(3) if last is None else np.array(last, float)
        self.lag_max = 0.0

    def done(self) -> bool:
        return self.k >= len(self.len)

    def ref(self):
        if self.done():
            return self.p[-1], np.zeros(3)
        f = self.s / self.len[self.k]
        a, b = self.p[self.k], self.p[self.k + 1]
        return a + f * (b - a), (b - a) / self.len[self.k]  # pose, d pose / d s

    def twist(self, pose, dt: float, cap: float):
        """World bar twist (vx, vy, w) for the current bar pose (x, y, yaw)."""
        ref, tangent = self.ref()
        err = ref - np.asarray(pose)
        err[2] = (err[2] + math.pi) % (2 * math.pi) - math.pi  # the measured yaw wraps at +-pi
        lag = math.hypot(err[0], err[1]) + LEVER * abs(err[2])
        self.lag_max = max(self.lag_max, lag)
        if not self.done():
            left = self.len[self.k] - self.s
            last = self.k == len(self.len) - 1
            v_end = 0.0 if last else self.v_corner
            want = min(self.v_max, math.sqrt(v_end**2 + 2 * self.accel * left))
            want *= max(0.0, 1.0 - lag / self.wait)
            self.v = min(want, self.v + self.accel * dt)
            self.s += self.v * dt
            while not self.done() and self.s >= self.len[self.k]:
                self.s -= self.len[self.k]
                self.k += 1
            if self.done():
                self.s = 0.0
        ff = tangent * (0.0 if self.done() else self.v)
        tw = np.array((ff[0] + self.kp * err[0], ff[1] + self.kp * err[1],
                       ff[2] + self.kyaw * err[2]))
        speed = math.hypot(tw[0], tw[1]) + LEVER * abs(tw[2])
        if speed > cap:
            tw *= cap / speed
        step = tw - self.last
        size = math.hypot(step[0], step[1]) + LEVER * abs(step[2])
        if size > self.slew * dt:
            tw = self.last + step * (self.slew * dt / size)
        self.last = tw
        return tw


class Pilot:
    """The planner and tracker of one trip. `twist(env)` gives the world bar twist to ask for now.
    known_range None: the whole scene is known from the start. Otherwise only the obstacles whose
    surface has been within known_range of either base centre; when a new one appears the rest of
    the route is checked against it (exact swept moves) and planned again only if it is blocked,
    keeping the speed."""

    def __init__(self, sc, params: Params, margins, known_range=None, v_max=0.42, wait=0.06,
                 replan_lag=None):
        self.wait, self.replan_lag = wait, replan_lag
        self.sc, self.params, self.margins, self.range, self.v_max = sc, params, margins, \
            known_range, v_max
        self.space = ObsSpace.from_scene(sc)
        self.known = set(range(len(sc.obstacles))) if known_range is None else set()
        self.tracker, self.margin = None, None
        self.plans, self.stuck, self.margins_used, self.lag_max = 0, 0, [], 0.0
        self.cap = 0.94 * params.max_speed

    def _view(self, bar):
        return dataclasses.replace(
            self.sc, obstacles=tuple(self.sc.obstacles[k] for k in sorted(self.known)),
            start_center=bar[:2], start_yaw=bar[2], meta=None)

    def _blocked(self, bar) -> bool:
        """True if the rest of the tracked route is not clear of what is known now."""
        t = self.tracker
        if t is None or t.done():
            return t is None
        view = self._view(bar)
        ref, _ = t.ref()
        poses = [tuple(bar), tuple(ref)] + [tuple(q) for q in t.p[t.k + 1:]]
        return any(not transition_clear(view, a, b, self.params, ROUTE_MARGIN)
                   for a, b in zip(poses, poses[1:], strict=False))

    def twist(self, env) -> np.ndarray:
        raw = env.raw_state()
        bar = (float(raw["bar_pos"][0]), float(raw["bar_pos"][1]), float(env.bar_yaw()))
        new = False
        if self.range is not None:
            pts = np.array([complex(*q[:2]) for q in raw["robot_pose"]])
            near = (self.space.distances(pts)[:, self.space.n_walls:] <= self.range).any(0)
            seen = set(np.flatnonzero(near).tolist())
            new = bool(seen - self.known)
            self.known |= seen
        far = False
        if self.replan_lag is not None and self.tracker is not None:  # pushed far off the route
            err = self.tracker.ref()[0] - np.asarray(bar)
            err[2] = (err[2] + math.pi) % (2 * math.pi) - math.pi
            far = math.hypot(err[0], err[1]) + LEVER * abs(err[2]) > self.replan_lag
        if self.tracker is None or far or (new and self._blocked(bar)):
            poses, m = plan(self._view(bar), self.params, self.margins)
            self.plans += 1
            last = None if self.tracker is None else self.tracker.last
            v0 = 0.0 if self.tracker is None else self.tracker.v
            self.lag_max = max(self.lag_max, 0.0 if self.tracker is None else self.tracker.lag_max)
            if poses is not None:
                self.tracker, self.margin = Tracker(poses, v_max=self.v_max, wait=self.wait,
                                                    last=last, v0=v0), m
                self.margins_used.append(m)
            else:
                self.tracker = Tracker([bar, bar], last=last)  # no route known: stand still
                self.margins_used.append(None)
                self.stuck += 1
        return self.tracker.twist(bar, self.params.decision_dt, self.cap)


class RouteHint:
    """A route hint for each robot: the point D metres ahead of the bar on a route planned from the
    obstacles that robot itself has had within `rng` of its own base so far (rng < 0: all of them
    from the start; shared=True: one route from what either robot has sensed, the first probe of
    next_diag). `apply(env, o)` writes it over the goal channels (26-27: the goal in the robot's
    own frame / POS_SCALE), so a robot that heads for its "goal" heads along its own route. The two
    robots may plan different routes: nothing is passed between them."""

    def __init__(self, sc, params: Params, ahead: float, rng: float, margins, shared=False):
        self.sc, self.params, self.ahead, self.margins = sc, params, ahead, margins
        self.space = ObsSpace.from_scene(sc)
        self.n = 1 if shared else 2
        # rng: one range, or one per robot (Params.obstacle_range); None or < 0 = everything
        rng = [rng, rng] if rng is None or np.isscalar(rng) else list(rng)
        self.rng = np.array([-1.0 if r is None else float(r) for r in rng])
        every = set(range(len(sc.obstacles)))
        self.known = [set(every) if self.rng[i] < 0 else set() for i in range(self.n)]
        self.path = [None] * self.n
        self.plans, self.fails = 0, 0

    def _plan(self, i: int, bar) -> None:
        view = dataclasses.replace(
            self.sc, obstacles=tuple(self.sc.obstacles[k] for k in sorted(self.known[i])),
            start_center=(bar[0], bar[1]), start_yaw=bar[2], meta=None)
        poses, _ = plan(view, self.params, self.margins)
        self.plans += 1
        if poses is None:  # no route from here with what is known: keep the old one, or the goal
            self.fails += 1
            if self.path[i] is None:
                self.path[i] = np.array([bar[:2], self.sc.goal], float)
            return
        self.path[i] = np.array([q[:2] for q in poses], float)

    def _ahead(self, p: np.ndarray, c: np.ndarray) -> np.ndarray:
        """The point of path p nearest to c, then `ahead` metres further along it."""
        seg = p[1:] - p[:-1]
        ln = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
        f = np.clip(((c - p[:-1]) * seg).sum(1) / ln**2, 0.0, 1.0)
        foot = p[:-1] + f[:, None] * seg
        k = int(np.argmin(np.hypot(*(foot - c).T)))
        left, at = self.ahead, foot[k]
        while True:
            rest = float(np.hypot(*(p[k + 1] - at)))
            if rest >= left:
                return at + (p[k + 1] - at) * (left / max(rest, 1e-9))
            left -= rest
            k += 1
            at = p[k]
            if k >= len(p) - 1:
                return p[-1]

    def points(self, env) -> np.ndarray:
        """(2, 2): each robot's hint point in the world."""
        raw = env.raw_state()
        bar = (float(raw["bar_pos"][0]), float(raw["bar_pos"][1]), float(env.bar_yaw()))
        near = None
        if (self.rng >= 0).any():
            pts = np.array([complex(*q[:2]) for q in raw["robot_pose"]])
            near = self.space.distances(pts)[:, self.space.n_walls:] <= self.rng[:, None]
        out = np.empty((2, 2))
        for i in range(self.n):
            new = False
            if near is not None:
                seen = set(np.flatnonzero(near.any(0) if self.n == 1 else near[i]).tolist())
                new = bool(seen - self.known[i])
                self.known[i] |= seen
            if self.path[i] is None or new:
                self._plan(i, bar)
            out[i] = self._ahead(self.path[i], np.array(bar[:2]))
        if self.n == 1:
            out[1] = out[0]
        return out

    def apply(self, env, o: np.ndarray) -> np.ndarray:
        pts = self.points(env)
        for i, (x, y, yaw) in enumerate(np.asarray(env.raw_state()["robot_pose"], float)):
            dx, dy = pts[i, 0] - x, pts[i, 1] - y
            c, s = math.cos(-yaw), math.sin(-yaw)
            o[i, 26] = (dx * c - dy * s) / POS_SCALE
            o[i, 27] = (dx * s + dy * c) / POS_SCALE
        return o


def actions(tw, bar_yaw: float, params: Params) -> np.ndarray:
    c, s = math.cos(bar_yaw), math.sin(bar_yaw)
    ax = (tw[0] * c + tw[1] * s) / params.max_speed
    ay = (-tw[0] * s + tw[1] * c) / params.max_speed
    t = tw[2] / params.yaw_rate_cap
    return np.clip(np.array(((ax, ay, t), (-ax, -ay, t)), np.float32), -1.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--kind", default="T8")
    ap.add_argument("--key", type=int, default=8)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--known-range", type=float, default=None)
    ap.add_argument("--margins", default="0.25,0.15,0.10,0.05")
    ap.add_argument("--v-max", type=float, default=0.42)
    a = ap.parse_args()
    if a.key in (7, 9):
        raise SystemExit("keys 7 and 9 are not for this tool")
    margins = [float(x) for x in a.margins.split(",")]
    params = Params()
    env = TidyCarryEnv(task_of(a.kind), params, record=True)
    trips = []
    for i, sc in list(enumerate(eval_scenes(a.kind, a.offset + a.n, params, a.key)))[a.offset:]:
        obs, info = env.reset(scene=sc)
        shapes = ShapeSet.of_scene(sc)
        pilot = Pilot(sc, params, margins, a.known_range, a.v_max)
        min_gap, events = math.inf, []
        while True:
            tw = pilot.twist(env)
            obs, _, term, trunc, info = env.step(actions(tw, env.bar_yaw(), params))
            events += list(info["events"])
            f = body_footprints(env.raw_state(), params)
            d = shapes.distances(*zip(*f.values(), strict=True))
            min_gap = min(min_gap, float(d.min()),
                          float(shapes.polygon_distance(bar_outline(env.raw_state(), params))))
            if term or trunc:
                break
        margin, plans, stuck, margins_used = pilot.margin, pilot.plans, pilot.stuck, \
            pilot.margins_used
        lag_max, tracker = pilot.lag_max, pilot.tracker
        row = describe(env, info, env.frames, events)
        row["phase"] = phase(row)
        row.update({"i": i, "n_obst": len(sc.obstacles), "margin": margin, "plans": plans,
                    "no_route_plans": stuck, "margins_used": margins_used,
                    "min_gap": round(min_gap, 3),
                    "lag_max": round(max(lag_max, tracker.lag_max), 3),
                    "route": (sc.meta or {}).get("geodesic_len_m"),
                    "events": [e for e in events if not e.startswith("touch")][:6]})
        trips.append(row)
        print(i, row["outcome"], row["phase"], row["time"], margin, plans, round(min_gap, 3),
              flush=True)
    ok = sum(t["outcome"] == "success" for t in trips)
    Path(a.out).write_text(json.dumps({"meta": vars(a) | {"out": None}, "success": ok,
                                       "n": len(trips), "trips": trips}))
    print(f"{a.kind} key {a.key}: {ok}/{len(trips)}", flush=True)


if __name__ == "__main__":
    main()
