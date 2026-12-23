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
from who_leads.envs.tidycarry.obs import ObsSpace  # noqa: E402
from who_leads.envs.tidycarry.params import Params  # noqa: E402
from who_leads.envs.tidycarry.scene import pair_hits, route, transition_clear  # noqa: E402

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
                 wait=0.06, slew=0.30, last=None):
        self.p = np.array(poses, float)
        d = np.diff(self.p, axis=0)
        # a segment's length in grasp-point metres: translation plus the arc of the turn
        self.len = np.hypot(d[:, 0], d[:, 1]) + LEVER * np.abs(d[:, 2])
        self.len = np.maximum(self.len, 1e-6)
        self.k, self.s = 0, 0.0
        self.v_max, self.v_corner, self.accel = v_max, v_corner, accel
        self.kp, self.kyaw, self.wait = kp, kyaw, wait
        self.v = 0.0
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
    cap = 0.94 * params.max_speed
    trips = []
    for i, sc in list(enumerate(eval_scenes(a.kind, a.offset + a.n, params, a.key)))[a.offset:]:
        obs, info = env.reset(scene=sc)
        shapes = ShapeSet.of_scene(sc)
        space = ObsSpace.from_scene(sc)
        nw = space.n_walls
        known = set(range(len(sc.obstacles))) if a.known_range is None else set()
        tracker, margin, plans, stuck = None, None, 0, 0
        min_gap, events, lag_max = math.inf, [], 0.0
        margins_used = []
        while True:
            raw = env.raw_state()
            bar = (float(raw["bar_pos"][0]), float(raw["bar_pos"][1]), float(env.bar_yaw()))
            new = False
            if a.known_range is not None:
                pts = np.array([complex(*p[:2]) for p in raw["robot_pose"]])
                near = (space.distances(pts)[:, nw:] <= a.known_range).any(0)
                seen = set(np.flatnonzero(near).tolist())
                new = bool(seen - known)
                known |= seen
            if tracker is None or new:
                view = dataclasses.replace(
                    sc, obstacles=tuple(sc.obstacles[k] for k in sorted(known)),
                    start_center=bar[:2], start_yaw=bar[2], meta=None)
                poses, m = plan(view, params, margins)
                plans += 1
                last = None if tracker is None else tracker.last
                lag_max = max(lag_max, 0.0 if tracker is None else tracker.lag_max)
                if poses is not None:
                    tracker, margin = Tracker(poses, v_max=a.v_max, last=last), m
                    margins_used.append(m)
                else:
                    tracker = Tracker([bar, bar], last=last)  # no route known: stand still
                    margins_used.append(None)
                    stuck += 1
            tw = tracker.twist(bar, params.decision_dt, cap)
            obs, _, term, trunc, info = env.step(actions(tw, bar[2], params))
            events += list(info["events"])
            f = body_footprints(env.raw_state(), params)
            d = shapes.distances(*zip(*f.values(), strict=True))
            min_gap = min(min_gap, float(d.min()),
                          float(shapes.polygon_distance(bar_outline(env.raw_state(), params))))
            if term or trunc:
                break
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
