"""next_diag.py OUT.json --model MODEL.zip --kind T8 [--key 8] [--n 64] [probes]

A robot with a copy of itself on held-out scenes (t148-next research tool; evaluation only), with
a record of every decision and optional probes that change one thing at test time. It answers
"how do trips fail" and "what would help" without any training.

Per trip: the usual row of cross_eval (outcome, phase, ...), the scene's route length, and per
decision: time, bar pose and speed, both base poses, both executed actions, and the true gap
(m) from each base and from the bar to the nearest wall or obstacle (reward.ClearTrue geometry).

Probes (each off by default; a run with none is the deterministic self pair of cross_eval):
  --speed-scale S     the forward / left part of every action is multiplied by S (turn is kept)
  --inflate D         every listed wall / obstacle looks D metres larger on each side to the
                      policy (half sizes in its observation); the physics is unchanged
  --governor LO,HI    a speed limit from the true gap g (smallest of both bases and the bar):
                      the forward / left action is scaled by clip((g - LO) / (HI - LO), FLOOR, 1)
  --governor-floor F  the smallest scale of the governor (default 0.25: 0.125 m/s, under the
                      0.15 m/s at which a contact counts as a collision)
  --stochastic        actions are sampled (as in the training lanes) instead of the mean
  --range R           the robots list obstacles within R metres (spec: 4)
  --time-limit T      trip limit in seconds (the robots' time input stays relative to 45 s)
  --light             no per-decision record (smaller file)
  --see first|none    the robots are shown only obstacle 0 (the one planted on the start-goal
                      line of a blocked scene) or no obstacle; walls stay; the physics keeps all
  --keep first        the scene itself keeps only obstacle 0 (the others are removed for real)
  --torch-seed N      seed of the action sampling (--stochastic)
  --carrot D          route hint, no training: both robots are told a point D metres ahead on a
                      planned route (next_ref.plan, the scene's own route search) in place of the
                      goal, until the goal itself is within D. The planner knows the obstacles
                      seen so far within --carrot-range of either base (default 4 m, the robots'
                      own sensing rule; a negative value = the whole scene) and plans again when a
                      new one blocks the rest of the route.
  --carrot-margins    clearance margins the planner tries, widest first (default 0.3,0.2,0.1,0.05)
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

import cross_eval as ce  # noqa: E402
from analyze_run import describe, phase  # noqa: E402
from reward import ShapeSet, bar_outline, body_footprints  # noqa: E402
from train_ppo import eval_scenes, run_params, task_of  # noqa: E402

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.obs import N_NEAREST, POS_SCALE, SLOT_SIZE, ObsSpace  # noqa: E402
from who_leads.envs.tidycarry.scene import route_length  # noqa: E402


def gaps(env, shapes: ShapeSet) -> list[float]:
    """True gap (m) of robot 0's base, robot 1's base and the bar to the nearest static."""
    raw = env.raw_state()
    f = body_footprints(raw, env.params)
    d = shapes.distances(*zip(*f.values(), strict=True))
    return [float(d[0]), float(d[1]), float(shapes.polygon_distance(bar_outline(raw, env.params)))]


def inflate(o: np.ndarray, d: float) -> np.ndarray:
    """The observation with every present slot's half sizes grown by d metres."""
    if not d:
        return o
    o = o.copy()
    for k in range(N_NEAREST):
        b = 29 + k * SLOT_SIZE
        present = o[:, b] > 0.5
        o[present, b + 4] += d / POS_SCALE
        o[present, b + 5] += d / POS_SCALE
    return o


class Carrot:
    """The route hint of --carrot: the point D metres ahead of the bar on a route planned from what
    has been sensed so far."""

    def __init__(self, sc, params, ahead: float, rng: float, margins):
        from who_leads.envs.tidycarry.obs import ObsSpace as Space

        self.sc, self.params, self.ahead, self.rng, self.margins = sc, params, ahead, rng, margins
        self.space = Space.from_scene(sc)
        self.known = set(range(len(sc.obstacles))) if rng < 0 else set()
        self.path, self.margin, self.plans, self.fails = None, None, 0, 0

    def _plan(self, bar) -> None:
        import next_ref

        view = dataclasses.replace(
            self.sc, obstacles=tuple(self.sc.obstacles[k] for k in sorted(self.known)),
            start_center=(bar[0], bar[1]), start_yaw=bar[2], meta=None)
        poses, m = next_ref.plan(view, self.params, self.margins)
        self.plans += 1
        if poses is None:  # no route from here with what is known: keep the old one, or the goal
            self.fails += 1
            if self.path is None:
                self.path = np.array([bar[:2], self.sc.goal], float)
            return
        self.path, self.margin = np.array([p[:2] for p in poses], float), m

    def point(self, env) -> np.ndarray:
        raw = env.raw_state()
        bar = (float(raw["bar_pos"][0]), float(raw["bar_pos"][1]), float(env.bar_yaw()))
        new = False
        if self.rng >= 0:
            pts = np.array([complex(*p[:2]) for p in raw["robot_pose"]])
            near = (self.space.distances(pts)[:, self.space.n_walls:] <= self.rng).any(0)
            seen = set(np.flatnonzero(near).tolist())
            new = bool(seen - self.known)
            self.known |= seen
        if self.path is None or new:
            self._plan(bar)
        # the point of the path nearest to the bar centre, then `ahead` metres further along it
        p, c = self.path, np.array(bar[:2])
        seg = p[1:] - p[:-1]
        ln = np.maximum(np.hypot(seg[:, 0], seg[:, 1]), 1e-9)
        f = np.clip(((c - p[:-1]) * seg).sum(1) / ln**2, 0.0, 1.0)
        foot = p[:-1] + f[:, None] * seg
        k = int(np.argmin(np.hypot(*(foot - c).T)))
        left = self.ahead
        at = foot[k]
        while True:
            rest = float(np.hypot(*(p[k + 1] - at)))
            if rest >= left:
                return at + (p[k + 1] - at) * (left / max(rest, 1e-9))
            left -= rest
            k += 1
            at = p[k]
            if k >= len(p) - 1:
                return p[-1]


def with_carrot(o: np.ndarray, env, point: np.ndarray) -> np.ndarray:
    """The observation with the goal channels (26-27, own frame, / POS_SCALE) pointing at `point`."""
    o = o.copy()
    for i, (x, y, yaw) in enumerate(np.asarray(env.raw_state()["robot_pose"], float)):
        dx, dy = point[0] - x, point[1] - y
        c, s = math.cos(-yaw), math.sin(-yaw)
        o[i, 26] = (dx * c - dy * s) / POS_SCALE
        o[i, 27] = (dx * s + dy * c) / POS_SCALE
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", default="T8")
    ap.add_argument("--key", type=int, default=8)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--speed-scale", type=float, default=1.0)
    ap.add_argument("--inflate", type=float, default=0.0)
    ap.add_argument("--governor", default="")
    ap.add_argument("--governor-floor", type=float, default=0.25)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--range", type=float, default=None)
    ap.add_argument("--time-limit", type=float, default=None)
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--see", default="all", choices=("all", "first", "none"))
    ap.add_argument("--keep", default="all", choices=("all", "first"))
    ap.add_argument("--torch-seed", type=int, default=None)
    ap.add_argument("--carrot", type=float, default=0.0)
    ap.add_argument("--carrot-range", type=float, default=4.0)
    ap.add_argument("--carrot-margins", default="0.3,0.2,0.1,0.05")
    a = ap.parse_args()
    if a.key in (7, 9):
        raise SystemExit("keys 7 and 9 are not for this tool")
    import torch

    torch.set_num_threads(1)
    if a.torch_seed is not None:
        torch.manual_seed(a.torch_seed)
    seats = [ce.make_seat(a.model), ce.make_seat(a.model)]
    params = run_params(seats[0].cfg, "spec")
    if a.range is not None:
        params = dataclasses.replace(params, obstacle_range=a.range)
    gov = tuple(float(x) for x in a.governor.split(",")) if a.governor else None
    env = TidyCarryEnv(task_of(a.kind), params, record=True)
    rng = np.random.default_rng(1234)
    trips = []
    for i, sc in enumerate(eval_scenes(a.kind, a.n, params, a.key)):
        own_limit = None
        full = sc
        if a.keep == "first":
            sc = dataclasses.replace(sc, obstacles=sc.obstacles[:1])
        if a.time_limit is not None:
            own_limit, sc = sc.time_limit_s, dataclasses.replace(sc, time_limit_s=a.time_limit)
        obs, info = env.reset(scene=sc)
        if a.see != "all":  # what the robots are shown, not what is there
            shown = sc.obstacles[:1] if a.see == "first" else ()
            env.obs_space = ObsSpace.from_scene(dataclasses.replace(sc, obstacles=shown))
            obs = env.observe()
        shapes = ShapeSet.of_scene(sc)
        carrot = Carrot(sc, params, a.carrot, a.carrot_range,
                        [float(x) for x in a.carrot_margins.split(",")]) if a.carrot else None
        for j, x in enumerate(seats):
            x.reset(env, j, rng)
        events, dec = [], []
        g = gaps(env, shapes)
        g0 = list(g)
        while True:
            o = inflate(ce.policy_obs(env, obs, own_limit), a.inflate)
            if carrot is not None:
                o = with_carrot(o, env, carrot.point(env))
            if a.stochastic:
                act = np.stack([
                    x.model.predict(x.norm.normalize_obs(o[j:j + 1]), deterministic=False)[0][0]
                    for j, x in enumerate(seats)]).astype(np.float32)
            else:
                act = np.stack([x.act(env, o) for x in seats]).astype(np.float32)
            act = np.clip(act, -1.0, 1.0)
            scale = a.speed_scale
            if gov:
                lo, hi = gov
                scale *= min(1.0, max(a.governor_floor, (min(g) - lo) / (hi - lo)))
            act[:, :2] *= scale
            obs, _, term, trunc, info = env.step(act)
            for x in seats:
                x.push(obs, act)
            ev = list(info["events"])
            events += ev
            g = gaps(env, shapes)
            if not a.light:
                rp = np.asarray(info["robot_pose"], float)
                dec.append([round(float(info["time"]), 2),
                            *np.round(info["bar_pos"][:2], 3).tolist(),
                            round(float(info["bar_yaw"]), 3),
                            *np.round(info["bar_lin_vel"][:2], 3).tolist(),
                            round(float(info["bar_ang_vel"][2]), 3),
                            *np.round(rp.ravel(), 3).tolist(),
                            *np.round(act.ravel(), 2).tolist(),
                            *np.round(g, 3).tolist()])
            if term or trunc:
                break
        row = describe(env, info, env.frames, events)
        row["phase"] = phase(row)
        row.update(ce.arrival(env))
        row.update({"i": i, "n_obst": len(sc.obstacles), "route": route_length(full, params),
                    "straight": round(math.dist(sc.start_center, sc.goal), 3),
                    "events": [e for e in events if not e.startswith("touch")][:6],
                    "gap0": [round(x, 3) for x in g0], "gap_end": [round(x, 3) for x in g]})
        if carrot is not None:
            row.update({"plans": carrot.plans, "plan_fails": carrot.fails, "margin": carrot.margin})
        trips.append({"row": row, "dec": dec})
        print(i, row["outcome"], row["phase"], row["time"], flush=True)
    ok = sum(t["row"]["outcome"] == "success" for t in trips)
    meta = {k: v for k, v in vars(a).items() if k != "out"}
    meta["dec_columns"] = ["t", "bar_x", "bar_y", "bar_yaw", "bar_vx", "bar_vy", "bar_w",
                           "r0_x", "r0_y", "r0_yaw", "r1_x", "r1_y", "r1_yaw",
                           "a0_f", "a0_l", "a0_t", "a1_f", "a1_l", "a1_t",
                           "gap_r0", "gap_r1", "gap_bar"]
    Path(a.out).write_text(json.dumps({"meta": meta, "success": ok, "n": len(trips),
                                       "trips": trips}))
    print(f"{a.kind} key {a.key}: {ok}/{len(trips)}", flush=True)


if __name__ == "__main__":
    main()
