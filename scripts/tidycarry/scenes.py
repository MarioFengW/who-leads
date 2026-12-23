"""Scene kinds of train_ppo.py (--scenes, --ramp-from) and the robot a run trains or is tested
with: which scene a training trip or a held-out test gets, and the Params of a run."""

from __future__ import annotations

import argparse
import dataclasses
import math
import re

import numpy as np

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import (
    _TASK_CODE,
    TASKS,
    Scene,
    Shape,
    _finish,
    _sample_scene_steps,
    has_roomy_route_steps,
    sample_scene,
    scene_from_seed,
    scene_from_seed_steps,
    task_count,
    wall_clear,
)

EMPTY_TRIPS = {"empty-short": (1.0, 3.0), "empty-long": (3.0, 7.0)}
T1_AIDS = ("T1clear", "T1small")
EXAM_LIKE = ("T1e", "T4e", "T8e")  # training seeds, the spec's "eval" layout (exam-style trips)
GOAL_APPROACH = "goal-approach"  # endgame drill (who-leads PROPOSAL B4), plays as T1
SCENE_KINDS = (tuple(t for t in TASKS if t != "Maze") + tuple(EMPTY_TRIPS) + T1_AIDS + EXAM_LIKE
               + (GOAL_APPROACH,))
# Count kinds (who-leads t148-next): "T<n>" / "T<n>e" = n obstacles in the training / exam layout
# (T1, T4, T8 are the old kinds); "TR<a>-<b>" / "TR<a>-<b>e" = a count drawn per trip, uniform in
# a..b, from the trip's seed (so a seed still fixes its scene).
_COUNT_KIND = re.compile(r"T(\d+)(e?)")
_RANDOM_KIND = re.compile(r"TR(\d+)-(\d+)(e?)")


def count_kind(kind: str) -> tuple[str, str] | None:
    """(task, layout) of a fixed-count kind "T<n>" or "T<n>e", else None."""
    m = _COUNT_KIND.fullmatch(kind)
    if m and task_count("T" + m.group(1)) is not None:
        return "T" + m.group(1), "eval" if m.group(2) else "train"
    return None


def random_kind(kind: str) -> tuple[int, int, str] | None:
    """(lowest count, highest count, layout) of a random-count kind "TR<a>-<b>[e]", else None."""
    m = _RANDOM_KIND.fullmatch(kind)
    if m and int(m.group(1)) <= int(m.group(2)) and task_count("T" + m.group(2)) is not None:
        return int(m.group(1)), int(m.group(2)), "eval" if m.group(3) else "train"
    return None


def random_count(kind: str, seed: int) -> int:
    """The obstacle count a random-count kind gives this seed."""
    lo, hi, _ = random_kind(kind)
    return int(np.random.default_rng([4177, int(seed)]).integers(lo, hi + 1))


def is_kind(kind: str) -> bool:
    return kind in SCENE_KINDS or count_kind(kind) is not None or random_kind(kind) is not None


def exam_like(kind: str) -> bool:
    """True for a kind in the exam layout (its scenes get a route check)."""
    if kind in EXAM_LIKE:
        return True
    c, r = count_kind(kind), random_kind(kind)
    return bool((c and c[1] == "eval") or (r and r[2] == "eval"))


GA_DIST = (0.8, 1.6)  # m from the goal, on the start -> goal line of the T1e scene
GA_YAW = math.radians(20.0)  # bar yaw offset from the line, uniform in +-
GA_SPEED = (0.15, 0.40)  # m/s toward the goal, the bar and both bases
GA_LIMIT = 15.0  # s, trip limit
GA_TIME_SCALE = 45.0  # s: time input = (limit - t) / 45, as for a 45 s trip's last 15 s
GA_CLEAR = 0.2  # m: bar and both bases at least this far from posts and walls at the start
GA_TRIES = 32  # start draws per T1e scene before the next one


def empty_scene(kind: str, seed: int, params: Params, route_margin: float | None = None) -> Scene:
    """Empty arena, random start pose, goal at a 1-3 m (short) or 3-7 m (long) trip.
    `route_margin` (None or 0 = off): draw again (same stream) until the scene has a roomy route
    (scene.has_roomy_route_steps: in an empty arena it only fails for a goal in a corner)."""
    return _finish(_empty_scene_steps(kind, seed, params, route_margin))


def _empty_scene_steps(kind: str, seed: int, params: Params, route_margin: float | None):
    rng = np.random.default_rng([99, seed])
    lo, hi = EMPTY_TRIPS[kind]
    w, h = params.arena
    while True:
        start = (float(rng.uniform(1.5, w - 1.5)), float(rng.uniform(1.5, h - 1.5)))
        trip, heading = rng.uniform(lo, hi), rng.uniform(-math.pi, math.pi)
        goal = (start[0] + trip * math.cos(heading), start[1] + trip * math.sin(heading))
        sc = Scene(kind, seed, params.arena, (), (), start, float(rng.uniform(-math.pi, math.pi)),
                   goal, params.time_limit)
        if wall_clear(sc, goal):
            if route_margin and not (yield from has_roomy_route_steps(sc, params, route_margin)):
                continue
            return sc


def train_params(a) -> Params:
    """The robot a training run uses: spec v3 defaults plus its training-only choices."""
    f, m = (float(x) for x in str(a.wrist_noise).split(","))
    r = None if str(a.obstacle_range).lower() == "none" else float(a.obstacle_range)
    return dataclasses.replace(Params(twist_mode=a.twist_mode), contact_ends_episode=a.contact_ends,
                               wrist_noise_force=f, wrist_noise_moment=m, obstacle_range=r)


def run_params(cfg: dict, rules: str = "spec") -> Params:
    """Params to test a saved run (cfg = its cmd.txt arguments). "spec": the fixed spec v3 robot
    and evaluation rules (Params()), whatever the run trained with. "train": the rules it trained
    under (its twist mode and training choices); runs from before spec v3 (no "wrist_noise"
    argument) get the old robot (374 N servo, free yaw without stiffness or limit, no noise, no
    obstacle range, every contact a collision)."""
    if rules == "spec":
        return Params()
    if rules != "train":
        raise ValueError(f"rules must be spec or train, got {rules!r}")
    if "wrist_noise" not in cfg:
        return dataclasses.replace(
            Params(twist_mode=cfg["twist_mode"]), push_cap=374.0, free_yaw_k=0.0, yaw_limit=None,
            wrist_noise_force=0.0, wrist_noise_moment=0.0, obstacle_range=None,
            collision_speed=0.0, contact_ends_episode=bool(cfg["contact_ends"]))
    return train_params(argparse.Namespace(**cfg))


def task_of(kind: str) -> str:
    """The env task a scene kind runs as."""
    if kind in TASKS:
        return kind
    if kind in EXAM_LIKE:
        return kind[:-1]
    if count_kind(kind):
        return count_kind(kind)[0]
    if random_kind(kind):
        return f"T{random_kind(kind)[1]}"
    return "T1"  # goal-approach too


def goal_approach_scene(seed: int, params: Params) -> Scene:
    """Endgame drill (PROPOSAL B4): the T1e scene of `seed` with the start moved onto its
    start -> goal line, GA_DIST m from the goal, the bar yawed by +-GA_YAW from the line (either
    robot in front, drawn), bar and both bases moving toward the goal at GA_SPEED (meta
    "start_velocity": env.reset sets it, servos included), a GA_LIMIT s trip whose time input is
    scaled by GA_TIME_SCALE (meta "time_scale_s", lanes._obs). A start where the bar or a base is
    closer than GA_CLEAR m to a post or wall is redrawn (GA_TRIES times, then the T1e scene of the
    next derived seed)."""
    from reward import ShapeSet  # the true shapes (oriented boxes, discs) and signed distances

    bar_half = (params.bar_length / 2, params.bar_width / 2)
    base_half = (params.base_length / 2, params.base_width / 2)
    for k in range(1000):
        sub = seed if k == 0 else int(np.random.default_rng([seed, 31, k]).integers(0, 10**9))
        sc = scene_from_seed("T1", sub, params, "eval")
        shapes = ShapeSet.of_scene(sc)
        rng = np.random.default_rng([_TASK_CODE["T1"], 31, int(seed), k])
        g, s = np.asarray(sc.goal, float), np.asarray(sc.start_center, float)
        u = (s - g) / float(np.hypot(*(s - g)))  # goal -> original start
        heading = math.atan2(-u[1], -u[0])  # toward the goal
        for _ in range(GA_TRIES):
            dist, off = rng.uniform(*GA_DIST), rng.uniform(-GA_YAW, GA_YAW)
            flip, speed = bool(rng.random() < 0.5), rng.uniform(*GA_SPEED)
            c = g + dist * u
            yaw = (heading + off + (math.pi if flip else 0.0) + math.pi) % (2 * math.pi) - math.pi
            ends = [c + side * params.grasp_offset * np.array((math.cos(yaw), math.sin(yaw)))
                    for side in (-1, 1)]
            d = min(shapes.distance(c, bar_half, yaw),
                    *(shapes.distance(e, base_half, yaw) for e in ends))
            if d >= GA_CLEAR:
                v = speed * np.array((math.cos(heading), math.sin(heading)))
                meta = dict(sc.meta or {}, kind=GOAL_APPROACH, base_seed=sub,
                            start_velocity=(float(v[0]), float(v[1])),
                            time_scale_s=GA_TIME_SCALE, start_dist=round(float(dist), 4),
                            start_clear=round(float(d), 4))
                return Scene("T1", seed, sc.arena, sc.walls, sc.obstacles,
                             (float(c[0]), float(c[1])), float(yaw), sc.goal, GA_LIMIT, meta)
    raise RuntimeError(f"goal-approach: no clear start near seed {seed}")


def make_scene(kind: str, seed: int, params: Params, layout: str = "train",
               route_margin: float | None = None) -> Scene:
    """The scene of a kind and seed. `route_margin` M (train_ppo --route-margin; None or 0 = off,
    the scenes of before): every kind's scene has a roomy route with margin M
    (scene._sample_scene_steps; T1small is the roomy T1 scene with its post halved, which only
    adds room)."""
    return _finish(_make_scene_steps(kind, seed, params, layout, route_margin or None, False))


def make_scene_steps(kind: str, seed: int, params: Params, route_margin: float | None = None):
    """`make_scene` (training layout) in slices: a generator that returns the same scene. The
    route checks are the work worth slicing (scene.route_steps of the exam-like kinds,
    scene.has_roomy_route_steps of every kind with `route_margin`)."""
    return (yield from _make_scene_steps(kind, seed, params, "train", route_margin or None, True))


def _make_scene_steps(kind: str, seed: int, params: Params, layout: str,
                      route_margin: float | None, sliced: bool):
    if kind == GOAL_APPROACH:  # B4: its own clearance check; --route-margin does not apply
        return goal_approach_scene(seed, params)

    def seeded(task: str, layout: str):
        if sliced:
            return (yield from scene_from_seed_steps(task, seed, params, layout, route_margin))
        return scene_from_seed(task, seed, params, layout, route_margin)

    if kind in EXAM_LIKE:
        return (yield from seeded(kind[:-1], "eval"))
    if kind not in SCENE_KINDS and random_kind(kind):  # the count from the seed, then that task
        return (yield from seeded(f"T{random_count(kind, seed)}", random_kind(kind)[2]))
    if kind not in SCENE_KINDS and count_kind(kind):
        task, lay = count_kind(kind)
        return (yield from seeded(task, "eval" if lay == "eval" else layout))
    if kind in EMPTY_TRIPS:
        return (yield from _empty_scene_steps(kind, seed, params, route_margin))
    if kind == "T1clear":
        rng = np.random.default_rng([_TASK_CODE["T1"], 7, int(seed)])
        if not route_margin:
            return sample_scene("T1", rng, params, seed=int(seed), blocked=False)
        return (yield from _sample_scene_steps("T1", rng, params, int(seed), 10_000, False,
                                               "train", sliced, route_margin))
    if kind == "T1small":
        sc = yield from seeded("T1", "train")
        obs = tuple(Shape("cylinder", o.center, radius=o.radius / 2) for o in sc.obstacles)
        return Scene(sc.task, sc.seed, sc.arena, sc.walls, obs, sc.start_center, sc.start_yaw,
                     sc.goal, sc.time_limit_s)
    return (yield from seeded(kind, layout))


def eval_kinds(spec: str) -> list[str]:
    def held_out(k: str) -> str:
        if k in EXAM_LIKE:
            return k[:-1]
        if k == GOAL_APPROACH:
            return "T1"
        if k not in SCENE_KINDS and random_kind(k):  # judged on its hardest count
            return f"T{random_kind(k)[1]}"
        if k not in SCENE_KINDS and count_kind(k):
            return count_kind(k)[0]
        return k

    kinds = list(dict.fromkeys(held_out(k) for k in parse_scenes(spec)[0]))
    if any(k.startswith("T1") for k in kinds) and "T1" not in kinds:
        kinds.insert(0, "T1")
    return kinds


def normalized(weights, what: str) -> np.ndarray:
    """Weights as probabilities, scaled by the largest first so huge weights cannot overflow."""
    w = np.asarray(weights, float)
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0) or w.max() <= 0:
        raise SystemExit(f"{what}: weights must be finite, >= 0 and not all 0, got {list(weights)}")
    w = w / w.max()
    return w / w.sum()


def parse_scenes(spec: str) -> tuple[list[str], np.ndarray]:
    kinds, weights = [], []
    for part in spec.split(","):
        name, _, w = part.partition(":")
        if not is_kind(name):
            raise SystemExit(f"unknown scene kind {name!r}; choose from {SCENE_KINDS}, "
                             "T<n>[e] or TR<a>-<b>[e]")
        kinds.append(name)
        weights.append(float(w) if w else 1.0)
    return kinds, normalized(weights, "--scenes")
