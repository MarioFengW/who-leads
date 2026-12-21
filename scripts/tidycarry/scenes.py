"""Scene kinds of train_ppo.py (--scenes, --ramp-from) and the robot a run trains or is tested
with: which scene a training trip or a held-out test gets, and the Params of a run."""

from __future__ import annotations

import argparse
import dataclasses
import math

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
    wall_clear,
)

EMPTY_TRIPS = {"empty-short": (1.0, 3.0), "empty-long": (3.0, 7.0)}
T1_AIDS = ("T1clear", "T1small")
EXAM_LIKE = ("T1e", "T4e", "T8e")  # training seeds, the spec's "eval" layout (exam-style trips)
SCENE_KINDS = tuple(t for t in TASKS if t != "Maze") + tuple(EMPTY_TRIPS) + T1_AIDS + EXAM_LIKE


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
    return kind[:-1] if kind in EXAM_LIKE else "T1"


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
    def seeded(task: str, layout: str):
        if sliced:
            return (yield from scene_from_seed_steps(task, seed, params, layout, route_margin))
        return scene_from_seed(task, seed, params, layout, route_margin)

    if kind in EXAM_LIKE:
        return (yield from seeded(kind[:-1], "eval"))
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
    kinds = list(dict.fromkeys(k[:-1] if k in EXAM_LIKE else k for k in parse_scenes(spec)[0]))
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
        if name not in SCENE_KINDS:
            raise SystemExit(f"unknown scene kind {name!r}; choose from {SCENE_KINDS}")
        kinds.append(name)
        weights.append(float(w) if w else 1.0)
    return kinds, normalized(weights, "--scenes")
