"""Scenes: where the walls, obstacles, start and goal are. JSON format = docs/unified-env-spec.md.

Origin at the arena's bottom-left corner, metres, radians. `walls` holds interior walls only
(the four outer walls are implied by `arena`). `start.bar_yaw` is the direction of the bar's long
axis, from the minus end (robot 0) to the plus end (robot 1).

Generators (`sample_scene`) for the four tasks:
- T1: one round post, radius 0.4-0.8 m.
- T4 / T8: 4 / 8 obstacles, each a post (radius 0.3-0.6 m) or a box (sides 0.4-1.2 m, any yaw)
  with equal chance; they may overlap each other.
- Maze: 4 x 3 rooms with 0.15 m walls and a 2.5 m door centred in every interior wall.
Rules shared by all tasks:
- trip (start to goal) 3-7 m; start and goal bar centres >= 1 m from every wall;
- the pair (both bases and the bar, plus PAIR_MARGIN) touches nothing at the start pose, and
  fits at the goal at some yaw;
- 80% of scenes are "in the way": the pair cannot carry the bar lengthwise straight to the goal,
  i.e. something (an obstacle, an interior wall or an outer wall) overlaps the area the pair
  sweeps doing so (see `swept_footprint`: both bases and the bar, aligned with the trip, from the
  start pose to the goal pose, plus PAIR_MARGIN on every side, ends included). The other 20% have
  that area clear.
- Which scenes are in the way is fixed by the seed (`scene_from_seed`): seed % 5 != 0 is in the
  way, so any 5 consecutive seeds hold exactly 4, and a fixed test set of 128 (`test_scenes`)
  exactly 102 in every task. `sample_scene` without a seed draws it (Bernoulli 0.8).
Not checked: that a collision-free route exists.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from who_leads.envs.tidycarry.params import Params

TASKS = ("T1", "T4", "T8", "Maze")
IN_THE_WAY_SHARE = 0.8
TRIP_RANGE = (3.0, 7.0)
WALL_CLEARANCE = 1.0  # start / goal bar centre to any wall (m)
PAIR_MARGIN = 0.10  # extra clearance around the pair at the start pose (m)
MAZE_ROOMS = (4, 3)
MAZE_DOOR = 2.5
MAZE_WALL_THICKNESS = 0.15
TEST_SEED_BASE = 1_000_000_000  # seeds at or above this are reserved for fixed test sets
CLEAR_EVERY = 5  # seed % CLEAR_EVERY == 0 -> clear scene (1 in 5 = 20%)
_TASK_CODE = {task: i + 1 for i, task in enumerate(TASKS)}


@dataclass(frozen=True)
class Shape:
    """A vertical obstacle: a cylinder (radius) or a box (half sizes, yaw)."""

    type: str  # "cylinder" | "box"
    center: tuple[float, float]
    radius: float = 0.0
    half: tuple[float, float] = (0.0, 0.0)
    yaw: float = 0.0

    def to_json(self) -> dict:
        if self.type == "cylinder":
            return {"type": "cylinder", "center": list(self.center), "radius": self.radius}
        return {"type": "box", "center": list(self.center), "half": list(self.half),
                "yaw": self.yaw}

    @classmethod
    def from_json(cls, d: dict) -> Shape:
        if d["type"] == "cylinder":
            return cls("cylinder", tuple(map(float, d["center"])), radius=float(d["radius"]))
        if d["type"] == "box":
            return cls("box", tuple(map(float, d["center"])), half=tuple(map(float, d["half"])),
                       yaw=float(d.get("yaw", 0.0)))
        raise ValueError(f"unknown shape type {d['type']!r}")


@dataclass(frozen=True)
class Scene:
    task: str
    seed: int | None
    arena: tuple[float, float]
    walls: tuple[Shape, ...]
    obstacles: tuple[Shape, ...]
    start_center: tuple[float, float]
    start_yaw: float
    goal: tuple[float, float]
    time_limit_s: float = 45.0

    def outer_walls(self, thickness: float = 0.1) -> tuple[Shape, ...]:
        """The four arena walls as boxes just outside the arena."""
        w, h = self.arena
        t = thickness / 2
        return (
            Shape("box", (-t, h / 2), half=(t, h / 2 + 2 * t)),
            Shape("box", (w + t, h / 2), half=(t, h / 2 + 2 * t)),
            Shape("box", (w / 2, -t), half=(w / 2 + 2 * t, t)),
            Shape("box", (w / 2, h + t), half=(w / 2 + 2 * t, t)),
        )

    def all_walls(self) -> tuple[Shape, ...]:
        return self.outer_walls() + self.walls

    def to_json(self) -> dict:
        return {
            "task": self.task,
            "seed": self.seed,
            "arena": list(self.arena),
            "walls": [s.to_json() for s in self.walls],
            "obstacles": [s.to_json() for s in self.obstacles],
            "start": {"bar_center": list(self.start_center), "bar_yaw": self.start_yaw},
            "goal": list(self.goal),
            "time_limit_s": self.time_limit_s,
        }

    @classmethod
    def from_json(cls, d: dict) -> Scene:
        return cls(
            task=d["task"],
            seed=d.get("seed"),
            arena=tuple(map(float, d["arena"])),
            walls=tuple(Shape.from_json(s) for s in d.get("walls", [])),
            obstacles=tuple(Shape.from_json(s) for s in d.get("obstacles", [])),
            start_center=tuple(map(float, d["start"]["bar_center"])),
            start_yaw=float(d["start"]["bar_yaw"]),
            goal=tuple(map(float, d["goal"])),
            time_limit_s=float(d.get("time_limit_s", 45.0)),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Scene:
        return cls.from_json(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------------------------
# 2D geometry: shapes vs oriented rectangles
# ---------------------------------------------------------------------------------------------


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array(((c, -s), (s, c)))


def _box_corners(center, half, yaw) -> np.ndarray:
    hx, hy = half
    local = np.array(((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)))
    return local @ _rot(yaw).T + np.asarray(center, float)


def rect_hits(center, half, yaw: float, shape: Shape) -> bool:
    """True if the oriented rectangle (center, half sizes, yaw) overlaps the shape."""
    center = np.asarray(center, float)
    if shape.type == "cylinder":
        local = _rot(yaw).T @ (np.asarray(shape.center) - center)
        nearest = np.clip(local, -np.asarray(half), np.asarray(half))
        return float(np.hypot(*(local - nearest))) < shape.radius
    # separating axis test, two boxes
    a = _box_corners(center, half, yaw)
    b = _box_corners(shape.center, shape.half, shape.yaw)
    for ang in (yaw, yaw + math.pi / 2, shape.yaw, shape.yaw + math.pi / 2):
        axis = np.array((math.cos(ang), math.sin(ang)))
        pa, pb = a @ axis, b @ axis
        if pa.max() <= pb.min() or pb.max() <= pa.min():
            return False
    return True


def point_distance(point, shape: Shape) -> float:
    """Distance from a point to the shape's surface (negative inside)."""
    p = np.asarray(point, float) - np.asarray(shape.center)
    if shape.type == "cylinder":
        return float(np.hypot(*p)) - shape.radius
    q = np.abs(_rot(shape.yaw).T @ p) - np.asarray(shape.half)
    outside = np.hypot(*np.maximum(q, 0.0))
    return float(outside + min(max(q[0], q[1]), 0.0))


def pair_hits(scene: Scene, center, yaw: float, shapes, margin: float = PAIR_MARGIN,
              params: Params | None = None) -> bool:
    """True if the pair at this bar pose (plus margin) overlaps any shape, or leaves the arena."""
    p = params or Params()
    along, across = p.pair_half_extent
    half = (along + margin, across + margin)
    corners = _box_corners(center, half, yaw)
    w, h = scene.arena
    if corners.min() < 0 or corners[:, 0].max() > w or corners[:, 1].max() > h:
        return True
    return any(rect_hits(center, half, yaw, s) for s in shapes)


def swept_footprint(scene: Scene, params: Params | None = None):
    """(center, half sizes, yaw) of the area the pair sweeps carrying the bar lengthwise straight
    from start to goal: the pair rectangle (both bases and the bar) aligned with the trip, swept
    from the start pose to the goal pose, plus PAIR_MARGIN on every side (so the bases' clearance
    past both ends counts too)."""
    p = params or Params()
    along, across = p.pair_half_extent
    s, g = np.asarray(scene.start_center), np.asarray(scene.goal)
    d = g - s
    half = (float(np.hypot(*d)) / 2 + along + PAIR_MARGIN, across + PAIR_MARGIN)
    return (s + g) / 2, half, float(math.atan2(d[1], d[0]))


def in_the_way(scene: Scene, params: Params | None = None) -> bool:
    """True if any wall (outer or interior) or obstacle overlaps `swept_footprint`."""
    center, half, yaw = swept_footprint(scene, params)
    return any(rect_hits(center, half, yaw, s) for s in scene.all_walls() + scene.obstacles)


def goal_fits(scene: Scene, params: Params | None = None, n_yaw: int = 36) -> bool:
    """True if the pair fits (with margin) with its bar centre on the goal at some yaw."""
    shapes = scene.walls + scene.obstacles
    return any(
        not pair_hits(scene, scene.goal, math.pi * k / n_yaw, shapes, params=params)
        for k in range(n_yaw)
    )


def wall_clear(scene: Scene, point) -> bool:
    """Point >= WALL_CLEARANCE from the outer walls and every interior wall."""
    x, y = point
    w, h = scene.arena
    if min(x, y, w - x, h - y) < WALL_CLEARANCE:
        return False
    return all(point_distance(point, s) >= WALL_CLEARANCE for s in scene.walls)


def check_scene(scene: Scene, params: Params | None = None) -> list[str]:
    """Problems with a scene (empty list = valid). Does not check the in-the-way share."""
    problems = []
    trip = float(np.hypot(*(np.asarray(scene.goal) - np.asarray(scene.start_center))))
    if not TRIP_RANGE[0] - 1e-9 <= trip <= TRIP_RANGE[1] + 1e-9:
        problems.append(f"trip {trip:.2f} m outside {TRIP_RANGE}")
    for name, point in (("start", scene.start_center), ("goal", scene.goal)):
        if not wall_clear(scene, point):
            problems.append(f"{name} closer than {WALL_CLEARANCE} m to a wall")
    if pair_hits(scene, scene.start_center, scene.start_yaw, scene.walls + scene.obstacles,
                 params=params):
        problems.append("pair not clear at the start")
    if not goal_fits(scene, params):
        problems.append("pair does not fit at the goal at any yaw")
    return problems


# ---------------------------------------------------------------------------------------------
# generators
# ---------------------------------------------------------------------------------------------


def maze_walls(arena=(14.0, 10.0), rooms=MAZE_ROOMS, door=MAZE_DOOR,
               thickness=MAZE_WALL_THICKNESS) -> tuple[Shape, ...]:
    """Interior walls of a rooms-grid maze with a door centred in every wall between two rooms.
    Wall pieces that meet at a junction are merged into one box."""
    w, h = arena
    nx, ny = rooms
    t = thickness / 2
    walls = []
    for line_x in (w * i / nx for i in range(1, nx)):  # vertical walls, rooms stacked in y
        room = h / ny
        piece = (room - door) / 2
        for j in range(ny + 1):
            lo, hi = max(0.0, j * room - piece), min(h, j * room + piece)
            walls.append(Shape("box", (line_x, (lo + hi) / 2), half=(t, (hi - lo) / 2)))
    for line_y in (h * j / ny for j in range(1, ny)):  # horizontal walls
        room = w / nx
        piece = (room - door) / 2
        for i in range(nx + 1):
            lo, hi = max(0.0, i * room - piece), min(w, i * room + piece)
            walls.append(Shape("box", ((lo + hi) / 2, line_y), half=((hi - lo) / 2, t)))
    return tuple(walls)


def _random_obstacle(rng: np.random.Generator, task: str, center) -> Shape:
    if task == "T1":
        return Shape("cylinder", tuple(center), radius=float(rng.uniform(0.4, 0.8)))
    if rng.random() < 0.5:
        return Shape("cylinder", tuple(center), radius=float(rng.uniform(0.3, 0.6)))
    sides = rng.uniform(0.4, 1.2, 2)
    return Shape("box", tuple(center), half=(sides[0] / 2, sides[1] / 2),
                 yaw=float(rng.uniform(0, math.pi)))


def _uniform_point(rng, arena, margin=1.0):
    return (float(rng.uniform(margin, arena[0] - margin)),
            float(rng.uniform(margin, arena[1] - margin)))


def sample_scene(task: str, rng: np.random.Generator, params: Params | None = None,
                 seed: int | None = None, max_tries: int = 10_000,
                 blocked: bool | None = None) -> Scene:
    """Draw one valid scene. Deterministic given the rng state. `blocked`: whether it must be in
    the way (None: drawn, True with probability IN_THE_WAY_SHARE)."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    p = params or Params()
    arena = p.arena
    walls = maze_walls(arena) if task == "Maze" else ()
    n_obstacles = {"T1": 1, "T4": 4, "T8": 8, "Maze": 0}[task]
    if blocked is None:
        blocked = bool(rng.random() < IN_THE_WAY_SHARE)
    for _ in range(max_tries):
        start = _uniform_point(rng, arena)
        trip = rng.uniform(*TRIP_RANGE)
        heading = rng.uniform(-math.pi, math.pi)
        goal = (start[0] + trip * math.cos(heading), start[1] + trip * math.sin(heading))
        draft = Scene(task, seed, arena, walls, (), start, 0.0, goal, p.time_limit)
        if not (wall_clear(draft, start) and wall_clear(draft, goal)):
            continue
        obstacles = []
        if blocked and n_obstacles:
            # first obstacle on the start-goal segment, 30-70% of the way, up to 0.3 m off it
            frac, offset = rng.uniform(0.3, 0.7), rng.uniform(-0.3, 0.3)
            on = np.asarray(start) + frac * (np.asarray(goal) - np.asarray(start))
            on += offset * np.array((-math.sin(heading), math.cos(heading)))
            obstacles.append(_random_obstacle(rng, task, on))
        while len(obstacles) < n_obstacles:
            obstacles.append(_random_obstacle(rng, task, _uniform_point(rng, arena)))
        draft = Scene(task, seed, arena, walls, tuple(obstacles), start, 0.0, goal, p.time_limit)
        if in_the_way(draft, p) != blocked or not goal_fits(draft, p):
            continue
        shapes = walls + tuple(obstacles)
        for _ in range(50):  # start yaw by rejection
            yaw = float(rng.uniform(-math.pi, math.pi))
            if not pair_hits(draft, start, yaw, shapes, params=p):
                return Scene(task, seed, arena, walls, tuple(obstacles), start, yaw, goal,
                             p.time_limit)
    raise RuntimeError(f"no valid {task} scene in {max_tries} tries")


def scene_from_seed(task: str, seed: int, params: Params | None = None) -> Scene:
    """The scene an env reset with this seed uses (the task is mixed into the rng). In the way
    unless seed % CLEAR_EVERY == 0."""
    rng = np.random.default_rng([_TASK_CODE[task], int(seed)])
    return sample_scene(task, rng, params, seed=int(seed), blocked=blocked_by_seed(seed))


def blocked_by_seed(seed: int) -> bool:
    return int(seed) % CLEAR_EVERY != 0


def test_scenes(task: str, n: int = 128, key: int = 0, params: Params | None = None) -> list[Scene]:
    """A fixed test set: scene i uses seed TEST_SEED_BASE + key * 100_000 + i (the base is a
    multiple of CLEAR_EVERY, so n = 128 holds exactly 102 scenes in the way). Keep training seeds
    below TEST_SEED_BASE."""
    if not 0 <= n <= 100_000:
        raise ValueError("n must be in [0, 100000]")
    base = TEST_SEED_BASE + key * 100_000
    return [scene_from_seed(task, base + i, params) for i in range(n)]


test_scenes.__test__ = False  # not a pytest test
