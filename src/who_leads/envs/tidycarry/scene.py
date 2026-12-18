"""Scenes: where the walls, obstacles, start and goal are. JSON format = docs/unified-env-spec.md.

Origin at the arena's bottom-left corner, metres, radians. `walls` holds interior walls only
(the four outer walls are implied by `arena`). `start.bar_yaw` is the direction of the bar's long
axis, from the minus end (robot 0) to the plus end (robot 1).

Generators (`sample_scene`) for the four tasks:
- T1: one round post, radius 0.4-0.8 m.
- T4 / T8: 4 / 8 obstacles, each a post (radius 0.3-0.6 m) or a box (sides 0.4-1.2 m, any yaw)
  with equal chance; they may overlap each other.
- Maze: 4 x 3 rooms with 0.15 m walls and a 2.5 m door centred in every interior wall.
Two layouts of start and goal:
- "train" (default of `sample_scene` / `scene_from_seed`; training is free to use anything):
  trip 3-7 m in any direction, anywhere in the arena.
- "eval" (spec v3 section 1; `test_scenes` uses it): start in x in [1.5, 4.0], goal in x in
  [10.0, 12.5], both y in [2, 8], left and right swapped for half the scenes; trip >= 6 m; and a
  route must exist (`route_length`: a grid search whose every move, from the exact start pose to
  the exact goal, is checked with exact rectangles along the swept move). `Scene.meta` holds the
  route length.
Rules shared by all tasks:
- start and goal bar centres >= 1 m from every wall;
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
"""

from __future__ import annotations

import functools
import heapq
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from who_leads.envs.tidycarry.params import Params

TASKS = ("T1", "T4", "T8", "Maze")
IN_THE_WAY_SHARE = 0.8
TRIP_RANGE = (3.0, 7.0)  # "train" layout
LAYOUTS = ("train", "eval")
EVAL_START_X = (1.5, 4.0)  # "eval" layout (spec v3 section 1)
EVAL_GOAL_X = (10.0, 12.5)
EVAL_Y = (2.0, 8.0)
EVAL_MIN_TRIP = 6.0
ROUTE_CELL = 0.2  # m, route grid
ROUTE_YAWS = 12  # bar yaw steps over pi (the pair is the same turned by pi)
ROUTE_MARGIN = 0.05  # m
FIELD_CELL = 0.04  # m, clearance raster of the route check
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
    # optional, filled by generators: {"layout", "geodesic_len_m", "line_blocked"}
    meta: dict | None = field(default=None, compare=False, hash=False)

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
            **({"meta": dict(self.meta)} if self.meta else {}),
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
            meta=dict(d["meta"]) if d.get("meta") else None,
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


def check_scene(scene: Scene, params: Params | None = None, layout: str | None = None
                ) -> list[str]:
    """Problems with a scene (empty list = valid). Does not check the in-the-way share. `layout`
    defaults to scene.meta["layout"], else "train"."""
    layout = layout or (scene.meta or {}).get("layout", "train")
    problems = []
    trip = float(np.hypot(*(np.asarray(scene.goal) - np.asarray(scene.start_center))))
    if layout == "train" and not TRIP_RANGE[0] - 1e-9 <= trip <= TRIP_RANGE[1] + 1e-9:
        problems.append(f"trip {trip:.2f} m outside {TRIP_RANGE}")
    if layout == "eval":
        problems += _eval_layout_problems(scene, trip)
        if route_length(scene, params) is None:
            problems.append("no route for the pair from start to goal")
    for name, point in (("start", scene.start_center), ("goal", scene.goal)):
        if not wall_clear(scene, point):
            problems.append(f"{name} closer than {WALL_CLEARANCE} m to a wall")
    if pair_hits(scene, scene.start_center, scene.start_yaw, scene.walls + scene.obstacles,
                 params=params):
        problems.append("pair not clear at the start")
    if not goal_fits(scene, params):
        problems.append("pair does not fit at the goal at any yaw")
    return problems


def _eval_layout_problems(scene: Scene, trip: float) -> list[str]:
    w = scene.arena[0]
    (sx, sy), (gx, gy) = scene.start_center, scene.goal
    if sx > w / 2:  # mirrored: start on the right
        sx, gx = w - sx, w - gx
    ok = (EVAL_START_X[0] - 1e-9 <= sx <= EVAL_START_X[1] + 1e-9
          and EVAL_GOAL_X[0] - 1e-9 <= gx <= EVAL_GOAL_X[1] + 1e-9
          and all(EVAL_Y[0] - 1e-9 <= y <= EVAL_Y[1] + 1e-9 for y in (sy, gy)))
    out = [] if ok else ["start or goal outside the eval zones"]
    if trip < EVAL_MIN_TRIP - 1e-9:
        out.append(f"trip {trip:.2f} m < {EVAL_MIN_TRIP}")
    return out


# ---------------------------------------------------------------------------------------------
# route check: can the pair get from the start to the goal at all?
# ---------------------------------------------------------------------------------------------


def _pair_points(params: Params, step: float = 0.1) -> np.ndarray:
    """Sample points (complex, pair frame) on the outline and the centre line of the pair
    rectangle (both bases and the bar). A shape overlaps the rectangle if it touches one of them
    (shapes are at least 0.15 m thick, the spacing is 0.1 m)."""
    a, b = params.pair_half_extent
    xs = np.linspace(-a, a, max(2, math.ceil(2 * a / step) + 1))
    ys = np.linspace(-b, b, max(2, math.ceil(2 * b / step) + 1))
    pts = [xs + 1j * b, xs - 1j * b, xs + 0j, -a + 1j * ys, a + 1j * ys]
    return np.concatenate(pts)


def _shape_distance(points: np.ndarray, shapes) -> np.ndarray:
    """Distance from each point (complex array) to the nearest shape surface."""
    best = np.full(points.shape, np.inf)
    for s in shapes:
        local = (points - complex(*s.center)) * np.exp(-1j * s.yaw)
        if s.type == "cylinder":
            dd = np.abs(local) - s.radius
        else:
            qx = np.abs(local.real) - s.half[0]
            qy = np.abs(local.imag) - s.half[1]
            dd = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)
        best = np.minimum(best, dd)
    return best


def transition_clear(scene: Scene, a, b, params: Params | None = None,
                     margin: float = ROUTE_MARGIN) -> bool:
    """True if the pair (both bases and the bar, plus margin) can move from bar pose a to bar pose
    b, poses (x, y, yaw), by moving and turning at the same time in a straight line, without
    touching a wall or obstacle or leaving the arena. Exact rectangle tests (`pair_hits`) every
    <= 2 cm and <= 1 degree along the move. The pair is the same turned by pi, so the shorter
    turn mod pi is used."""
    p = params or Params()
    shapes = scene.walls + scene.obstacles
    (x0, y0, t0), (x1, y1, t1) = a, b
    turn = (t1 - t0 + math.pi / 2) % math.pi - math.pi / 2
    n = max(1, math.ceil(math.hypot(x1 - x0, y1 - y0) / 0.02),
            math.ceil(abs(turn) / math.radians(1)))
    for i in range(n + 1):
        f = i / n
        if pair_hits(scene, (x0 + f * (x1 - x0), y0 + f * (y1 - y0)), t0 + f * turn, shapes,
                     margin=margin, params=p):
            return False
    return True


def route_length(scene: Scene, params: Params | None = None) -> float | None:
    """Length (m, bar centre path) of the verified route from `route`, or None."""
    r = route(scene, params)
    return None if r is None else r[0]


@functools.lru_cache(maxsize=4096)
def route(scene: Scene, params: Params | None = None):
    """(length, poses) of a route for the pair from its exact start pose to the goal
    (any final yaw), or None if none is found. Search: a grid of ROUTE_CELL m and ROUTE_YAWS bar
    yaws (moves: 8 neighbours in xy, or one yaw step in place) whose nodes keep ROUTE_MARGIN from
    every wall and obstacle (a raster estimate). Proof: every move of the returned route, from the
    exact start pose to the first node and from the last node to the exact goal, is checked with
    `transition_clear` (exact rectangles along the swept move); a move that fails is removed and
    the search runs again. So a returned length is a verified route for a rigid pair; it does not
    show that robots will find it, and None can mean the grid is too coarse for a tight route."""
    p = params or Params()
    w, h = scene.arena
    nx, ny = int(round(w / ROUTE_CELL)) + 1, int(round(h / ROUTE_CELL)) + 1
    gx = np.arange(nx) * ROUTE_CELL
    gy = np.arange(ny) * ROUTE_CELL
    centers = gx[:, None] + 1j * gy[None, :]  # (nx, ny)
    pts = _pair_points(p)
    # clearance field on a fine raster (one lookup per sample point instead of one distance per
    # shape); the raster error (<= FIELD_CELL / sqrt 2) is kept inside the margin
    fx = np.arange(int(round(w / FIELD_CELL)) + 1) * FIELD_CELL
    fy = np.arange(int(round(h / FIELD_CELL)) + 1) * FIELD_CELL
    field = _shape_distance(fx[:, None] + 1j * fy[None, :], scene.all_walls() + scene.obstacles)
    need = ROUTE_MARGIN + FIELD_CELL / math.sqrt(2)
    free = np.zeros((ROUTE_YAWS, nx, ny), dtype=bool)
    for k in range(ROUTE_YAWS):
        world = centers[..., None] + pts * np.exp(1j * math.pi * k / ROUTE_YAWS)  # (nx, ny, m)
        inside = ((world.real >= 0) & (world.real <= w) & (world.imag >= 0)
                  & (world.imag <= h)).all(-1)
        ix = np.clip(np.rint(world.real / FIELD_CELL).astype(int), 0, len(fx) - 1)
        iy = np.clip(np.rint(world.imag / FIELD_CELL).astype(int), 0, len(fy) - 1)
        free[k] = inside & (field[ix, iy].min(-1) >= need)

    def pose(node):
        k, x, y = node
        return (x * ROUTE_CELL, y * ROUTE_CELL, math.pi * k / ROUTE_YAWS)

    start = (*scene.start_center, scene.start_yaw)
    sx, sy = (v / ROUTE_CELL for v in scene.start_center)
    syaw = (scene.start_yaw % math.pi) / (math.pi / ROUTE_YAWS)
    # entry nodes: the 4 grid cells around the start and the 2 yaws around its yaw, each joined
    # to the exact start pose by a checked move
    entries = {}
    for x in {math.floor(sx), math.ceil(sx)}:
        for y in {math.floor(sy), math.ceil(sy)}:
            for k in {math.floor(syaw) % ROUTE_YAWS, math.ceil(syaw) % ROUTE_YAWS}:
                node = (k, x, y)
                if (0 <= x < nx and 0 <= y < ny and free[node]
                        and transition_clear(scene, start, pose(node), p)):
                    entries[node] = math.dist(scene.start_center, pose(node)[:2])
    tx, ty = (v / ROUTE_CELL for v in scene.goal)
    exits = {(x, y) for x in {math.floor(tx), math.ceil(tx)}
             for y in {math.floor(ty), math.ceil(ty)}}
    moves = [(dx, dy, ROUTE_CELL * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
             if dx or dy]
    banned: set = set()  # moves (node, node) whose exact check failed
    checked: set = set()  # moves that passed
    for _ in range(200):
        dist = dict(entries)
        prev: dict = {}
        heap = [(d0, n0) for n0, d0 in entries.items()]
        heapq.heapify(heap)
        end = None
        while heap:
            d0, node = heapq.heappop(heap)
            if d0 > dist.get(node, math.inf):
                continue
            k, x, y = node
            if (x, y) in exits:
                if ("exit", node) in banned:
                    pass
                elif ("exit", node) in checked or transition_clear(
                        scene, pose(node), (*scene.goal, pose(node)[2]), p):
                    checked.add(("exit", node))
                    end = node
                    break
                else:
                    banned.add(("exit", node))
            nbrs = [((k, x + dx, y + dy), c) for dx, dy, c in moves]
            nbrs += [(((k + s) % ROUTE_YAWS, x, y), 1e-3) for s in (-1, 1)]
            for n2, c in nbrs:
                _, x2, y2 = n2
                if (0 <= x2 < nx and 0 <= y2 < ny and free[n2] and (node, n2) not in banned):
                    nd = d0 + c
                    if nd < dist.get(n2, math.inf):
                        dist[n2], prev[n2] = nd, node
                        heapq.heappush(heap, (nd, n2))
        if end is None:
            return None
        path = [end]
        while path[-1] in prev:
            path.append(prev[path[-1]])
        path.reverse()
        bad = None
        for u, v in zip(path, path[1:], strict=False):
            if (u, v) in checked:
                continue
            if transition_clear(scene, pose(u), pose(v), p):
                checked.add((u, v))
                checked.add((v, u))
            else:
                bad = (u, v)
                break
        if bad is None:
            poses = [start] + [pose(n) for n in path] + [(*scene.goal, pose(end)[2])]
            return round(dist[end] + math.dist(pose(end)[:2], scene.goal), 3), tuple(poses)
        banned.add(bad)
        banned.add(bad[::-1])
    return None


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


def _draw_start_goal(rng, arena, layout: str):
    if layout == "train":
        start = _uniform_point(rng, arena)
        trip = rng.uniform(*TRIP_RANGE)
        heading = rng.uniform(-math.pi, math.pi)
        goal = (start[0] + trip * math.cos(heading), start[1] + trip * math.sin(heading))
        return start, goal, heading
    w = arena[0]
    start = (float(rng.uniform(*EVAL_START_X)), float(rng.uniform(*EVAL_Y)))
    goal = (float(rng.uniform(*EVAL_GOAL_X)), float(rng.uniform(*EVAL_Y)))
    if rng.random() < 0.5:  # left and right swapped
        start, goal = (w - start[0], start[1]), (w - goal[0], goal[1])
    return start, goal, math.atan2(goal[1] - start[1], goal[0] - start[0])


def sample_scene(task: str, rng: np.random.Generator, params: Params | None = None,
                 seed: int | None = None, max_tries: int = 10_000,
                 blocked: bool | None = None, layout: str = "train") -> Scene:
    """Draw one valid scene. Deterministic given the rng state. `blocked`: whether it must be in
    the way (None: drawn, True with probability IN_THE_WAY_SHARE). `layout`: "train" or "eval"
    (module docstring)."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    p = params or Params()
    arena = p.arena
    walls = maze_walls(arena) if task == "Maze" else ()
    n_obstacles = {"T1": 1, "T4": 4, "T8": 8, "Maze": 0}[task]
    if blocked is None:
        blocked = bool(rng.random() < IN_THE_WAY_SHARE)
    for _ in range(max_tries):
        start, goal, heading = _draw_start_goal(rng, arena, layout)
        if layout == "eval" and math.dist(start, goal) < EVAL_MIN_TRIP:
            continue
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
                scene = Scene(task, seed, arena, walls, tuple(obstacles), start, yaw, goal,
                              p.time_limit)
                meta = {"layout": layout, "line_blocked": blocked}
                if layout == "eval":
                    length = route_length(scene, p)
                    if length is None:
                        break  # no route: draw the whole scene again
                    meta["geodesic_len_m"] = length
                return Scene(task, seed, arena, walls, tuple(obstacles), start, yaw, goal,
                             p.time_limit, meta)
    raise RuntimeError(f"no valid {task} scene in {max_tries} tries")


@functools.lru_cache(maxsize=8192)
def scene_from_seed(task: str, seed: int, params: Params | None = None, layout: str = "train"
                    ) -> Scene:
    """The scene an env reset with this seed uses (the task is mixed into the rng; "eval" scenes
    use their own rng stream). In the way unless seed % CLEAR_EVERY == 0. Cached."""
    key = [_TASK_CODE[task], int(seed)] + ([LAYOUTS.index(layout)] if layout != "train" else [])
    rng = np.random.default_rng(key)
    return sample_scene(task, rng, params, seed=int(seed), blocked=blocked_by_seed(seed),
                        layout=layout)


def blocked_by_seed(seed: int) -> bool:
    return int(seed) % CLEAR_EVERY != 0


def test_scenes(task: str, n: int = 128, key: int = 0, params: Params | None = None,
                layout: str = "eval") -> list[Scene]:
    """A fixed test set: scene i uses seed TEST_SEED_BASE + key * 100_000 + i (the base is a
    multiple of CLEAR_EVERY, so n = 128 holds exactly 102 scenes in the way), in the spec's
    "eval" layout. Keep training seeds below TEST_SEED_BASE."""
    if not 0 <= n <= 100_000:
        raise ValueError("n must be in [0, 100000]")
    base = TEST_SEED_BASE + key * 100_000
    return [scene_from_seed(task, base + i, params, layout) for i in range(n)]


test_scenes.__test__ = False  # not a pytest test
