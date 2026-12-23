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
MAX_COUNT = 24  # most obstacles of a count task ("T0" ... "T24")


def task_count(task: str) -> int | None:
    """The obstacle count of a count task "T<n>" (n = 0 .. MAX_COUNT; T1, T4, T8 included), else
    None. T1 keeps its own obstacle (one large round post); every other count draws posts and
    boxes as T4 / T8 do."""
    if len(task) > 1 and task[0] == "T" and task[1:].isdigit() and int(task[1:]) <= MAX_COUNT \
            and str(int(task[1:])) == task[1:]:
        return int(task[1:])
    return None


def task_code(task: str) -> int:
    """The number that mixes the task into a scene's random stream: 1-4 for TASKS (as before),
    100 + n for the other count tasks."""
    return _TASK_CODE[task] if task in _TASK_CODE else 100 + task_count(task)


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


def _one_shape_distance(points: np.ndarray, s: Shape) -> np.ndarray:
    """Distance from each point (complex array) to the surface of one shape."""
    local = (points - complex(*s.center)) * np.exp(-1j * s.yaw)
    if s.type == "cylinder":
        return np.abs(local) - s.radius
    qx = np.abs(local.real) - s.half[0]
    qy = np.abs(local.imag) - s.half[1]
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0)


def _shape_distance(points: np.ndarray, shapes) -> np.ndarray:
    """Distance from each point (complex array) to the nearest shape surface."""
    best = np.full(points.shape, np.inf)
    for s in shapes:
        best = np.minimum(best, _one_shape_distance(points, s))
    return best


def transition_clear(scene: Scene, a, b, params: Params | None = None,
                     margin: float = ROUTE_MARGIN) -> bool:
    """True if the pair (both bases and the bar, plus margin) can move from bar pose a to bar pose
    b, poses (x, y, yaw), by moving and turning at the same time in a straight line, without
    touching a wall or obstacle or leaving the arena. Exact rectangle tests (`pair_hits`) every
    <= 2 cm and <= 1 degree along the move. The pair is the same turned by pi, so the shorter
    turn mod pi is used."""
    return _finish(_transition_clear_steps(scene, a, b, params, margin))


def _transition_clear_steps(scene: Scene, a, b, params: Params | None = None,
                            margin: float = ROUTE_MARGIN):
    """`transition_clear` in slices: a generator that yields after every rectangle test (each
    about 0.05 ms) and returns the result. A whole move in one piece (up to 2 ms in a T8 scene)
    made a lane late for its next decision when it was checked in a spare moment."""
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
        yield
    return True


def route_length(scene: Scene, params: Params | None = None,
                 margin: float = ROUTE_MARGIN) -> float | None:
    """Length (m, bar centre path) of the verified route from `route`, or None."""
    r = route(scene, params, margin)
    return None if r is None else r[0]


_SLICE_ROWS = 48  # clearance raster rows per slice of the route check
_SLICE_COLUMNS = 12  # grid columns per slice of the free-node table
_SLICE_POPS = 64  # search steps per slice


def _finish(steps):
    """Run a computation written in slices (a generator that yields between slices and returns
    its result) to the end."""
    try:
        while True:
            next(steps)
    except StopIteration as done:
        return done.value


@functools.lru_cache(maxsize=4096)
def route(scene: Scene, params: Params | None = None, margin: float = ROUTE_MARGIN):
    """(length, poses) of a route for the pair from its exact start pose to the goal
    (any final yaw), or None if none is found. Search: a grid of ROUTE_CELL m and ROUTE_YAWS bar
    yaws (moves: 8 neighbours in xy, or one yaw step in place) whose nodes keep `margin` (default
    ROUTE_MARGIN) from every wall and obstacle (a raster estimate). Proof: every move of the
    returned route, from the exact start pose to the first node and from the last node to the
    exact goal, is checked with `transition_clear` (exact rectangles along the swept move, the
    pair grown by `margin` on every side); a move that fails is removed and the search runs
    again. So a returned length is a verified route for a rigid pair; it does not show that
    robots will find it, and None can mean the grid is too coarse for a tight route."""
    return _finish(route_steps(scene, params, margin))


def route_steps(scene: Scene, params: Params | None = None, margin: float = ROUTE_MARGIN):
    """`route` in slices: a generator that yields between slices of work (about 0.1 ms each, a
    few of 1 ms) and returns `route`'s result, so a caller can do the check in spare moments
    (train_ppo builds the next trip's scene while a lane waits). Not cached.

    Same search as before 2026-12-19 and the same result to the last bit (tests/
    test_tidycarry_speed.py keeps the old code and compares), about 3x faster:
    - the free-node table reads one clearance value per (grid column, pair point) and
      (grid row, pair point) instead of building every node's points;
    - the shortest-path search (Dijkstra) runs on flat lists. A node (yaw k, column x, row y) is
      one integer that sorts like (k, x, y), so equal distances are still taken in the same order;
      a border of blocked cells replaces the bounds checks."""
    p = params or Params()
    w, h = scene.arena
    nx, ny = int(round(w / ROUTE_CELL)) + 1, int(round(h / ROUTE_CELL)) + 1
    gx = np.arange(nx) * ROUTE_CELL
    gy = np.arange(ny) * ROUTE_CELL
    pts = _pair_points(p)
    # clearance field on a fine raster (one lookup per sample point instead of one distance per
    # shape); the raster error (<= FIELD_CELL / sqrt 2) is kept inside the margin
    fx = np.arange(int(round(w / FIELD_CELL)) + 1) * FIELD_CELL
    fy = np.arange(int(round(h / FIELD_CELL)) + 1) * FIELD_CELL
    raster = fx[:, None] + 1j * fy[None, :]
    field = np.full(raster.shape, np.inf)
    yield
    for s in scene.all_walls() + scene.obstacles:
        for a in range(0, len(fx), _SLICE_ROWS):  # in blocks of rows: short slices
            rows = slice(a, a + _SLICE_ROWS)
            field[rows] = np.minimum(field[rows], _one_shape_distance(raster[rows], s))
            yield
    clear = (field >= margin + FIELD_CELL / math.sqrt(2)).ravel()
    free = np.zeros((ROUTE_YAWS, nx, ny), dtype=bool)
    for k in range(ROUTE_YAWS):
        # the pair's points at node (k, x, y) are (gx[x] + off.real, gy[y] + off.imag): x and y
        # separate, so the raster indices are per column and per row
        off = pts * np.exp(1j * math.pi * k / ROUTE_YAWS)
        wx = gx[:, None] + off.real  # (nx, m)
        wy = gy[:, None] + off.imag  # (ny, m)
        inside = (((wx >= 0) & (wx <= w)).all(-1)[:, None]
                  & ((wy >= 0) & (wy <= h)).all(-1)[None, :])
        ix = np.clip(np.rint(wx / FIELD_CELL).astype(int), 0, len(fx) - 1) * len(fy)
        iy = np.clip(np.rint(wy / FIELD_CELL).astype(int), 0, len(fy) - 1)
        for a in range(0, nx, _SLICE_COLUMNS):
            cols = slice(a, a + _SLICE_COLUMNS)
            free[k, cols] = inside[cols] & clear[ix[cols, None, :] + iy[None, :, :]].all(-1)
            yield

    # nodes as integers: yaw layer k, then column x + 1, then row y + 1 of a grid with one blocked
    # cell all round (sorts like (k, x, y))
    py = ny + 2
    layer = (nx + 2) * py
    wrap = (ROUTE_YAWS - 1) * layer  # from the first yaw layer to the last
    padded = np.zeros((ROUTE_YAWS, nx + 2, py), dtype=bool)
    padded[:, 1:-1, 1:-1] = free
    # distance labels at the start of a search: inf = free, not reached yet; -inf = blocked (no
    # move can improve it, so it is never entered)
    blank = np.where(padded.ravel(), math.inf, -math.inf).tolist()
    yield

    def ident(k: int, x: int, y: int) -> int:
        return k * layer + (x + 1) * py + y + 1

    def pose(node: int):
        k, cell = divmod(node, layer)
        x, y = divmod(cell, py)
        return ((x - 1) * ROUTE_CELL, (y - 1) * ROUTE_CELL, math.pi * k / ROUTE_YAWS)

    start = (*scene.start_center, scene.start_yaw)
    sx, sy = (v / ROUTE_CELL for v in scene.start_center)
    syaw = (scene.start_yaw % math.pi) / (math.pi / ROUTE_YAWS)
    # entry nodes: the 4 grid cells around the start and the 2 yaws around its yaw, each joined
    # to the exact start pose by a checked move
    entries = {}
    for x in {math.floor(sx), math.ceil(sx)}:
        for y in {math.floor(sy), math.ceil(sy)}:
            for k in {math.floor(syaw) % ROUTE_YAWS, math.ceil(syaw) % ROUTE_YAWS}:
                if 0 <= x < nx and 0 <= y < ny and free[k, x, y]:
                    node = ident(k, x, y)
                    if (yield from _transition_clear_steps(scene, start, pose(node), p, margin)):
                        entries[node] = math.dist(scene.start_center, pose(node)[:2])
                    yield
    tx, ty = (v / ROUTE_CELL for v in scene.goal)
    exits = {ident(k, x, y) for x in {math.floor(tx), math.ceil(tx)}
             for y in {math.floor(ty), math.ceil(ty)} for k in range(ROUTE_YAWS)
             if 0 <= x < nx and 0 <= y < ny}
    straight, diagonal = ROUTE_CELL * math.hypot(1, 0), ROUTE_CELL * math.hypot(1, 1)
    turn = 1e-3  # cost of one yaw step in place
    shut_exits: set = set()  # exit nodes whose exact move to the goal failed
    open_exits: set = set()  # ... passed
    banned: dict = {}  # node -> the neighbours it may not move to (the exact check failed)
    checked: set = set()  # moves that passed
    pop, push = heapq.heappop, heapq.heappush
    for _ in range(200):
        dist = blank.copy()
        prev = [-1] * len(blank)
        heap = []
        for node, d0 in entries.items():
            dist[node] = d0
            heap.append((d0, node))
        heapq.heapify(heap)
        end = None
        pops = 0
        while heap:
            d0, i = pop(heap)
            if d0 > dist[i]:
                continue
            pops += 1
            if not pops % _SLICE_POPS:
                yield
            if i in exits:
                if i in shut_exits:
                    pass
                elif i in open_exits or (yield from _transition_clear_steps(
                        scene, pose(i), (*scene.goal, pose(i)[2]), p, margin)):
                    open_exits.add(i)
                    end = i
                    break
                else:
                    shut_exits.add(i)
            down = i - layer if i >= layer else i + wrap
            up = i + layer if i < wrap else i - wrap
            if i in banned:  # rare: after a failed exact check
                no = banned[i]
                for j, nd in ((i - py - 1, d0 + diagonal), (i - py, d0 + straight),
                              (i - py + 1, d0 + diagonal), (i - 1, d0 + straight),
                              (i + 1, d0 + straight), (i + py - 1, d0 + diagonal),
                              (i + py, d0 + straight), (i + py + 1, d0 + diagonal),
                              (down, d0 + turn), (up, d0 + turn)):
                    if j not in no and nd < dist[j]:
                        dist[j], prev[j] = nd, i
                        push(heap, (nd, j))
                continue
            nd = d0 + straight
            j = i - py
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            j = i - 1
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            j = i + 1
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            j = i + py
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            nd = d0 + diagonal
            j = i - py - 1
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            j = i - py + 1
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            j = i + py - 1
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            j = i + py + 1
            if nd < dist[j]:
                dist[j], prev[j] = nd, i
                push(heap, (nd, j))
            nd = d0 + turn
            if nd < dist[down]:
                dist[down], prev[down] = nd, i
                push(heap, (nd, down))
            if nd < dist[up]:
                dist[up], prev[up] = nd, i
                push(heap, (nd, up))
        if end is None:
            return None
        path = [end]
        while prev[path[-1]] >= 0:
            path.append(prev[path[-1]])
        path.reverse()
        bad = None
        for u, v in zip(path, path[1:], strict=False):
            if (u, v) in checked:
                continue
            ok = yield from _transition_clear_steps(scene, pose(u), pose(v), p, margin)
            yield
            if ok:
                checked.add((u, v))
                checked.add((v, u))
            else:
                bad = (u, v)
                break
        if bad is None:
            poses = [start] + [pose(n) for n in path] + [(*scene.goal, pose(end)[2])]
            return round(dist[end] + math.dist(pose(end)[:2], scene.goal), 3), tuple(poses)
        banned.setdefault(bad[0], set()).add(bad[1])
        banned.setdefault(bad[1], set()).add(bad[0])
    return None


# ---------------------------------------------------------------------------------------------
# roomy routes: a route with clearance to spare, proven fast (training scenes, --route-margin)
# ---------------------------------------------------------------------------------------------

ROOMY_CELL = 0.1  # m, grid of the fast proof
ROOMY_YAWS = 36  # bar yaw steps over pi of the fast proof
ROOMY_MAX_NODES = 20_000  # nodes the fast proof may expand before it gives up
_ROOMY_EPS = 1e-6  # m, slack for rounding in the fast proof
_ROOMY_BLOCK = 12_000  # grid nodes per slice of the fast proof's table


def _grown_gap(center, yaw: float, half, shapes, arena) -> float:
    """A lower bound (m) on the gap between the rectangle (center, half sizes, yaw) and the
    nearest of `shapes` and of the arena's edges; never above the true gap. Discs: exact. Boxes:
    the largest gap along the four edge directions of the two boxes (a separating axis)."""
    cx, cy = center
    hx, hy = half
    c, s = math.cos(yaw), math.sin(yaw)
    ex, ey = hx * abs(c) + hy * abs(s), hx * abs(s) + hy * abs(c)
    w, h = arena
    best = min(cx - ex, w - cx - ex, cy - ey, h - cy - ey)
    for sh in shapes:
        dx, dy = sh.center[0] - cx, sh.center[1] - cy
        du, dv = dx * c + dy * s, -dx * s + dy * c  # the shape's centre in the rectangle's frame
        if sh.type == "cylinder":
            gap = math.hypot(max(abs(du) - hx, 0.0), max(abs(dv) - hy, 0.0)) - sh.radius
        else:
            bx, by = sh.half
            rc, rs = math.cos(sh.yaw - yaw), math.sin(sh.yaw - yaw)  # the box's axes in that frame
            gap = max(abs(du) - hx - (bx * abs(rc) + by * abs(rs)),
                      abs(dv) - hy - (bx * abs(rs) + by * abs(rc)),
                      abs(du * rc + dv * rs) - bx - (hx * abs(rc) + hy * abs(rs)),
                      abs(-du * rs + dv * rc) - by - (hx * abs(rs) + hy * abs(rc)))
        best = min(best, gap)
    return best


def roomy_route_steps(scene: Scene, params: Params | None = None, margin: float = ROUTE_MARGIN,
                      cell: float = ROOMY_CELL, yaws: int = ROOMY_YAWS,
                      max_nodes: int = ROOMY_MAX_NODES):
    """A fast proof that the pair, grown by `margin` on every side, can go from its exact start
    pose to the goal (any final yaw) without touching anything: a generator (slices of about
    0.1 ms) that returns the poses (x, y, yaw) of such a route, or None when it finds none (None
    proves nothing: `route_steps` may still find a tight route).

    No move is checked on its own. Instead every grid node (`cell` m, `yaws` yaws over pi) on the
    route keeps the grown pair at least `slack` away from everything (`_grown_gap`, a lower
    bound from the true shapes), and two neighbouring nodes differ by one cell along x or y
    (every point of the pair moves cell / 2 at most from the nearer node) or by one yaw step in
    place (at most reach * step / 2, reach = the grown pair's half diagonal); slack is the
    larger of the two. So the grown pair touches nothing anywhere along a move between two such
    nodes. The start pose joins the grid by a turn in place to a grid yaw and then a straight
    move to a grid node, the goal by a straight move from a grid node: the turn needs
    reach * turn / 2 of room at both of its yaws, a straight move of length D needs the rooms at
    its two ends to add up to D (the node's is at least slack, so the off-grid end needs
    D - slack). Every move is one `transition_clear(..., margin)` passes (tests check it on the
    returned poses)."""
    p = params or Params()
    w, h = scene.arena
    a, b = p.pair_half_extent
    half = (a + margin, b + margin)
    hx, hy = half
    reach = math.hypot(hx, hy)
    step = math.pi / yaws
    slack = max(cell / 2, reach * step / 2) + _ROOMY_EPS
    shapes = scene.walls + scene.obstacles
    nx, ny = int(round(w / cell)) + 1, int(round(h / cell)) + 1
    theta = np.arange(yaws) * step
    cos, sin = np.cos(theta), np.sin(theta)
    gx, gy = np.arange(nx) * cell, np.arange(ny) * cell
    # the arena: the grown pair's extent along x and y at each yaw
    ex, ey = hx * np.abs(cos) + hy * np.abs(sin), hx * np.abs(sin) + hy * np.abs(cos)
    safe = (((gx - ex[:, None] >= slack) & (gx + ex[:, None] <= w - slack))[:, :, None]
            & ((gy - ey[:, None] >= slack) & (gy + ey[:, None] <= h - slack))[:, None, :])
    yield
    for sh in shapes:
        box = sh.type == "box"
        size = math.hypot(*sh.half) if box else sh.radius
        far = reach + size + slack  # nodes farther than this from the shape's centre are safe
        i0, i1 = max(0, math.ceil((sh.center[0] - far) / cell)), min(nx - 1, math.floor(
            (sh.center[0] + far) / cell))
        j0, j1 = max(0, math.ceil((sh.center[1] - far) / cell)), min(ny - 1, math.floor(
            (sh.center[1] + far) / cell))
        if i1 < i0 or j1 < j0:
            continue
        dx = (sh.center[0] - gx[i0:i1 + 1])[None, :, None]
        dy = (sh.center[1] - gy[j0:j1 + 1])[None, None, :]
        per = max(1, _ROOMY_BLOCK // ((i1 - i0 + 1) * (j1 - j0 + 1)))  # yaws per slice
        for k0 in range(0, yaws, per):
            ks = slice(k0, k0 + per)
            c, s = cos[ks, None, None], sin[ks, None, None]
            du, dv = dx * c + dy * s, dy * c - dx * s
            if box:
                rel = sh.yaw - theta[ks]
                rc, rs = np.abs(np.cos(rel))[:, None, None], np.abs(np.sin(rel))[:, None, None]
                bx, by = sh.half
                cb, sb = math.cos(sh.yaw), math.sin(sh.yaw)
                gap = np.maximum(
                    np.maximum(np.abs(du) - (hx + bx * rc + by * rs),
                               np.abs(dv) - (hy + bx * rs + by * rc)),
                    np.maximum(np.abs(dx * cb + dy * sb) - (bx + hx * rc + hy * rs),
                               np.abs(dy * cb - dx * sb) - (by + hx * rs + hy * rc)))
            else:
                gap = np.hypot(np.maximum(np.abs(du) - hx, 0.0),
                               np.maximum(np.abs(dv) - hy, 0.0)) - sh.radius
            safe[ks, i0:i1 + 1, j0:j1 + 1] &= gap >= slack
            yield
    table = safe.tobytes()  # node (k, i, j) at (k * nx + i) * ny + j
    layer = nx * ny
    total = yaws * layer
    yield

    def pose(node: int):
        k, rest = divmod(node, layer)
        i, j = divmod(rest, ny)
        return (i * cell, j * cell, k * step)

    def near(v: float, n: int):
        return {q for q in (math.floor(v / cell), math.ceil(v / cell)) if 0 <= q < n}

    # start: turn in place to a grid yaw, then straight to a grid node
    sx, sy = scene.start_center
    start = (sx, sy, scene.start_yaw)
    room = _grown_gap(scene.start_center, scene.start_yaw, half, shapes, scene.arena)
    at = (scene.start_yaw % math.pi) / step
    parent: dict = {}
    for k in {math.floor(at) % yaws, math.ceil(at) % yaws}:
        turn = abs((k * step - scene.start_yaw + math.pi / 2) % math.pi - math.pi / 2)
        need = reach * turn / 2 + _ROOMY_EPS
        if room < need:
            continue
        turned = _grown_gap(scene.start_center, k * step, half, shapes, scene.arena)
        for i in near(sx, nx):
            for j in near(sy, ny):
                node = (k * nx + i) * ny + j
                # the straight move: the node has at least `slack` of room (the table), so the
                # two ends' rooms add up to more than the move's length
                move = math.dist((sx, sy), (i * cell, j * cell)) - slack + 2 * _ROOMY_EPS
                if table[node] and turned >= max(need, move):
                    parent[node] = (sx, sy, k * step)
    yield
    # goal: straight from a grid node, at that node's yaw
    tx, ty = scene.goal
    exits = set()
    for k in range(yaws):
        there = _grown_gap(scene.goal, k * step, half, shapes, scene.arena)
        for i in near(tx, nx):
            for j in near(ty, ny):
                node = (k * nx + i) * ny + j
                if table[node] and there >= math.dist((tx, ty), (i * cell, j * cell)) - slack \
                        + 2 * _ROOMY_EPS:
                    exits.add(node)
    yield
    if not parent or not exits:
        return None
    # best-first search toward the goal over the safe nodes (edge nodes of the grid are never
    # safe, so a safe node's neighbours are all inside the table)
    gi, gj = tx / cell, ty / cell
    heap = [(math.hypot(node % layer // ny - gi, node % ny - gj), node) for node in parent]
    heapq.heapify(heap)
    seen = bytearray(total)
    for _, node in heap:
        seen[node] = 1
    end = None
    for count in range(1, max_nodes + 1):
        if not heap:
            return None
        _, node = heapq.heappop(heap)
        if node in exits:
            end = node
            break
        if not count % 64:
            yield
        for nxt in (node - 1, node + 1, node - ny, node + ny, (node - layer) % total,
                    (node + layer) % total):
            if table[nxt] and not seen[nxt]:
                seen[nxt] = 1
                parent[nxt] = node
                rest = nxt % layer
                heapq.heappush(heap, (math.hypot(rest // ny - gi, rest % ny - gj), nxt))
    if end is None:
        return None
    path = [end]
    while not isinstance(parent[path[-1]], tuple):
        path.append(parent[path[-1]])
    turned = parent[path[-1]]
    poses = [start, turned] + [pose(n) for n in reversed(path)] + [(tx, ty, pose(end)[2])]
    return tuple(poses)


def has_roomy_route_steps(scene: Scene, params: Params | None = None,
                          margin: float = ROUTE_MARGIN):
    """True if a route exists on which the pair, grown by `margin` on every side, touches
    nothing from its exact start pose to the goal: a generator in slices that returns a bool.
    The fast proof (`roomy_route_steps`) first; when it finds none, the full search with every
    move checked (`route_steps` with this margin). False without a search when the grown pair
    already touches something at the start pose."""
    p = params or Params()
    if pair_hits(scene, scene.start_center, scene.start_yaw, scene.walls + scene.obstacles,
                 margin=margin, params=p):
        return False
    if (yield from roomy_route_steps(scene, p, margin)) is not None:
        return True
    return (yield from route_steps(scene, p, margin)) is not None


def has_roomy_route(scene: Scene, params: Params | None = None,
                    margin: float = ROUTE_MARGIN) -> bool:
    """`has_roomy_route_steps` run to the end."""
    return _finish(has_roomy_route_steps(scene, params, margin))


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
                 blocked: bool | None = None, layout: str = "train",
                 route_margin: float | None = None) -> Scene:
    """Draw one valid scene. Deterministic given the rng state. `blocked`: whether it must be in
    the way (None: drawn, True with probability IN_THE_WAY_SHARE). `layout`: "train" or "eval"
    (module docstring). `route_margin` (m; None or 0 = off, the default): the scene must also
    have a roomy route (`_sample_scene_steps`)."""
    return _finish(_sample_scene_steps(task, rng, params, seed, max_tries, blocked, layout, False,
                                       route_margin))


def _sample_scene_steps(task: str, rng: np.random.Generator, params: Params | None,
                        seed: int | None, max_tries: int, blocked: bool | None, layout: str,
                        sliced: bool, route_margin: float | None = None):
    """`sample_scene` as a generator that returns the scene. `sliced`: the route check of an
    "eval" scene runs in slices (`route_steps`, yielding between them; not cached) instead of in
    one go (`route`, cached). Same draws and the same scene either way.

    `route_margin` M (train_ppo --route-margin; None or 0 = off: the draws, checks and scene of
    before): every scene, in either layout, has a route on which the pair, grown by M on every
    side, touches nothing from the start pose to the goal (`has_roomy_route_steps`). Two changes
    to the drawing, both on the same random stream, so a seed whose scene already passes gets
    that same scene: the start yaw is drawn until the pair has max(PAIR_MARGIN, M) of room at the
    start pose (not just PAIR_MARGIN), and a scene without such a route is drawn again as a
    whole. meta gets "route_margin": M. An "eval" scene still gets its route search with
    ROUTE_MARGIN first (meta "geodesic_len_m")."""
    if task not in TASKS and task_count(task) is None:
        raise ValueError(f"task must be one of {TASKS} or T<n>, got {task!r}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    p = params or Params()
    arena = p.arena
    walls = maze_walls(arena) if task == "Maze" else ()
    n_obstacles = 0 if task == "Maze" else task_count(task)
    if blocked is None:
        blocked = bool(rng.random() < IN_THE_WAY_SHARE)
    if task == "T0":  # an empty arena has nothing to put in the way
        blocked = False
    for _ in range(max_tries):
        if sliced and route_margin:
            yield  # a draw that fails is thrown away here: every try is its own slice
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
        start_room = max(PAIR_MARGIN, route_margin) if route_margin else PAIR_MARGIN
        if sliced and route_margin:
            yield
        for _ in range(50):  # start yaw by rejection
            yaw = float(rng.uniform(-math.pi, math.pi))
            if not pair_hits(draft, start, yaw, shapes, margin=start_room, params=p):
                scene = Scene(task, seed, arena, walls, tuple(obstacles), start, yaw, goal,
                              p.time_limit)
                meta = {"layout": layout, "line_blocked": blocked}
                if layout == "eval":
                    if sliced:
                        found = yield from route_steps(scene, p)
                        length = None if found is None else found[0]
                    else:
                        length = route_length(scene, p)
                    if length is None:
                        break  # no route: draw the whole scene again
                    meta["geodesic_len_m"] = length
                if route_margin:
                    if not (yield from has_roomy_route_steps(scene, p, route_margin)):
                        break  # no roomy route: draw the whole scene again
                    meta["route_margin"] = route_margin
                return Scene(task, seed, arena, walls, tuple(obstacles), start, yaw, goal,
                             p.time_limit, meta)
    raise RuntimeError(f"no valid {task} scene in {max_tries} tries")


@functools.lru_cache(maxsize=8192)
def scene_from_seed(task: str, seed: int, params: Params | None = None, layout: str = "train",
                    route_margin: float | None = None) -> Scene:
    """The scene an env reset with this seed uses (the task is mixed into the rng; "eval" scenes
    use their own rng stream). In the way unless seed % CLEAR_EVERY == 0. Cached. `route_margin`:
    see `sample_scene` (off by default)."""
    return sample_scene(task, _seed_rng(task, seed, layout), params, seed=int(seed),
                        blocked=blocked_by_seed(seed), layout=layout, route_margin=route_margin)


def scene_from_seed_steps(task: str, seed: int, params: Params | None = None,
                          layout: str = "train", route_margin: float | None = None):
    """`scene_from_seed` in slices: a generator that yields between slices of the route checks
    (`route_steps`, `has_roomy_route_steps`) and returns the same scene. Not cached."""
    return (yield from _sample_scene_steps(task, _seed_rng(task, seed, layout), params, int(seed),
                                           10_000, blocked_by_seed(seed), layout, True,
                                           route_margin))


def _seed_rng(task: str, seed: int, layout: str) -> np.random.Generator:
    key = [task_code(task), int(seed)] + ([LAYOUTS.index(layout)] if layout != "train" else [])
    return np.random.default_rng(key)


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
