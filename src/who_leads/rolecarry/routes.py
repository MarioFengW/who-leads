"""Route fields on a TidyCarry scene: how far the goal is for the carried pair, around each obstacle
on a chosen side.

Ported from zsc-carry's `DemoCarry` layout bank (field version 2, docs/rolecarry/RECIPE.md) to
metres and to any trip direction. The fields are *map knowledge*: scripted partners steer with them
and the trainer shapes its reward with them. They never enter a policy's observation.

Frames. The trip frame of a scene has `u` = unit vector from the start to the goal and `r` = its
right-hand normal (u turned by -90 degrees). The *side* of a pass is the sign of the lateral offset
(bar centre - obstacle centre) . r when the bar centre crosses the obstacle along u: -1 = the pair
passed on the obstacle's left (seen along the trip), +1 = on its right. This is the 2D convention
(trip = +y, r = +x) unchanged.

Grid. Cells of CELL m cover the arena; a cell is *free* if the pair rectangle (both bases and the
bar, plus a margin) fits with its centre there at enough of N_YAWS bar yaws. First choice
(FREE_PASSES): margin SAFE_MARGIN (0.25 m) at >= 4 of 12 yaws, so that a script tracking the route
with keys, a lag and a bar that is not yet turned the right way does not graze the obstacles (a
touch at >= 0.15 m/s is a collision); scenes with no route that way fall back to any yaw, then to
MARGIN (0.05 m, the spec's route check). `RouteMap.margin` says which margin was used.

Fields (metres along the bar-centre path, capped at FIELD_CAP; the last stored field is the
clearance of each free cell from the nearest blocked one, see RouteMap.clearance):
- field 0, *shortest*: geodesic distance to the goal through free cells (8-neighbour Dijkstra);
- for every real decision j (below) and side s: the same, with a *virtual wall* - a ray from the
  obstacle's extreme point on the other side (-s) outward along -s r to the arena edge - so the
  route has to pass the obstacle on side s. Field id = 1 + 2 j + (s > 0).
Blocked cells get an *outward fill* (field version 2): layer by layer from the reachable cells, beta
x the step per layer, so inside an obstacle the field rises with depth and its gradient points out.
Virtual-wall cells are made local maxima (largest neighbour + beta x cell), so no gradient points
through a wall from either side.

Decisions are made around *clusters*: obstacles closer than PASS_GAP (the pair's narrow width plus
margins) cannot be passed between, so they count as one (T4 / T8 obstacles may overlap; in 2D they
were spaced). A cluster is a real decision (same rule as 2D) if its centre (mean of its members'
centres) lies between the start and the goal along the trip, both constrained routes exist, their
lengths from the start differ by at most DECISION_TOL (relative), and the better side costs at most
5 % more than the shortest route. A decision that repeats the previous one (route lengths within 2 %
and centres within a pair length along the trip, e.g. a row of posts across the trip) is dropped.
Sorted along the trip (j = 0 first), at most MAX_DECISIONS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene, Shape

CELL = 0.1  # m
N_YAWS = 12  # bar yaws over pi (the pair rectangle turned by pi is the same)
MARGIN = 0.05  # m around the pair rectangle (fallback)
SAFE_MARGIN = 0.25  # m around the pair rectangle (first choice)
# (margin, yaws that must fit) tried in order until the start connects to the goal
FREE_PASSES = ((SAFE_MARGIN, 4), (SAFE_MARGIN, 1), (MARGIN, 1))
RASTER = 0.04  # m, clearance raster used to test the pair rectangle
BETA = 2.0  # outward fill cost per metre inside blocked cells
DECISION_TOL = 0.2
DECISION_SLACK = 1.05
MAX_DECISIONS = 4
FIELD_CAP = 200.0
WALL_HALF_WIDTH = 0.75  # x CELL: half thickness of a virtual wall (>= 1.5 cells, no diagonal leaks)
PASS_GAP = 0.6  # m: obstacles closer than this form one cluster (pair width 0.5 m + margins)
DUP_ALONG = (
    1.07  # m (half the pair length): nearby decisions with the same route lengths are one choice
)
DUP_TOL = 0.02


def _rot(v: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array((c * v[0] - s * v[1], s * v[0] + c * v[1]))


def shape_distance(points: np.ndarray, shapes) -> np.ndarray:
    """Distance from points (..., 2) to the nearest shape surface (negative inside)."""
    best = np.full(points.shape[:-1], np.inf)
    for s in shapes:
        d = points - np.asarray(s.center)
        if s.type == "cylinder":
            dist = np.hypot(d[..., 0], d[..., 1]) - s.radius
        else:
            c, sn = math.cos(s.yaw), math.sin(s.yaw)
            lx, ly = c * d[..., 0] + sn * d[..., 1], -sn * d[..., 0] + c * d[..., 1]
            qx, qy = np.abs(lx) - s.half[0], np.abs(ly) - s.half[1]
            dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(
                np.maximum(qx, qy), 0
            )
        best = np.minimum(best, dist)
    return best


def support_point(shape: Shape, direction: np.ndarray) -> np.ndarray:
    """The shape's extreme point in `direction` (unit 2-vector)."""
    c = np.asarray(shape.center, float)
    if shape.type == "cylinder":
        return c + shape.radius * direction
    hx, hy = shape.half
    corners = np.array(((hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)))
    world = np.array([_rot(k, shape.yaw) for k in corners]) + c
    return world[int(np.argmax(world @ direction))]


def support_extent(shape: Shape, direction: np.ndarray) -> float:
    """Half width of the shape along `direction` (unit 2-vector)."""
    return float((support_point(shape, direction) - np.asarray(shape.center)) @ direction)


def cluster_center(shapes) -> np.ndarray:
    return np.mean([np.asarray(sh.center, float) for sh in shapes], axis=0)


def _outline(shape: Shape, n: int = 48) -> np.ndarray:
    """Points on the shape's outline (n, 2)."""
    c = np.asarray(shape.center, float)
    if shape.type == "cylinder":
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return c + shape.radius * np.stack((np.cos(a), np.sin(a)), -1)
    hx, hy = shape.half
    t = np.linspace(-1, 1, n // 4)
    local = np.concatenate(
        [
            np.stack((hx * np.ones_like(t), hy * t), -1),
            np.stack((-hx * np.ones_like(t), hy * t), -1),
            np.stack((hx * t, hy * np.ones_like(t)), -1),
            np.stack((hx * t, -hy * np.ones_like(t)), -1),
        ]
    )
    cs, sn = math.cos(shape.yaw), math.sin(shape.yaw)
    return c + local @ np.array(((cs, sn), (-sn, cs)))


def clusters(shapes, gap: float = PASS_GAP) -> list[list[int]]:
    """Group obstacles whose surfaces are closer than `gap` (union-find), in index order."""
    n = len(shapes)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in range(n):
        pa = _outline(shapes[a])
        for b in range(a + 1, n):
            if float(shape_distance(pa, [shapes[b]]).min()) < gap:
                parent[find(a)] = find(b)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


@dataclass
class RouteMap:
    """Fields of one scene. Arrays are indexed [field, ix, iy] with cell (ix, iy) at (ix CELL, iy
    CELL)."""

    scene: Scene
    fields: np.ndarray  # (n_fields, nx, ny) float32 (or a float16 memmap from a bank)
    decisions: tuple[
        tuple[int, ...], ...
    ]  # obstacle indices of decision j's cluster, sorted along the trip
    dec_cost: np.ndarray  # (D, 2): route length from the start passing decision j on side -1 / +1
    start_cost: float  # shortest route length from the start (m); inf if none
    cell: float = CELL
    scale: float = 1.0  # metres per stored unit (banks store uint16 fixed point, see bank.py)
    margin: float = SAFE_MARGIN  # clearance around the pair used for the free cells

    # -- trip frame -----------------------------------------------------------------------------
    @property
    def u(self) -> np.ndarray:
        d = np.asarray(self.scene.goal, float) - np.asarray(self.scene.start_center, float)
        return d / max(float(np.hypot(*d)), 1e-9)

    @property
    def r(self) -> np.ndarray:
        u = self.u
        return np.array((u[1], -u[0]))

    @property
    def n_decisions(self) -> int:
        return len(self.decisions)

    @property
    def solvable(self) -> bool:
        return math.isfinite(self.start_cost)

    def members(self, j: int) -> list[Shape]:
        return [self.scene.obstacles[k] for k in self.decisions[j]]

    def center(self, j: int) -> np.ndarray:
        """Centre of decision j's cluster (mean of its members' centres)."""
        return cluster_center(self.members(j))

    def extent(self, j: int, direction: np.ndarray) -> float:
        """How far decision j's cluster reaches from its centre along `direction` (unit)."""
        c = self.center(j)
        return max(float((support_point(sh, direction) - c) @ direction) for sh in self.members(j))

    @property
    def clear_id(self) -> int:
        """The last stored field: clearance (m) of a cell from the nearest blocked cell (0 outside
        the free cells), for scripts that slow down near obstacles."""
        return self.fields.shape[0] - 1

    def clearance(self, p) -> float:
        return self.value(p, self.clear_id)

    @staticmethod
    def field_id(j: int, side: float) -> int:
        """Field of decision j passed on `side` (+-1); the shortest field if j < 0."""
        return 0 if j < 0 else 1 + 2 * j + (1 if side > 0 else 0)

    # -- lookups ----------------------------------------------------------------------------------
    def value(self, p, fid: int = 0) -> float:
        """Bilinear field value at the 2D point p (m)."""
        f = self.fields[fid]
        nx, ny = f.shape
        fx = min(max(p[0] / self.cell, 0.0), nx - 1.001)
        fy = min(max(p[1] / self.cell, 0.0), ny - 1.001)
        i, j = int(fx), int(fy)
        tx, ty = fx - i, fy - j
        v00, v10 = float(f[i, j]), float(f[i + 1, j])
        v01, v11 = float(f[i, j + 1]), float(f[i + 1, j + 1])
        return (
            (v00 * (1 - tx) + v10 * tx) * (1 - ty) + (v01 * (1 - tx) + v11 * tx) * ty
        ) * self.scale

    def grad(self, p, fid: int = 0, d: float = 0.05) -> np.ndarray:
        x, y = float(p[0]), float(p[1])
        return np.array(
            (
                self.value((x + d, y), fid) - self.value((x - d, y), fid),
                self.value((x, y + d), fid) - self.value((x, y - d), fid),
            )
        ) / (2 * d)

    def direction(self, p, fid: int = 0) -> np.ndarray:
        """Unit direction down the field at p (toward the goal along the route); toward the goal if
        flat."""
        g = -self.grad(p, fid)
        n = float(np.hypot(*g))
        if n > 1e-6:
            return g / n
        d = np.asarray(self.scene.goal, float) - np.asarray(p[:2], float)
        n = float(np.hypot(*d))
        return d / n if n > 1e-9 else np.zeros(2)


# -------------------------------------------------------------------------------------------------
# building
# -------------------------------------------------------------------------------------------------


def _grid(scene: Scene, cell: float):
    w, h = scene.arena
    nx, ny = int(round(w / cell)) + 1, int(round(h / cell)) + 1
    return nx, ny


def free_mask(
    scene: Scene,
    params: Params | None = None,
    cell: float = CELL,
    margin: float = MARGIN,
    min_yaws: int = 1,
) -> np.ndarray:
    """(nx, ny) bool: the pair rectangle (plus `margin`) fits at this centre at >= min_yaws of the
    N_YAWS yaws."""
    p = params or Params()
    w, h = scene.arena
    nx, ny = _grid(scene, cell)
    shapes = scene.all_walls() + scene.obstacles
    fx = np.arange(int(round(w / RASTER)) + 1) * RASTER
    fy = np.arange(int(round(h / RASTER)) + 1) * RASTER
    raster = shape_distance(np.stack(np.meshgrid(fx, fy, indexing="ij"), -1), shapes)
    need = margin + RASTER / math.sqrt(2)
    a, b = p.pair_half_extent
    xs = np.linspace(-a, a, max(2, math.ceil(2 * a / 0.1) + 1))
    ys = np.linspace(-b, b, max(2, math.ceil(2 * b / 0.1) + 1))
    pts = np.concatenate([xs + 1j * b, xs - 1j * b, xs + 0j, -a + 1j * ys, a + 1j * ys])
    centers = (np.arange(nx) * cell)[:, None] + 1j * (np.arange(ny) * cell)[None, :]
    count = np.zeros((nx, ny), dtype=np.int16)
    for k in range(N_YAWS):
        world = centers[..., None] + pts * np.exp(1j * math.pi * k / N_YAWS)
        inside = (
            (world.real >= 0) & (world.real <= w) & (world.imag >= 0) & (world.imag <= h)
        ).all(-1)
        ix = np.clip(np.rint(world.real / RASTER).astype(int), 0, len(fx) - 1)
        iy = np.clip(np.rint(world.imag / RASTER).astype(int), 0, len(fy) - 1)
        count += inside & (raster[ix, iy].min(-1) >= need)
    return count >= min_yaws


_NEIGHBOURS = ((1, 0, 1.0), (0, 1, 1.0), (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)))
_SHIFTS8 = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def _shift(a: np.ndarray, di: int, dj: int, fill: float) -> np.ndarray:
    """out[i, j] = a[i - di, j - dj] (fill outside)."""
    out = np.full_like(a, fill)
    nx, ny = a.shape
    out[max(di, 0) : nx + min(di, 0), max(dj, 0) : ny + min(dj, 0)] = a[
        max(-di, 0) : nx + min(-di, 0), max(-dj, 0) : ny + min(-dj, 0)
    ]
    return out


def geodesic(free: np.ndarray, target: tuple[int, int], cell: float) -> np.ndarray:
    """Distance (m) from every free cell to `target` through free cells (8 neighbours); inf
    elsewhere."""
    nx, ny = free.shape
    idx = np.arange(nx * ny).reshape(nx, ny)
    rows, cols, cost = [], [], []
    for di, dj, c in _NEIGHBOURS:
        a = free[max(-di, 0) : nx - max(di, 0), max(-dj, 0) : ny - max(dj, 0)]
        b = free[max(di, 0) : nx + min(di, 0) or None, max(dj, 0) : ny + min(dj, 0) or None]
        if b.shape != a.shape:  # guard for the slicing above (never expected)
            raise RuntimeError("neighbour slice mismatch")
        ok = a & b
        ia = idx[max(-di, 0) : nx - max(di, 0), max(-dj, 0) : ny - max(dj, 0)][ok]
        ib = idx[max(di, 0) : nx + min(di, 0) or None, max(dj, 0) : ny + min(dj, 0) or None][ok]
        rows.append(ia)
        cols.append(ib)
        cost.append(np.full(ia.shape, c * cell))
    r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(cost)
    g = coo_matrix((v, (r, c)), shape=(nx * ny, nx * ny)).tocsr()
    d = dijkstra(g, directed=False, indices=int(idx[target]))
    out = d.reshape(nx, ny)
    out[~free] = np.inf
    return out


def outward_fill(d: np.ndarray, cell: float, beta: float = BETA) -> np.ndarray:
    """Give every unreachable cell a value from the reachable ones, layer by layer: min over
    neighbours of (value + beta x step). Inside an obstacle the field then rises with depth."""
    d = d.copy()
    assigned = np.isfinite(d)
    if not assigned.any():
        return d
    while not assigned.all():
        src = np.where(assigned, d, np.inf)
        best = np.full_like(d, np.inf)
        for di, dj in _SHIFTS8:
            best = np.minimum(best, _shift(src, di, dj, np.inf) + beta * cell * math.hypot(di, dj))
        new = ~assigned & np.isfinite(best)
        if not new.any():
            break
        d[new] = best[new]
        assigned |= new
    return d


def _wall_cells(scene: Scene, shapes, side: int, r: np.ndarray, cell: float) -> np.ndarray:
    """Cells of the virtual wall that forces a pass on `side`: a ray from the cluster's extreme
    point on -side, along -side r, to the arena edge."""
    nx, ny = _grid(scene, cell)
    direction = -side * r
    q = max((support_point(sh, direction) for sh in shapes), key=lambda pt: float(pt @ direction))
    xs = (np.arange(nx) * cell)[:, None]
    ys = (np.arange(ny) * cell)[None, :]
    rel_x, rel_y = xs - q[0], ys - q[1]
    t = rel_x * direction[0] + rel_y * direction[1]  # along the ray
    off = np.abs(rel_x * direction[1] - rel_y * direction[0])  # distance from the ray's line
    return (t >= -0.5 * cell) & (off <= WALL_HALF_WIDTH * cell)


def _wall_maxima(f: np.ndarray, wall: np.ndarray, cell: float, beta: float = BETA) -> np.ndarray:
    """Virtual-wall cells take the largest finite non-wall neighbour + beta x cell (two passes for a
    wall two cells thick), so the wall is a ridge."""
    f = f.copy()
    done = ~wall
    for _ in range(4):
        src = np.where(done, f, -np.inf)
        best = np.full_like(f, -np.inf)
        for di, dj in _SHIFTS8:
            best = np.maximum(best, _shift(src, di, dj, -np.inf))
        upd = wall & ~done & np.isfinite(best)
        if not upd.any():
            break
        f[upd] = best[upd] + beta * cell
        done |= upd
    return f


def _nearest_free(free: np.ndarray, point, cell: float) -> tuple[int, int] | None:
    i, j = int(round(point[0] / cell)), int(round(point[1] / cell))
    nx, ny = free.shape
    i, j = min(max(i, 0), nx - 1), min(max(j, 0), ny - 1)
    if free[i, j]:
        return i, j
    _, (ii, jj) = ndimage.distance_transform_edt(~free, return_indices=True)
    ci, cj = int(ii[i, j]), int(jj[i, j])
    if math.hypot(ci - i, cj - j) * cell > 0.5:
        return None
    return ci, cj


def build_routes(scene: Scene, params: Params | None = None, cell: float = CELL) -> RouteMap:
    """All fields of a scene (about 0.3-1 s)."""
    p = params or Params()
    for margin, min_yaws in FREE_PASSES:
        free = free_mask(scene, p, cell, margin, min_yaws)
        goal = _nearest_free(free, scene.goal, cell)
        start = _nearest_free(free, scene.start_center, cell)
        nx, ny = free.shape
        if goal is None or start is None:
            continue
        base = geodesic(free, goal, cell)
        if math.isfinite(float(base[start])):
            break
    clear = np.minimum(ndimage.distance_transform_edt(free) * cell, FIELD_CAP).astype(np.float32)
    if goal is None or start is None:
        empty = np.full((1, nx, ny), FIELD_CAP, dtype=np.float32)
        return RouteMap(
            scene,
            np.concatenate((empty, clear[None])),
            (),
            np.zeros((0, 2)),
            math.inf,
            cell,
            margin=margin,
        )
    start_cost = float(base[start])
    fields = [np.minimum(outward_fill(base, cell), FIELD_CAP)]
    rm = RouteMap(
        scene,
        np.zeros((0, nx, ny), np.float32),
        (),
        np.zeros((0, 2)),
        start_cost,
        cell,
        margin=margin,
    )
    if not math.isfinite(start_cost):
        return RouteMap(
            scene,
            np.stack(fields + [clear]).astype(np.float32),
            (),
            np.zeros((0, 2)),
            start_cost,
            cell,
            margin=margin,
        )
    u, r = rm.u, rm.r
    trip = float(np.hypot(*(np.asarray(scene.goal) - np.asarray(scene.start_center))))
    cands = []
    for group in clusters(scene.obstacles):
        shapes = [scene.obstacles[k] for k in group]
        along = float((cluster_center(shapes) - np.asarray(scene.start_center)) @ u)
        if not 0.0 < along < trip:
            continue
        costs, fk = [], []
        for side in (-1, 1):
            wall = _wall_cells(scene, shapes, side, r, cell)
            f = geodesic(free & ~wall, goal, cell)
            costs.append(float(f[start]))
            fk.append(_wall_maxima(np.minimum(outward_fill(f, cell), FIELD_CAP), wall, cell))
        cl, cr = costs
        if (
            math.isfinite(cl)
            and math.isfinite(cr)
            and abs(cl - cr) <= DECISION_TOL * min(cl, cr)
            and min(cl, cr) <= start_cost * DECISION_SLACK
        ):
            cands.append((along, tuple(group), costs, fk))
    cands.sort(key=lambda c: c[0])
    #  drop a decision that repeats the previous one (same two route lengths, within a pair
    kept = []
    for c in cands:  # length along the trip): a row of obstacles across the trip is one choice
        if (
            kept
            and c[0] - kept[-1][0] < 2 * DUP_ALONG
            and all(
                abs(x - y) <= DUP_TOL * max(x, y) for x, y in zip(c[2], kept[-1][2], strict=True)
            )
        ):
            continue
        kept.append(c)
    cands = kept[:MAX_DECISIONS]
    for _, _, _, fk in cands:
        fields += fk
    return RouteMap(
        scene,
        np.stack(fields + [clear]).astype(np.float32),
        tuple(c[1] for c in cands),
        np.array([c[2] for c in cands], dtype=float).reshape(-1, 2),
        start_cost,
        cell,
        margin=margin,
    )


# -------------------------------------------------------------------------------------------------
# progress through the decisions of an episode
# -------------------------------------------------------------------------------------------------


class DecisionTracker:
    """Which side the bar centre passed each real decision on (0 = not yet), and the current
    decision: the first one not passed (-1 once all are passed: the final stretch). Update once per
    decision step."""

    def __init__(self, routes: RouteMap):
        self.routes = routes
        self.u, self.r = routes.u, routes.r
        self.centers = np.array(
            [routes.center(j) for j in range(routes.n_decisions)], dtype=float
        ).reshape(-1, 2)
        self.sides = np.zeros(len(self.centers))

    def update(self, bar_xy) -> list[int]:
        """Record passes (the first time the bar centre reaches a decision's obstacle centre along
        the trip; decisions lie between the start and the goal). Returns the decisions passed in
        this update."""
        if not len(self.centers):
            return []
        rel = np.asarray(bar_xy[:2], float) - self.centers
        passed = []
        for j in np.nonzero((self.sides == 0) & (rel @ self.u >= 0))[0]:
            self.sides[j] = float(np.sign(rel[j] @ self.r)) or 1.0
            passed.append(int(j))
        return passed

    @property
    def current(self) -> int:
        pending = np.nonzero(self.sides == 0)[0]
        return int(pending[0]) if len(pending) else -1

    def geometry(self, j: int, bar_xy, params: Params | None = None):
        """(p, lat, need, along) of decision j for the change-of-mind triggers (2D docs/12 M3, in
        metres): p = along offset of the pair's front band past the obstacle's near edge (> 0: the
        bands overlap), lat = lateral offset (signed by the caller), need = lateral offset that
        clears the obstacle, along = bar centre minus obstacle centre along the trip."""
        p = params or Params()
        rel = np.asarray(bar_xy[:2], float) - self.centers[j]
        along = float(rel @ self.u)
        eu = self.routes.extent(j, -self.u)  # the near edge (toward the start)
        er = max(self.routes.extent(j, self.r), self.routes.extent(j, -self.r))
        across = p.pair_half_extent[1]
        return along + eu + across, float(rel @ self.r), er + p.pair_half_extent[0], along
