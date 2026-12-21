"""The team reward of train_ppo.py (see its docstring), the clearance shaping (--r-clear) and the
true-geometry clearance cost (--r-clear-true, ClearTrue), the axial tug-of-war cost (--r-axial,
Axial), the goal damping cost (--r-goal-damp, GoalDamp) and the stopping-envelope cost on the
ClearTrue geometry (--r-brake, Brake)."""

from __future__ import annotations

import math

import numpy as np

from who_leads.envs.tidycarry.env import TidyCarryEnv

STOP_SPEED = 0.05  # m/s, same as Params.success_speed
BASE_REACH = 0.37  # m, base centre to corner (0.54 x 0.50 base)
AXIAL_DEAD = 16.0  # N^2: --r-axial's dead zone on -(f0 f1) (4 N in line from each wrist)
GOAL_DAMP_RADIUS = 0.35  # m: --r-goal-damp acts with the bar centre this close to the goal


def clearance_potential(env: TidyCarryEnv, k: float, dist: float) -> float:
    """-k * sum of max(0, dist - gap) over both bases and the bar, gap = distance to the nearest
    obstacle surface (cylinders; boxes approximated by their bounding circle)."""
    obstacles = env.scene.obstacles
    if not k or not obstacles:
        return 0.0
    raw = env.raw_state()
    c = np.array([o.center for o in obstacles], float)
    r = np.array([o.radius if o.type == "cylinder" else float(np.hypot(*o.half[:2]))
                  for o in obstacles])
    pen = 0.0
    for x, y, _ in raw["robot_pose"]:
        gap = (np.hypot(c[:, 0] - x, c[:, 1] - y) - r).min() - BASE_REACH
        pen += max(0.0, dist - gap)
    half = env.params.bar_length / 2
    mid, ax = raw["bar_pos"][:2], raw["bar_mat"][:2, 0]
    a, b = mid - half * ax, mid + half * ax
    ab = b - a
    t = np.clip(((c - a) @ ab) / (ab @ ab), 0, 1)
    gap = (np.linalg.norm(a + t[:, None] * ab - c, axis=1) - r).min()
    pen += max(0.0, dist - gap)
    return -k * pen


# --- --r-clear-true: true geometry ----------------------------------------------------------------

CLEAR_MARGIN = 0.3  # m, default --clear-margin
CLEAR_BODIES = ("robot0", "robot1", "bar")


def _rect_sdf(points: np.ndarray, center, axis, half) -> np.ndarray:
    """Signed distance (negative inside) from points (..., 2) to oriented rectangles given by
    center (..., 2), unit long axis (..., 2) and half sizes (..., 2), broadcast together."""
    px, py = points[..., 0] - center[..., 0], points[..., 1] - center[..., 1]
    c, s = axis[..., 0], axis[..., 1]
    qx = np.abs(px * c + py * s) - half[..., 0]
    qy = np.abs(py * c - px * s) - half[..., 1]
    return np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0)) + np.minimum(np.maximum(qx, qy), 0.0)


def _axes(yaw) -> np.ndarray:
    yaw = np.asarray(yaw, float)
    return np.stack([np.cos(yaw), np.sin(yaw)], -1)


def _corners(center, axis, half) -> np.ndarray:
    """(..., 4, 2) corners of oriented rectangles (center, unit long axis, half sizes)."""
    ux = axis * half[..., :1]
    uy = np.stack([-axis[..., 1], axis[..., 0]], -1) * half[..., 1:]
    signs = np.array(((1, 1), (-1, 1), (-1, -1), (1, -1)), float)
    return (center[..., None, :] + signs[:, :1] * ux[..., None, :]
            + signs[:, 1:] * uy[..., None, :])


def _reach(axis, half, n) -> np.ndarray:
    """Half extent along unit directions n of rectangles (unit long axis, half sizes)."""
    along = np.abs(axis[..., 0] * n[..., 0] + axis[..., 1] * n[..., 1])
    across = np.abs(axis[..., 0] * n[..., 1] - axis[..., 1] * n[..., 0])
    return half[..., 0] * along + half[..., 1] * across


class ShapeSet:
    """A scene's physical statics as arrays: the four outer walls, the interior walls and the
    obstacles (model.build_xml makes exactly these collide with the bases and the bar; start and
    goal are not bodies). Boxes keep their real size and yaw; posts are discs."""

    def __init__(self, shapes):
        boxes = [s for s in shapes if s.type != "cylinder"]
        posts = [s for s in shapes if s.type == "cylinder"]
        self.box_c = np.array([s.center for s in boxes], float).reshape(-1, 2)
        self.box_h = np.array([s.half[:2] for s in boxes], float).reshape(-1, 2)
        self.box_u = _axes([s.yaw for s in boxes]).reshape(-1, 2)
        self.box_v = np.stack([-self.box_u[:, 1], self.box_u[:, 0]], -1)
        self.box_corners = _corners(self.box_c, self.box_u, self.box_h)  # (B, 4, 2)
        self.post_c = np.array([s.center for s in posts], float).reshape(-1, 2)
        self.post_r = np.array([s.radius for s in posts], float)

    @classmethod
    def of_scene(cls, scene) -> ShapeSet:
        return cls(scene.all_walls() + tuple(scene.obstacles))

    def distances(self, centers, halves, yaws) -> np.ndarray:
        """(K,) signed distances (m, negative = overlap depth) from K oriented rectangles to the
        nearest shape. Box pairs: when apart, the smallest distance of a corner of one to the
        other (exact for two convex polygons); when they overlap (separating axis test over the
        four edge normals), minus the depth along the best axis. Posts: the signed distance from
        the post's centre to the rectangle, minus the radius (exact)."""
        c = np.asarray(centers, float).reshape(-1, 2)
        h = np.asarray(halves, float).reshape(-1, 2)
        u = _axes(yaws).reshape(-1, 2)
        best = np.full(len(c), np.inf)
        if len(self.post_r):
            d = _rect_sdf(self.post_c[None], c[:, None], u[:, None], h[:, None]) - self.post_r
            best = np.minimum(best, d.min(1))
        if len(self.box_h):
            mine = _corners(c, u, h)  # (K, 4, 2)
            d_mine = _rect_sdf(mine[:, None], self.box_c[None, :, None], self.box_u[None, :, None],
                               self.box_h[None, :, None]).min(2)  # (K, B)
            d_theirs = _rect_sdf(self.box_corners[None], c[:, None, None], u[:, None, None],
                                 h[:, None, None]).min(2)
            apart = np.minimum(d_mine, d_theirs)
            k, b = len(c), len(self.box_h)
            v = np.stack([-u[:, 1], u[:, 0]], -1)
            n = np.concatenate([np.broadcast_to(u[:, None, None], (k, b, 1, 2)),
                                np.broadcast_to(v[:, None, None], (k, b, 1, 2)),
                                np.broadcast_to(self.box_u[None, :, None], (k, b, 1, 2)),
                                np.broadcast_to(self.box_v[None, :, None], (k, b, 1, 2))], 2)
            gap = np.abs(((self.box_c[None] - c[:, None])[:, :, None] * n).sum(-1))  # (K, B, 4)
            sep = (gap - _reach(u[:, None, None], h[:, None, None], n)
                   - _reach(self.box_u[None, :, None], self.box_h[None, :, None], n)).max(2)
            best = np.minimum(best, np.where(sep < 0, sep, apart).min(1))
        return best

    def distance(self, center, half, yaw: float) -> float:
        """distances() for one rectangle."""
        return float(self.distances([center], [half], [yaw])[0])

    def polygon_distance(self, poly: np.ndarray) -> float:
        """Signed distance (m, negative = overlap depth) from a convex polygon (V, 2), corners in
        counter-clockwise order, to the nearest shape; exact as distances(). Boxes: when apart,
        the smallest corner-to-other distance; when they overlap (separating axes: the polygon's
        edge normals and the box's two), minus the depth along the best axis. Posts: the signed
        distance from the centre to the polygon, minus the radius."""
        poly = np.asarray(poly, float)
        best = math.inf
        if len(self.post_r):
            best = float((_poly_sdf(self.post_c, poly) - self.post_r).min())
        if len(self.box_h):
            d_mine = _rect_sdf(poly[None], self.box_c[:, None], self.box_u[:, None],
                               self.box_h[:, None]).min(1)  # (B,)
            d_theirs = _poly_sdf(self.box_corners.reshape(-1, 2), poly).reshape(-1, 4).min(1)
            apart = np.minimum(d_mine, d_theirs)
            e = np.roll(poly, -1, 0) - poly
            ln = np.hypot(e[:, 0], e[:, 1])
            keep = ln > 1e-12
            normals = np.stack([e[keep, 1], -e[keep, 0]], 1) / ln[keep, None]  # (E, 2)
            n = np.concatenate([np.broadcast_to(normals[None], (len(self.box_h),) + normals.shape),
                                self.box_u[:, None], self.box_v[:, None]], 1)  # (B, E + 2, 2)
            pp = np.einsum("vk,bak->bav", poly, n)  # polygon corners on each axis
            pb = np.einsum("bck,bak->bac", self.box_corners, n)  # box corners on each axis
            sep = np.maximum(pb.min(2) - pp.max(2), pp.min(2) - pb.max(2)).max(1)
            best = min(best, float(np.where(sep < 0, sep, apart).min()))
        return best


def _poly_sdf(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Signed distance (negative inside) from points (P, 2) to a convex polygon (V, 2) with
    counter-clockwise corners (a degenerate polygon, a segment or a point, has no inside)."""
    a = poly[None]  # (1, V, 2)
    e = np.roll(poly, -1, 0)[None] - a
    w = points[:, None] - a  # (P, V, 2)
    t = np.clip((w * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-300), 0.0, 1.0)
    d = np.hypot(*np.moveaxis(w - t[..., None] * e, -1, 0)).min(1)
    cross = e[..., 0] * w[..., 1] - e[..., 1] * w[..., 0]
    x, y = poly[:, 0], poly[:, 1]
    area = float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())
    inside = (cross > 0).all(1) & (area > 1e-12)
    return np.where(inside, -d, d)


def body_footprints(raw: dict, params) -> dict:
    """(center, half sizes, yaw) of both bases (their collision boxes, base_length x base_width,
    at the base pose; the bases only slide and turn about z, so this is exact)."""
    return {name: ((float(x), float(y)), (params.base_length / 2, params.base_width / 2),
                   float(yaw))
            for name, (x, y, yaw) in zip(CLEAR_BODIES[:2], raw["robot_pose"], strict=True)}


def bar_outline(raw: dict, params) -> np.ndarray:
    """The bar's floor footprint: the convex hull (counter-clockwise) of the 8 corners of its geom
    (bar_length x bar_width x bar_thickness at bar_pos, axes bar_mat) projected on the floor. The
    bar is a free body: pitch and roll change this outline, not only its yaw. A projected box is
    the sum of its three projected half axes (a zonogon): walking the axes in angle order gives
    its (up to 6) corners."""
    half = np.array((params.bar_length, params.bar_width, params.bar_thickness)) / 2
    g = (np.asarray(raw["bar_mat"], float)[:2] * half).T  # (3, 2) projected half axes
    g = g[np.hypot(g[:, 0], g[:, 1]) > 1e-12]
    flip = (g[:, 1] < 0) | ((g[:, 1] == 0) & (g[:, 0] < 0))
    g[flip] *= -1  # every axis pointing into the upper half plane
    g = g[np.argsort(np.arctan2(g[:, 1], g[:, 0]))]
    c = np.asarray(raw["bar_pos"], float)[:2]
    if not len(g):
        return c[None]
    steps = np.concatenate([2 * g, -2 * g])
    return c - g.sum(0) + np.concatenate([np.zeros((1, 2)), np.cumsum(steps, 0)[:-1]])


def clear_cost(d: float, margin: float) -> float:
    """clip((margin - d) / margin, 0, 1) ** 2: 0 at d >= margin, 1 at contact or overlap."""
    x = min(1.0, max(0.0, (margin - d) / margin))
    return x * x


class ClearTrue:
    """--r-clear-true W with --clear-margin M: a per-decision cost, after the decision,
        -W * sum over b in (robot0 base, robot1 base, bar) of clip((M - d_b) / M, 0, 1) ** 2,
    d_b = signed distance (m) from body b's real footprint to the nearest physical static (outer
    and interior walls, obstacles as their real oriented boxes or discs; ShapeSet). Robot-robot
    and bar-robot distances are left out. Never positive; 0 when every body is at least M from
    everything; at most 3 W per decision. Unlike --r-clear it is not a potential: it does change
    what is best (keep M away, or pass close for less time)."""

    def __init__(self, a, params):
        self.w = float(a.r_clear_true)
        self.margin = float(getattr(a, "clear_margin", CLEAR_MARGIN))
        self.params = params
        self.shapes, self._scene = None, None
        self.total, self.min, self.trip_reward = 0.0, math.inf, 0.0

    def reset(self, env: TidyCarryEnv) -> None:
        if self._scene is not env.scene:
            self.shapes, self._scene = ShapeSet.of_scene(env.scene), env.scene
        self.total, self.min, self.trip_reward = 0.0, math.inf, 0.0

    def distances(self, env: TidyCarryEnv) -> dict:
        """{body: signed distance (m) to the nearest static}, for the env's current state."""
        raw = env.raw_state()
        f = body_footprints(raw, self.params)
        d = self.shapes.distances(*zip(*f.values(), strict=True))
        out = dict(zip(f, map(float, d), strict=True))
        out["bar"] = self.shapes.polygon_distance(bar_outline(raw, self.params))
        return out

    def __call__(self, env: TidyCarryEnv) -> float:
        d = self.distances(env)
        self.min = min(self.min, *d.values())
        r = -self.w * sum(clear_cost(x, self.margin) for x in d.values())
        self.total += r
        return r


# --- --r-brake: stopping-envelope cost on the true-clearance geometry ---------------------------

BRAKE_ACCEL = 0.5  # m/s^2, a: the bases' max_accel (a shaping scale; the bar has no guaranteed one)
BRAKE_BUFFER = 0.05  # m, the stopping distance is d' = max(0, d - this)
BRAKE_EPS = 1e-3  # s, the step of the closing-speed derivative (state moved along its velocity)


def _spin(mat: np.ndarray, w: np.ndarray, t: float) -> np.ndarray:
    """Rotation matrix mat turned by the world angular velocity w (rad/s) for t seconds
    (Rodrigues)."""
    ang = float(np.linalg.norm(w)) * t
    if ang < 1e-15:
        return mat
    k = np.asarray(w, float) / np.linalg.norm(w)
    kx = np.array(((0, -k[2], k[1]), (k[2], 0, -k[0]), (-k[1], k[0], 0)))
    r = np.eye(3) + math.sin(ang) * kx + (1 - math.cos(ang)) * kx @ kx
    return r @ mat


def v_safe(d: float, accel: float = BRAKE_ACCEL, buffer: float = BRAKE_BUFFER) -> float:
    """sqrt(2 a max(0, d - buffer)): the closing speed that can still stop before d - buffer."""
    return math.sqrt(2.0 * accel * max(0.0, d - buffer))


def static_contact(event: str) -> str | None:
    """For an env event "touch:<a>/<b>" or "collision:<a>/<b>" in which a base or the bar touches
    something that is not a base or the bar (a wall or an obstacle; only these pairs can touch,
    model.py), the body ("robot0", "robot1" or "bar"); else None."""
    kind, _, pair = event.partition(":")
    if kind not in ("touch", "collision"):
        return None
    a, _, b = pair.partition("/")
    if (a in CLEAR_BODIES) == (b in CLEAR_BODIES):
        return None
    return a if a in CLEAR_BODIES else b


class Brake:
    """--r-brake W: a per-decision cost, after the decision,
        -W * sum over b in (robot0 base, robot1 base, bar) of max(0, v_b - v_safe(d_b)) ** 2,
    d_b = ClearTrue's signed distance (m) from body b's real footprint to the nearest physical
    static, v_b = its closing speed (m/s, > 0 approaching) = -d/dt d_b with the body moving at its
    current velocity: the bases slide and turn (vx, vy, yaw rate), the bar moves and turns about
    all three axes (linear velocity and world angular velocity), so a swinging bar end counts even
    when the bar's centre stands still. Computed as (d_b(now) - d_b(now + e)) / e with every body
    moved rigidly along its velocity for e = BRAKE_EPS seconds. v_safe(d) = sqrt(2 a max(0,
    d - 0.05)), a = 0.5 m/s^2 (the bases' max acceleration, a scale only). Zero in open space,
    when moving away or along, and when creeping slowly past; never positive. The other robot is
    not a static (as in ClearTrue)."""

    def __init__(self, a, params):
        self.w = float(a.r_brake)
        self.params = params
        self.shapes, self._scene = None, None
        self.reset_trip()

    def reset_trip(self) -> None:
        self.total, self.excess_max = 0.0, 0.0
        # the closing speed (m/s) of the body that first touches a static, measured after the
        # decision before that contact (at the trip's start for a contact in its first
        # decision); None if no base or bar touched a static
        self.contact_speed = None
        self._last_v = None

    def reset(self, env: TidyCarryEnv) -> None:
        if self._scene is not env.scene:
            self.shapes, self._scene = ShapeSet.of_scene(env.scene), env.scene
        self.reset_trip()
        self._last_v = self.measure(env)[1]

    def _distances(self, raw: dict) -> dict:
        f = body_footprints(raw, self.params)
        d = self.shapes.distances(*zip(*f.values(), strict=True))
        out = dict(zip(f, map(float, d), strict=True))
        out["bar"] = self.shapes.polygon_distance(bar_outline(raw, self.params))
        return out

    def measure(self, env: TidyCarryEnv) -> tuple[dict, dict]:
        """({body: d (m)}, {body: closing speed (m/s)}) for the env's current state."""
        raw = env.raw_state()
        d0 = self._distances(raw)
        e = BRAKE_EPS
        pose = np.asarray(raw["robot_pose"], float)
        vel = np.asarray(raw["robot_vel"], float)
        moved = {"robot_pose": pose + e * vel,
                 "bar_pos": np.asarray(raw["bar_pos"], float) + e * np.asarray(raw["bar_vel"])[:3],
                 "bar_mat": _spin(np.asarray(raw["bar_mat"], float),
                                  np.asarray(raw["bar_angvel_world"], float), e)}
        d1 = self._distances(moved)
        return d0, {k: (d0[k] - d1[k]) / e for k in d0}

    def __call__(self, env: TidyCarryEnv, events=()) -> float:
        """The cost of the state after a decision; events: that decision's info["events"] (the
        trip's first contact of a base or the bar with a static sets contact_speed to that body's
        closing speed after the decision before)."""
        d, v = self.measure(env)
        excess = [max(0.0, v[k] - v_safe(d[k])) for k in d]
        if self.contact_speed is None:
            body = next((b for b in map(static_contact, events) if b), None)
            if body is not None:
                self.contact_speed = self._last_v[body]
        self._last_v = v
        self.excess_max = max(self.excess_max, *excess)
        r = -self.w * sum(x * x for x in excess)
        self.total += r
        return r


class Reward:
    def __init__(self, a):
        self.progress, self.hold, self.bump = a.r_progress, a.r_hold, a.r_bump
        self.success, self.fail = a.r_success, a.r_fail
        self.strain, self.strain_start = a.r_strain, a.strain_start
        self.idle, self.idle_speed = a.r_idle, a.idle_speed
        self.spin, self.spin_radius = a.r_spin, a.spin_radius

    def __call__(self, prev_dist: float, info: dict, radius: float, scale: float = 1.0) -> float:
        """scale multiplies the punishments (bump, strain, fail): --penalty-ramp."""
        r = self.progress * (prev_dist - info["goal_distance"])
        vx, vy = info["bar_lin_vel"][:2]
        speed2 = vx * vx + vy * vy
        if info["goal_distance"] <= radius and speed2 <= STOP_SPEED**2:
            r += self.hold
        elif self.idle and info["goal_distance"] > radius and speed2 <= self.idle_speed**2:
            r -= self.idle
        if self.spin and info["goal_distance"] < self.spin_radius:  # turning the bar near the goal
            r -= scale * self.spin * abs(float(info["bar_ang_vel"][2]))
        if info["bumped"]:
            r -= self.bump * scale
        if self.strain:
            lim_f, lim_m = info["detach_limits"]
            peak = info["peak_wrench_norm"]  # (2, 2): |F|, |M| per wrist this decision
            load = float(max(peak[:, 0].max() / lim_f, peak[:, 1].max() / lim_m))
            over = (load - self.strain_start) / (1 - self.strain_start)
            r -= scale * self.strain * max(0.0, over)
        if info["outcome"] == "success":
            r += self.success
        elif info["outcome"] in ("detach", "drop", "collision"):  # collision: --contact-ends
            r -= self.fail * scale
        return r


def axial_load(wrench: np.ndarray, bar_yaw: float, dead: float = AXIAL_DEAD) -> float:
    """max(0, -(f0 f1) - dead), f_i = the force wrist i puts on the bar (true, world axes; rows of
    `wrench`, (2, >= 2)) along the bar's horizontal axis u = (cos yaw, sin yaw). Positive only when
    the two in-line forces point apart (pulling the bar apart) or together (pushing it together)
    and their product is beyond the dead zone; a force across the bar, or two in-line forces the
    same way (both carry it along), never counts. The sign of u does not matter."""
    c, s = math.cos(bar_yaw), math.sin(bar_yaw)
    f0 = float(wrench[0][0]) * c + float(wrench[0][1]) * s
    f1 = float(wrench[1][0]) * c + float(wrench[1][1]) * s
    return max(0.0, -(f0 * f1) - dead)


class Axial:
    """--r-axial W (who-leads PROPOSAL B6, in place of the strain cost): after every decision,
    cost W * axial_load / detach_force^2 (22^2 N^2) from both true wrist forces (privileged,
    training reward only) at the decision's end, with the bar's horizontal axis at that moment.
    Pays only for a tug of war along the bar (pulling it apart or pushing it together beyond a 4 N
    dead zone each); the steady pull that leads and the sideways pair that turns the bar are free.
    Scaled by --penalty-ramp like the other punishments. Never positive."""

    def __init__(self, a, params):
        self.w = float(getattr(a, "r_axial", 0.0) or 0.0)
        self.lim2 = float(params.detach_force) ** 2
        self.reset()

    def reset(self) -> None:
        self.total = 0.0

    def __call__(self, env: TidyCarryEnv, info: dict, scale: float = 1.0) -> float:
        r = -scale * self.w * axial_load(info["wrench"], env.bar_yaw()) / self.lim2
        self.total += r
        return r


class GoalDamp:
    """--r-goal-damp K (PROPOSAL B6's second change, neon; run only if --r-axial alone is not
    "worse"): after every decision with the bar centre within --goal-damp-radius R (default 0.35 m)
    of the goal, cost K x the bar's xy speed (m/s) at the decision's end. Scaled by --penalty-ramp.
    Never positive."""

    def __init__(self, a):
        self.k = float(getattr(a, "r_goal_damp", 0.0) or 0.0)
        self.radius = float(getattr(a, "goal_damp_radius", GOAL_DAMP_RADIUS))
        self.reset()

    def reset(self) -> None:
        self.total = 0.0

    def __call__(self, info: dict, scale: float = 1.0) -> float:
        if info["goal_distance"] >= self.radius:
            return 0.0
        vx, vy = info["bar_lin_vel"][:2]
        r = -scale * self.k * math.hypot(float(vx), float(vy))
        self.total += r
        return r


class Rest:
    """--r-rest C: pay for coming to rest at the goal (AUDIT-SPEC F: pairs that reach the goal but
    time out with the bar still moving).

    A rest decision: the bar centre within success_radius of the goal (the success rule's position
    test) and its xy speed at most --rest-speed V (default 0.05 m/s = Params.success_speed, the
    success rule's speed test), at the end of a decision that did not end the trip, or ended it in
    success (a decision ending in detach, drop, collision or timeout never pays). With the default
    V a rest decision is exactly one the env adds to its success hold. `run` counts consecutive
    rest decisions; C is paid for a decision only when `run` beats the longest run of this trip so
    far (`best`): the candidate record is min(run, need), need = success_hold / decision_dt (50),
    and it may reach need only on the decision whose outcome is success (elsewhere it is capped at
    need - 1). The success decision, too, pays only if its candidate beats `best`.

    Why it cannot be farmed: the pay is a record, not a rate. A trip earns at most need * C in all
    (each run length 1..need is paid once per trip), however long it lingers, circles slowly or
    stops and starts inside the goal, and a trip without success at most (need - 1) * C, for any V
    (with V above 0.05 a run can reach 50 without the env's hold moving). Keep (need - 1) * C well
    below --r-success so stopping short of success is never the better deal (default C = 0: off;
    e.g. C = 0.05 gives at most 2.45 against 10). --r-hold already pays every decision that meets
    the success condition; this term differs by being capped per trip."""

    def __init__(self, a, params):
        self.c = float(getattr(a, "r_rest", 0.0) or 0.0)
        self.speed = float(getattr(a, "rest_speed", params.success_speed))
        self.need = max(1, round(params.success_hold / params.decision_dt))
        self.reset()

    def reset(self) -> None:
        self.run, self.best, self.total = 0, 0, 0.0

    def __call__(self, info: dict, radius: float) -> float:
        vx, vy = info["bar_lin_vel"][:2]
        outcome = info["outcome"]
        rest = (outcome in (None, "success")
                and info["goal_distance"] <= radius and vx * vx + vy * vy <= self.speed**2)
        self.run = self.run + 1 if rest else 0
        if not rest:
            return 0.0
        # a record only: the run, capped; only the success decision may reach the cap
        candidate = min(self.run, self.need if outcome == "success" else self.need - 1)
        if candidate <= self.best:
            return 0.0
        self.best = candidate
        self.total += self.c
        return self.c
