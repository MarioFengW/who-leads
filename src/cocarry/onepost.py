"""One-Post Floor scenes (named by the user, Dec 15).

A larger walled floor (8 x 8 m), random Bar start and goal, and one round post of random size in a
new place every episode. Half the scenes are BLOCKED by construction (the post sits on the straight
start-goal line, so even a pair carrying the Bar lengthwise must go around it) and half are CLEAR
(the post is far enough from the start-goal segment that a pair can ignore it at any Bar angle).
The label is stored with each scene so every result can be split by it.

Geometry facts used below (src/cocarry/env.py): the Bar is 1.2 m long, Movers hold it 0.54 m from
its centre and have radius 0.14 m, so a turned pair reaches 0.68 m from the Bar centre and a pair
carrying lengthwise is 0.28 m wide.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Inner wall faces: 8 x 8 m, centred on the legacy arena centre (2.0, 0.0).
ONEPOST_ARENA = ((-2.0, 6.0), (-4.0, 4.0))
SG_WALL_MARGIN = 1.0  # start and goal Bar centres at least this far from every wall
TRIP = (1.0, 5.0)  # start-goal distance, m
POST_RADIUS = (0.25, 0.45)  # drawn uniformly per episode
REACH = 0.68  # turned pair: Mover edge from the Bar centre
POST_SG_MARGIN = 0.07  # post edge >= REACH + this from the start and goal centres
POST_WALL_GAP = 1.40  # open floor between post edge and every wall (turned pair needs 1.36)
LENGTHWISE_HALF_WIDTH = 0.14  # Mover radius
BLOCKED_OFFSET = 1.0  # BLOCKED: |post centre offset from the line| <= this x post radius
CLEAR_EXTRA = 1.10  # CLEAR: post centre >= radius + this from the start-goal segment
BLOCKED_FRAC = 0.5
HOLD_STEPS = 100  # 2.0 s at the goal (physics Steps of 20 ms)
MAX_DECISIONS = 800  # 32 s (decision = 2 physics Steps)
PARKED_DOORWAY_WIDTH = 9.0  # pushes the two legacy doorway boxes to |y| >= 4.5, outside the walls
ONEPOST_EVAL_KEY = 20261216
ROUTE_MARGIN = 0.30  # route progress: go around the post at its radius + this (Bar-centre clearance)


@dataclass(frozen=True)
class Scene:
    start: tuple[float, float]
    goal: tuple[float, float]
    post: tuple[float, float]
    radius: float
    label: str  # "BLOCKED" or "CLEAR"

    @property
    def trip(self) -> float:
        return float(np.hypot(self.goal[0] - self.start[0], self.goal[1] - self.start[1]))

    def as_tuple(self) -> tuple[float, ...]:
        return (*self.start, *self.goal, *self.post, self.radius)


def segment_distance(p, a, b) -> float:
    p, a, b = (np.asarray(v, float) for v in (p, a, b))
    ab = b - a
    denom = ab @ ab
    t = np.clip((p - a) @ ab / denom, 0.0, 1.0) if denom > 0 else 0.0
    return float(np.linalg.norm(p - (a + t * ab)))


def line_frame(scene: Scene, xy):
    """(along, lateral) coordinates of points in the start->goal frame (lateral > 0 = left)."""
    s, g = np.asarray(scene.start), np.asarray(scene.goal)
    u = (g - s) / np.linalg.norm(g - s)
    n = np.array([-u[1], u[0]])
    d = np.asarray(xy, float) - s
    return d @ u, d @ n


def _uniform_in(rng, margin):
    (x0, x1), (y0, y1) = ONEPOST_ARENA
    return np.array([rng.uniform(x0 + margin, x1 - margin), rng.uniform(y0 + margin, y1 - margin)])


def _post_ok(post, r, s, g) -> bool:
    (x0, x1), (y0, y1) = ONEPOST_ARENA
    m = r + POST_WALL_GAP
    if not (x0 + m <= post[0] <= x1 - m and y0 + m <= post[1] <= y1 - m):
        return False
    near = r + REACH + POST_SG_MARGIN
    return np.linalg.norm(post - s) >= near and np.linalg.norm(post - g) >= near


def blocked_offset_limit(r: float) -> float:
    """Largest |sideways offset| (m) of a BLOCKED post centre from the start-goal line.

    Normal posts (r >= POST_RADIUS[0]): BLOCKED_OFFSET x r, as always (the line runs through the post).
    Thin posts (post ladder, training only): the offset stays in normal metres (at least
    BLOCKED_OFFSET x POST_RADIUS[0] = 0.25 m, so the side to take is as ambiguous as in the real task
    instead of a nearly dead-centre post), capped at r + LENGTHWISE_HALF_WIDTH so a straight lengthwise
    carry (Mover discs 0.14 m wide) still hits the post: BLOCKED keeps meaning "a straight carry is
    blocked", judged with the carried body rather than the Bar centre line."""
    if r >= POST_RADIUS[0]:
        return BLOCKED_OFFSET * r
    return min(BLOCKED_OFFSET * POST_RADIUS[0], r + LENGTHWISE_HALF_WIDTH)


LADDER_RUNGS = 5  # post ladder (training only): rung 0 thin .. rung LADDER_RUNGS - 1 = POST_RADIUS
LADDER_THIN = (0.05, 0.10)  # rung 0 radius range, m


def ladder_radius_range(rung: int, rungs: int = LADDER_RUNGS) -> tuple[float, float]:
    """Post radius range of a ladder rung: linear from LADDER_THIN (rung 0) to POST_RADIUS (last rung,
    returned exactly)."""
    if not 0 <= rung < rungs:
        raise ValueError(f"rung {rung} outside 0..{rungs - 1}")
    if rung == rungs - 1:
        return POST_RADIUS
    t = rung / (rungs - 1)
    return tuple(float(a + t * (b - a)) for a, b in zip(LADDER_THIN, POST_RADIUS))


def sample_scene(rng: np.random.Generator, blocked_frac: float = BLOCKED_FRAC,
                 radius_range: tuple[float, float] = POST_RADIUS) -> Scene:
    """Draw one scene. The label is drawn first, so the BLOCKED share is blocked_frac. radius_range
    (training-only post ladder) replaces POST_RADIUS; the draws are the same calls, so the default
    stream is unchanged."""
    label = "BLOCKED" if rng.random() < blocked_frac else "CLEAR"
    while True:
        s = _uniform_in(rng, SG_WALL_MARGIN)
        g = _uniform_in(rng, SG_WALL_MARGIN)
        d = float(np.linalg.norm(g - s))
        if not TRIP[0] <= d <= TRIP[1]:
            continue
        r = float(rng.uniform(*radius_range))
        u = (g - s) / d
        n = np.array([-u[1], u[0]])
        for _ in range(50):
            if label == "BLOCKED":
                post = s + rng.uniform(0, d) * u + rng.uniform(-1, 1) * blocked_offset_limit(r) * n
            else:
                post = _uniform_in(rng, r + POST_WALL_GAP)
                if segment_distance(post, s, g) < r + CLEAR_EXTRA:
                    continue
            if _post_ok(post, r, s, g):
                return Scene(tuple(map(float, s)), tuple(map(float, g)), tuple(map(float, post)), r, label)


NEAR_GOAL_DIST = (0.8, 1.5)  # finish practice: start this far from the goal (Bar centre), m


def near_goal_start(sc: Scene, rng: np.random.Generator, tries: int = 50) -> Scene:
    """Finish practice (training only): the same goal and post, with the start moved to a random
    point NEAR_GOAL_DIST from the goal in a random direction, at least SG_WALL_MARGIN from every
    wall and clear of the post as for a normal start (_post_ok). Returns `sc` unchanged if no such
    point is found. The label is kept for bookkeeping."""
    (x0, x1), (y0, y1) = ONEPOST_ARENA
    g = np.asarray(sc.goal, float)
    for _ in range(tries):
        ang, dist = rng.uniform(0, 2 * np.pi), rng.uniform(*NEAR_GOAL_DIST)
        s = g + dist * np.array([np.cos(ang), np.sin(ang)])
        if not (x0 + SG_WALL_MARGIN <= s[0] <= x1 - SG_WALL_MARGIN
                and y0 + SG_WALL_MARGIN <= s[1] <= y1 - SG_WALL_MARGIN):
            continue
        if _post_ok(np.asarray(sc.post), sc.radius, s, g):
            return Scene(tuple(map(float, s)), sc.goal, sc.post, sc.radius, sc.label)
    return sc


NEAR_POST_DIST = (0.6, 1.5)  # practice starts: Bar centre this far before the post's near edge, m
NEAR_POST_LATERAL = 0.3  # ... and up to this far sideways of the post's centre line, m
NEAR_POST_CLEAR = 0.05  # body (Movers) at least this far from the post edge and from every wall, m


def near_post_start(sc: Scene, rng: np.random.Generator, tries: int = 50):
    """Practice start just before the post (training only, BLOCKED scenes): the Bar centre
    NEAR_POST_DIST before the post's near edge along the start->goal line, up to NEAR_POST_LATERAL
    sideways of the post, with a random yaw in [-90, 90) degrees (the Bar is symmetric under a half
    turn); same goal and post. Both Movers (discs MOVER_RADIUS at +-GRASP_OFFSET along the Bar) must
    clear the post and every wall by NEAR_POST_CLEAR. Returns (scene, yaw) or None if no try fits."""
    (x0, x1), (y0, y1) = ONEPOST_ARENA
    s0, g = np.asarray(sc.start, float), np.asarray(sc.goal, float)
    c = np.asarray(sc.post, float)
    u = (g - s0) / np.linalg.norm(g - s0)
    n = np.array([-u[1], u[0]])
    for _ in range(tries):
        dist, lat = rng.uniform(*NEAR_POST_DIST), rng.uniform(-NEAR_POST_LATERAL, NEAR_POST_LATERAL)
        yaw = float(rng.uniform(-np.pi / 2, np.pi / 2))
        s = c - (sc.radius + dist) * u + lat * n
        along = np.array([-np.sin(yaw), np.cos(yaw)])
        movers = s + np.outer([-GRASP_OFFSET, GRASP_OFFSET], along)
        m = MOVER_RADIUS + NEAR_POST_CLEAR
        if not np.all((movers[:, 0] >= x0 + m) & (movers[:, 0] <= x1 - m)
                      & (movers[:, 1] >= y0 + m) & (movers[:, 1] <= y1 - m)):
            continue
        if segment_distance(c, movers[0], movers[1]) < sc.radius + m:
            continue
        return Scene(tuple(map(float, s)), sc.goal, sc.post, sc.radius, sc.label), yaw
    return None


def eval_scenes(n: int, key: int = ONEPOST_EVAL_KEY, blocked_first: bool = True) -> list[Scene]:
    """n eval-only scenes (n/2 BLOCKED, n/2 CLEAR) from seeds SeedSequence([key, k]).
    Training draws from other seed trees, so these scenes are never trained on."""
    out = {"BLOCKED": [], "CLEAR": []}
    k = 0
    while min(len(v) for v in out.values()) < n // 2:
        rng = np.random.default_rng(np.random.SeedSequence([key, k]))
        label = "BLOCKED" if k % 2 == 0 else "CLEAR"
        sc = sample_scene(rng, blocked_frac=1.0 if label == "BLOCKED" else 0.0)
        out[label].append(sc)
        k += 1
    return out["BLOCKED"][: n // 2] + out["CLEAR"][: n // 2]


def passing_side(scene: Scene, bar_xy) -> str | None:
    """Which side of the post the Bar centre passed ('left'/'right' of the start->goal line,
    seen from the start), judged where the path first reaches the post's position along the
    line; None if the path never got that far."""
    along, lat = line_frame(scene, bar_xy)
    p_along, p_lat = line_frame(scene, np.asarray(scene.post)[None])
    idx = np.nonzero(along >= p_along[0])[0]
    if len(idx) == 0:
        return None
    return "left" if lat[idx[0]] > p_lat[0] else "right"


def route_distance(p, g, center, radius) -> float:
    """Length from p to g around the disk (center, radius), continuous everywhere.

    Both points outside: the shortest route (straight if the goal is visible, else tangent + arc +
    tangent). A point at depth (radius - rho) inside the disk counts as the radial way out plus the
    route from its rim point, so there is no jump anywhere and stepping outward always pays. Moving
    around the post inside the disk pays up to radius / rho per metre, offset by the radial cost
    of being inside. How deep a Bar centre can get depends on the margin: a lengthwise carry
    (half-width 0.14 m) reaches margin - 0.14 m inside (0.16 m at margin 0.30, ratio <= 1.4; 0.56 m
    at margin 0.70, ratio up to ~2.4). Exactly at the centre the direction is undefined and the
    value jumps (unreachable: the post is solid)."""
    if not (np.isfinite(radius) and radius >= 0):
        raise ValueError("route_distance radius must be finite and >= 0")
    if radius == 0:
        return float(np.linalg.norm(np.asarray(g, float) - np.asarray(p, float)))
    p, g, c = (np.asarray(v, float) for v in (p, g, center))
    vp, vg = p - c, g - c
    nvp, nvg = np.linalg.norm(vp), np.linalg.norm(vg)  # each norm computed once (same values as before)
    rp, rg = float(nvp), float(nvg)
    if rp < 1e-9:
        vp, rp = np.array([1.0, 0.0]), 0.0
        nvp = np.linalg.norm(vp)
    if rg < 1e-9:
        vg, rg = np.array([1.0, 0.0]), 0.0
        nvg = np.linalg.norm(vg)
    dp, dg = max(rp, radius), max(rg, radius)
    ap, ag = np.arccos(radius / dp), np.arccos(radius / dg)  # tangent angles (0 on the rim)
    cos = max(min(vp @ vg / (nvp * nvg), 1.0), -1.0)  # = np.clip(., -1, 1), NaN kept
    angle = float(np.arccos(cos))
    depth = (radius - rp if rp < radius else 0.0) + (radius - rg if rg < radius else 0.0)
    if angle <= ap + ag:  # goal visible from the (rim-projected) start: straight
        q = c + vp / nvp * dp
        h = c + vg / nvg * dg
        return float(depth + np.linalg.norm(h - q))
    tangents = np.sqrt(dp**2 - radius**2) + np.sqrt(dg**2 - radius**2)
    return float(depth + tangents + radius * (angle - ap - ag))



from cocarry.env import BAR_HALF_LENGTH, BAR_HALF_WIDTH, GRASP_OFFSET, MOVER_RADIUS  # noqa: E402


BODY_HALF_SPAN = GRASP_OFFSET  # Mover centres from the Bar centre along the Bar (0.54 m)


def body_extent_toward(bar_xy, yaw, point) -> float:
    """Half-extent of the carried body (both Movers and the Bar: a stadium of discs MOVER_RADIUS at
    +-BODY_HALF_SPAN along the Bar's long axis, local y) in the direction from the Bar centre to `point`:
    MOVER_RADIUS + BODY_HALF_SPAN x |cos(angle to the long axis)|, 0.14 lengthwise .. 0.68 side-on.
    Continuous in position and yaw (the direction is taken as along x at the point itself)."""
    d = np.asarray(point, float) - np.asarray(bar_xy, float)
    n = float(np.linalg.norm(d))
    u = d / n if n > 1e-9 else np.array([1.0, 0.0])
    along = np.array([-np.sin(yaw), np.cos(yaw)])
    return float(MOVER_RADIUS + BODY_HALF_SPAN * abs(u @ along))


def body_halfwidth_across(bar_xy, yaw, goal) -> float:
    """Half-width of the carried body across the travel direction (Bar centre -> goal): MOVER_RADIUS +
    BODY_HALF_SPAN x |sin(angle between the Bar's long axis and the travel direction)|; 0.14 for a lengthwise
    carry toward the goal, 0.68 side-on. Continuous in position and yaw (direction along x at the goal itself)."""
    d = np.asarray(goal, float) - np.asarray(bar_xy, float)
    n = float(np.linalg.norm(d))
    t = d / n if n > 1e-9 else np.array([1.0, 0.0])
    along = np.array([-np.sin(yaw), np.cos(yaw)])
    return float(MOVER_RADIUS + BODY_HALF_SPAN * abs(t[0] * along[1] - t[1] * along[0]))


def _box_point_distance(center, yaw, point) -> float:
    """Distance from a point to the Bar's planar box (0 inside). The box is BAR_HALF_WIDTH across
    the Bar and BAR_HALF_LENGTH along it (the Bar's long axis is its local y)."""
    d = np.asarray(point, float) - np.asarray(center, float)
    across = d @ np.array([np.cos(yaw), np.sin(yaw)])
    along = d @ np.array([-np.sin(yaw), np.cos(yaw)])
    return float(np.hypot(max(abs(across) - BAR_HALF_WIDTH, 0.0), max(abs(along) - BAR_HALF_LENGTH, 0.0)))


def _box_corners(center, yaw):
    c = np.asarray(center, float)
    v, u = np.array([np.cos(yaw), np.sin(yaw)]), np.array([-np.sin(yaw), np.cos(yaw)])
    return [c + sx * BAR_HALF_WIDTH * v + sy * BAR_HALF_LENGTH * u for sx in (-1, 1) for sy in (-1, 1)]


def clearance_gaps(movers_xy, bar_pose, post_center, post_radius, bounds) -> list[float]:
    """Free distances (m, negative = overlap) of each Mover body and of the Bar box to the post
    (skipped when post_center is None) and to the nearest wall."""
    (x0, x1), (y0, y1) = bounds

    def wall_gap(p):
        return min(p[0] - x0, x1 - p[0], p[1] - y0, y1 - p[1])

    gaps = []
    for p in np.asarray(movers_xy, float)[:, :2]:
        if post_center is not None:
            gaps.append(float(np.linalg.norm(p - np.asarray(post_center, float))) - post_radius - MOVER_RADIUS)
        gaps.append(wall_gap(p) - MOVER_RADIUS)
    bx, by, yaw = (float(v) for v in np.asarray(bar_pose, float)[:3])
    if post_center is not None:
        gaps.append(_box_point_distance((bx, by), yaw, post_center) - post_radius)
    gaps.append(min(wall_gap(q) for q in _box_corners((bx, by), yaw)))
    return gaps


def clearance_cost(movers_xy, bar_pose, post_center, post_radius, bounds, band) -> float:
    """Closeness to obstacles: each of up to 6 terms (2 Movers and the Bar, each vs the post and vs
    the nearest wall) is (band - gap) / band clipped to [0, 1]: 0 at least `band` m away, 1 when
    touching or overlapping. Range [0, 6] (3 terms, [0, 3], without the post)."""
    return float(sum(min(1.0, max(0.0, (band - g) / band))
                     for g in clearance_gaps(movers_xy, bar_pose, post_center, post_radius, bounds)))


# Optional observation features (sb3_pair --post-goal-frame / --lookahead), written into spare obstacle
# slots of the 120-number frame (slots 3-7 are always zero in One-Post frames: only 3 obstacles exist).
GOAL_FRAME_SLOT = slice(75, 84)  # obstacle slot 3
LOOKAHEAD_SLOT = slice(84, 93)  # obstacle slot 4
LOOKAHEAD_SECONDS = (0.5, 1.0)


def post_goal_frame_slot(frames: np.ndarray) -> np.ndarray:
    """Per frame (..., 120) -> (..., 9): the post in the Bar-to-goal frame, from the frame's own numbers
    (goal 32:34, goal-known flag 35, post xy 68:70 and radius 70; Bar frame, / POSITION_SCALE).
    [1 (computed), goal_known, along, lateral, radius, 0, 0, 0, 0]: origin the Bar centre, x axis toward the
    goal the Mover sees; along = post centre along that axis; lateral = signed offset of the post centre
    from the Bar-centre-to-goal line (+ = left of the direction of travel). A Mover without the goal
    (goal_known 0) reads 0 for along and lateral. Index 3 (lateral) flips sign under the y-mirror, as an
    obstacle slot's y does (cocarry.doorway._MIRROR_SIGN)."""
    f = np.asarray(frames, np.float64)
    g, p = f[..., 32:34], f[..., 68:70]
    known = f[..., 35]
    n = np.linalg.norm(g, axis=-1)
    safe = n > 1e-9
    ux = np.where(safe, g[..., 0] / np.where(safe, n, 1.0), 1.0)
    uy = np.where(safe, g[..., 1] / np.where(safe, n, 1.0), 0.0)
    along = p[..., 0] * ux + p[..., 1] * uy
    lateral = ux * p[..., 1] - uy * p[..., 0]
    out = np.zeros(f.shape[:-1] + (9,))
    out[..., 0] = 1.0
    out[..., 1] = known
    out[..., 2] = along * known
    out[..., 3] = lateral * known
    out[..., 4] = f[..., 70]
    return out.astype(np.float32)


def lookahead_slot(info, post_center, post_radius) -> np.ndarray:
    """(2, 9) per Mover row: clearance gaps (m / POSITION_SCALE, negative = overlap) to the post edge if
    the Bar's current planar motion continued unchanged: Bar-centre velocity constant in arena axes and
    yaw rate constant about the Bar centre, both from telemetry (info.bar_twist), the Movers carried
    rigidly. Mover gap = centre distance - post radius - MOVER_RADIUS (as clearance_gaps); Bar-centre
    gap = centre distance - post radius.
    Row i: [1 (computed), own 0.5 s, own 1.0 s, 0, partner 0.5 s, partner 1.0 s, Bar 0.5 s, Bar 1.0 s, 0]
    (indices 3 and 8 stay 0: they flip sign under the y-mirror; the gaps do not)."""
    from cocarry.env import POSITION_SCALE

    c = np.asarray(info.bar_pose, np.float64)[:2]
    v, w = np.asarray(info.bar_twist, np.float64)[:2], float(info.bar_twist[2])
    movers = np.asarray(info.mover_poses, np.float64)[:, :2]
    post = np.asarray(post_center, np.float64)
    gaps = np.zeros((3, len(LOOKAHEAD_SECONDS)))  # rows: Mover 0, Mover 1, Bar centre
    for k, t in enumerate(LOOKAHEAD_SECONDS):
        a = w * t
        rot = np.array(((np.cos(a), -np.sin(a)), (np.sin(a), np.cos(a))))
        ct = c + v * t
        for i in range(2):
            m = ct + rot @ (movers[i] - c)
            gaps[i, k] = np.linalg.norm(m - post) - post_radius - MOVER_RADIUS
        gaps[2, k] = np.linalg.norm(ct - post) - post_radius
    gaps /= POSITION_SCALE
    out = np.zeros((2, 9))
    out[:, 0] = 1.0
    for i in range(2):
        out[i, 1:3] = gaps[i]
        out[i, 4:6] = gaps[1 - i]
        out[i, 6:8] = gaps[2]
    return out.astype(np.float32)
