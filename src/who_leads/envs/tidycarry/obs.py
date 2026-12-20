"""Reference per-robot observation (spec "Agent 能知道什麼"). Optional: build your own from
`TidyCarryEnv.raw_state()`.

No partner information at all: the observation of robot i is computed from `robot_view(raw, i)`,
which holds only robot i's own base state and wrist wrench, the bar, the goal and the obstacle
list. The partner is felt only through the bar's motion and robot i's own wrist.

Layout (vectors in robot i's own frame: origin at its base centre, x = its forward axis;
obs_dim = 29 + 8 * 8 = 93):

    0-1    own heading in the world: cos(yaw), sin(yaw)
    2-4    own velocity: vx, vy (/ max_speed), yaw rate (/ max_yaw_rate)
    5-7    bar centre relative to the own grasp point (m)
    8-10   bar long axis from the own end toward the partner's end, unit vector (end-relative:
           at reset it is (1, 0, 0) for both robots)
    11-13  bar up axis, unit vector
    14-16  bar linear velocity / max_speed
    17-19  bar angular velocity / max_yaw_rate
    20-22  own wrist force on the bar / detach_force (sensed: with Params.wrist_noise_force noise)
    23-25  own wrist torque on the bar / detach_moment (sensed: with wrist_noise_moment noise)
    26-28  goal relative to own base (/ POS_SCALE; the third number is always 0)
    29-92  8 nearest walls and obstacles (outer walls included, as boxes), nearest surface first,
           only those whose nearest surface is within Params.obstacle_range (4 m) of the own base
           centre (spec v3 4.2; farther ones leave the slot empty),
           8 numbers each: present (1/0), is_box (1/0), centre x, centre y, half size x,
           half size y (both = radius for a cylinder) (/ POS_SCALE), cos(2 yaw), sin(2 yaw)
           (box yaw relative to own frame; 2 yaw since a box turned by pi is the same box;
           0, 0 for cylinders). Missing slots are all zero.
           A range of exactly 0 (Params.obstacle_range 0, or 0 for one robot of a pair) means
           blind: the scene's obstacles are left out before the nearest are chosen (as if the
           scene had none; masking them in place would leave a telltale empty slot before a
           farther wall), and the walls (outer and inner) are listed within BLIND_WALL_RANGE
           (4 m, the spec v3 range) as usual. A blind robot is not told it is blind.

Seat symmetry: nothing in the observation says which end (minus or plus) a robot holds. Turn the
world by pi about a vertical axis and swap the two robots, and each robot's observation is
unchanged (tests/test_tidycarry_env.py checks it at reset and after steps).

The time left is not in the observation; add it yourself if your policy needs it
(raw_state()["time"], ["time_limit"]).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import Scene

POS_SCALE = 5.0
N_NEAREST = 8
SLOT_SIZE = 8
BLIND_WALL_RANGE = 4.0  # m: the walls a blind robot (range 0) still senses (spec v3 range)
OBS_DIM = 29 + N_NEAREST * SLOT_SIZE


@dataclass(frozen=True)
class ObsSpace:
    """The scene's walls and obstacles as arrays, built once per reset. 2D points are complex
    numbers (x + iy), so a turn by yaw is a product with exp(i yaw)."""

    center: np.ndarray  # (n,) complex
    turn: np.ndarray  # (n,) complex, exp(-i yaw): world -> shape frame
    inner: np.ndarray  # (n, 2) box half sizes; 0 for cylinders
    rounding: np.ndarray  # (n,) cylinder radius; 0 for boxes
    # (n, 5): is_box, half x / POS_SCALE, half y / POS_SCALE, cos 2yaw, sin 2yaw
    features: np.ndarray
    n_walls: int = 0  # the first n_walls shapes are walls (outer, then inner), the rest obstacles

    @classmethod
    def from_scene(cls, scene: Scene) -> ObsSpace:
        shapes = scene.all_walls() + scene.obstacles
        is_box = np.array([s.type == "box" for s in shapes], dtype=float)
        yaw = np.array([s.yaw for s in shapes]) * is_box
        radius = np.array([s.radius for s in shapes]) * (1 - is_box)
        inner = np.array([s.half for s in shapes], dtype=float).reshape(-1, 2) * is_box[:, None]
        half = inner + radius[:, None]
        return cls(
            center=np.array([complex(*s.center) for s in shapes]),
            turn=np.exp(-1j * yaw),
            inner=inner,
            rounding=radius,
            features=np.column_stack((is_box, half / POS_SCALE, np.cos(2 * yaw) * is_box,
                                      np.sin(2 * yaw) * is_box)).reshape(-1, 5),
            n_walls=len(scene.all_walls()),
        )

    def distances(self, points: np.ndarray) -> np.ndarray:
        """Distance from each point (k,) complex to each shape's surface, (k, n); negative inside.
        A cylinder is a box of size 0 rounded by its radius."""
        local = (points[:, None] - self.center) * self.turn
        qx = np.abs(local.real) - self.inner[:, 0]
        qy = np.abs(local.imag) - self.inner[:, 1]
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        return outside + np.minimum(np.maximum(qx, qy), 0.0) - self.rounding


@dataclass(frozen=True)
class RobotView:
    """What robot i may know. Built by `robot_view`; holds nothing about the partner."""

    pose: np.ndarray  # (3,) own x, y, yaw (world)
    vel: np.ndarray  # (3,) own vx, vy, yaw rate (world)
    wrench: np.ndarray  # (6,) own wrist force, torque on the bar as sensed, with noise (world)
    bar_pos: np.ndarray  # (3,)
    bar_mat: np.ndarray  # (3, 3) the robot's own bar frame (columns: toward partner, left, up)
    bar_lin_vel: np.ndarray  # (3,) world
    bar_ang_vel: np.ndarray  # (3,) world
    goal: np.ndarray  # (2,)


def robot_view(raw: dict, i: int) -> RobotView:
    """Robot i's view. The bar axes are its own bar frame (params.py): for robot 1 the bar frame
    turned by pi about its up axis, so the long axis points from its own end to the partner's."""
    bar_mat = raw["bar_mat"] if i == 0 else raw["bar_mat"] * np.array((-1.0, -1.0, 1.0))
    return RobotView(
        pose=raw["robot_pose"][i],
        vel=raw["robot_vel"][i],
        wrench=raw.get("wrench_sensed", raw["wrench"])[i],
        bar_pos=raw["bar_pos"],
        bar_mat=bar_mat,
        bar_lin_vel=raw["bar_vel"][:3],
        bar_ang_vel=raw["bar_angvel_world"],
        goal=raw["goal"],
    )


def observe(view: RobotView, space: ObsSpace, params: Params,
            seat: int | None = None) -> np.ndarray:
    """One robot's observation, (OBS_DIM,) float32. `seat` (0 or 1, the robot the view is of) is
    needed only when params.obstacle_range is a pair (one range per robot)."""
    return observe_views([view], space, params, None if seat is None else (seat,))[0]


def observe_views(views: list[RobotView], space: ObsSpace, params: Params,
                  seats: tuple[int, ...] | None = None) -> np.ndarray:
    """Observations of several robots at once, (k, OBS_DIM) float32. Row j depends only on
    views[j] (and, when params.obstacle_range is a pair, on seats[j]: which robot it is, to pick
    that robot's range); batching only saves time."""
    p = params
    k = len(views)
    grasp_z = p.grasp_height
    # one row per view: own pose, then the nine 3-vectors that are turned into the own frame
    rows = np.array([np.concatenate((
        v.pose,
        (v.vel[0], v.vel[1], 0.0),
        (v.bar_pos[0] - v.pose[0], v.bar_pos[1] - v.pose[1], v.bar_pos[2] - grasp_z),
        v.bar_mat[:, 0], v.bar_mat[:, 2], v.bar_lin_vel, v.bar_ang_vel, v.wrench,
        (v.goal[0] - v.pose[0], v.goal[1] - v.pose[1], 0.0),
    )) for v in views])
    vecs = rows[:, 3:].reshape(k, 9, 3) / _scale(p)[:, None]
    turn = np.exp(-1j * rows[:, 2:3])  # (k, 1): world -> own frame
    xy = (vecs[..., 0] + 1j * vecs[..., 1]) * turn  # (k, 9)
    local = np.stack((xy.real, xy.imag, vecs[..., 2]), axis=-1).reshape(k, 27)
    local[:, 2] = [v.vel[2] / p.max_yaw_rate for v in views]  # own yaw rate
    out = np.zeros((k, OBS_DIM), dtype=np.float32)
    out[:, 0] = turn.real[:, 0]
    out[:, 1] = -turn.imag[:, 0]
    out[:, 2:29] = local
    n = min(N_NEAREST, len(space.center))
    if n:
        own = rows[:, 0] + 1j * rows[:, 1]
        dist = space.distances(own)
        r = p.obstacle_range
        if isinstance(r, tuple):  # one range per robot (train_ppo --sight-ranges / --sight-pairs)
            if seats is None or len(seats) != k or any(s not in (0, 1) for s in seats):
                raise ValueError(f"obstacle_range {r} is a pair: give each view's robot "
                                 f"(seats 0 or 1), got {seats}")
            r = np.array([[float(r[s])] for s in seats])
        blind = None
        if r is not None and np.any(np.asarray(r) == 0):  # blind rows (range 0, see the doc)
            rk = np.broadcast_to(np.asarray(r, float).reshape(-1, 1), (k, 1))
            blind = rk[:, 0] == 0
            dist[np.ix_(blind, np.arange(space.n_walls, len(space.center)))] = np.inf
            r = np.where(rk == 0, BLIND_WALL_RANGE, rk)
        nearest = np.argsort(dist, axis=1, kind="stable")[:, :n]  # (k, n)
        rel = (space.center[nearest] - own[:, None]) * turn / POS_SCALE
        f = space.features[nearest]  # (k, n, 5)
        rel2 = (f[..., 3] + 1j * f[..., 4]) * turn**2  # shape's 2 yaw relative to own yaw
        slots = np.stack((np.ones((k, n)), f[..., 0], rel.real, rel.imag, f[..., 1], f[..., 2],
                          rel2.real, rel2.imag), axis=-1)
        if r is not None:  # spec v3 4.2: beyond range -> empty slot (all zero)
            near = np.take_along_axis(dist, nearest, 1)
            slots *= (near <= r)[..., None]
            if blind is not None:  # a hidden obstacle's slot: exact zeros (no -0.0 left from its
                # numbers), as the empty slot of a scene without obstacles
                slots[blind] = np.where(np.isinf(near[blind])[..., None], 0.0, slots[blind])
        out[:, 29:29 + n * SLOT_SIZE] = slots.reshape(k, -1)
    return out


def _scale(p: Params) -> np.ndarray:
    """Divisor of each 3-vector in observe_views (same order as there)."""
    return np.array((p.max_speed, 1.0, 1.0, 1.0, p.max_speed, p.max_yaw_rate,
                     p.detach_force, p.detach_moment, POS_SCALE))


def observe_all(raw: dict, space: ObsSpace, params: Params) -> np.ndarray:
    """(2, OBS_DIM): row i from robot_view(raw, i) only."""
    return observe_views([robot_view(raw, 0), robot_view(raw, 1)], space, params, (0, 1))
