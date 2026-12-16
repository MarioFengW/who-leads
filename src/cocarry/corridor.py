"""Corridor scenes (asked for by the user, Dec 16): a long walled corridor with one round post near
its centre line, trips in both directions.

The corridor runs along x over the One-Post floor's x range (8 m) and is CORRIDOR_WIDTH wide. One post
(radius in the One-Post range) stands near the middle, offset sideways by at most POST_OFFSET from the
centre line, so the two side gaps differ by at most 2 x POST_OFFSET: the side choice is a near-tie.
Start and goal Bar centres lie in opposite end zones; which end is the start is drawn 50/50 (east-bound
or west-bound trips). Every scene is BLOCKED (the start-goal line runs through the post, as One-Post's
BLOCKED), so a straight carry hits the post.

Sizes (src/cocarry/env.py): a pair carrying lengthwise (Bar along the corridor) is 2 x MOVER_RADIUS =
0.28 m wide; a broadside pair (Bar across the corridor, the start pose) is 2 x (GRASP_OFFSET +
MOVER_RADIUS) = 1.36 m wide. The side gaps (wall to post edge) are W/2 - r -+ offset, in
[0.53, 0.97] m with the defaults: always wider than a lengthwise pair (>= 0.25 m spare) and always
narrower than a broadside pair (a pair must turn its Bar at least ~50 degrees from broadside to fit:
0.28 + 1.08 x sin(angle off lengthwise) <= 0.97 -> angle <= 40 degrees). The corridor itself (2.2 m)
is wider than 1.36 m, so the pair can turn in place anywhere it is centred.

Scenes reuse onepost.Scene (start, goal, post, radius, label="BLOCKED"); CorridorScene adds the travel
direction and the side of the post's offset as properties, so eval results can be split by them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cocarry import onepost as op
from cocarry.env import GRASP_OFFSET, MOVER_RADIUS

CORRIDOR_WIDTH = 2.2  # m between the two long walls
CORRIDOR_ARENA = ((op.ONEPOST_ARENA[0][0], op.ONEPOST_ARENA[0][1]),
                  (-CORRIDOR_WIDTH / 2, CORRIDOR_WIDTH / 2))  # x -2..6 (8 m), y -1.1..1.1
CENTER_Y = 0.0
POST_RADIUS = op.POST_RADIUS  # (0.25, 0.45)
POST_X = (1.75, 2.25)  # post centre x: the corridor's middle (2.0) +- 0.25
POST_OFFSET = 0.12  # |post centre y - CENTER_Y| uniform in [0, this]
WEST_ZONE = (-0.5, 0.2)  # start/goal Bar centre x, west end zone
EAST_ZONE = (3.8, 4.5)  # east end zone (mirror of the west zone about x = 2.0)
SG_Y = 0.20  # start/goal Bar centre |y - CENTER_Y| <= this
LENGTHWISE_WIDTH = 2 * MOVER_RADIUS  # 0.28 m
BROADSIDE_WIDTH = 2 * (GRASP_OFFSET + MOVER_RADIUS)  # 1.36 m
CORRIDOR_EVAL_KEY = 20261227  # eval-only seed tree (never used before Dec 16; checked on all branches)


@dataclass(frozen=True)
class CorridorScene(op.Scene):
    @property
    def direction(self) -> str:
        """'east' if the trip runs toward +x, else 'west'."""
        return "east" if self.goal[0] > self.start[0] else "west"

    @property
    def offset_side(self) -> str:
        """Side of the corridor centre line the post centre is on: 'north' (+y) or 'south'."""
        return "north" if self.post[1] > CENTER_Y else "south"

    @property
    def gaps(self) -> tuple[float, float]:
        """(north, south) free widths between the post edge and the long walls, m."""
        (_, _), (y0, y1) = CORRIDOR_ARENA
        return (y1 - self.post[1] - self.radius, self.post[1] - self.radius - y0)


def sample_scene(rng: np.random.Generator, direction: str | None = None,
                 offset_side: str | None = None) -> CorridorScene:
    """Draw one corridor scene. Direction and offset side are drawn first (50/50 each) and then replaced
    by the given values, so forcing them does not shift the rest of the stream. Redrawn until the
    start-goal line runs through the post (|post offset from the line| <= radius: BLOCKED)."""
    east = rng.random() < 0.5
    north = rng.random() < 0.5
    if direction is not None:
        if direction not in ("east", "west"):
            raise ValueError(f"direction must be 'east' or 'west', not {direction!r}")
        east = direction == "east"
    if offset_side is not None:
        if offset_side not in ("north", "south"):
            raise ValueError(f"offset_side must be 'north' or 'south', not {offset_side!r}")
        north = offset_side == "north"
    while True:
        r = float(rng.uniform(*POST_RADIUS))
        post = np.array([rng.uniform(*POST_X), CENTER_Y + (1 if north else -1) * rng.uniform(0, POST_OFFSET)])
        w = np.array([rng.uniform(*WEST_ZONE), CENTER_Y + rng.uniform(-SG_Y, SG_Y)])
        e = np.array([rng.uniform(*EAST_ZONE), CENTER_Y + rng.uniform(-SG_Y, SG_Y)])
        s, g = (w, e) if east else (e, w)
        sc = CorridorScene(tuple(map(float, s)), tuple(map(float, g)), tuple(map(float, post)), r, "BLOCKED")
        _, lat = op.line_frame(sc, post[None])
        if abs(lat[0]) <= r:
            return sc


def eval_scenes(n: int, key: int = CORRIDOR_EVAL_KEY) -> list[CorridorScene]:
    """n eval-only scenes from seeds SeedSequence([key, k]), k = 0..n-1 (scene k is the k-th draw, so a
    scene is the same whatever n is). Balanced: k even = east-bound, odd = west-bound; (k // 2) even =
    post offset north, odd = south. n must be a multiple of 4."""
    if n < 4 or n % 4:
        raise ValueError("corridor eval scenes come in groups of 4 (direction x offset side)")
    return [sample_scene(np.random.default_rng(np.random.SeedSequence([key, k])),
                         "east" if k % 2 == 0 else "west", "north" if (k // 2) % 2 == 0 else "south")
            for k in range(n)]


def as_scene(t) -> CorridorScene:
    """Rebuild a scene from Scene fields (start, goal, post, radius, label)."""
    return CorridorScene(*t)


def passing_side_world(scene: op.Scene, bar_xy) -> str | None:
    """Which side of the post the Bar centre passed, in corridor terms ('north' = +y / 'south'), from
    onepost.passing_side (left/right of the start->goal line, judged where the path first reaches the
    post); None if the path never got that far."""
    side = op.passing_side(scene, bar_xy)
    if side is None:
        return None
    east = scene.goal[0] > scene.start[0]
    return "north" if (side == "left") == east else "south"
