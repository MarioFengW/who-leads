"""Post Floor scenes (new task, Dec 17 2026; name temporary; plan: docs/carry3d/runs/postfloor/PLAN.md).

A 10 x 10 m walled floor, random Bar start and goal 3-7 m apart, and one round post of radius 0.4-0.8 m in a new
place every episode. 80% of scenes are BLOCKED (the post sits on the straight start-goal line, offset at most its
radius, so a pair must go around it); 20% are CLEAR (the straight line misses the post by at least radius + 1.1 m).
Same Scene record, frame layout, physics and decision rate as the One-Post Floor (cocarry.onepost); only the scene
numbers, the floor and the time limit differ.

The floor is centred on y = 0 (the mirror line of cocarry.doorway's y-mirror), like One-Post, so a mirrored scene
is again a Post Floor scene. The two legacy doorway boxes are parked outside the walls (PARKED_DOORWAY_WIDTH).
"""

from __future__ import annotations

import numpy as np

from cocarry.onepost import REACH, Scene, segment_distance

POSTFLOOR_ARENA = ((-3.0, 7.0), (-5.0, 5.0))  # inner wall faces: 10 x 10 m, centred on (2, 0) like One-Post
SG_WALL_MARGIN = 1.0  # start and goal Bar centres at least this far from every wall
TRIP = (3.0, 7.0)  # start-goal distance, m
POST_RADIUS = (0.4, 0.8)
POST_END_MIN = 1.5  # post centre at least max(this, radius + REACH + POST_SG_MARGIN) from start and goal
POST_SG_MARGIN = 0.07  # as One-Post: post edge >= REACH + this from the start and goal centres
POST_WALL_GAP = 1.40  # open floor between post edge and every wall (a turned pair needs 1.36)
BLOCKED_OFFSET = 1.0  # BLOCKED: |post centre offset from the line| <= this x radius
CLEAR_EXTRA = 1.10  # CLEAR: post centre >= radius + this from the start-goal segment
BLOCKED_FRAC = 0.8
HOLD_STEPS = 100  # 2.0 s at the goal (physics Steps of 20 ms), as One-Post
MAX_DECISIONS = 1000  # 40 s (decision = 2 physics Steps)
# doorway boxes (cocarry.doorway: centre y = 0.95 + width / 2, half-extent 0.95) moved to |y| >= 5.5: outside
# the y = +-5 walls (outer faces at +-5.1)
PARKED_DOORWAY_WIDTH = 11.0
POSTFLOOR_EVAL_KEY = 20261717


def post_end_distance(r: float) -> float:
    """Smallest distance from the post centre to the start and to the goal for a post of radius r."""
    return max(POST_END_MIN, r + REACH + POST_SG_MARGIN)


def _uniform_in(rng, margin):
    (x0, x1), (y0, y1) = POSTFLOOR_ARENA
    return np.array([rng.uniform(x0 + margin, x1 - margin), rng.uniform(y0 + margin, y1 - margin)])


def post_ok(post, r, s, g) -> bool:
    """Post inside the walls with POST_WALL_GAP of open floor, and far enough from start and goal."""
    (x0, x1), (y0, y1) = POSTFLOOR_ARENA
    m = r + POST_WALL_GAP
    if not (x0 + m <= post[0] <= x1 - m and y0 + m <= post[1] <= y1 - m):
        return False
    near = post_end_distance(r)
    return np.linalg.norm(post - s) >= near and np.linalg.norm(post - g) >= near


def sample_scene(rng: np.random.Generator, blocked_frac: float = BLOCKED_FRAC,
                 radius_range: tuple[float, float] = POST_RADIUS) -> Scene:
    """Draw one scene. The label is drawn first, so the BLOCKED share is exactly blocked_frac."""
    label = "BLOCKED" if rng.random() < blocked_frac else "CLEAR"
    while True:
        s = _uniform_in(rng, SG_WALL_MARGIN)
        g = _uniform_in(rng, SG_WALL_MARGIN)
        d = float(np.linalg.norm(g - s))
        if not TRIP[0] <= d <= TRIP[1]:
            continue
        r = float(rng.uniform(*radius_range))
        end = post_end_distance(r)
        if 2 * end > d and label == "BLOCKED":
            continue
        u = (g - s) / d
        n = np.array([-u[1], u[0]])
        for _ in range(50):
            if label == "BLOCKED":
                post = s + rng.uniform(end, d - end) * u + rng.uniform(-1, 1) * BLOCKED_OFFSET * r * n
            else:
                post = _uniform_in(rng, r + POST_WALL_GAP)
                if segment_distance(post, s, g) < r + CLEAR_EXTRA:
                    continue
            if post_ok(post, r, s, g):
                return Scene(tuple(map(float, s)), tuple(map(float, g)), tuple(map(float, post)), r, label)


def eval_scenes(n: int, key: int = POSTFLOOR_EVAL_KEY, blocked_share: float = BLOCKED_FRAC) -> list[Scene]:
    """n eval-only scenes, round(n x blocked_share) BLOCKED first, then CLEAR, from seeds SeedSequence([key, k]).
    Training draws from other seed trees (lane seeds), so these scenes are never trained on."""
    n_blocked = int(round(n * blocked_share))
    want = {"BLOCKED": n_blocked, "CLEAR": n - n_blocked}
    out = {"BLOCKED": [], "CLEAR": []}
    k = 0
    while any(len(out[lab]) < want[lab] for lab in out):
        rng = np.random.default_rng(np.random.SeedSequence([key, k]))
        label = "BLOCKED" if k % 2 == 0 else "CLEAR"
        if len(out[label]) < want[label]:
            out[label].append(sample_scene(rng, blocked_frac=1.0 if label == "BLOCKED" else 0.0))
        k += 1
    return out["BLOCKED"] + out["CLEAR"]
