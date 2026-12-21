"""Edited beliefs for pool partners (who-leads PROPOSAL B1): --pool-goal-shift, --pool-post-shift.

A frozen pool robot is made into many coherent partners by editing what it *sees*, never what it
is: on a copy of the partner's observation row, before the mirror and its normalizer, so the
learner's row, the reward, the true goal, the hold clock and self-play lanes are untouched. Each
pool lane has a dedicated stream (seed, lane, POOL_EDIT_STREAM) that draws the same three numbers
per trip whatever is on, so the partner, scene and every other draw stay exactly as without it.
Half the trips (draw u < 0.5) stay clean; on the other half:

--pool-goal-shift LO,HI   a displacement of radius uniform in [LO, HI] m, angle uniform, fixed in
    world axes for the trip, is added to the partner's goal: with c, s = row[0:2] (cos, sin of the
    partner's yaw), row[26:28] += (c dx + s dy, -s dx + c dy) / POS_SCALE. At 0.30 m the two
    0.25 m goal disks still overlap. The partner aims at a nearby point; the learner's goal and
    the success rule are the true ones.

--pool-post-shift LO,HI   (separate arm) on blocked trips (the first post or box the pair's straight
    swept path start -> goal overlaps, scene.swept_footprint) the partner sees that blocker moved by
    d uniform in [LO, HI] m across the start -> goal line, toward the side it would pass alone,
    and grown by d (a cylinder's radius, a box's two half sizes). Decided here (the proposal says
    "the side the partner takes alone" without a way to know it during training): that side is
    the wider gap, opposite the post's own offset from the start -> goal line (a post on the line
    draws the side from the trip's angle draw). Growing by d keeps the far edge of a post where it
    was, so the phantom contains the real post: the partner's detour on the other side is never
    closer to the real post than a detour round the real post would be, and passing the phantom
    on the near side is 2 d narrower. The slot is found by its centre (obs.py slots 29-92; within
    SLOT_TOL); a blocker outside the partner's sight leaves the row unchanged; the slot keeps its
    place in the nearest-first order. Unblocked trips are never edited.

Both may be on together (each acts on its own trips' half by the same draw, so they then always
coincide); the proposal runs them as separate arms.
"""

from __future__ import annotations

import math

import numpy as np

from who_leads.envs.tidycarry.obs import N_NEAREST, POS_SCALE, SLOT_SIZE
from who_leads.envs.tidycarry.scene import rect_hits, swept_footprint

POOL_EDIT_STREAM = 0xB1  # the dedicated stream: default_rng([seed, lane, POOL_EDIT_STREAM])
GOAL = slice(26, 28)  # obs.py: goal relative to own base (/ POS_SCALE), own frame
SLOTS = 29  # obs.py: first obstacle slot
SLOT_TOL = 1e-3  # / POS_SCALE units: 5 mm, slot centre match


def parse_range(spec: str, flag: str) -> tuple[float, float] | None:
    """'LO,HI' metres (0 <= LO <= HI, finite), or '' / None for off."""
    if spec is None or str(spec).strip() == "":
        return None
    try:
        lo, hi = (float(x) for x in str(spec).split(","))
    except ValueError:
        raise SystemExit(f"{flag} must be LO,HI in metres, got {spec!r}") from None
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 <= lo <= hi and hi > 0.0):
        raise SystemExit(f"{flag} must be LO,HI with 0 <= LO <= HI, HI > 0, finite; got {spec!r}")
    return lo, hi


def first_blocker(scene, params=None):
    """(index, obstacle) of the first obstacle along start -> goal whose shape the pair's straight
    swept path overlaps, or None."""
    center, half, yaw = swept_footprint(scene, params)
    s, g = np.asarray(scene.start_center, float), np.asarray(scene.goal, float)
    d = (g - s) / max(1e-9, float(np.hypot(*(g - s))))
    best = None
    for i, o in enumerate(scene.obstacles):
        if rect_hits(center, half, yaw, o):
            t = float((np.asarray(o.center, float) - s) @ d)
            if best is None or t < best[0]:
                best = (t, i, o)
    return None if best is None else best[1:]


def to_own(row: np.ndarray, v: np.ndarray) -> np.ndarray:
    """A world xy vector in the row's own frame (row[0:2] = cos, sin of its yaw), / POS_SCALE."""
    c, s = float(row[0]), float(row[1])
    return np.array((c * v[0] + s * v[1], -s * v[0] + c * v[1])) / POS_SCALE


def shift_goal(row: np.ndarray, shift: np.ndarray) -> None:
    """In place: the row's goal moved by the world xy vector `shift`."""
    row[GOAL] += to_own(row, shift).astype(row.dtype)


def shift_post(row: np.ndarray, goal, post_center, shift: np.ndarray, grow: float) -> bool:
    """In place: the slot holding the obstacle centred at `post_center` (world) moved by the world
    vector `shift` and grown by `grow` m. The slot is found from the row's own goal (row[26:28]
    and the world goal locate the obstacle in the row's frame). False if no slot matches (out of
    sight)."""
    want = row[GOAL] + to_own(row, np.asarray(post_center, float) - np.asarray(goal, float))
    for k in range(N_NEAREST):
        j = SLOTS + k * SLOT_SIZE
        if row[j] > 0.5 and abs(row[j + 2] - want[0]) < SLOT_TOL and \
                abs(row[j + 3] - want[1]) < SLOT_TOL:
            row[j + 2:j + 4] += to_own(row, shift).astype(row.dtype)
            row[j + 4:j + 6] += np.float32(grow / POS_SCALE)
            return True
    return False


class PoolEdit:
    """One pool lane's edits: draw() once per trip (after the scene is set), edit() per decision."""

    def __init__(self, a, lane: int, params=None):
        self.goal = parse_range(getattr(a, "pool_goal_shift", ""), "--pool-goal-shift")
        self.post = parse_range(getattr(a, "pool_post_shift", ""), "--pool-post-shift")
        self.params = params
        self.rng = np.random.default_rng([a.seed, lane, POOL_EDIT_STREAM])
        self.goal_shift = self.post_shift = None
        self.post_center, self.post_grow = None, 0.0
        self.seen = False  # post shift: the blocker was in the partner's sight at least once

    def draw(self, scene, force: bool = False) -> None:
        """This trip's edit. force (preflight only): edit every trip, not half (same draws)."""
        u, r, ang = self.rng.random(), self.rng.random(), self.rng.uniform(-math.pi, math.pi)
        self.goal_shift = self.post_shift = self.post_center = None
        self.post_grow, self.seen = 0.0, False
        self._goal_xy = np.asarray(scene.goal, float)
        if u >= 0.5 and not force:
            return
        if self.goal is not None:
            rad = self.goal[0] + r * (self.goal[1] - self.goal[0])
            self.goal_shift = rad * np.array((math.cos(ang), math.sin(ang)))
        if self.post is not None:
            b = first_blocker(scene, self.params)
            if b is not None:
                _, o = b
                s, g = np.asarray(scene.start_center, float), self._goal_xy
                d = (g - s) / max(1e-9, float(np.hypot(*(g - s))))
                n = np.array((-d[1], d[0]))
                off = float((np.asarray(o.center, float) - s) @ n)
                side = -math.copysign(1.0, off) if abs(off) > 1e-9 else (1.0 if ang >= 0 else -1.0)
                dist = self.post[0] + r * (self.post[1] - self.post[0])
                self.post_shift = side * dist * n
                self.post_center, self.post_grow = np.asarray(o.center, float), dist

    @property
    def edited(self) -> bool:
        return self.goal_shift is not None or self.post_shift is not None

    def edit(self, obs: np.ndarray, seat: int) -> np.ndarray:
        """obs (2, width), world-seat rows as the env gives them (before any mirror): a copy with
        the partner's row (`seat`) edited; obs itself when this trip is clean."""
        if not self.edited:
            return obs
        out = obs.copy()
        row = out[seat]
        if self.post_shift is not None:  # first: it finds the slot from the true goal
            self.seen |= shift_post(row, self._goal_xy, self.post_center, self.post_shift,
                                    self.post_grow)
        if self.goal_shift is not None:
            shift_goal(row, self.goal_shift)
        return out

    def record(self) -> dict:
        """The trip record's fields (only when an option is on)."""
        out = {}
        if self.goal is not None:
            out["goal_shift"] = None if self.goal_shift is None else [
                round(float(x), 4) for x in self.goal_shift]
        if self.post is not None:
            out["post_shift"] = None if self.post_shift is None else [
                round(float(x), 4) for x in self.post_shift]
            out["post_seen"] = self.seen
        return out
