"""Sight twins (team proposal C1, T1): pairs of T1e scenes that differ only in which side of the
start-goal line the post stands, and --sight-twins of train_ppo.py.

A twin pair is built from one training T1e scene (scene.scene_from_seed("T1", seed, params,
"eval"), its post in the way): the post's foot on the start-goal line stays; twin A has the post
shift / 2 to the left of the line (seen from start to goal), twin B shift / 2 to the right, shift
drawn in TWIN_SHIFT (0.35-0.55 m apart) from a generator of the pair's own ([TWIN_TAG, seed]).
Start, start yaw, goal, walls, post radius, time limit and scene seed (so the wrist noise, drawn
from the scene seed) are the same in both. A pair is kept only if, in both twins: the post is in
the way, the goal fits, the start pose is clear, a verified route exists (scene.route), and a
verified route exists past each side of the post (the other side closed by a thin wall from the
post to beyond the arena), and the shortest verified routes of A and B pass the post on opposite
sides (A right, B left: the shorter detour reverses). Pairs from seeds with seed % HELDOUT_EVERY
== 0 are held out (prototype and held-out measurements); training never draws them. Building a
pair takes about 0.4 s (its route checks).

--sight-twins P (default 0 = off), self-play lanes only (never pool or scripted lanes): each trip
of a self-play lane (self and self-mirror trips) is, with probability P, a twin trip. The draws
come from a generator of the lane's own (`twin_rng`: the run seed with TWIN_TAG and the lane as
SeedSequence spawn key): the coin, then seeds from 1..TWIN_BANK (4096; held-out seeds skipped)
until a kept pair (about 60% are kept; each worker caches what it built), then the member (A or B)
and the seeing seat. The scene the lane drew for the trip is drawn as usual and replaced, so the
other trips are those of a run without the flag. The seeing seat senses obstacles at the run's
--obstacle-range, the other is blind (range 0). --sight-twins-mode plain (the control): the same
draws and sight, on the pair's original T1e scene (its post where the generator put it, unpaired).
Trips are counted under the kind "T1tw" ("T1tp" in plain mode), "~m" added for self-mirror. Trip
records get "twin": {"seed", "member", "seeing", "short_side"} (short_side: the side of the post
the shortest verified route passes, "left"/"right" as analyze_run.post_side; plain mode: that of
the original scene's route). Not with --sight-ranges or --sight-pairs.
"""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np

from who_leads.envs.tidycarry.params import Params
from who_leads.envs.tidycarry.scene import (
    TEST_SEED_BASE,
    Scene,
    Shape,
    goal_fits,
    in_the_way,
    pair_hits,
    route,
    scene_from_seed,
)

TWIN_SHIFT = (0.35, 0.55)  # m between the two posts, across the start-goal line
TWIN_TAG = 0x7477696E  # "twin"
HELDOUT_EVERY = 16  # seed % this == 0: held-out pairs
TWIN_BANK = 4096  # training twins come from seeds 1..TWIN_BANK (not held out; cached per worker)
KINDS = {"twins": "T1tw", "plain": "T1tp"}
CLOSE_HALF_WIDTH = 0.05  # m, the thin wall that closes one side of the post


def _frame(scene: Scene):
    """(start, unit direction start->goal, unit left normal) of a scene."""
    s, g = np.asarray(scene.start_center, float), np.asarray(scene.goal, float)
    d = (g - s) / np.linalg.norm(g - s)
    return s, d, np.array((-d[1], d[0]))


def route_side(scene: Scene, poses) -> str | None:
    """Side ("left"/"right") of the start-goal line, relative to the first post, on which the
    route's bar centre passes the post (as analyze_run.post_side on a path), or None."""
    s, d, n = _frame(scene)
    c = np.asarray(scene.obstacles[0].center, float)
    path = np.asarray([p[:2] for p in poses], float)
    along, lat = (path - s) @ d, (path - c) @ n
    if along.max() < (c - s) @ d or along.min() > (c - s) @ d:
        return None
    k = int(np.argmin(np.abs(along - (c - s) @ d)))
    return "left" if lat[k] > 0 else "right"


def _closed(scene: Scene, side: str) -> Scene:
    """The scene with the given side of the post closed by a thin wall across the arena."""
    s, d, n = _frame(scene)
    post = scene.obstacles[0]
    c = np.asarray(post.center, float)
    length = float(np.hypot(*scene.arena))
    sign = 1.0 if side == "left" else -1.0
    mid = c + sign * n * (length / 2)
    wall = Shape("box", tuple(map(float, mid)), half=(length / 2, CLOSE_HALF_WIDTH),
                 yaw=float(math.atan2(n[1], n[0])))
    return dataclasses.replace(scene, obstacles=scene.obstacles + (wall,), meta=None)


def _moved(scene: Scene, offset: float) -> Scene:
    s, d, n = _frame(scene)
    post = scene.obstacles[0]
    c = np.asarray(post.center, float)
    foot = s + ((c - s) @ d) * d
    new = dataclasses.replace(post, center=tuple(map(float, foot + offset * n)))
    return dataclasses.replace(scene, obstacles=(new,), meta=None)


def _ok(scene: Scene, p: Params) -> tuple[str | None, float | None]:
    """(side of the shortest verified route, its length) if the scene passes every check, else
    (None, None)."""
    if not in_the_way(scene, p) or not goal_fits(scene, p):
        return None, None
    if pair_hits(scene, scene.start_center, scene.start_yaw, scene.walls + scene.obstacles,
                 params=p):
        return None, None
    best = route(scene, p)
    if best is None or any(route(_closed(scene, side), p) is None for side in ("left", "right")):
        return None, None
    return route_side(scene, best[1]), best[0]


@functools.lru_cache(maxsize=2 * TWIN_BANK)
def twin_pair(seed: int, params: Params | None = None):
    """(base, twin A, twin B) for a training seed, or None if the pair is not kept (module doc).
    The twins' meta: {"layout": "eval", "twin_of": seed, "member", "shift", "short_side",
    "geodesic_len_m"}; the base's meta gains "short_side"."""
    p = params or Params()
    if not 0 <= seed < TEST_SEED_BASE:
        return None
    base = scene_from_seed("T1", int(seed), p, "eval")
    if len(base.obstacles) != 1 or not (base.meta or {}).get("line_blocked"):
        return None
    shift = float(np.random.default_rng([TWIN_TAG, int(seed)]).uniform(*TWIN_SHIFT))
    out = []
    for member, sign in (("A", 1.0), ("B", -1.0)):
        tw = _moved(base, sign * shift / 2)
        side, length = _ok(tw, p)
        if side is None:
            return None
        out.append(dataclasses.replace(tw, meta={
            "layout": "eval", "twin_of": int(seed), "member": member, "shift": round(shift, 4),
            "short_side": side, "geodesic_len_m": length}))
    if out[0].meta["short_side"] == out[1].meta["short_side"]:
        return None  # the shorter detour does not reverse
    b = route(base, p)
    base = dataclasses.replace(base, meta={**(base.meta or {}), "short_side": None if b is None
                                           else route_side(base, b[1])})
    return base, out[0], out[1]


def heldout(seed: int) -> bool:
    return seed % HELDOUT_EVERY == 0


def heldout_pairs(n: int, params: Params | None = None, start: int = 0):
    """The first n kept held-out pairs (seeds HELDOUT_EVERY * k, k = start, start + 1, ...)."""
    out, k = [], start
    while len(out) < n:
        k += 1
        pair = twin_pair(HELDOUT_EVERY * k, params)
        if pair is not None:
            out.append(pair)
    return out


# --- --sight-twins in the lanes ------------------------------------------------------------------


def twin_rng(seed: int, lane: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(TWIN_TAG, lane)))


def check(a) -> None:
    """Refuse bad --sight-twins settings before any worker starts."""
    p = getattr(a, "sight_twins", 0.0)
    if not (math.isfinite(p) and 0.0 <= p <= 1.0):
        raise SystemExit(f"--sight-twins must be a share in [0, 1], got {p}")
    mode = getattr(a, "sight_twins_mode", "twins")
    if mode not in KINDS:
        raise SystemExit(f"--sight-twins-mode must be one of {tuple(KINDS)}, got {mode!r}")
    if p and (getattr(a, "sight_ranges", "") or getattr(a, "sight_pairs", "")):
        raise SystemExit("--sight-twins is not combined with --sight-ranges or --sight-pairs")


class Twins:
    """A self-play lane's twin trips (module doc)."""

    def __init__(self, a, lane: int, params: Params):
        self.share, self.mode = float(a.sight_twins), getattr(a, "sight_twins_mode", "twins")
        self.rng = twin_rng(a.seed, lane)
        self.params = params
        r = params.obstacle_range
        self.base_range = math.inf if r is None else r
        self.trip = None  # this trip's {"seed", "member", "seeing", "short_side"} or None

    def draw(self):
        """At a trip's start: None (an ordinary trip) or (kind, scene, (range seat 0, seat 1))."""
        self.trip = None
        if not self.rng.random() < self.share:
            return None
        while True:
            seed = int(self.rng.integers(1, TWIN_BANK + 1))
            if heldout(seed):
                continue
            pair = twin_pair(seed, self.params)
            if pair is not None:
                break
        member = int(self.rng.integers(2))
        seeing = int(self.rng.integers(2))
        scene = pair[1 + member] if self.mode == "twins" else pair[0]
        ranges = [0.0, 0.0]
        ranges[seeing] = self.base_range
        self.trip = {"seed": seed, "member": "AB"[member], "seeing": seeing,
                     "short_side": scene.meta["short_side"]}
        return KINDS[self.mode], scene, tuple(ranges)


def make_twins(a, lane: int, params: Params) -> Twins | None:
    """The lane's Twins with --sight-twins on a self-play lane, else None."""
    from lanes import lane_kind

    if not getattr(a, "sight_twins", 0.0) or lane_kind(a, lane) != "self":
        return None
    return Twins(a, lane, params)
