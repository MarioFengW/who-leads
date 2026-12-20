"""--sight-ranges R1,R2,... of train_ppo.py: graded sight, one obstacle sensing range per seat and
trip.

Without it (default) every robot of a run senses obstacles within --obstacle-range (Params.
obstacle_range, the same for both seats, default 4 m), as before.

With it, each trip, after the partner and seat draws (Lane._pick), the lane draws one range per
seat uniformly from the list (repeats weigh more), from a generator of its own (`sight_rng`: the
run seed with SIGHT_TAG and the lane as SeedSequence spawn key), two draws per trip in every lane
kind. A learner seat keeps its draw. The other seat of a partner lane does not:
- a pool partner gets the range it was trained with: --obstacle-range of its run's cmd.txt
  (`trained_range`; a run from before spec v3 had no range), or this run's --obstacle-range when
  the model has no cmd.txt;
- a scripted partner gets this run's --obstacle-range, as today (scripted partners read the scene,
  not the observation, so its value changes nothing).
"none" (no range) is held as math.inf, which masks the same slots. The env's Params then carries
the pair (obs.py masks each robot's obstacle slots with its own range, exactly as a global range
does) and the trip's first observation is recomputed with it. The policy is not told its range.

Logged: each trip record gets "sight": {"seats": [range of seat 0, of seat 1], "learner": [the
learner seats' ranges]}; each outcomes.jsonl row gets "by_sight" ({range: [learner seat-trips,
successes]}, a self-play trip counts once per seat) and "by_sight_pair" ({"a|b" (both seats'
ranges, smaller first): [trips, successes]}).
"""

from __future__ import annotations

import math

import numpy as np

SIGHT_TAG = 0x73696768  # "sigh" in ASCII


def sight_rng(seed: int, lane: int) -> np.random.Generator:
    """Lane `lane`'s range generator: key [seed, 0, 0, 0, SIGHT_TAG, lane]."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(SIGHT_TAG, lane)))


def parse(a) -> list[float] | None:
    """The --sight-ranges list (metres), None when off. Refuses bad values."""
    spec = getattr(a, "sight_ranges", "")
    if not spec:
        return None
    try:
        out = [float(x) for x in str(spec).split(",")]
    except ValueError:
        out = []
    if not out or not all(math.isfinite(x) and x > 0 for x in out):
        raise SystemExit(f"--sight-ranges must be R1,R2,... metres (finite, > 0), got {spec!r}")
    return out


def as_range(r: float | None) -> float:
    return math.inf if r is None else float(r)


def trained_range(cfg: dict) -> float:
    """The obstacle range a run (its cmd.txt arguments) trained with (spec v3 runs:
    --obstacle-range, default 4; runs from before spec v3 had none)."""
    if "wrist_noise" not in cfg:
        return math.inf
    r = str(cfg.get("obstacle_range", "4"))
    return math.inf if r.lower() == "none" else float(r)


class SeatSight:
    """One lane's per-seat ranges (see module doc)."""

    def __init__(self, a, lane: int, ranges: list[float], base: float | None):
        from lanes import pool_spec, run_cfg

        self.ranges, self.base, self.rng = ranges, as_range(base), sight_rng(a.seed, lane)
        self.pool = {}
        for name, path in pool_spec(a):
            cfg = run_cfg(path)
            self.pool[name] = trained_range(cfg) if cfg is not None else self.base
        self.seats = (self.base, self.base)

    def draw(self, ln) -> tuple[float, float]:
        """The seats' ranges of the trip lane `ln` has just drawn (after its _pick)."""
        r = [self.ranges[int(self.rng.integers(len(self.ranges)))] for _ in range(2)]
        if ln.partners:
            r[1 - ln.seat] = self.base if ln.scripted else self.pool[ln.partner[0]]
        self.seats = (r[0], r[1])
        return self.seats

    def record(self, ln) -> dict:
        return {"seats": list(self.seats),
                "learner": [self.seats[ln.seat]] if ln.partners else list(self.seats)}


def make_sight(a, lane: int, base: float | None) -> SeatSight | None:
    ranges = parse(a)
    return SeatSight(a, lane, ranges, base) if ranges else None


def _key(r: float) -> str:
    return "none" if math.isinf(r) else f"{r:g}"


def by_sight(eps: list[dict]) -> tuple[dict, dict]:
    """(by_sight, by_sight_pair) of the trips `eps` (see module doc)."""
    one, pair = {}, {}
    for e in eps:
        st = e.get("sight")
        if st is None:
            continue
        ok = int(e["outcome"] == "success")
        for r in st["learner"]:
            c = one.setdefault(_key(r), [0, 0])
            c[0], c[1] = c[0] + 1, c[1] + ok
        k = "|".join(_key(r) for r in sorted(st["seats"]))
        c = pair.setdefault(k, [0, 0])
        c[0], c[1] = c[0] + 1, c[1] + ok
    return dict(sorted(one.items())), dict(sorted(pair.items()))
