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

--sight-pairs A:B@w,... (default off; refused together with --sight-ranges): knowledge pairs for
"who is more informed leads" (AUDIT-SPEC 4.H; replaces the planned --blind). Each trip, after the
partner and seat draws (Lane._pick), the lane draws one listed pair (A, B) with probability
w / sum(w) and an order bit, from a generator of its own (`pairs_rng`: the run seed with PAIRS_TAG
and the lane as SeedSequence spawn key), the same two draws per trip in every lane kind:
- a lane with two learner seats (self-play, also when one seat plays through the mirror): seat 0
  gets A and seat 1 gets B, or the other way round (the order bit);
- a lane with one learner seat (pool, scripted): the learner gets A or B (the order bit), i.e. one
  value from the multiset of all pair values, each pair's two values weighted w / 2; the partner
  keeps its own range exactly as under --sight-ranges (pool: its run's; scripted: this run's
  --obstacle-range, which changes nothing for a partner that reads the scene).
--sight-pairs-pool-partner (default off; refused without --sight-pairs): arm H2b. In pool lanes
only, the same pair and order bit also set the partner's seat: the learner gets its value as
above, the pool partner the other value of the pair, capped at its own trained range
(min(other value, trained_range), so a 4 m-trained partner plays 6 as 4, and 0 and 1.5 as
drawn). The learner can then be the informed side with a blind or short-sighted normal partner.
No extra draw: no generator gets a different number of draws. With a fixed scene mix (no
--ramp-from) and uniform pool sampling (no --partner-sampling failure), every learner pick
(scenes, seats, partners, mirror flips, pair, order bit) is the same trip by trip with the flag on
and off; only the pool partner's range changes. Under outcome- or time-dependent sampling the
random streams are still untouched, but the picks can differ: a different trip outcome moves the
failure weights, a different trip length moves the ramp. H2 and H2b use a fixed --scenes mix
(T1:0.4,T1e:0.4,empty-short:0.2) and uniform pool sampling. Self-play, mirror and scripted lanes
are unchanged.

A, B: metres, finite and >= 0; 0 = blind (obs.py: no obstacle slots at all, walls stay). w: finite
and > 0. The policy is told neither its range nor its partner's, nor who is more informed; the
team reward is unchanged.

Logged: each trip record gets "sight": {"seats", "learner"} as above, plus "informed" (the seat
with the larger range, null if equal) and "pair" (the drawn pair's type: "A:B" as listed for a
two-learner lane, "L+pool" / "L+scripted" with the learner's value L for a one-learner lane;
with --sight-pairs-pool-partner a pool lane's type is "L+poolP" with the partner's actual
(capped) range P, e.g. "4+pool0" = learner informed, partner blind, "1.5+pool4" from 1.5:6);
each outcomes.jsonl row gets by_sight and by_sight_pair as above and "by_sight_pairs" ({pair type:
[trips, successes]}).
"""

from __future__ import annotations

import math

import numpy as np

SIGHT_TAG = 0x73696768  # "sigh" in ASCII
PAIRS_TAG = 0x70616972  # "pair" in ASCII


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


def pairs_rng(seed: int, lane: int) -> np.random.Generator:
    """Lane `lane`'s --sight-pairs generator: key [seed, 0, 0, 0, PAIRS_TAG, lane]."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(PAIRS_TAG, lane)))


def parse_pairs(a) -> list[tuple[float, float, float]] | None:
    """The --sight-pairs list [(A, B, w), ...], None when off. Refuses bad lists, negative or
    non-finite ranges, non-positive weights, --sight-ranges at the same time, and
    --sight-pairs-pool-partner without --sight-pairs."""
    spec = getattr(a, "sight_pairs", "")
    if not spec:
        if getattr(a, "sight_pairs_pool_partner", False):
            raise SystemExit("--sight-pairs-pool-partner needs --sight-pairs")
        return None
    if getattr(a, "sight_ranges", ""):
        raise SystemExit("--sight-pairs and --sight-ranges cannot be combined (both set the "
                         "seats' ranges)")
    out = []
    for part in str(spec).split(","):
        ab, at, w = part.partition("@")
        x, colon, y = ab.partition(":")
        try:
            r = (float(x), float(y), float(w))
        except ValueError:
            r = None
        if (r is None or not at or not colon or not all(math.isfinite(v) for v in r)
                or min(r[:2]) < 0 or r[2] <= 0):
            raise SystemExit(f"--sight-pairs must be A:B@w,... (ranges in metres, finite and "
                             f">= 0, 0 = blind; weights finite and > 0), got {spec!r}")
        out.append(r)
    return out


def pair_probs(pairs: list[tuple[float, float, float]]) -> np.ndarray:
    """The pairs' draw probabilities: weights scaled by the largest first (scenes.normalized), so
    huge finite weights (1e308) cannot overflow the sum."""
    from scenes import normalized

    return normalized([w for _, _, w in pairs], "--sight-pairs")


def _informed(seats) -> int | None:
    return None if seats[0] == seats[1] else int(seats[1] > seats[0])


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


class SightPairs(SeatSight):
    """One lane's --sight-pairs draws (see module doc); the partner's range as in SeatSight."""

    def __init__(self, a, lane: int, pairs: list[tuple[float, float, float]],
                 base: float | None):
        super().__init__(a, lane, [], base)
        self.pairs, self.rng = pairs, pairs_rng(a.seed, lane)
        self.p = pair_probs(pairs)
        self.type = None
        self.pool_partner = bool(getattr(a, "sight_pairs_pool_partner", False))

    def draw(self, ln) -> tuple[float, float]:
        i = int(self.rng.choice(len(self.pairs), p=self.p))
        bit = int(self.rng.integers(2))
        a, b = self.pairs[i][:2]
        if ln.partners:
            r = [0.0, 0.0]
            r[ln.seat] = (a, b)[bit]
            r[1 - ln.seat] = self.base if ln.scripted else self.pool[ln.partner[0]]
            self.type = f"{_key(r[ln.seat])}+{'scripted' if ln.scripted else 'pool'}"
            if self.pool_partner and not ln.scripted:  # H2b: the partner plays the other value
                r[1 - ln.seat] = min((b, a)[bit], r[1 - ln.seat])
                self.type += _key(r[1 - ln.seat])
        else:
            r = [a, b] if bit == 0 else [b, a]
            self.type = f"{_key(a)}:{_key(b)}"
        self.seats = (float(r[0]), float(r[1]))
        return self.seats

    def record(self, ln) -> dict:
        return {**super().record(ln), "informed": _informed(self.seats), "pair": self.type}


def make_sight(a, lane: int, base: float | None) -> SeatSight | None:
    pairs = parse_pairs(a)
    if pairs:
        return SightPairs(a, lane, pairs, base)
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


def by_pair_type(eps: list[dict]) -> dict:
    """by_sight_pairs of the trips `eps` (--sight-pairs): {pair type: [trips, successes]}."""
    out = {}
    for e in eps:
        st = e.get("sight")
        if st is None or "pair" not in st:
            continue
        c = out.setdefault(st["pair"], [0, 0])
        c[0], c[1] = c[0] + 1, c[1] + int(e["outcome"] == "success")
    return dict(sorted(out.items()))
