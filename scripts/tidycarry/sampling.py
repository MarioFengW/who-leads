"""--partner-sampling uniform|failure and --sampling-floor F of train_ppo.py: which partner a pool
or scripted lane draws for its next trip.

uniform (the default): as before. A pool lane draws its partner uniformly, a scripted lane draws
its style by the --scripted weights; both from the lane's partner stream (Lane.prng, seeded
[seed, lane, 77]), once per trip, after the scene is drawn.

failure: each pool lane and each scripted lane keeps, per partner, an exponential moving average
s_p of that partner's success in the lane's own finished trips (s_p <- (1 - ALPHA) s_p + ALPHA x
success, ALPHA = 0.05, so about the last 20 trips with that partner; every s_p starts at START =
0.5; a timeout counts as a failure). The next partner is drawn with probability proportional to
prior_p x max(1 - s_p, F): prior = the --scripted weights in a scripted lane, equal in a pool lane.
So the pool partners are weighed among themselves and the scripted styles among themselves; F (the
floor, default 0.1) keeps a partner that always succeeds at prior_p x F. Each lane draws from a
generator of its own (`sampling_rng`: the run seed with SAMPLING_TAG and the lane as SeedSequence
spawn key). The lane still makes its uniform / weighted draw from its partner stream and discards
it, so the seat and mirror draws of a pool lane stay the ones the uniform run makes; in a scripted
lane the personality draws that follow depend on the style (styles draw different numbers of
values), so that stream stays aligned only up to the first trip with another style.

State: per lane, in the lane's worker; not saved with the model. A run (also a continuation with
--init-from) starts every s_p at START and the generators from the run seed, as every lane stream
of train_ppo does.

Logged (only with failure): each finished trip's record gets "sampling" (the lane, and its s_p and
draw probabilities after the trip); progress.csv gets, for every partner p of the run's pool and
scripted lanes, sampling/s/<p> and sampling/p/<p>: the mean over the lanes holding p of s_p and of
its probability, as of the last finished trip in each lane (the start values before any).
"""

from __future__ import annotations

import math

import numpy as np

SAMPLING_TAG = 0x73616d70  # "samp" in ASCII
ALPHA = 0.05  # weight of one finished trip in s_p
START = 0.5  # s_p before any trip
MODES = ("uniform", "failure")


def sampling_rng(seed: int, lane: int) -> np.random.Generator:
    """Lane `lane`'s partner-draw generator: key [seed, 0, 0, 0, SAMPLING_TAG, lane], which no lane,
    scene, env, guess (SHUFFLE_TAG) or norm-init (NORM_TAG) generator starts from."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(SAMPLING_TAG, lane)))


def check(a) -> None:
    mode = getattr(a, "partner_sampling", "uniform")
    floor = getattr(a, "sampling_floor", 0.1)
    if mode not in MODES:
        raise SystemExit(f"--partner-sampling must be one of {MODES}, got {mode!r}")
    if not (math.isfinite(floor) and 0.0 < floor <= 1.0):
        raise SystemExit(f"--sampling-floor must be in (0, 1], got {floor}")
    partner_lanes = (a.pool and a.pool_lanes) or (a.scripted and a.scripted_lanes)
    if mode == "failure" and not partner_lanes:
        raise SystemExit("--partner-sampling failure needs pool or scripted lanes")


class FailureSampler:
    """One lane's failure-weighted draw over its partners (see module doc)."""

    def __init__(self, names: list[str], prior, floor: float, seed: int, lane: int):
        self.names, self.floor, self.lane = list(names), floor, lane
        self.prior = np.asarray(prior, float) / np.sum(prior)
        self.s = np.full(len(self.names), START)
        self.rng = sampling_rng(seed, lane)

    def probs(self) -> np.ndarray:
        w = self.prior * np.maximum(1.0 - self.s, self.floor)
        return w / w.sum()

    def draw(self) -> int:
        return int(self.rng.choice(len(self.names), p=self.probs()))

    def update(self, i: int, success: bool) -> None:
        self.s[i] = (1.0 - ALPHA) * self.s[i] + ALPHA * float(success)

    def state(self) -> dict:
        return {"lane": self.lane, "names": self.names, "s": self.s.tolist(),
                "p": self.probs().tolist()}


def make_sampler(a, lane: int, partners, weights) -> FailureSampler | None:
    """The lane's sampler with --partner-sampling failure and partners, else None. `weights`: the
    scripted lane's normalized weights, None in a pool lane (equal prior)."""
    if getattr(a, "partner_sampling", "uniform") != "failure" or not partners:
        return None
    prior = weights if weights is not None else np.ones(len(partners))
    return FailureSampler([p[0] for p in partners], prior, a.sampling_floor, a.seed, lane)


class Board:
    """The trainer's view for progress.csv: the last sampler state of each partner lane, read from
    the trip records."""

    def __init__(self, a):
        from lanes import lane_kind, pool_spec, scripted_spec

        self.seen, self.last = 0, {}
        for lane in range(a.lanes):
            kind = lane_kind(a, lane)
            if kind == "pool":
                names, prior = [n for n, _ in pool_spec(a)], np.ones(len(pool_spec(a)))
            elif kind == "scripted":
                spec = scripted_spec(a)
                names, prior = [f"s:{style}" for style, _ in spec], [w for _, w in spec]
            else:
                continue
            self.last[lane] = FailureSampler(names, prior, a.sampling_floor, a.seed, lane).state()

    def record(self, logger, episodes: list[dict]) -> None:
        for ep in episodes[self.seen:]:
            st = ep.get("sampling")
            if st is not None:
                self.last[st["lane"]] = st
        self.seen = len(episodes)
        s, p = {}, {}
        for st in self.last.values():
            for name, si, pi in zip(st["names"], st["s"], st["p"], strict=True):
                s.setdefault(name, []).append(si)
                p.setdefault(name, []).append(pi)
        for name in s:
            logger.record(f"sampling/s/{name}", float(np.mean(s[name])))
            logger.record(f"sampling/p/{name}", float(np.mean(p[name])))
