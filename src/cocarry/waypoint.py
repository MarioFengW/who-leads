"""Private waypoint (Post Floor stage 3; plan: docs/carry3d/runs/postfloor/PLAN.md, DIRECTION.md decision 6).

A waypoint ("spot") is a point on the floor beside the post that ONE robot privately wants the Bar centre to
pass through on the way to the goal. Pure functions and one small tracker; no env, no PPO. Works on any walled
floor: the wall faces are an argument (onepost.ONEPOST_ARENA, postfloor.POSTFLOOR_ARENA).

Cases per trip (`draw`, shares default 0.25 each for the first four, 0 for "same"): "end0" (only Bar end 0 holds a
spot), "end1", "both" (each end holds one, on OPPOSITE sides of the post: a real disagreement), "none", "same" (both
ends hold the SAME spot, the matched one a single holder would get on that trip: no disagreement; the crux test of
docs/carry3d/runs/postfloor/RUNS.md section 3). "same" was added after the first runs: with its share 0 every draw is
bit-identical to the 4-case code (tests/carry3d/test_waypoint.py pins this).

Spot geometry (`place_spot`), in the start->goal frame of the scene (u = unit start->goal, n = left of u):
    spot = post + along * u + side * lateral * n,  lateral = r + U(0.5, 0.9), along = U(-0.3, 0.3), side = +-1.
Reachability: the spot must lie at least WALL_MARGIN = 0.68 m (onepost.REACH: a turned pair's Mover edge from the
Bar centre) inside every wall face, so a pair can hold the Bar centre exactly on the spot at ANY heading (a
lengthwise pair would get within 0.14 m of a wall; the 0.68 m bound does not depend on which way the pair faces
relative to the wall). If the drawn spot is too near a wall, the lateral offset is SHRUNK (same side, same along
offset) to the largest value >= r + 0.5 that fits. The side is never flipped, so the side stays exactly 50/50
whatever the geometry (no wall-side information leaks into the side), and "both" always gets opposite sides. On
scenes whose post keeps >= 1.27 m of open floor to every wall (both samplers keep 1.40 m) the shrink always
succeeds: at lateral r + 0.5 and |along| <= 0.3 the spot is sqrt((r + 0.5)^2 + 0.09) <= r + 0.59 m from the post
centre for any r >= 0.05, so >= 0.81 m from every wall. Only for other scenes is the last resort used: the spot
clipped into the margin box (status "clipped"); such a spot can sit by or even inside the post (there is no
passable gap on that side), so a caller should treat "clipped" as unusable (drop the spot or redraw the scene).
Measured Dec 17 (20,000 default-mix scenes per sampler, both sides of each: 40,000 spots): shrink needed on 0.68%
of spots for onepost.sample_scene and 0.59% for postfloor.sample_scene (BLOCKED-only: 0.63% / 0.61%), never
clipped; through `draw` with default shares 0.60% / 0.50% of spots, and a shrunk spot still sits >= r + 0.69 m
sideways (median r + 0.78 m) instead of up to r + 0.9. A spot lands within HIT_RADIUS of the start in 0.03%
(One-Post) / 0.01% (Post Floor) of spots (CLEAR scenes only): a free bonus that rare is left alone.

Determinism: `draw` makes exactly ONE call, rng.random(DRAW_SIZE), whatever the case, so a stream shared with
anything else shifts by the same amount every trip.

Guidance (sb3_pair --waypoint-guide K; BonusTracker docstring has the exact rule). What it pays, and the two
alternatives NOT built (left for the user to choose; review finding, Dec 17):
- Built: F = gamma Phi(s') - Phi(s), Phi = -K d (d = Bar centre to the holder's spot, m), paid until the hit, NO
  terminal refund (the last decision pays its plain F; a failure decision min(F, 0)). Because Phi < 0, a Bar that
  stands still d m from the spot earns (1 - gamma) K d > 0 every decision: with K = 1, gamma = 0.998, d = 3 m and
  1000 decisions to the timeout that is 2.5948 discounted to the trip start (3 (1 - 0.998^1000)) and 6.0 as a plain
  sum (tests/carry3d/test_waypoint.py::test_guidance_numbers_quoted_in_the_docs). The discounted total of a trip is
  gamma^T Phi(s_T) - Phi(s_0) = K (d_0 - gamma^T d_T): mostly the constant K d_0, minus a share that shrinks the
  later (or nearer the spot) the trip ends. Logged as waypoint/<case>_guide (plain) and _guide_disc (discounted).
- Alternative 1, exact shaping (Ng et al. 1999, Phi(terminal) = 0): the last decision pays -Phi(s_{T-1}) = +K d,
  so the discounted total is exactly -Phi(s_0) whatever happens (policy-invariant), but a crash far from the spot
  is then paid K d at the crash (refused in the spec: "a crash far from the spot must not pay").
- Alternative 2, undiscounted differences F = Phi(s') - Phi(s) = K (d - d'): a stationary Bar earns exactly 0 per
  decision and the PLAIN sum telescopes to K (d_0 - d_T). Caveat: PPO still discounts rewards, so the discounted sum
  of this F is not K (d_0 - d_T) (e.g. a steady approach from 3 m to 0.4 m over 300 decisions: plain 2.60,
  discounted at 0.998 only 1.96) and it is not exactly policy-invariant under the discounted objective.

Hidden spots (sb3_pair --waypoint-hidden): spots are drawn, tracked and paid as usual but slot 6 is never written
(both ends read zeros, as in "none"); the draws do not depend on it.

Input slot: obstacle slot 6 of each 120-number frame, WAYPOINT_SLOT = 102:111:
    [1 (has spot), done (0; with --waypoint-done-flag 1 once this end hit its spot), ahead, sideways, 0, 0, 0, 0, 0]
ahead / sideways = the spot in the holder's goal-line frame (origin the Bar centre, x axis toward the goal,
sideways + = left of travel), / env.POSITION_SCALE; all zeros for a robot without a spot. Same convention as
onepost.post_goal_frame_slot. The y-mirror (cocarry.doorway._MIRROR_INDEX / _MIRROR_SIGN) keeps slot 6 in place
and flips index 105 (sideways) and 110 (always 0 here), so the slot of the mirrored world is the mirrored slot.
Row i of the (2, 120) newest frames is Bar end i (the sidetold.write_side convention).

Normalisation: `pin_normalizer` pins mean 0 / var 1 at every slot-6 entry of every frame (sidetold.PinnedSlotRMS),
so "no spot" reads exactly 0 and a spot reads its raw value. With sb3_symmetric / sb3_mirror_aug, call
`mirror_normalizer` FIRST and pin AFTER: MirrorRunningMeanStd(base) copies base's arrays, so wrapping an already
pinned normaliser in a mirror one drops the pin (the pinned values are mirror-consistent, so pin-over-mirror is
exact).

Bonus (`BonusTracker`): an end HITS its spot on the first decision the Bar centre is within HIT_RADIUS = 0.4 m of
it, if that decision has no failure outcome (FAILURES, the same tuple as doorway_train._FAILURES and
sb3_pair.FAILURES; timeout and success are clean). PAY_ON = "success" (user decision, Dec 17 ~03:45, after the audit
showed that paying at the hit makes "hit, then fail" pay more than an equally useless trip without the hit): each
end that hit its spot is paid B[end] once, on the trip's success decision; a trip that fails or times out pays no
bonus. pay_on="hit" (the first design: paid at the hit, kept whatever happens later) stays available for tests.
The tracker also records per end: hit, the decision of the hit, and the closest clean distance (eval/logging).

Integration note: how per-end bonuses reach PPO (smallest change; sb3_pair / sb3_pool not edited here)
------------------------------------------------------------------------------------------------------------
Facts: PairEnv.step returns ONE team reward; RobotVecEnv.step_wait repeats it for both ends; shm_vec_env's fast
path only carries a step whose info is empty (otherwise the pickled path carries info exactly); PoolLaneEnv has
one learner end per lane.
1. PairEnv: draw the spots in patched_reset right after the scene (own stream, e.g. SeedSequence([seed, 23,
   n_draws]); 7/11/13/17/19 are taken), so scene and yaw draws do not change; tracker.reset(spots).
   In recording_step (it runs BEFORE the lane resets into the next scene): b = tracker.step(info.bar_pose[:2],
   outcome); add b to a per-PairEnv accumulator; when outcome is not None, snapshot tracker.hit (and closest)
   there, because the lane's reset will clear the tracker before PairEnv.step sees the outcome.
2. PairEnv.step: keep `reward` the TEAM reward (do not add the bonus). Sum the accumulator over the action hold;
   only when it is non-zero put info["end_bonus"] = (2,) float array (a running step then returns
   {"end_bonus": b} instead of {}: at most 2 pickled replies per episode, the fast path is kept otherwise).
   On an episode end put info["waypoint_hit"] = snapshot (and the case) for logging.
3. RobotVecEnv.step_wait: rewards = np.repeat(rewards, 2); for lane k with "end_bonus" in infos[k]:
   rewards[2k + end] += infos[k]["end_bonus"][end].
4. PoolLaneEnv.step: reward += info["end_bonus"][self.learner] if present, BEFORE the running-step branch,
   which returns {} and would drop it; also on interior carry ends (block > 1).
Traps:
- VecNormalize wraps RobotVecEnv, so the bonus is added before reward normalisation (right): never add it after
  VecNormalize (wrong scale). The bonus changes the return variance, so the reward scale shifts a little.
- Team-reward logs and eval scripts (onepost_eval, sb3_stranger_eval, sidetold_eval) read PairEnv's reward /
  outcome: they keep seeing the team reward; per-end returns, hit rate and B must be logged separately.
- Frozen partners: sb3_pool.partner_frame copies the partner's row and zeros only the slots IT was not trained
  with (goal-frame, lookahead, side). It must also zero WAYPOINT_SLOT for partners trained without --waypoint:
  their normaliser has ~0 variance there, so a spot would normalise to huge numbers. Firm practice partners
  trained with --waypoint keep their own row's slot (their spot) and need the pinned normaliser on load.
- Saved VecNormalize files pickle as plain RunningMeanStd: re-apply mirror_normalizer then pin_normalizer on load.
- Write the slot in _add_features (lane scene build), as the side slot is, so the frame history carries it;
  bar_xy there is the lane's current Bar centre (env telemetry bar_pose), goal_xy the scene goal.
- The slot uses the TRUE goal direction: only use it with modes where the holder knows the goal (info "both").
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from cocarry.env import FRAME_SIZE, POSITION_SCALE
from cocarry.onepost import REACH, Scene
from cocarry.sidetold import PinnedSlotRMS

WAYPOINT_SLOT = slice(102, 111)  # obstacle slot 6
FLAG_INDEX, DONE_INDEX, AHEAD_INDEX, SIDEWAYS_INDEX = 102, 103, 104, 105
HIT_RADIUS = 0.4  # m, Bar centre to spot
LATERAL_EXTRA = (0.5, 0.9)  # sideways distance from the post centre = radius + U(this)
ALONG_JITTER = 0.3  # +- m along the start->goal line
WALL_MARGIN = REACH  # 0.68 m: spot inside every wall face by this (a pair can stand on it at any heading)
CASES = ("end0", "end1", "both", "none", "same")
BASE_CASES = CASES[:4]  # the original four (a 4-number share list means these, with "same" 0)
DEFAULT_SHARES = (0.25, 0.25, 0.25, 0.25, 0.0)
FAILURES = ("detach", "collision", "drop")  # = doorway_train._FAILURES (sb3_pair.FAILURES, same set)
DRAW_SIZE = 6  # uniforms per draw: case, side, lateral x2, along x2
PAY_ON = "success"  # the bonus of an end that hit its spot is paid at the trip's success (module docstring)
_HOLDERS = {"end0": (True, False), "end1": (False, True), "both": (True, True), "none": (False, False),
            "same": (True, True)}


@dataclass(frozen=True)
class Waypoints:
    """One trip's draw. spots[i] is end i's spot (world xy) or None; sides[i] = +1 left / -1 right of travel
    (start->goal) / 0; status[i] = "ok", "shrunk" (lateral offset reduced to fit the walls), "clipped" (last
    resort, see module docstring) or "" for no spot."""

    case: str
    spots: tuple[tuple[float, float] | None, tuple[float, float] | None]
    sides: tuple[int, int]
    status: tuple[str, str]
    # the matched spot: where a single holder's spot is on this trip (side0, first lateral/along draws), drawn in
    # every case; nobody sees it. With "none" it is the hidden control spot (chance hit rate); with "both" it is
    # end 0's spot; with "same" it is both ends' spot. The same rng state gives the same probe and the same single-holder spot in every case.
    probe: tuple[float, float] | None = None
    probe_side: int = 0  # the matched spot's side (side0: +1 left / -1 right of travel), in every case

    @property
    def holders(self) -> tuple[bool, bool]:
        return _HOLDERS[self.case]


def _line_axes(scene: Scene):
    s, g = np.asarray(scene.start, float), np.asarray(scene.goal, float)
    d = float(np.linalg.norm(g - s))
    if d < 1e-9:
        raise ValueError("waypoint: start and goal coincide (no start->goal line)")
    u = (g - s) / d
    return u, np.array([-u[1], u[0]])


def _lateral_interval(c, d, bounds, margin) -> tuple[float, float]:
    """Values L with c + L d inside the margin box (an interval, possibly empty: lo > hi)."""
    lo, hi = -np.inf, np.inf
    for k, (a, b) in enumerate(bounds):
        a, b = a + margin, b - margin
        if abs(d[k]) < 1e-12:
            if not a <= c[k] <= b:
                return np.inf, -np.inf
            continue
        t0, t1 = (a - c[k]) / d[k], (b - c[k]) / d[k]
        lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
    return lo, hi


def place_spot(scene: Scene, side: int, lateral: float, along: float, bounds,
               margin: float = WALL_MARGIN) -> tuple[np.ndarray, str]:
    """Spot = post + along u + side lateral n (u = start->goal unit, n = its left normal), lateral measured from
    the post centre. If it is closer than `margin` to a wall face of `bounds` ((x0, x1), (y0, y1)), lateral is
    shrunk to the largest value in [radius + LATERAL_EXTRA[0], lateral] that fits ("shrunk"); if none fits, the
    spot is clipped into the margin box ("clipped": unusable, see module docstring; never on sampler scenes).
    Returns (spot xy, status)."""
    if side not in (1, -1):
        raise ValueError("side must be +1 (left) or -1 (right)")
    u, n = _line_axes(scene)
    c = np.asarray(scene.post, float) + along * u
    d = side * n
    spot = c + lateral * d
    lo, hi = _lateral_interval(c, d, bounds, margin)
    if lo <= lateral <= hi:
        return spot, "ok"
    lmin = scene.radius + LATERAL_EXTRA[0]
    best = min(lateral, hi)
    if best >= max(lmin, lo):
        return c + best * d, "shrunk"
    (x0, x1), (y0, y1) = bounds
    return np.array([np.clip(spot[0], x0 + margin, x1 - margin), np.clip(spot[1], y0 + margin, y1 - margin)]), \
        "clipped"


SHARES_TOL = 1e-6  # |sum - 1| allowed (CLI and env use this one check)


def validate_shares(shares) -> tuple[float, float, float, float, float]:
    """The case shares as a 5-tuple in CASES order. Accepts 4 numbers (BASE_CASES order, "same" = 0: the meaning
    they had before "same" existed), 5 numbers (CASES order) or a {case: share} mapping (missing cases 0); refuses
    unknown cases, non-finite or negative values and sums off 1 by more than SHARES_TOL. The single check used by
    the CLI and the env."""
    given = shares
    if isinstance(shares, Mapping):
        if set(shares) - set(CASES):
            raise ValueError(f"unknown waypoint cases {set(shares) - set(CASES)}")
        shares = [float(shares.get(c, 0.0)) for c in CASES]
    p = np.asarray(shares, float)
    if p.shape == (4,):
        p = np.append(p, 0.0)
    if p.shape != (5,) or not np.all(np.isfinite(p)) or np.any(p < 0) or abs(p.sum() - 1.0) > SHARES_TOL:
        raise ValueError(f"waypoint shares must be 4 ({BASE_CASES}) or 5 ({CASES}) finite non-negative numbers, or "
                         f"case=share pairs, summing to 1; got {given}")
    return tuple(float(x) for x in p)


def parse_shares(tokens) -> tuple[float, float, float, float, float]:
    """CLI form of the shares: 4 numbers (BASE_CASES order), 5 numbers (CASES order) or case=share pairs (e.g.
    "same=0.75 none=0.25"; missing cases 0). Returns validate_shares' 5-tuple; ValueError on anything else."""
    tokens = [str(t) for t in tokens]
    named = ["=" in t for t in tokens]
    if any(named) and not all(named):
        raise ValueError(f"waypoint shares: give all numbers or all case=share pairs, not a mix ({tokens})")
    if all(named) and tokens:
        pairs = [t.split("=", 1) for t in tokens]
        keys = [k.strip() for k, _ in pairs]
        if len(set(keys)) != len(keys):
            raise ValueError(f"waypoint shares: a case is given twice ({tokens})")
        return validate_shares({k: float(v) for k, (_, v) in zip(keys, pairs)})
    return validate_shares([float(t) for t in tokens])


def _thresholds(shares) -> np.ndarray:
    p = np.asarray(validate_shares(shares), float)
    t = np.cumsum(p)
    # u in [0, 1) always lands somewhere, whatever the round-off: the last case with a share > 0 takes everything
    # above (t[last:] = inf), so the round-off residue of accepted shares (sum within SHARES_TOL of 1) can never pick
    # a zero-share case (a zero-share case k has t[k] = t[k-1], so an earlier case always wins first). Shares whose
    # cumulative sum reaches exactly 1 at the last positive case (the defaults, every forced case_shares, the live
    # runs' shares) pick exactly what the 4-case rule (t of "none" = inf) picked: bit-identical draws.
    t[int(np.flatnonzero(p > 0)[-1]):] = np.inf
    return t


def draw(rng: np.random.Generator, scene: Scene, bounds, shares=DEFAULT_SHARES,
         margin: float = WALL_MARGIN) -> Waypoints:
    """One trip's waypoints. Exactly one rng call (rng.random(DRAW_SIZE)) whatever the case. shares: as
    validate_shares (4 or 5 numbers or a {case: share} mapping). A single holder's side is 50/50; in "both", end 1
    takes the side opposite end 0's; in "same" both ends hold the matched spot (side0)."""
    t = _thresholds(shares)
    v = rng.random(DRAW_SIZE)
    case = CASES[int(np.argmax(v[0] < t))]
    side0 = 1 if v[1] < 0.5 else -1
    holders = _HOLDERS[case]
    sides = [0, 0]
    if case == "both":
        sides = [side0, -side0]
    elif case == "same":
        sides = [side0, side0]
    elif case != "none":
        sides[holders.index(True)] = side0
    def place(side, j):  # j = 0: the matched (first) geometry draws, j = 1: the second spot in "both"
        lateral = scene.radius + LATERAL_EXTRA[0] + (LATERAL_EXTRA[1] - LATERAL_EXTRA[0]) * v[2 + j]
        along = ALONG_JITTER * (2 * v[4 + j] - 1)
        xy, st = place_spot(scene, side, lateral, along, bounds, margin)
        return (float(xy[0]), float(xy[1])), st

    probe, probe_status = place(side0, 0)
    spots, status = [None, None], ["", ""]
    if case == "both":
        spots[0], status[0] = probe, probe_status
        spots[1], status[1] = place(-side0, 1)
    elif case == "same":  # both ends hold the matched spot (no second geometry draw is used)
        spots = [probe, probe]
        status = [probe_status, probe_status]
    elif case != "none":  # a single holder gets the matched spot, whichever end holds it
        h = holders.index(True)
        spots[h], status[h] = probe, probe_status
    return Waypoints(case, tuple(spots), tuple(sides), tuple(status), probe, side0)


def case_shares(case: str) -> tuple[float, float, float, float, float]:
    """Shares that force one case (eval: the same scene and rng state under each case in turn)."""
    if case not in CASES:
        raise ValueError(f"unknown waypoint case {case!r} (expected one of {CASES})")
    return tuple(1.0 if c == case else 0.0 for c in CASES)


def slot_values(bar_xy, goal_xy, spot, done: bool = False) -> np.ndarray:
    """(9,) slot-6 numbers of a holder: [1, done, ahead, sideways, 0, 0, 0, 0, 0], the spot in the goal-line frame
    (origin Bar centre, x toward the goal, sideways + = left), / POSITION_SCALE. At the goal itself (no
    direction) the x axis is world +x. done (sb3_pair --waypoint-done-flag): 1 from the decision this end hit its
    spot on (entry 103, DONE_INDEX; the mirror keeps it in place, unsigned); 0 otherwise. spot None -> zeros."""
    out = np.zeros(9, np.float32)
    if spot is None:
        return out
    if done:
        out[1] = 1.0
    b = np.asarray(bar_xy, np.float64)[:2]
    g = np.asarray(goal_xy, np.float64)[:2] - b
    p = np.asarray(spot, np.float64)[:2] - b
    norm = float(np.hypot(g[0], g[1]))
    ux, uy = (g[0] / norm, g[1] / norm) if norm > 1e-9 else (1.0, 0.0)
    out[0] = 1.0
    out[2] = (p[0] * ux + p[1] * uy) / POSITION_SCALE
    out[3] = (ux * p[1] - uy * p[0]) / POSITION_SCALE
    return out


def write(latest: np.ndarray, bar_xy, goal_xy, spots, done=(False, False)) -> None:
    """In place: newest frames (2, FRAME_SIZE), row i = end i, get slot 6 = slot_values for end i's spot (zeros
    for an end without one); done[i] = end i already hit its spot (only with --waypoint-done-flag)."""
    for i in range(2):
        latest[i, WAYPOINT_SLOT] = slot_values(bar_xy, goal_xy, spots[i], bool(done[i]))


def waypoint_index(width: int) -> np.ndarray:
    """Indices of every slot-6 entry in every whole frame of a width-wide observation row (a trailing time-left
    column, if any, is not a frame)."""
    base = np.arange(WAYPOINT_SLOT.start, WAYPOINT_SLOT.stop)
    return np.concatenate([f * FRAME_SIZE + base for f in range(width // FRAME_SIZE)])


def pin_normalizer(venv) -> None:
    """Pin slot 6 of every frame at mean 0 / var 1 in a VecNormalize's observation statistics (in place).
    An already pinned normaliser (e.g. the side slot) gets the union of both index sets. Call after
    sb3_symmetric.mirror_normalizer, never before (module docstring)."""
    idx = waypoint_index(venv.obs_rms.mean.shape[0])
    if isinstance(venv.obs_rms, PinnedSlotRMS):
        venv.obs_rms.index = np.union1d(venv.obs_rms.index, idx)
        venv.obs_rms.pin()
    else:
        venv.obs_rms = PinnedSlotRMS(venv.obs_rms, idx)


class BonusTracker:
    """Per-end waypoint bonus (and optional guidance) for one episode at a time (module docstring). step() once per
    env decision.

    guide K > 0 (sb3_pair --waypoint-guide): potential-based guidance for each spot holder until its own spot is hit,
    F = gamma Phi(s') - Phi(s), Phi = -K x (Bar-centre distance to that end's spot) in m (moving toward the spot pays
    F > 0). Phi(s_0) is taken at reset's `origin` (the trip's start Bar centre). The hit decision still pays its F;
    after the hit no F is paid at all (Phi frozen, F stopped: nothing after the hit can pay a refund). No terminal
    refund: an episode's last decision pays gamma Phi(s_T) - Phi(s_{T-1}) like any other (never -Phi(s_{T-1})), and a
    failure decision pays min(F, 0) (a crash never earns positive guidance). The discounted guidance of a trip
    therefore telescopes to gamma^T Phi(s_T) - Phi(s_0) (T = the last paid decision) up to that clip. NOTE: since
    Phi < 0, standing still d m from the spot earns (1 - gamma) K d > 0 per decision (K = 1, gamma 0.998, d = 3 m,
    1000 decisions: 2.59 discounted, 6.0 plain); the exact-shaping and undiscounted alternatives are compared in
    the module docstring (not built; the user decides).
    shared (sb3_pair --waypoint-shared): every payment (bonus and guidance) is paid to BOTH ends: each end receives
    the sum of what the two ends earned (in "same" both ends hit the one spot, so each receives 2 B).
    Per trip: guide_sum[i] = guidance end i received, guide_disc[i] = the same discounted to the trip's start
    (sum gamma^(t-1) F_t over decisions t = 1, 2, ...: the size PPO's discounted return sees; the plain sum also
    holds the (1 - gamma) K d drift each decision a holder stays d m from its spot), paid_sum[i] = everything end i
    received."""

    def __init__(self, bonus=(0.0, 0.0), radius: float = HIT_RADIUS, pay_on: str = PAY_ON, guide: float = 0.0,
                 gamma: float = 1.0, shared: bool = False):
        if pay_on not in ("success", "hit"):
            raise ValueError(f"pay_on must be 'success' or 'hit', got {pay_on!r}")
        if not (np.isfinite(guide) and guide >= 0 and np.isfinite(gamma) and 0 < gamma <= 1):
            raise ValueError(f"guide must be finite >= 0 and gamma in (0, 1], got {guide}, {gamma}")
        self.bonus = np.broadcast_to(np.asarray(bonus, np.float64), (2,)).copy()
        self.radius, self.pay_on = float(radius), pay_on
        self.guide, self.gamma, self.shared = float(guide), float(gamma), bool(shared)
        self.reset((None, None))

    def reset(self, spots, bonus=None, probe=None, origin=None) -> None:
        """New episode: spots[i] (xy or None) per end; bonus (scalar or (2,)) replaces the per-end bonus; probe = the
        matched hidden spot (Waypoints.probe), scored like a spot (probe_hit, probe_closest) but never paid; origin =
        the Bar centre at the trip's start (needed with guide > 0: Phi(s_0))."""
        if bonus is not None:
            self.bonus = np.broadcast_to(np.asarray(bonus, np.float64), (2,)).copy()
        self.spots = tuple(None if s is None else np.asarray(s, np.float64)[:2].copy() for s in spots)
        self.probe = None if probe is None else np.asarray(probe, np.float64)[:2].copy()
        self.probe_hit, self.probe_closest = False, np.inf
        self.hit = np.zeros(2, bool)
        self.hit_decision = np.full(2, -1)
        self.closest = np.full(2, np.inf)
        self.decisions, self.closed = 0, False
        self.guide_sum, self.guide_disc, self.paid_sum = np.zeros(2), np.zeros(2), np.zeros(2)
        self.phi = np.zeros(2)
        if self.guide > 0 and any(s is not None for s in self.spots):
            if origin is None:
                raise ValueError("guide > 0 needs the trip's start Bar centre (origin)")
            o = np.asarray(origin, np.float64)[:2]
            self.phi = np.array([0.0 if s is None else -self.guide * float(np.hypot(*(o - s))) for s in self.spots])

    def _guidance(self, b, outcome, was_hit) -> np.ndarray:
        """F per end this decision (holders whose spot was not hit before it); updates Phi."""
        g = np.zeros(2)
        for i, s in enumerate(self.spots):
            if s is None or was_hit[i]:
                continue
            phi = -self.guide * float(np.hypot(*(b - s)))
            f = self.gamma * phi - self.phi[i]
            g[i] = min(f, 0.0) if outcome in FAILURES else f
            self.phi[i] = phi
        return g

    def step(self, bar_xy, outcome=None) -> np.ndarray:
        """Payment (2,) this decision. outcome: the decision's outcome (None while running). A failure
        decision pays no bonus (and guidance min(F, 0)) and is not counted as a hit; after any outcome the tracker
        pays nothing until reset. pay_on "success": the ends that hit are paid on the success decision only; "hit":
        at the hit."""
        out = np.zeros(2)
        if self.closed:
            return out
        self.decisions += 1
        if outcome is not None:
            self.closed = True
        if self.guide > 0 or self.shared:
            return self._step_extended(bar_xy, outcome)
        if outcome in FAILURES:
            return out
        b = np.asarray(bar_xy, np.float64)[:2]
        self._score(b)
        for i, s in enumerate(self.spots):
            if s is None:
                continue
            if self.hit_decision[i] == self.decisions and self.pay_on == "hit":
                out[i] = self.bonus[i]
        if self.pay_on == "success" and outcome == "success":
            out = np.where(self.hit, self.bonus, 0.0)
        self.paid_sum += out
        return out

    def _score(self, b) -> None:
        """Probe and spot distances and hits at Bar centre b (a clean decision)."""
        if self.probe is not None:
            d = float(np.hypot(*(b - self.probe)))
            self.probe_closest = min(self.probe_closest, d)
            self.probe_hit = self.probe_hit or d <= self.radius
        for i, s in enumerate(self.spots):
            if s is None:
                continue
            d = float(np.hypot(*(b - s)))
            self.closest[i] = min(self.closest[i], d)
            if not self.hit[i] and d <= self.radius:
                self.hit[i], self.hit_decision[i] = True, self.decisions

    def _step_extended(self, bar_xy, outcome) -> np.ndarray:
        """step() with guidance and / or shared pay (the plain path above is kept untouched for old runs)."""
        b = np.asarray(bar_xy, np.float64)[:2]
        was_hit = self.hit.copy()
        g = self._guidance(b, outcome, was_hit) if self.guide > 0 else np.zeros(2)
        bonus = np.zeros(2)
        if outcome not in FAILURES:
            self._score(b)
            if self.pay_on == "hit":
                bonus = np.where(self.hit & ~was_hit, self.bonus, 0.0)
            elif outcome == "success":
                bonus = np.where(self.hit, self.bonus, 0.0)
        if self.shared:
            g, bonus = np.full(2, g.sum()), np.full(2, bonus.sum())
        out = bonus + g
        self.guide_sum += g
        self.guide_disc += self.gamma ** (self.decisions - 1) * g
        self.paid_sum += out
        return out
