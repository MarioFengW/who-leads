"""Pairing test, and the spec v3 evaluation (spec section 6): pair robots from different runs
(each seat runs its own network and normalizer) on fixed held-out scenes, every ordered pair (so
both seat orders for different partners, self-pairs included), and classify every trip like
analyze_run.py.

Spec evaluation = the defaults: --rules spec (the fixed v3 robot and rules), --scenes spec (the
eval-layout test set), --n 128 per task and seat order; run it once per task (--kind T1 / T4 / T8).
Each pair reports success, detach, collision, drop, timeout, mean touch count, mean contact time
and mean time of successful trips. Smaller --n, --rules train or --scenes historical are for
debugging and rerunning pre-v3 results, not benchmark numbers.

    python scripts/tidycarry/cross_eval.py OUT.json --kind T1 NAME=MODEL.zip NAME2=MODEL2.zip ...

A robot may also be NAME=mirror:MODEL.zip (the model run through the left-right mirror,
mirror.py: same skill, every left/right habit flipped) or NAME=script:STYLE (a scripted partner,
partners.py; its personality is drawn per trip from a fixed seed, so every pair meets the same
draws). Pairs of two scripted partners are skipped, and with --focus A,B only pairs that seat A
or B are played (the other robots are partners, not under test). --scripted-pairs (off by default)
plays a pair of two scripted partners when --focus names one of them; it is how the scripted
ceiling (script:firm with script:easy) is measured, with independent personalities: seat 0 draws
from the standard stream, seat 1 from a separate one (only when both seats are scripted; a model +
scripted pair draws from the standard stream in either seat). It takes --rules spec only. Each pair
row says how the two robots are related (lineage.py): "same root", "met" (one practised with the other's root), "strangers",
"scripted" or "unresolved" (a lineage that cannot be traced); only "strangers" rows measure
never-met partners.

MODEL may be a run's model.zip (uses vecnormalize.pkl next to it) or checkpoints/model_<N>_steps.zip
(uses the matching vecnormalize). Every ordered pair (A in seat 0, B in seat 1), self-pairs
included, is played on the same n scenes. Pass --jobs to run pairs in parallel processes.
OUT.json: {"pairs": [{"a", "b", "kind", "n", "success", "scenarios": {...}, "phases": {...}}],
"trips": [...], "key", "scene_set"}.

--key K picks the scene set (default EVAL_KEY, the test scenes; SELECT_KEY = the picking scenes,
for every decision before the final test). OUT.json names it at top level: "key" and "scene_set"
("test", "picking" or "other"), and the printed summary says it too. --scenes historical reruns
pre-v3 results, which all used the test scenes, so it takes no other key. Keys are >= 0 and --n at
most 100000 (check_key), so no scene comes from the training seeds or from another key's set.
meta.benchmark is true only on the test key, and never with --scripted-pairs (an experimental
mode for the ceilings, not the spec test).

Every failed trip gets its phase (analyze_run.phase, AUDIT-SPEC section 3): "launch" (grip loss or
collision in the first 4 s), "pass" (never entered the goal circle), "settle" (entered it but
failed); successes get null. Each pair counts them in "phases".

Arrival and stop (AUDIT-SPEC E2 idea): every trip row has "goal_entry_s", the sim time of the first
recorded physics step (replay frame) at which the bar centre was within success_radius of the goal
(xy), the position half of the env's success rule (success also needs the bar stopped there for
success_hold), null if never (null exactly when "entered_goal" is false: the same frames and test);
and "end_s", the sim time the trip ended (env time, 6 decimals; "time" is the same rounded to 0.01).
--time-limit SECONDS (evaluation only; default: each scene's own limit, 45 s) replaces the scene's
time limit, which is where the env enforces it (Scene.time_limit_s: a trip times out at the end of
the first decision at or past it). The robots' "time left" input stays relative to the scene's own
limit, held at 0 past it, so up to the shorter of the two limits a trip is the one played without
the option. OUT.json then has meta.time_limit and meta.benchmark false.

Touch knockout (AUDIT-SPEC E1 idea): --knockout touch (default none; needs --focus) takes the touch
signal from every focus robot that is a trained model, in every seat it holds (both seats of its
self pair); its partners are unchanged. Every input channel that carries its own wrist force or
torque, or is derived from them, is set to the value its own VecNormalize maps to 0 (the running
mean): the policy gets "average touch, no information". It is done on the normalized input (those
channels set to 0 after normalize_obs), which is the same thing. The channels (knockout_channels),
in the learner's input (OBS_DIM = 93 base channels, 93 = time left, then Reader windows of
TOUCH_DIM = 18 each from 94: own velocity 3, bar velocity 6, wrist force 3, wrist torque 3, own last
action 3):
    no Reader                  20-25 (wrist force 20-22, torque 23-25)
    --reader W                 also 94 + 18 k + 9 .. 94 + 18 k + 14 for each window k < W
                               (W = 5: 103-108, 121-126, 139-144, 157-162, 175-180)
    --reader W --reader-long L the same for every window k < W + L, the long ones after the short
                               (5 + 5: also 193-198, 211-216, 229-234, 247-252, 265-270)
Own and bar velocity are not touch channels and are kept (the bar's motion still tells the robot
what its partner does). OUT.json: meta.knockout = {"kind", "focus", "channels": {robot: indices},
"value"}; meta.benchmark is false.

Who is more informed (AUDIT-SPEC 4.H, H1): a robot NAME=sight=R:MODEL (also sight=R:mirror:MODEL
or mirror:sight=R:MODEL, the same seat) plays that seat sensing obstacles within R metres (R
finite, >= 0; 0 = blind: no obstacle at all, walls stay, obs.py); every other seat senses the
rules' range (spec: 4 m). Refused for script: seats (they read the scene, not the observation).
The robot is not told its range. Only when some robot of the call has the prefix:
- every trip row (of every pair of the call) gets "seat_ranges" [seat 0, seat 1] (metres, null for
  no limit), "informed_seat" (the seat with the larger range; null if equal or if neither seat of
  the pair has the prefix), "post_collision" (a collision with an obstacle, not a wall), and the
  work each seat does on the bar (metrics/effort.py work_split, both seats as [seat 0, seat 1], J):
  "useful_work" / "opposing_work" over the trip and "approach_useful_work" /
  "approach_opposing_work" over the approach window, "post_pass_s" (end of the first decision at
  which the bar centre is at or past the first post (scene.obstacles[0], the post of post_side)
  along the start-goal line), "approach_s" [start, end] = [max(0, post_pass_s - 3), post_pass_s]
  (decisions ending in (start, end]); the window fields are null if the bar never gets there or
  the scene has no post. "lead_share" = the informed seat's share of the useful work in the
  window (null without an informed seat, a window or useful work in it).
  The forces and velocity are sampled once per decision (25 Hz), not per physics step: the true
  wrist force each robot puts on the bar (env info "wrench", world xy) and the bar's xy velocity
  (info "bar_lin_vel") at the end of each decision, times the decision's length (info "step_dt").
  The vertical part (holding the bar up) is left out.
- OUT.json meta.sight = {"seats": {NAME: {"range": R or null, "mirror", "model"}}} for every
  robot of the call ("model": the model path, null for script:), and meta.benchmark is false.
Without the prefix, OUT.json is exactly as before.

A model trained with --route-hint D (its cmd.txt says so) plays with its hint: its own goal channels
show the point D m ahead on the route it plans itself (next_ref.RouteHint, with the range its seat
senses); the other seat's input is unchanged.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import math
import multiprocessing as mp
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from analyze_run import PHASES, describe, phase  # noqa: E402
from lineage import lineage, pair_relation  # noqa: E402
from train_ppo import (  # noqa: E402
    EVAL_KEY,
    OBS_DIM,
    OUTCOMES,
    SELECT_KEY,
    TOUCH,
    TOUCH_DIM,
    _obs,
    eval_scenes,
    make_reader,
    policy_obs_dim,
    run_params,
    task_of,
)

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.metrics.effort import work_split  # noqa: E402
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs  # noqa: E402
from who_leads.envs.tidycarry.partners import Scripted  # noqa: E402

KNOCKOUTS = ("none", "touch")
WRENCH = np.arange(20, 26)  # obs.py: own wrist force (20-22) and torque (23-25), sensed
KNOCKOUT_VALUE = "the model's own VecNormalize running mean (normalized input 0)"


def knockout_channels(cfg: dict) -> list[int]:
    """Indices of the learner's input (base observation, time left, Reader windows) that carry the
    robot's own wrist force and torque: WRENCH in the base observation and, in every Reader window
    (short ones, then long ones, TOUCH_DIM each), the window means of the same channels."""
    reader = make_reader(cfg)
    in_row = np.flatnonzero(np.isin(TOUCH, WRENCH))  # their place in one touch row: 9-14
    windows = reader.n_windows if reader else 0
    out = [*WRENCH.tolist(),
           *(OBS_DIM + 1 + k * TOUCH_DIM + j for k in range(windows) for j in in_row.tolist())]
    return [int(i) for i in out]


def run_cfg(path: str) -> dict:
    """A model's cmd.txt config (the file load reads)."""
    p = Path(path)
    return json.loads((p.parent if p.name == "model.zip" else p.parent.parent)
                      .joinpath("cmd.txt").read_text().split("\n", 1)[1])


def policy_obs(env, obs: np.ndarray, own_limit: float | None) -> np.ndarray:
    """The base observation and time left, as train_ppo._obs. With own_limit (only under
    --time-limit) the time left is relative to the scene's own limit, held at 0 past it, so the
    robots see what they would see without the option."""
    if own_limit is None:
        return _obs(env, obs)
    left = max(0.0, 1.0 - env.time / own_limit)
    return np.concatenate((obs, np.full((2, 1), left, np.float32)), axis=1)


def arrival(env) -> dict:
    """goal_entry_s: time of the first replay frame with the bar centre within success_radius of
    the goal (the same frames and test as describe's entered_goal), else None; end_s: trip end."""
    goal, r = np.asarray(env.scene.goal, float), env.params.success_radius
    entry = next((f["t"] for f in env.frames
                  if np.linalg.norm(np.asarray(f["bar"]["pos"][:2]) - goal) <= r), None)
    return {"goal_entry_s": entry, "end_s": round(env.time, 6)}


def load(path: str):
    from stable_baselines3 import PPO

    p = Path(path)
    vn = p.with_name(p.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if p.name.startswith("model_") else p.with_name("vecnormalize.pkl")
    with open(vn, "rb") as f:
        norm = pickle.load(f)
    norm.training = False
    cfg = json.loads((p.parent if p.name == "model.zip" else p.parent.parent)
                     .joinpath("cmd.txt").read_text().split("\n", 1)[1])
    return PPO.load(str(p), device="cpu"), norm, cfg


class ModelSeat:
    """A trained robot in one seat, with its own Reader memory, optionally through the mirror."""

    def __init__(self, path: str, mirrored: bool, knockout: str = "none"):
        self.model, self.norm, self.cfg = load(path)
        self.mirrored = mirrored
        self.reader = make_reader(self.cfg)
        self.ahead = float(self.cfg.get("route_hint") or 0.0)  # trained with --route-hint D
        self.hint = None  # this seat's own RouteHint, new every trip (reset)
        self.knock = None  # input channels set to normalized 0 (--knockout touch)
        if knockout == "touch":
            width = self.model.observation_space.shape[0]
            if not self.norm.norm_obs or width != policy_obs_dim(
                    int(self.cfg.get("reader") or 0), int(self.cfg.get("reader_long") or 0)):
                raise SystemExit(f"{path}: --knockout needs a normalized input of the train_ppo "
                                 f"layout (got width {width}, norm_obs {self.norm.norm_obs})")
            self.knock = knockout_channels(self.cfg)
        elif knockout != "none":
            raise ValueError(f"unknown knockout {knockout!r}")

    def reset(self, env, seat: int, rng) -> None:
        self.seat = seat
        if self.reader:
            self.reader.reset()
        if self.ahead > 0:  # as lanes.set_route_hint, but on this seat, not on the env
            from next_ref import RouteHint  # here: only a hinted model needs it

            self.hint = RouteHint(env.scene, env.params, self.ahead, env.params.obstacle_range,
                                  (0.25, 0.1))

    def view(self, x: np.ndarray) -> np.ndarray:
        return mirror_obs(x) if self.mirrored else x

    def act(self, env, o: np.ndarray) -> np.ndarray:
        if self.hint is not None:  # own row only, on a copy: the partner's input is its own
            own = self.hint.apply(env, o.copy())[self.seat]
            o = o.copy()
            o[self.seat] = own
        v = self.view(o)
        v = self.reader.obs(v) if self.reader else v
        x = self.norm.normalize_obs(v[self.seat:self.seat + 1])
        if self.knock is not None:  # = the running mean before normalization
            x[:, self.knock] = 0.0
        a, _ = self.model.predict(x, deterministic=True)
        return mirror_action(a[0]) if self.mirrored else a[0]

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        if self.reader:  # memory in the robot's own (possibly mirrored) frame
            self.reader.push(self.view(env_obs), mirror_action(act) if self.mirrored else act)


class ScriptSeat:
    def __init__(self, style: str):
        self.partner = Scripted(style)

    def reset(self, env, seat: int, rng) -> None:
        self.partner.reset(env, seat, rng)

    def act(self, env, o: np.ndarray) -> np.ndarray:
        return self.partner.act(env)

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        pass


SIGHT = "sight="
APPROACH_S = 3.0  # s before the bar passes the first post: the approach window


def has_sight(spec: str) -> bool:
    return spec.startswith((SIGHT, "mirror:" + SIGHT))


def parse_sight(spec: str) -> tuple[float, bool, str]:
    """"sight=R:[mirror:]MODEL" or "mirror:sight=R:MODEL" -> (R, mirrored, MODEL)."""
    r, mirrored, rest = None, False, spec
    while rest.startswith((SIGHT, "mirror:")):
        if rest.startswith("mirror:"):
            if mirrored:
                raise SystemExit(f"{spec!r}: mirror: given twice")
            mirrored, rest = True, rest[len("mirror:"):]
            continue
        if r is not None:
            raise SystemExit(f"{spec!r}: sight= given twice")
        value, sep, rest = rest[len(SIGHT):].partition(":")
        try:
            r = float(value)
        except ValueError:
            r = math.nan
        if not sep or not (math.isfinite(r) and r >= 0):
            raise SystemExit(f"{spec!r}: expected sight=R:MODEL with R a range in metres "
                             "(finite, >= 0; 0 = blind)")
    if rest.startswith("script:"):
        raise SystemExit(f"{spec!r}: sight= is refused for a scripted partner (it reads the "
                         "scene, not the observation)")
    return r, mirrored, rest


def seat_sight(spec: str) -> float | None:
    return parse_sight(spec)[0] if has_sight(spec) else None


def make_seat(spec: str, knockout: str = "none"):
    if has_sight(spec):
        _, mirrored, path = parse_sight(spec)
        return ModelSeat(path, mirrored=mirrored, knockout=knockout)
    if spec.startswith("script:"):
        if knockout != "none":
            raise ValueError("a scripted partner has no input to knock out")
        return ScriptSeat(spec.split(":", 1)[1])
    if spec.startswith("mirror:"):
        return ModelSeat(spec.split(":", 1)[1], mirrored=True, knockout=knockout)
    return ModelSeat(spec, mirrored=False, knockout=knockout)


def model_path(spec: str) -> str | None:
    if has_sight(spec):
        return parse_sight(spec)[2]
    if spec.startswith("script:"):
        return None
    return spec.split(":", 1)[1] if spec.startswith("mirror:") else spec


def scene_label(key: int) -> str:
    """Plain name of a scene key, so picking-scene results are never read as test results."""
    return {EVAL_KEY: "test", SELECT_KEY: "picking"}.get(key, "other")


def run_meta(a, trace: dict) -> dict:
    """OUT.json "meta". benchmark is true only for the spec test: spec rules, spec scenes, the test
    key (EVAL_KEY), n >= 128, a spec task, no --scripted-pairs, no --knockout, no --time-limit
    and no sight= seat; picking-scene results, scripted-pair, knockout, other-time-limit and sight
    runs are never benchmark numbers."""
    return {"rules": a.rules, "scenes": a.scenes, "n": a.n,
            "benchmark": a.rules == "spec" and a.scenes == "spec" and a.key == EVAL_KEY
            and a.n >= 128 and a.kind in ("T1", "T4", "T8") and not a.scripted_pairs
            and getattr(a, "knockout", "none") == "none"
            and getattr(a, "time_limit", None) is None
            and not getattr(a, "sight_seats", None),
            "lineage": trace}


def check_key(a) -> None:
    """Refuse scene sets that leave the test-seed range or overlap another key's scenes. Scene i of
    key K uses seed TEST_SEED_BASE + K * 100_000 + i: a negative key reaches below TEST_SEED_BASE,
    the seeds training draws from, and n > 100_000 runs into key K + 1 (EVAL_KEY into SELECT_KEY).
    Seeds above TEST_SEED_BASE hold no other reserved range, so a large key is allowed."""
    if a.key < 0:
        raise SystemExit(f"--key {a.key}: keys must be >= 0 (a negative key reaches the seeds "
                         "below TEST_SEED_BASE that training scenes use)")
    if a.n > 100_000:
        raise SystemExit(f"--n {a.n}: at most 100000 trips per pair (more would use the scenes "
                         "of the next key)")
    if a.scenes == "historical" and a.key != EVAL_KEY:
        raise SystemExit("--scenes historical reruns pre-v3 results on the test scenes; "
                         f"it takes no --key other than {EVAL_KEY}")


def _range(r: float) -> float | None:
    return None if math.isinf(r) else r


def post_collision(events: list[str]) -> bool:
    """A collision of the bar or a base with an obstacle (env event "collision:<a>/<b>")."""
    return any(e.startswith("collision:") and "obstacle_" in e for e in events)


def informed_seat(ranges, sight) -> int | None:
    """The seat with the larger range, None if equal or if neither seat has a sight= prefix."""
    if sight == [None, None] or ranges[0] == ranges[1]:
        return None
    return int(ranges[1] > ranges[0])


def work_fields(scene, steps: list[tuple], informed: int | None) -> dict:
    """The trip's work fields (module doc) from per-decision samples (time at the decision's end,
    its length, bar xy, wrist forces xy (2, 2), bar velocity xy)."""
    t = np.array([x[0] for x in steps])
    dt = np.array([x[1] for x in steps])
    pos = np.array([x[2] for x in steps]).reshape(-1, 2)
    f = np.array([x[3] for x in steps]).reshape(-1, 2, 2)
    v = np.array([x[4] for x in steps]).reshape(-1, 2)

    def split(sel):  # raw J per seat; rounded only for the row (after lead_share)
        w = work_split(f[sel], v[sel], dt[sel])
        return w.useful, w.opposing

    def show(x):
        return [round(float(y), 4) for y in x]

    useful, opposing = (show(x) for x in split(np.ones(len(t), bool)))
    out = {"useful_work": useful, "opposing_work": opposing, "post_pass_s": None,
           "approach_s": None, "approach_useful_work": None, "approach_opposing_work": None,
           "lead_share": None}
    if not scene.obstacles or not len(t):
        return out
    s, g = np.asarray(scene.start_center, float), np.asarray(scene.goal, float)
    d = (g - s) / np.linalg.norm(g - s)
    past = (pos - s) @ d >= (np.asarray(scene.obstacles[0].center, float) - s) @ d
    if not past.any():
        return out
    end = float(t[np.argmax(past)])
    start = max(0.0, end - APPROACH_S)
    sel = (t > start + 1e-9) & (t <= end + 1e-9)
    u, o = split(sel)
    total = float(u.sum())
    out.update(post_pass_s=round(end, 6), approach_s=[round(start, 6), round(end, 6)],
               approach_useful_work=show(u), approach_opposing_work=show(o),
               lead_share=(round(float(u[informed]) / total, 4)
                           if informed is not None and total > 0 else None))
    return out


def play(job) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    # opt (only with --knockout, --time-limit or a sight= seat in the call): {"knock": [seat 0,
    # seat 1], "time_limit"}, and "sight" [R or None per seat] when the call has a sight= seat
    (na, pa), (nb, pb), kind, n, rules, scene_set, key, *opt = job
    opt = opt[0] if opt else {}
    knock = opt.get("knock", ["none", "none"])
    limit = opt.get("time_limit")
    sight = opt.get("sight")  # None: no sight= seat in the call, nothing measured or added
    seats = [make_seat(pa, knock[0]), make_seat(pb, knock[1])]
    cfgs = [x.cfg for x in seats if isinstance(x, ModelSeat)]
    if rules == "train" and not cfgs:
        raise SystemExit(f"{na} and {nb} are both scripted: --rules train needs a model's rules")
    if rules == "train" and len({c["twist_mode"] for c in cfgs}) > 1:
        raise SystemExit(f"{na} and {nb} trained with different wrists; use --rules spec")
    # "spec": the fixed v3 robot (no model needed); "train": a model's rules
    params = run_params(cfgs[0] if cfgs else {}, rules)
    env_params, ranges = params, None
    if sight is not None:  # a sight= seat senses R, the others the rules' range
        base = math.inf if params.obstacle_range is None else float(params.obstacle_range)
        ranges = [base if r is None else float(r) for r in sight]
        if sight != [None, None]:
            env_params = dataclasses.replace(params, obstacle_range=tuple(ranges))
    env = TidyCarryEnv(task_of(kind), env_params, record=True)
    # scripted personalities: the same draws for every pair (the standard stream); when both seats
    # are scripted, seat 1 draws from a separate stream so the two personalities are independent
    standard = np.random.default_rng(1234)
    rngs = [standard, np.random.default_rng([1234, 1]) if not cfgs else standard]
    rows = []
    for i, sc in enumerate(eval_scenes(kind, n, params, key, scene_set)):
        own_limit = None
        if limit is not None:  # the env times a trip out by its scene's limit
            own_limit, sc = sc.time_limit_s, dataclasses.replace(sc, time_limit_s=limit)
        obs, info = env.reset(scene=sc)
        for j, x in enumerate(seats):
            x.reset(env, j, rngs[j])
        events, steps = [], []
        while True:
            o = policy_obs(env, obs, own_limit)
            act = np.stack([x.act(env, o) for x in seats]).astype(np.float32)
            obs, _, term, trunc, info = env.step(act)
            for x in seats:
                x.push(obs, np.clip(act, -1.0, 1.0))
            events += info["events"]
            if sight is not None:  # once per decision (module doc)
                steps.append((info["time"], info["step_dt"], info["bar_pos"][:2].copy(),
                              info["wrench"][:, :2].copy(), info["bar_lin_vel"][:2].copy()))
            if term or trunc:
                break
        partner = {f"seat{j}": x.partner.info for j, x in enumerate(seats)
                   if isinstance(x, ScriptSeat)}
        row = {"a": na, "b": nb, "kind": kind, "i": i, **partner,
               **describe(env, info, env.frames, events)}
        row["phase"] = phase(row)
        row.update(arrival(env))
        if sight is not None:
            informed = informed_seat(ranges, sight)
            row.update({"seat_ranges": [_range(r) for r in ranges], "informed_seat": informed,
                        "post_collision": post_collision(events),
                        **work_fields(env.scene, steps, informed)})
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="+", help="NAME=PATH")
    ap.add_argument("--kind", default="T1", help="T1 / T4 / T8 (spec tasks), or a training kind")
    ap.add_argument("--n", type=int, default=128, help="trips per ordered pair (spec: >= 128)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--rules", default="spec", choices=("spec", "train"),
                    help="spec: the fixed v3 robot and rules; train: seat 0's training rules")
    ap.add_argument("--scenes", default="spec", choices=("spec", "historical"),
                    help="spec: eval-layout test scenes; historical: the pre-v3 test set")
    ap.add_argument("--focus", default=None,
                    help="comma list of NAMEs under test: only pairs with at least one of them "
                         "in a seat are played (default: every pair)")
    ap.add_argument("--scripted-pairs", action="store_true",
                    help="also play a pair of two scripted partners when --focus names one of "
                         "them (the scripted ceiling); --rules spec only")
    ap.add_argument("--key", type=int, default=EVAL_KEY,
                    help=f"scene set: {EVAL_KEY} (EVAL_KEY) = test, {SELECT_KEY} (SELECT_KEY) = "
                         "picking scenes for decisions before the final test")
    ap.add_argument("--knockout", default="none", choices=KNOCKOUTS,
                    help="touch: every --focus model gets its wrist force/torque channels (and "
                         "their Reader means) at its normalizer's mean; partners unchanged")
    ap.add_argument("--time-limit", type=float, default=None,
                    help="seconds: evaluation-only trip limit in place of each scene's own (45 s)")
    a = ap.parse_args()
    check_key(a)
    if a.time_limit is not None and not (np.isfinite(a.time_limit) and a.time_limit > 0):
        raise SystemExit(f"--time-limit {a.time_limit}: a positive number of seconds")
    models = [tuple(m.split("=", 1)) for m in a.models]
    sighted = {name: seat_sight(spec) for name, spec in models}  # refuses bad sight= seats
    a.sight_seats = sorted(n for n, r in sighted.items() if r is not None)
    if all(spec.startswith("script:") for _, spec in models) and not a.scripted_pairs:
        raise SystemExit("at least one trained model is needed")
    focus = None if a.focus is None else {f for f in a.focus.split(",") if f}
    if focus is not None and not focus:
        raise SystemExit(f"--focus {a.focus!r} names no robot (omit it to play every pair)")
    if focus and focus - {n for n, _ in models}:
        raise SystemExit(f"--focus names not among the models: {sorted(focus - {n for n, _ in models})}")
    scripted = {n for n, spec in models if spec.startswith("script:")}
    if a.scripted_pairs and a.rules != "spec":
        raise SystemExit("--scripted-pairs takes --rules spec only (a pair of two scripted "
                         "partners has no model's rules)")
    if a.scripted_pairs and not (focus and focus & scripted):
        raise SystemExit("--scripted-pairs needs --focus naming a scripted partner")
    if a.knockout != "none" and not focus:
        raise SystemExit("--knockout needs --focus: it applies to the robots under test only")
    if a.knockout != "none" and focus & scripted:
        raise SystemExit(f"--knockout: focus {sorted(focus & scripted)} is scripted and has no "
                         "touch input; focus only trained models")
    trace = {name: (lineage(model_path(spec)) if model_path(spec) else None)
             for name, spec in models}
    skipped = {(x, y) for (x, sx), (y, sy) in itertools.product(models, models)
                     if (sx.startswith("script:") and sy.startswith("script:")
                         and not (a.scripted_pairs and focus & {x, y}))
                     or (focus and x not in focus and y not in focus)}
    knocked = {} if a.knockout == "none" else {
        name: knockout_channels(run_cfg(model_path(spec))) for name, spec in models
        if name in focus}

    def options(x: str, y: str) -> tuple:  # nothing extra in the job without the options
        if a.knockout == "none" and a.time_limit is None and not a.sight_seats:
            return ()
        opt = {"knock": [a.knockout if z in knocked else "none" for z in (x, y)],
               "time_limit": a.time_limit}
        if a.sight_seats:
            opt["sight"] = [sighted[x], sighted[y]]
        return (opt,)

    jobs = [(x, y, a.kind, a.n, a.rules, a.scenes, a.key, *options(x[0], y[0]))
            for x, y in itertools.product(models, models) if (x[0], y[0]) not in skipped]
    with mp.get_context("fork").Pool(a.jobs) as pool:
        trips = [r for rows in pool.map(play, jobs) for r in rows]
    pairs = []
    for (na, _), (nb, _) in itertools.product(models, models):
        if (na, nb) in skipped:
            continue
        rs = [r for r in trips if r["a"] == na and r["b"] == nb]
        ok = [r["time"] for r in rs if r["outcome"] == "success"]
        pairs.append({"a": na, "b": nb, "kind": a.kind, "n": len(rs),
                      "relation": pair_relation(trace[na], trace[nb]),
                      **{o: sum(r["outcome"] == o for r in rs) for o in OUTCOMES},
                      "mean_touch_count": round(sum(r["touch_count"] for r in rs) / len(rs), 3),
                      "mean_contact_time": round(sum(r["contact_time"] for r in rs) / len(rs), 3),
                      "mean_success_time": round(sum(ok) / len(ok), 2) if ok else None,
                      "scenarios": dict(Counter(r["scenario"] for r in rs)),
                      "phases": {ph: sum(r["phase"] == ph for r in rs) for ph in PHASES}})
    meta = run_meta(a, trace)
    if a.scripted_pairs:  # only then, so OUT.json without the flag is as it was
        meta["scripted_pairs"] = True
        meta["scripted_pair_seat1_stream"] = "default_rng([1234, 1])"
    if a.knockout != "none":  # only then, as above
        meta["knockout"] = {"kind": a.knockout, "focus": sorted(knocked), "channels": knocked,
                            "value": KNOCKOUT_VALUE}
    if a.time_limit is not None:
        meta["time_limit"] = a.time_limit
        meta["time_left_input"] = "relative to the scene's own limit, held at 0 past it"
    if a.sight_seats:  # only then, as above
        meta["sight"] = {"seats": {
            name: {"range": sighted[name],
                   "mirror": parse_sight(spec)[1] if has_sight(spec) else spec.startswith(
                       "mirror:"),
                   "model": model_path(spec)} for name, spec in models}}
    label = scene_label(a.key)
    Path(a.out).write_text(json.dumps({"meta": meta, "pairs": pairs, "trips": trips,
                                       "key": a.key, "scene_set": label}))
    names = [m[0] for m in models]
    print(f"scenes: {label} (key {a.key}), {a.kind}, n {a.n} per ordered pair"
          + (f"; knockout {a.knockout} on {sorted(knocked)}" if knocked else "")
          + (f"; time limit {a.time_limit} s" if a.time_limit is not None else "")
          + (f"; sight {', '.join(f'{n}={sighted[n]:g}' for n in a.sight_seats)}"
             if a.sight_seats else ""))
    print("seat0 \\ seat1  " + "  ".join(f"{x:>10s}" for x in names))
    cell = {(p["a"], p["b"]): p for p in pairs}
    for na in names:
        print(f"{na:>13s}  " + "  ".join(
            f"{cell[(na, nb)]['success'] if (na, nb) in cell else '-':>10}" for nb in names))
    for p in pairs:
        print(f"{p['a']:>13s} + {p['b']:<13s} success {p['success']}/{p['n']}, "
              f"failed {p['n'] - p['success']}: "
              + "  ".join(f"{ph} {p['phases'][ph]}" for ph in PHASES))
    for rel in ("same root", "met", "strangers", "scripted", "unresolved"):
        rows = [p for p in pairs if p["relation"] == rel and p["a"] != p["b"]]
        if rows:
            ok, n = sum(p["success"] for p in rows), sum(p["n"] for p in rows)
            print(f"{rel:>10s}: {ok}/{n} = {ok / n:.1%} over {len(rows)} ordered pairs "
                  f"({label} scenes)")


if __name__ == "__main__":
    main()
