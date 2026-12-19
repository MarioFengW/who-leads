"""PPO self-play on the shared TidyCarry env (Lucas's trainer; rewards are per person, see spec).

One brain, two seats: both robots run the same network on their own reference observation (plus
the share of time left), so every env lane appears to Stable-Baselines3 as two environments.
The seats are interchangeable (obs.py, "Seat symmetry"), so one network can sit on either end.

Team reward, the same number for both robots, per decision:
    progress  * (previous - current bar-centre distance to the goal, m)
  + hold      while the bar centre is inside the goal radius AND stopped (xy speed <= 0.05 m/s;
              Dec 18 fix: paying it at any speed taught robots to circle the goal)
  - bump      if any wall/obstacle/base contact happened this decision (bumps do not end trips)
  - strain    optional (--r-strain, default 0 = off): grows from 0 at --strain-start (share of the
              grip limit, default 0.8) to r_strain at the limit, on the harder-loaded wrist. Off by
              default: a firm pull is how a robot tells its partner where to go.
  - spin      optional (--r-spin K, default 0 = off): K x |bar yaw rate| (rad/s) while the bar
              centre is within --spin-radius (default 1 m) of the goal: against spinning in place
  - idle      optional (--r-idle, default 0 = off): while the bar centre is outside the goal radius
              and stopped (xy speed <= --idle-speed, default 0.05 m/s): the "small cost for
              standing still" idea, against pairs that freeze in a standoff
  + success   once, when the trip succeeds (stopped at the goal for 2 s)
  - fail      once, when a grip lets go (detach), the bar hits the floor (drop) or, with
              --contact-ends, at a collision
A timeout is a truncation (the value is bootstrapped), not a failure.

Scenes (--scenes NAME[:WEIGHT],...): T1 / T4 / T8 (scene_from_seed with training seeds below
TEST_SEED_BASE, "train" layout: 3-7 m trips anywhere), empty-short (empty arena, 1-3 m trips),
empty-long (empty arena, 3-7 m trips). Held-out tests of T1 / T4 / T8 use the spec's "eval" layout
(start and goal zones at the two ends of the arena, >= 6 m) and the spec's evaluation rules (a
collision ends the trip), whatever the training used.

Robot (spec v3): the Params defaults (65 N servo cap, soft yaw wrist with a 120 deg limit, wrist
noise, obstacle range 4 m). Training-only choices: --contact-ends (a collision ends training
trips; default off: contacts are only recorded and cost --r-bump), --wrist-noise F,M and
--obstacle-range R|none (default: the spec values) for warm-start ramps.
Extra T1 kinds (training aids; eval always adds plain T1): T1clear (the post never in the way),
T1small (post radius halved, 0.2-0.4 m). T1e / T4e / T8e: training seeds in the exam's "eval" layout
(start and goal zones at the two ends of the arena, >= 6 m, route-checked); they score as T1 / T4 /
T8.

Night-1 options (Dec 18): --init-from MODEL.zip warm-starts weights and normalizer stats (a
checkpoint loads its own vecnormalize_<N>_steps.pkl); --penalty-ramp N scales bump, strain and fail
from 0 to full over the first N robot steps; --r-clear K adds potential-based clearance shaping
phi = -K * sum over robots and the bar of max(0, --clear-dist - gap to the nearest obstacle
surface), reward += gamma * phi' - phi (obstacles only, not walls).

Warm start detail: by default the warm-started robot acts exactly like the source (same weights,
same normalizer mean/var; new Reader inputs get mean 0 / var 1 and zero weights). The normalizer
count is capped at 10k so the statistics follow the new scenes. --fresh-reset (opt-in; before
2026-12-19 it was always on) also treats channels that were constant in the source run (var < 1e-6,
e.g. the post's slots for an open-floor model) as unseen: mean 0 / var 1 and zeroed first-layer
weights. Use it when moving to scenes where those channels start to vary (open floor -> posts).
--no-norm-reward turns off reward normalization; --timeout-terminal treats the time limit as a real
end (no bootstrap).

Partner pool (--pool NAME=MODEL.zip,... --pool-lanes K): the first K lanes pair the learner with
a frozen partner (its own network and normalizer, deterministic), drawn per trip, the learner in a
random seat; those lanes give the learner one seat only. Other lanes stay self-play. outcomes.jsonl
counts pool trips under "<kind>@<partner>" ("<kind>@<partner>~m" when mirrored).
--pool-mirror P: each pool trip, with probability P the partner runs through the left-right mirror
(mirror.py: it keeps its skill but flips every left/right habit).

Scripted partners (--scripted STYLE[:WEIGHT],... --scripted-lanes K): the K lanes after the pool
lanes pair the learner with a scripted partner (partners.py: easy, firm, wrong, mild, changer),
style drawn per trip by weight, its personality (compliance, speed, side) drawn per trip, learner
in a random seat, one seat per lane. Counted under "<kind>@s:<style>".

Held-out strangers: at launch, the warm start (--init-from) and every pool partner are traced back
to their roots (lineage.py); a run that would meet a TEST root of docs/unified-env/strangers.json,
or whose provenance cannot be traced, refuses to start. --allow-heldout (never for stranger-study
runs) starts it anyway but still records the real lineage, with "checked": false and the test or
unknown roots met. The trace is written to OUTPUT/lineage.json.

Gradual difficulty: --ramp-from SPEC --ramp-steps N starts each trip from the SPEC mix and shifts
linearly to the --scenes mix over the first N robot steps. "Robot steps" here and in
--penalty-ramp and --noise-ramp are PPO transitions (SB3 num_timesteps, the unit of --robot-steps):
2 per self-play lane and 1 per pool lane per decision; each lane derives the count from its own
decisions, since all lanes step together. Before 2026-12-19 the ramps counted 2 per lane, so pool
runs ramped a little early, and --noise-ramp changed the noise only at trip starts (now every
decision).

Writes into --output-dir: cmd.txt (arguments), progress.csv (SB3 logger), outcomes.jsonl (one row
per --log-every robot steps: episodes and outcome counts since the last row, the run board reads
it), checkpoints/model_<steps>_steps.zip + vecnormalize_<steps>_steps.pkl, model.zip +
vecnormalize.pkl at the end, and eval.json (self-play on fixed held-out scenes, both seat orders
are the same brain so one order is enough).

    python scripts/tidycarry/train_ppo.py --output-dir runs/x --scenes empty-short
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.mirror import mirror_action, mirror_obs  # noqa: E402
from who_leads.envs.tidycarry.obs import OBS_DIM  # noqa: E402
from who_leads.envs.tidycarry.params import TWIST_MODES, Params  # noqa: E402
from who_leads.envs.tidycarry.partners import STYLES, Scripted  # noqa: E402
from who_leads.envs.tidycarry.scene import (  # noqa: E402
    TASKS,
    TEST_SEED_BASE,
    Scene,
    Shape,
    _TASK_CODE,
    blocked_by_seed,
    sample_scene,
    scene_from_seed,
    wall_clear,
)

STOP_SPEED = 0.05  # m/s, same as Params.success_speed
EMPTY_TRIPS = {"empty-short": (1.0, 3.0), "empty-long": (3.0, 7.0)}
T1_AIDS = ("T1clear", "T1small")
EXAM_LIKE = ("T1e", "T4e", "T8e")  # training seeds, the spec's "eval" layout (exam-style trips)
SCENE_KINDS = tuple(t for t in TASKS if t != "Maze") + tuple(EMPTY_TRIPS) + T1_AIDS + EXAM_LIKE
BASE_REACH = 0.37  # m, base centre to corner (0.54 x 0.50 base)
EVAL_KEY = 7  # fixed held-out scenes: seeds TEST_SEED_BASE + EVAL_KEY * 100_000 + i
SELECT_KEY = 8  # separate held-out scenes for picking a checkpoint (never the test scenes)
OUTCOMES = ("success", "detach", "drop", "collision", "timeout")


# ------------------------------------------------------------------------------------------------
# scenes and reward
# ------------------------------------------------------------------------------------------------


def empty_scene(kind: str, seed: int, params: Params) -> Scene:
    """Empty arena, random start pose, goal at a 1-3 m (short) or 3-7 m (long) trip."""
    rng = np.random.default_rng([99, seed])
    lo, hi = EMPTY_TRIPS[kind]
    w, h = params.arena
    while True:
        start = (float(rng.uniform(1.5, w - 1.5)), float(rng.uniform(1.5, h - 1.5)))
        trip, heading = rng.uniform(lo, hi), rng.uniform(-math.pi, math.pi)
        goal = (start[0] + trip * math.cos(heading), start[1] + trip * math.sin(heading))
        sc = Scene(kind, seed, params.arena, (), (), start, float(rng.uniform(-math.pi, math.pi)),
                   goal, params.time_limit)
        if wall_clear(sc, goal):
            return sc


def train_params(a) -> Params:
    """The robot a training run uses: spec v3 defaults plus its training-only choices."""
    f, m = (float(x) for x in str(a.wrist_noise).split(","))
    r = None if str(a.obstacle_range).lower() == "none" else float(a.obstacle_range)
    return dataclasses.replace(Params(twist_mode=a.twist_mode), contact_ends_episode=a.contact_ends,
                               wrist_noise_force=f, wrist_noise_moment=m, obstacle_range=r)


def run_params(cfg: dict, rules: str = "spec") -> Params:
    """Params to test a saved run (cfg = its cmd.txt arguments). "spec": the fixed spec v3 robot
    and evaluation rules (Params()), whatever the run trained with. "train": the rules it trained
    under (its twist mode and training choices); runs from before spec v3 (no "wrist_noise"
    argument) get the old robot (374 N servo, free yaw without stiffness or limit, no noise, no
    obstacle range, every contact a collision)."""
    if rules == "spec":
        return Params()
    if rules != "train":
        raise ValueError(f"rules must be spec or train, got {rules!r}")
    if "wrist_noise" not in cfg:
        return dataclasses.replace(
            Params(twist_mode=cfg["twist_mode"]), push_cap=374.0, free_yaw_k=0.0, yaw_limit=None,
            wrist_noise_force=0.0, wrist_noise_moment=0.0, obstacle_range=None,
            collision_speed=0.0, contact_ends_episode=bool(cfg["contact_ends"]))
    return train_params(argparse.Namespace(**cfg))


def task_of(kind: str) -> str:
    """The env task a scene kind runs as."""
    if kind in TASKS:
        return kind
    return kind[:-1] if kind in EXAM_LIKE else "T1"


def make_scene(kind: str, seed: int, params: Params, layout: str = "train") -> Scene:
    if kind in EXAM_LIKE:
        return scene_from_seed(kind[:-1], seed, params, "eval")
    if kind in EMPTY_TRIPS:
        return empty_scene(kind, seed, params)
    if kind == "T1clear":
        rng = np.random.default_rng([_TASK_CODE["T1"], 7, int(seed)])
        return sample_scene("T1", rng, params, seed=int(seed), blocked=False)
    if kind == "T1small":
        sc = scene_from_seed("T1", seed, params)
        obs = tuple(Shape("cylinder", o.center, radius=o.radius / 2) for o in sc.obstacles)
        return Scene(sc.task, sc.seed, sc.arena, sc.walls, obs, sc.start_center, sc.start_yaw,
                     sc.goal, sc.time_limit_s)
    return scene_from_seed(kind, seed, params, layout)


def eval_kinds(spec: str) -> list[str]:
    kinds = list(dict.fromkeys(k[:-1] if k in EXAM_LIKE else k for k in parse_scenes(spec)[0]))
    if any(k.startswith("T1") for k in kinds) and "T1" not in kinds:
        kinds.insert(0, "T1")
    return kinds


def clearance_potential(env: TidyCarryEnv, k: float, dist: float) -> float:
    """-k * sum of max(0, dist - gap) over both bases and the bar, gap = distance to the nearest
    obstacle surface (cylinders; boxes approximated by their bounding circle)."""
    obstacles = env.scene.obstacles
    if not k or not obstacles:
        return 0.0
    raw = env.raw_state()
    c = np.array([o.center for o in obstacles], float)
    r = np.array([o.radius if o.type == "cylinder" else float(np.hypot(*o.half[:2]))
                  for o in obstacles])
    pen = 0.0
    for x, y, _ in raw["robot_pose"]:
        gap = (np.hypot(c[:, 0] - x, c[:, 1] - y) - r).min() - BASE_REACH
        pen += max(0.0, dist - gap)
    half = env.params.bar_length / 2
    mid, ax = raw["bar_pos"][:2], raw["bar_mat"][:2, 0]
    a, b = mid - half * ax, mid + half * ax
    ab = b - a
    t = np.clip(((c - a) @ ab) / (ab @ ab), 0, 1)
    gap = (np.linalg.norm(a + t[:, None] * ab - c, axis=1) - r).min()
    pen += max(0.0, dist - gap)
    return -k * pen


def normalized(weights, what: str) -> np.ndarray:
    """Weights as probabilities, scaled by the largest first so huge finite weights don't overflow."""
    w = np.asarray(weights, float)
    if w.size == 0 or not np.all(np.isfinite(w)) or np.any(w < 0) or w.max() <= 0:
        raise SystemExit(f"{what}: weights must be finite, >= 0 and not all 0, got {list(weights)}")
    w = w / w.max()
    return w / w.sum()


def parse_scenes(spec: str) -> tuple[list[str], np.ndarray]:
    kinds, weights = [], []
    for part in spec.split(","):
        name, _, w = part.partition(":")
        if name not in SCENE_KINDS:
            raise SystemExit(f"unknown scene kind {name!r}; choose from {SCENE_KINDS}")
        kinds.append(name)
        weights.append(float(w) if w else 1.0)
    return kinds, normalized(weights, "--scenes")


class Reward:
    def __init__(self, a):
        self.progress, self.hold, self.bump = a.r_progress, a.r_hold, a.r_bump
        self.success, self.fail = a.r_success, a.r_fail
        self.strain, self.strain_start = a.r_strain, a.strain_start
        self.idle, self.idle_speed = a.r_idle, a.idle_speed
        self.spin, self.spin_radius = a.r_spin, a.spin_radius

    def __call__(self, prev_dist: float, info: dict, radius: float, scale: float = 1.0) -> float:
        """scale multiplies the punishments (bump, strain, fail): --penalty-ramp."""
        r = self.progress * (prev_dist - info["goal_distance"])
        vx, vy = info["bar_lin_vel"][:2]
        speed2 = vx * vx + vy * vy
        if info["goal_distance"] <= radius and speed2 <= STOP_SPEED**2:
            r += self.hold
        elif self.idle and info["goal_distance"] > radius and speed2 <= self.idle_speed**2:
            r -= self.idle
        if self.spin and info["goal_distance"] < self.spin_radius:  # turning the bar near the goal
            r -= scale * self.spin * abs(float(info["bar_ang_vel"][2]))
        if info["bumped"]:
            r -= self.bump * scale
        if self.strain:
            lim_f, lim_m = info["detach_limits"]
            peak = info["peak_wrench_norm"]  # (2, 2): |F|, |M| per wrist this decision
            load = float(max(peak[:, 0].max() / lim_f, peak[:, 1].max() / lim_m))
            r -= scale * self.strain * max(0.0, (load - self.strain_start) / (1 - self.strain_start))
        if info["outcome"] == "success":
            r += self.success
        elif info["outcome"] in ("detach", "drop", "collision"):  # collision: --contact-ends
            r -= self.fail * scale
        return r


# ------------------------------------------------------------------------------------------------
# lanes in worker processes; each lane = one env = two SB3 environments
# ------------------------------------------------------------------------------------------------


def _obs(env: TidyCarryEnv, obs: np.ndarray) -> np.ndarray:
    left = 1.0 - env.time / env.scene.time_limit_s
    return np.concatenate((obs, np.full((2, 1), left, np.float32)), axis=1)


TOUCH = np.r_[2:5, 14:26]  # obs.py: own velocity, bar linear + angular velocity, own wrist wrench
TOUCH_DIM = len(TOUCH) + 3  # + own last action
READER_WIDTH = 5  # decisions per window (0.2 s)


class Reader:
    """--reader W: a memory of the touch channel (the Reader, RUN-PLAN Stage 2) as extra input.
    Each robot gets the mean of its own touch channel (own velocity, bar motion, own wrist force
    and torque, own last action) over each of the last W windows of READER_WIDTH decisions, most
    recent first (W = 5: the last 1 s). Averaging tells a sustained push from a short bump. Zero at
    the start of a trip. Only own-frame quantities, so seat symmetry holds."""

    def __init__(self, windows: int, width: int = READER_WIDTH):
        self.windows, self.width = windows, width
        self.buf = np.zeros((windows * width, 2, TOUCH_DIM), np.float32)

    @property
    def dim(self) -> int:
        return self.windows * TOUCH_DIM

    def reset(self) -> None:
        self.buf[:] = 0.0

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        """env_obs: (2, OBS_DIM) after the decision; act: (2, 3) the actions just executed."""
        self.buf = np.roll(self.buf, 1, axis=0)
        self.buf[0] = np.concatenate((env_obs[:, TOUCH], np.clip(act, -1.0, 1.0)), axis=1)

    def features(self) -> np.ndarray:
        w = self.buf.reshape(self.windows, self.width, 2, TOUCH_DIM).mean(axis=1)
        return w.transpose(1, 0, 2).reshape(2, -1)

    def obs(self, base: np.ndarray) -> np.ndarray:
        return np.concatenate((base, self.features()), axis=1)


def policy_obs_dim(reader: int) -> int:
    return OBS_DIM + 1 + reader * TOUCH_DIM


def load_partner(path: str):
    import pickle

    from stable_baselines3 import PPO

    p = Path(path)
    vn = p.with_name(p.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if p.name.startswith("model_") else p.with_name("vecnormalize.pkl")
    with open(vn, "rb") as f:
        norm = pickle.load(f)
    norm.training = False
    return PPO.load(str(p), device="cpu"), norm


def pool_spec(a) -> list[tuple[str, str]]:
    return [tuple(x.split("=", 1)) for x in a.pool.split(",")] if a.pool else []


def scripted_spec(a) -> list[tuple[str, float]]:
    out = []
    for part in a.scripted.split(",") if a.scripted else []:
        style, _, w = part.partition(":")
        if style not in STYLES:
            raise SystemExit(f"--scripted: unknown style {style!r} (styles: {STYLES})")
        try:
            weight = float(w or 1)
        except ValueError:
            raise SystemExit(f"--scripted: weight of {style!r} is not a number: {w!r}") from None
        if not (math.isfinite(weight) and weight > 0):
            raise SystemExit(f"--scripted: weight of {style!r} must be finite and > 0, got {w!r}")
        out.append((style, weight))
    if out:
        normalized([w for _, w in out], "--scripted")
    return out


def check_partner_args(a) -> None:
    """Refuse bad partner settings in the parent, before any worker starts."""
    if a.lanes < 1:
        raise SystemExit("--lanes must be >= 1")
    if a.pool_lanes < 0 or a.scripted_lanes < 0:
        raise SystemExit("--pool-lanes and --scripted-lanes must be >= 0")
    if not (math.isfinite(a.pool_mirror) and 0.0 <= a.pool_mirror <= 1.0):
        raise SystemExit(f"--pool-mirror must be a probability in [0, 1], got {a.pool_mirror}")
    scripted_spec(a)
    if a.scripted and a.scripted_lanes < 1:
        raise SystemExit("--scripted needs --scripted-lanes K >= 1")
    if a.scripted_lanes and not a.scripted:
        raise SystemExit("--scripted-lanes needs --scripted STYLE,...")
    k_pool = min(a.pool_lanes, a.lanes) if a.pool else 0
    if a.scripted and k_pool + a.scripted_lanes > a.lanes:
        raise SystemExit(f"{k_pool} pool + {a.scripted_lanes} scripted lanes exceed --lanes "
                         f"{a.lanes}")


def lane_kind(a, lane: int) -> str:
    """'pool' for the first --pool-lanes lanes (with --pool), 'scripted' for the next
    --scripted-lanes (with --scripted), else 'self'."""
    k_pool = min(a.pool_lanes, a.lanes) if a.pool else 0
    k_script = a.scripted_lanes if a.scripted else 0
    if lane < k_pool:
        return "pool"
    return "scripted" if lane < k_pool + k_script else "self"


def _worker(conn, lane: int, args_dict: dict) -> None:
    a = argparse.Namespace(**args_dict)
    kind = lane_kind(a, lane)
    if kind == "pool":
        import torch

        torch.set_num_threads(1)
        partners = [(name, *load_partner(path)) for name, path in pool_spec(a)]
    elif kind == "scripted":
        partners = [(f"s:{style}", Scripted(style), w) for style, w in scripted_spec(a)]
    else:
        _worker_body(conn, lane, a)
        return
    _worker_body(conn, lane, a, partners)


def transitions_per_step(a) -> int:
    """PPO transitions per vec step: 2 per self-play lane, 1 per partner lane (one learner seat)."""
    return sum(1 if lane_kind(a, lane) != "self" else 2 for lane in range(a.lanes))


def _worker_body(conn, lane: int, a, partners=None) -> None:
    params = train_params(a)
    kinds, probs = parse_scenes(a.scenes)
    p_start = None
    if a.ramp_from:
        k0, p0 = parse_scenes(a.ramp_from)
        kinds = list(dict.fromkeys(kinds + k0))
        p_end = np.zeros(len(kinds))
        for k, w in zip(*parse_scenes(a.scenes), strict=True):
            p_end[kinds.index(k)] += w
        p_start = np.zeros(len(kinds))
        for k, w in zip(k0, p0, strict=True):
            p_start[kinds.index(k)] += w
        probs = p_end
    decisions = 0
    rng = np.random.default_rng([a.seed, lane])
    env = TidyCarryEnv(kinds[0], params)
    reader = Reader(a.reader) if a.reader else None
    reward = Reward(a)
    radius = params.success_radius

    seats_total = transitions_per_step(a)

    def steps_done() -> int:  # PPO transitions so far (lanes step in lockstep), = num_timesteps
        return decisions * seats_total

    def set_noise() -> None:  # wrist noise 0 -> the run's value over the first N PPO transitions
        if a.noise_ramp:  # the env draws the next observation's noise from env.params
            frac = min(1.0, steps_done() / a.noise_ramp)
            env.params = dataclasses.replace(
                params, wrist_noise_force=frac * params.wrist_noise_force,
                wrist_noise_moment=frac * params.wrist_noise_moment)

    def new_episode():
        p = probs
        if p_start is not None:
            frac = min(1.0, steps_done() / max(1, a.ramp_steps))
            p = (1 - frac) * p_start + frac * probs
        kind = kinds[rng.choice(len(kinds), p=p / p.sum())]
        env.task = task_of(kind)
        seed = int(rng.integers(0, TEST_SEED_BASE))
        set_noise()
        obs, info = env.reset(scene=make_scene(kind, seed, params))
        if reader:
            reader.reset()
        return _obs(env, obs), info["goal_distance"], kind

    def learner(base):  # what the learner sees: the base observation (+ the Reader's memory)
        return reader.obs(base) if reader else base

    prng = np.random.default_rng([a.seed, lane, 77])
    seat, partner, mirrored = 0, None, False
    scripted = bool(partners) and isinstance(partners[0][1], Scripted)
    weights = normalized([p[2] for p in partners], "--scripted") if scripted else None

    def pick():  # after new_episode(): a scripted partner draws its personality from the scene
        nonlocal seat, partner, mirrored
        if not partners:
            return
        seat = int(prng.integers(2))
        if scripted:
            partner = partners[int(prng.choice(len(partners), p=weights))]
            partner[1].reset(env, 1 - seat, prng)
            mirrored = False
        else:
            partner = partners[int(prng.integers(len(partners)))]
            mirrored = bool(a.pool_mirror) and bool(prng.random() < a.pool_mirror)

    def partner_name() -> str:
        return partner[0] + ("~m" if mirrored else "")

    def mine(o):
        o = learner(o)
        return o[seat:seat + 1] if partners else o

    obs, dist, kind = new_episode()
    pick()
    pobs = obs
    phi = clearance_potential(env, a.r_clear, a.clear_dist)
    while True:
        cmd, data = conn.recv()
        if cmd == "step":
            decisions += 1
            set_noise()
            if partners:
                if scripted:
                    pa = partner[1].act(env)[None]
                else:
                    _, pm, pn = partner
                    po = pobs[1 - seat:2 - seat]
                    pa, _ = pm.predict(pn.normalize_obs(mirror_obs(po) if mirrored else po),
                                       deterministic=True)
                    pa = mirror_action(pa) if mirrored else pa
                act = np.zeros((2, 3), np.float32)
                act[seat], act[1 - seat] = data[0], pa[0]
                data = act
            o, _, term, trunc, info = env.step(data)
            if reader:
                reader.push(o, np.asarray(data, np.float32).reshape(2, 3))
            if a.timeout_terminal and trunc:
                term, trunc = True, False
            scale = min(1.0, steps_done() / a.penalty_ramp) if a.penalty_ramp else 1.0
            r = reward(dist, info, radius, scale)
            if a.r_clear:
                phi2 = 0.0 if term else clearance_potential(env, a.r_clear, a.clear_dist)
                r += a.gamma * phi2 - phi
                phi = phi2
            dist = info["goal_distance"]
            o = _obs(env, o)
            ep = None
            if term or trunc:
                ep = {"outcome": info["outcome"], "clean": bool(info["clean"]),
                      "kind": f"{kind}@{partner_name()}" if partners else kind,
                      "time": info["time"], "bump_decisions": info["bump_decisions"]}
                final = mine(o)
                o, dist, kind = new_episode()
                pick()
                pobs = o
                phi = clearance_potential(env, a.r_clear, a.clear_dist)
                conn.send((mine(o), r, term, trunc, ep, final))
            else:
                pobs = o
                conn.send((mine(o), r, False, False, None, None))
        elif cmd == "reset":
            obs, dist, kind = new_episode()
            pick()
            pobs = obs
            phi = clearance_potential(env, a.r_clear, a.clear_dist)
            conn.send(mine(obs))
        elif cmd == "close":
            conn.close()
            return


def make_vec_env(args):
    import gymnasium as gym
    from stable_baselines3.common.vec_env.base_vec_env import VecEnv

    class LaneVecEnv(VecEnv):
        def __init__(self, n_lanes: int):
            ctx = mp.get_context("fork")
            self.conns, self.procs = [], []
            for lane in range(n_lanes):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_worker, args=(child, lane, vars(args)), daemon=True)
                p.start()
                child.close()
                self.conns.append(parent)
                self.procs.append(p)
            self.n_lanes = n_lanes
            self.seats = [1 if lane_kind(args, lane) != "self" else 2 for lane in range(n_lanes)]
            obs_space = gym.spaces.Box(-np.inf, np.inf, (policy_obs_dim(args.reader),), np.float32)
            act_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
            super().__init__(sum(self.seats), obs_space, act_space)
            self._actions = None
            self.episodes: list[dict] = []

        def reset(self):
            for c in self.conns:
                c.send(("reset", None))
            return np.concatenate([c.recv() for c in self.conns])

        def step_async(self, actions):
            acts = np.asarray(actions).reshape(-1, 3)
            cut = np.cumsum([0] + self.seats)
            self._actions = [acts[cut[i]:cut[i + 1]] for i in range(self.n_lanes)]

        def step_wait(self):
            for c, act in zip(self.conns, self._actions, strict=True):
                c.send(("step", act))
            obs, rews, dones, infos = [], [], [], []
            for c, n in zip(self.conns, self.seats, strict=True):
                o, r, term, trunc, ep, final = c.recv()
                obs.append(o)
                rews += [r] * n
                dones += [term or trunc] * n
                for i in range(n):
                    info = {}
                    if ep is not None:
                        info["terminal_observation"] = final[i]
                        info["TimeLimit.truncated"] = bool(trunc and not term)
                        if i == 0:
                            info["episode_outcome"] = ep
                            self.episodes.append(ep)
                    infos.append(info)
            return (np.concatenate(obs), np.array(rews, np.float32), np.array(dones), infos)

        def close(self):
            for c in self.conns:
                try:
                    c.send(("close", None))
                except (BrokenPipeError, OSError):
                    pass
            for p in self.procs:
                p.join(timeout=5)

        def get_attr(self, name, indices=None):
            return [None] * len(self._get_indices(indices))

        def set_attr(self, name, value, indices=None):
            pass

        def env_method(self, name, *a, indices=None, **k):
            return [None] * len(self._get_indices(indices))

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * len(self._get_indices(indices))

    return LaneVecEnv(args.lanes)


# ------------------------------------------------------------------------------------------------
# evaluation: one brain in both seats on fixed held-out scenes
# ------------------------------------------------------------------------------------------------


def eval_scenes(kind: str, n: int, params: Params, key: int = EVAL_KEY,
                scenes: str = "spec") -> list[Scene]:
    """Held-out scenes. scenes="spec": T1 / T4 / T8 / Maze in the spec's "eval" layout (the
    benchmark set). scenes="historical": the set used before spec v3 (same seeds, "train"
    layout), to rerun old results."""
    if scenes not in ("spec", "historical"):
        raise ValueError(f"scenes must be spec or historical, got {scenes!r}")
    base = TEST_SEED_BASE + key * 100_000
    layout = "eval" if kind in TASKS and scenes == "spec" else "train"
    return [make_scene(kind, base + i, params, layout) for i in range(n)]


def evaluate(model, vecnorm, kind: str, n: int, params: Params, reader: int = 0) -> list[dict]:
    rows = []
    env = TidyCarryEnv(task_of(kind), params)
    mem = Reader(reader) if reader else None
    for sc in eval_scenes(kind, n, params):
        obs, info = env.reset(scene=sc)
        if mem:
            mem.reset()
        while True:
            o = mem.obs(_obs(env, obs)) if mem else _obs(env, obs)
            o = vecnorm.normalize_obs(o) if vecnorm is not None else o
            act, _ = model.predict(o, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            if mem:
                mem.push(obs, np.clip(act, -1.0, 1.0))
            if term or trunc:
                break
        rows.append({"mode": kind, "seed": sc.seed, "outcome": info["outcome"],
                     "success": info["outcome"] == "success",
                     "clean_success": info["outcome"] == "success" and bool(info["clean"]),
                     "bump_decisions": info["bump_decisions"], "time": round(info["time"], 3),
                     "touch_count": info["touch_count"], "collision_count": info["collision_count"],
                     "contact_time": round(info["contact_time"], 3),
                     "ok25": info["goal_distance"] <= params.success_radius})
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {"trials": len(rows)}
    for k in OUTCOMES:
        out[k] = sum(r["outcome"] == k for r in rows)
    out["clean_success"] = sum(r["clean_success"] for r in rows)
    out["bumped_trips"] = sum(r["bump_decisions"] > 0 for r in rows)
    n = max(1, len(rows))
    out["mean_touch_count"] = round(sum(r["touch_count"] for r in rows) / n, 3)
    out["mean_contact_time"] = round(sum(r["contact_time"] for r in rows) / n, 3)
    ok = [r["time"] for r in rows if r["outcome"] == "success"]
    out["mean_success_time"] = round(sum(ok) / len(ok), 2) if ok else None
    return out


# ------------------------------------------------------------------------------------------------
# training
# ------------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--scenes", default="T1")
    ap.add_argument("--init-from", default="", help="warm start: model zip (+ its vecnormalize)")
    ap.add_argument("--fresh-reset", action="store_true",
                    help="warm start: reset channels constant in the source (see docstring)")
    ap.add_argument("--penalty-ramp", type=int, default=0, help="bump/strain/fail 0->full over N")
    ap.add_argument("--r-clear", type=float, default=0.0, help="clearance shaping weight")
    ap.add_argument("--clear-dist", type=float, default=0.5, help="m, shaping starts below this")
    ap.add_argument("--pool", default="", help="NAME=MODEL.zip,... frozen practice partners")
    ap.add_argument("--pool-lanes", type=int, default=0)
    ap.add_argument("--pool-mirror", type=float, default=0.0,
                    help="probability a pool trip's partner runs through the mirror")
    ap.add_argument("--scripted", default="", help="STYLE[:WEIGHT],... scripted partners")
    ap.add_argument("--scripted-lanes", type=int, default=0)
    ap.add_argument("--allow-heldout", action="store_true",
                    help="skip the held-out stranger check (never for stranger-study runs)")
    ap.add_argument("--no-norm-reward", action="store_true")
    ap.add_argument("--timeout-terminal", action="store_true")
    ap.add_argument("--ramp-from", default="", help="start mix for gradual difficulty")
    ap.add_argument("--ramp-steps", type=int, default=0)
    ap.add_argument("--twist-mode", default="free_yaw", choices=TWIST_MODES)
    ap.add_argument("--contact-ends", action="store_true",
                    help="a collision (spec v3 rule) ends training trips")
    ap.add_argument("--wrist-noise", default="0.5,0.05", help="F,M sensor noise (N, N·m)")
    ap.add_argument("--obstacle-range", default="4", help="metres, or none")
    ap.add_argument("--robot-steps", type=int, default=4_000_000)
    ap.add_argument("--lanes", type=int, default=16)
    ap.add_argument("--n-steps", type=int, default=512, help="decisions per lane per update")
    ap.add_argument("--batch-size", type=int, default=8192)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--net", default="256,256")
    ap.add_argument("--r-progress", type=float, default=2.0)
    ap.add_argument("--r-hold", type=float, default=0.05)  # only when stopped (Dec 18 fix)
    ap.add_argument("--r-bump", type=float, default=0.2)  # Dec 18: 0.05 -> 0.2
    ap.add_argument("--r-strain", type=float, default=0.0)  # 0 = off
    ap.add_argument("--strain-start", type=float, default=0.8)  # share of limit
    ap.add_argument("--r-idle", type=float, default=0.0, help="cost per stopped decision off goal")
    ap.add_argument("--idle-speed", type=float, default=STOP_SPEED, help="m/s, 'stopped' for idle")
    ap.add_argument("--r-spin", type=float, default=0.0,
                    help="cost per rad/s of bar yaw rate while the bar centre is near the goal")
    ap.add_argument("--spin-radius", type=float, default=1.0, help="m, near the goal (--r-spin)")
    ap.add_argument("--reader", type=int, default=0,
                    help="Reader memory: windows of 0.2 s of own touch history as input (5 = 1 s)")
    ap.add_argument("--noise-ramp", type=int, default=0, help="wrist noise 0->full over N steps")
    ap.add_argument("--r-success", type=float, default=10.0)
    ap.add_argument("--r-fail", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--checkpoint-every", type=int, default=1_000_000)
    ap.add_argument("--log-every", type=int, default=50_000)
    ap.add_argument("--eval-n", type=int, default=64)
    args = ap.parse_args()
    parse_scenes(args.scenes)
    if args.ramp_from:
        parse_scenes(args.ramp_from)
    if args.init_from and not Path(args.init_from).exists():
        raise SystemExit(f"--init-from {args.init_from} not found")
    check_partner_args(args)
    from lineage import check_training, seed_root

    pool = [path for _, path in pool_spec(args)]
    # --allow-heldout still records the real lineage (and any test or unknown roots met)
    trace = check_training(args.init_from, pool, allow=args.allow_heldout) \
        if (args.init_from or pool) else {"checked": True, "met": []}
    trace["root"] = trace["init_from"]["root"] if trace.get("init_from") else seed_root(vars(args))

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(args.torch_threads)
    out = Path(args.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "cmd.txt").write_text(" ".join(sys.argv) + "\n" + json.dumps(vars(args), indent=1))
    (out / "lineage.json").write_text(json.dumps(trace, indent=1))

    venv = VecNormalize(make_vec_env(args), norm_obs=True, norm_reward=not args.no_norm_reward,
                        gamma=args.gamma)
    fresh = None
    if args.init_from:
        import pickle
        src = Path(args.init_from)
        vn_src = src.with_name(src.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
            if src.name.startswith("model_") else src.with_name("vecnormalize.pkl")
        with open(vn_src, "rb") as f:
            old = pickle.load(f)
        fresh = np.where(old.obs_rms.var < 1e-6)[0] if args.fresh_reset else np.zeros(0, int)
        old.obs_rms.mean[fresh], old.obs_rms.var[fresh] = 0.0, 1.0
        n_old, n_new = old.obs_rms.mean.shape[0], policy_obs_dim(args.reader)
        if n_old < n_new:  # e.g. adding the Reader to a model without one: new inputs start silent
            old.obs_rms.mean = np.concatenate((old.obs_rms.mean, np.zeros(n_new - n_old)))
            old.obs_rms.var = np.concatenate((old.obs_rms.var, np.ones(n_new - n_old)))
        old.obs_rms.count = min(old.obs_rms.count, 1e4)
        old.ret_rms.count = min(old.ret_rms.count, 1e4)
        venv.obs_rms, venv.ret_rms = old.obs_rms, old.ret_rms
    model = PPO("MlpPolicy", venv, n_steps=args.n_steps, batch_size=args.batch_size,
                n_epochs=args.epochs, learning_rate=args.lr, gamma=args.gamma,
                gae_lambda=args.gae_lambda, ent_coef=args.ent_coef, seed=args.seed, verbose=0,
                policy_kwargs={"net_arch": [int(x) for x in args.net.split(",")]})
    if args.init_from:
        from stable_baselines3.common.save_util import load_from_zip_file
        _, saved, _ = load_from_zip_file(str(args.init_from), device="cpu")
        state = saved["policy"]
        widened = []
        for key, w in model.policy.state_dict().items():
            if key in state and state[key].shape != w.shape:  # first layers: old inputs + zeros
                assert key.endswith("0.weight") and state[key].shape[0] == w.shape[0], key
                pad = torch.zeros(w.shape[0], w.shape[1] - state[key].shape[1])
                state[key] = torch.cat((state[key], pad), dim=1)
                widened.append(key)
        if widened:
            model.policy.load_state_dict(state)
            print(f"warm start widened {widened} to {policy_obs_dim(args.reader)} inputs")
        else:
            model.set_parameters(str(args.init_from), exact_match=True, device="cpu")
        with torch.no_grad():
            for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
                net[0].weight[:, fresh] = 0.0
        print(f"warm start from {args.init_from}: {len(fresh)} fresh channels {fresh.tolist()}")
    model.set_logger(configure(str(out), ["csv"]))
    start = time.time()

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_log, self.next_ckpt, self.seen = args.log_every, args.checkpoint_every, 0

        def _on_step(self) -> bool:
            n = self.num_timesteps
            if n >= self.next_log:
                self.next_log += args.log_every
                eps = venv.venv.episodes[self.seen:]
                self.seen = len(venv.venv.episodes)
                row = {"robot_steps": n, "elapsed_s": round(time.time() - start, 1),
                       "episodes": len(eps)}
                for k in OUTCOMES:
                    row[k] = sum(e["outcome"] == k for e in eps)
                row["clean_success"] = sum(e["outcome"] == "success" and e["clean"] for e in eps)
                row["bumped"] = sum(e["bump_decisions"] > 0 for e in eps)
                row["by_kind"] = {k: [sum(e["kind"] == k for e in eps),
                                      sum(e["kind"] == k and e["outcome"] == "success"
                                          for e in eps)]
                                  for k in sorted({e["kind"] for e in eps})}
                with open(out / "outcomes.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if n >= self.next_ckpt:
                self.next_ckpt += args.checkpoint_every
                model.save(out / "checkpoints" / f"model_{n}_steps.zip")
                venv.save(str(out / "checkpoints" / f"vecnormalize_{n}_steps.pkl"))
            return True

    model.learn(total_timesteps=args.robot_steps, callback=Log())
    model.save(out / "model.zip")
    venv.save(str(out / "vecnormalize.pkl"))
    venv.training = False

    params = run_params(vars(args), "spec")
    report = {"rows": [], "summary": {}}
    for kind in eval_kinds(args.scenes):
        rows = evaluate(model, venv, kind, args.eval_n, params, args.reader)
        report["rows"] += rows
        report["summary"][kind] = summarize(rows)
    (out / "eval.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"]))
    venv.close()


if __name__ == "__main__":
    main()
