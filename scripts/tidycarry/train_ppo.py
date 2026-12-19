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

Adaptive robots (Stage 2: lead or follow by feel; the earlier robots are "normal"):
--reader W adds W windows of 0.2 s of the robot's own touch history; --reader-long L adds L windows
of 1 s after them (5 = the last 5 s). --guess-coef C adds the guess head (guess.py): the robot also
predicts its partner's mean action over the next --guess-ahead decisions (25 = 1 s), trained as an
extra phase after each PPO update; never an input. --self-mirror P: in a self-play lane, with
probability P per trip one seat (random) plays through the mirror, so the robot meets itself with
every left-right habit flipped; its trips count under "<kind>~m". A pool partner with a Reader
gets its own memory (in its own, possibly mirrored, frame).

Exploration noise: the policy draws each action from a Gaussian around its mean action with one
learned standard deviation per action (forward, left, turn). --std-set F,L,T sets the three
standard deviations (not logs) once, after any warm start. --std-max S holds every one at or below S
whenever the lanes act: at start, before each guess phase and at the end of each update. Both take
standard deviations in [1e-3, 100]. Both leave the mean action of the policy they are applied to
unchanged, so a frozen model gives the same deterministic trips with and without them; a run
trained with them collects different rollouts and so can learn a different policy. progress.csv
gets train/std_forward, train/std_left and train/std_turn in every row: the noise the lanes acted
with in the rollout of that row.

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

Speed (docs/unified-env/v3/SPEED.md): a lane's trips are defined in one place, `Lane`; the two
vec envs only differ in how lanes are run. --vec-env fast (default, fast_vec.py): --workers
processes hold several lanes each (default: one per allowed core, less one for the trainer; pick
--lanes as a multiple), shared memory, polling instead of sleeping (--spin-ms), the next trips'
scenes built ahead in spare moments (--prefetch). --vec-env pipe: one process and pipe per lane, as
before 2026-12-19. Both give the same numbers for the same arguments. --torch-threads is the PPO
update's thread count, --collect-threads (default 1) the one used while collecting. progress.csv
gets speed/* columns (seconds collecting, updating, waiting for the lanes, per rollout).

Writes into --output-dir: cmd.txt (arguments), progress.csv (SB3 logger), outcomes.jsonl (one row
per --log-every robot steps: episodes and outcome counts since the last row, the run board reads
it), checkpoints/model_<steps>_steps.zip + vecnormalize_<steps>_steps.pkl, model.zip +
vecnormalize.pkl at the end, and eval.json (self-play on fixed held-out scenes, both seat orders
are the same brain so one order is enough).

    python scripts/tidycarry/train_ppo.py --output-dir runs/x --scenes empty-short
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import multiprocessing as mp
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.mirror import (  # noqa: E402
    ACTION_SIGN,
    OBS_SIGN,
    mirror_action,
    mirror_obs,
)
from who_leads.envs.tidycarry.obs import OBS_DIM  # noqa: E402
from who_leads.envs.tidycarry.params import TWIST_MODES, Params  # noqa: E402
from who_leads.envs.tidycarry.partners import STYLES, Scripted  # noqa: E402
from who_leads.envs.tidycarry.scene import (  # noqa: E402
    _TASK_CODE,
    TASKS,
    TEST_SEED_BASE,
    Scene,
    Shape,
    sample_scene,
    scene_from_seed,
    scene_from_seed_steps,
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


def make_scene_steps(kind: str, seed: int, params: Params):
    """`make_scene` (training layout) in slices: a generator that returns the same scene. Only
    the exam-like kinds have work worth slicing (their route check, scene.route_steps)."""
    if kind in EXAM_LIKE:
        return (yield from scene_from_seed_steps(kind[:-1], seed, params, "eval"))
    return make_scene(kind, seed, params)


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
    """Weights as probabilities, scaled by the largest first so huge weights cannot overflow."""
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
            over = (load - self.strain_start) / (1 - self.strain_start)
            r -= scale * self.strain * max(0.0, over)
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
TOUCH_SIGN = np.concatenate((OBS_SIGN[TOUCH], ACTION_SIGN))  # the mirror of one touch row
READER_WIDTH = 5  # decisions per short window (0.2 s)
LONG_WIDTH = 25  # decisions per long window (1 s)


class Reader:
    """--reader W [--reader-long L]: a memory of the touch channel (the Reader, RUN-PLAN Stage 2)
    as extra input. Each robot gets the mean of its own touch channel (own velocity, bar motion,
    own wrist force and torque, own last action) over each of the last W short windows of
    READER_WIDTH decisions (W = 5: the last 1 s), then over each of the last L long windows of
    LONG_WIDTH decisions (L = 5: the last 5 s, 1 s per window), most recent first. Averaging tells
    a sustained push from a short bump; the long windows hold a push that lasts seconds. Zero at
    the start of a trip. Only own-frame quantities, so seat symmetry holds."""

    def __init__(self, windows: int, width: int = READER_WIDTH, long: int = 0,
                 long_width: int = LONG_WIDTH):
        self.windows, self.width, self.long, self.long_width = windows, width, long, long_width
        self.buf = np.zeros((max(windows * width, long * long_width, 1), 2, TOUCH_DIM), np.float32)

    @property
    def n_windows(self) -> int:
        return self.windows + self.long

    @property
    def dim(self) -> int:
        return self.n_windows * TOUCH_DIM

    def reset(self) -> None:
        self.buf[:] = 0.0

    def push(self, env_obs: np.ndarray, act: np.ndarray) -> None:
        """env_obs: (2, OBS_DIM) after the decision; act: (2, 3) the actions just executed."""
        self.buf = np.roll(self.buf, 1, axis=0)
        self.buf[0] = np.concatenate((env_obs[:, TOUCH], np.clip(act, -1.0, 1.0)), axis=1)

    def _means(self, n: int, width: int) -> np.ndarray:  # (2, n * TOUCH_DIM)
        w = self.buf[:n * width].reshape(n, width, 2, TOUCH_DIM).mean(axis=1)
        return w.transpose(1, 0, 2).reshape(2, -1)

    def features(self) -> np.ndarray:
        return np.concatenate((self._means(self.windows, self.width),
                               self._means(self.long, self.long_width)), axis=1)

    def obs(self, base: np.ndarray) -> np.ndarray:
        return np.concatenate((base, self.features()), axis=1)


def make_reader(cfg) -> Reader | None:
    """The Reader a run's config asks for (dict or argparse namespace), or None."""
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    w, long = int(cfg.get("reader") or 0), int(cfg.get("reader_long") or 0)
    return Reader(w, long=long) if (w or long) else None


def policy_obs_dim(reader: int, reader_long: int = 0) -> int:
    return OBS_DIM + 1 + (reader + reader_long) * TOUCH_DIM


def mirror_policy_obs(x: np.ndarray) -> np.ndarray:
    """Mirror a learner input row (base observation, time left, Reader windows): what the same
    robot would see in the mirrored world. The Reader holds window means of own-frame touch rows,
    so each window mirrors like one touch row."""
    out = mirror_obs(x)
    n = (out.shape[-1] - OBS_DIM - 1) // TOUCH_DIM
    out[..., OBS_DIM + 1:] *= np.tile(TOUCH_SIGN, n)
    return out


PARTNER_FRAME = np.array((-1.0, -1.0, 1.0), np.float32)  # partner's bar frame -> mine (x, y flip)


def partner_in_my_frame(partner_act: np.ndarray, mirrored: bool = False) -> np.ndarray:
    """The partner's executed (forward, left, turn) seen in my bar frame (x toward the partner):
    both frames share the bar, the partner's x and y point the other way, the turn is the same.
    Through the mirror (my seat mirrored) left and turn also flip."""
    v = np.clip(partner_act, -1.0, 1.0) * PARTNER_FRAME
    return v * ACTION_SIGN if mirrored else v


def run_cfg(model_path: str | Path) -> dict | None:
    """The training config (cmd.txt) of the run a model file belongs to, or None."""
    p = Path(model_path)
    cmd = (p.parent.parent if p.parent.name == "checkpoints" else p.parent) / "cmd.txt"
    return json.loads(cmd.read_text().split("\n", 1)[1]) if cmd.exists() else None


def reader_layout(cfg) -> tuple[int, int]:
    """(short windows, long windows) of a config (dict or namespace)."""
    cfg = cfg if isinstance(cfg, dict) else vars(cfg)
    return int(cfg.get("reader") or 0), int(cfg.get("reader_long") or 0)


def input_map(src: tuple[int, int], new: tuple[int, int]) -> np.ndarray:
    """Where each input of a model with Reader layout `src` (short, long windows) sits in layout
    `new`: the base observation and time stay, short window i stays short window i, long window j
    stays long window j. New windows are extra inputs (start silent, so the warm-started robot acts
    exactly as before). Refuses a layout that drops windows."""
    if new[0] < src[0] or new[1] < src[1]:
        raise SystemExit(f"warm start: Reader layout {src} (short, long windows) cannot become "
                         f"{new}: windows would be dropped or relabelled")
    base = OBS_DIM + 1

    def win(start: int, k: int) -> list[int]:
        return list(range(start + k * TOUCH_DIM, start + (k + 1) * TOUCH_DIM))

    idx = list(range(base))
    for k in range(src[0]):
        idx += win(base, k)
    for k in range(src[1]):
        idx += win(base + new[0] * TOUCH_DIM, k)
    return np.array(idx, int)


def load_partner(path: str):
    import pickle

    from stable_baselines3 import PPO

    p = Path(path)
    vn = p.with_name(p.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if p.name.startswith("model_") else p.with_name("vecnormalize.pkl")
    with open(vn, "rb") as f:
        norm = pickle.load(f)
    norm.training = False
    return PPO.load(str(p), device="cpu"), norm, make_reader(run_cfg(p) or {})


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


def check_speed_args(a) -> None:
    """Refuse bad fast-lane settings in the parent, before run files or workers exist."""
    if getattr(a, "workers", 0) < 0 or getattr(a, "prefetch", 0) < 0:
        raise SystemExit("--workers and --prefetch must be >= 0")
    if getattr(a, "collect_threads", 1) < 1 or getattr(a, "torch_threads", 1) < 1:
        raise SystemExit("--collect-threads and --torch-threads must be >= 1")
    spin = getattr(a, "spin_ms", 0.0)
    if not (math.isfinite(spin) and spin >= 0.0):
        raise SystemExit(f"--spin-ms must be finite and >= 0, got {spin}")


def check_adaptive_args(a) -> None:
    """Refuse bad Reader and guess settings in the parent, before any worker starts."""
    if getattr(a, "reader", 0) < 0 or getattr(a, "reader_long", 0) < 0:
        raise SystemExit("--reader and --reader-long must be >= 0 windows")
    coef = getattr(a, "guess_coef", 0.0)
    if not (math.isfinite(coef) and coef >= 0.0):
        raise SystemExit(f"--guess-coef must be finite and >= 0, got {coef}")
    cap = getattr(a, "warm_norm_count", 0.0)
    if not (math.isfinite(cap) and cap >= 0.0):
        raise SystemExit(f"--warm-norm-count must be finite and >= 0, got {cap}")
    clone = getattr(a, "guess_clone", 1.0)
    if not (math.isfinite(clone) and clone >= 0.0):
        raise SystemExit(f"--guess-clone must be finite and >= 0, got {clone}")
    if getattr(a, "guess_ahead", 25) < 1:
        raise SystemExit(f"--guess-ahead must be >= 1 decision, got {a.guess_ahead}")
    std_args(a)


ACTION_NAMES = ("forward", "left", "turn")


STD_RANGE = (1e-3, 100.0)  # standard deviations the flags accept (float32 keeps them > 0, finite)


def std_args(a) -> tuple[list[float] | None, float | None]:
    """(--std-set as three standard deviations, --std-max), None when not given. Refuses bad
    values."""
    lo, hi = STD_RANGE
    spec, cap = getattr(a, "std_set", ""), getattr(a, "std_max", None)
    stds = None
    if spec:
        try:
            stds = [float(x) for x in str(spec).split(",")]
        except ValueError:
            stds = []
        if len(stds) != 3 or not all(lo <= x <= hi for x in stds):
            raise SystemExit(f"--std-set must be F,L,T: three standard deviations in [{lo:g}, "
                             f"{hi:g}], got {spec!r}")
    if cap is not None and not lo <= cap <= hi:
        raise SystemExit(f"--std-max must be a standard deviation in [{lo:g}, {hi:g}], got {cap}")
    return stds, cap


def clamp_std(policy, cap: float | None) -> None:
    """--std-max: every standard deviation of `policy` at or below `cap` (the mean is untouched)."""
    if cap is None:
        return
    import torch

    with torch.no_grad():
        policy.log_std.clamp_(max=math.log(cap))


def apply_std_args(model, a) -> None:
    """At start, after any warm start: --std-set, then --std-max."""
    import torch

    stds, cap = std_args(a)
    if stds is not None:
        log_std = model.policy.log_std
        with torch.no_grad():
            log_std.copy_(torch.log(torch.as_tensor(stds, dtype=log_std.dtype)))
    clamp_std(model.policy, cap)


def std_bounded(cls, cap: float):
    """`cls` (PPO or GuessPPO) that holds the noise at or below `cap` (--std-max). Two clamps:
    - after train(): the end of the whole update (GuessPPO runs its guess phase inside train()),
      so the lanes never act with more noise than `cap`;
    - at the start of the guess phase: the phase takes the policy as it finds it as the reference
      its clone term holds, so the reference must already be inside the cap.
    Only the training loop changes; saved models are plain."""

    class StdBounded(cls):
        def train(self) -> None:
            super().train()
            clamp_std(self.policy, cap)

        def train_guess(self) -> dict:  # GuessPPO only: called inside train(), after the update
            clamp_std(self.policy, cap)
            return super().train_guess()

    return StdBounded


def check_output_dir(a) -> None:
    """Refuse an output folder that is the run folder of the warm start or of a pool partner:
    the new run would overwrite the model, normalizer and cmd.txt it starts from (and its lineage
    would point at itself)."""
    out = Path(a.output_dir).resolve()
    sources = ([a.init_from] if a.init_from else []) + [path for _, path in pool_spec(a)]
    for src in sources:
        runs = set()
        for p in (Path(src), Path(src).resolve()):  # as spelled, and the file a symlink points at
            runs.add((p.parent.parent if p.parent.name == "checkpoints" else p.parent).resolve())
        if out in runs:
            raise SystemExit(f"--output-dir {a.output_dir} is the run folder of {src}; train into "
                             "a new folder (the source run stays untouched)")


def check_partner_args(a) -> None:
    """Refuse bad partner settings in the parent, before any worker starts."""
    check_adaptive_args(a)
    check_speed_args(a)
    if a.lanes < 1:
        raise SystemExit("--lanes must be >= 1")
    if a.pool_lanes < 0 or a.scripted_lanes < 0:
        raise SystemExit("--pool-lanes and --scripted-lanes must be >= 0")
    for flag in ("pool_mirror", "self_mirror"):
        x = getattr(a, flag, 0.0)
        if not (math.isfinite(x) and 0.0 <= x <= 1.0):
            raise SystemExit(f"--{flag.replace('_', '-')} must be a probability in [0, 1], got {x}")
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


def transitions_per_step(a) -> int:
    """PPO transitions per vec step: 2 per self-play lane, 1 per partner lane (one learner seat)."""
    return sum(1 if lane_kind(a, lane) != "self" else 2 for lane in range(a.lanes))


class FrozenPartner:
    """A frozen pool partner's action for one observation row: the numbers of
    `model.predict(norm.normalize_obs(row), deterministic=True)` (SB3), computed with the policy's
    own layers. Only for the exact layer types train_ppo builds (MlpPolicy or GuessPolicy, a plain
    flatten feature extractor over a flat Box, a diagonal Gaussian action, no squashing), and only
    if it also matches `predict` on sample rows; any other policy keeps using `predict`."""

    def __init__(self, model, norm):
        import torch

        self.torch, self.model, self.norm = torch, model, norm
        pol = model.policy
        self.direct = False
        try:
            if not self.known_layout(pol):
                return
            self.actor, self.head = pol.mlp_extractor.policy_net, pol.action_net
            self.low, self.high = pol.action_space.low, pol.action_space.high
            self.mean, self.clip = norm.obs_rms.mean, norm.clip_obs
            self.scale = np.sqrt(norm.obs_rms.var + norm.epsilon)
            rng = np.random.default_rng(0)
            rows = self.mean + rng.normal(size=(8, len(self.mean))) * np.sqrt(norm.obs_rms.var)
            rows = np.concatenate((rows, np.zeros((1, len(self.mean))))).astype(np.float32)
            pol.set_training_mode(False)
            self.direct = bool(norm.norm_obs) and all(
                np.array_equal(self._direct(r[None]), self._predict(r[None])) for r in rows)
        except Exception:  # an unusual policy: keep SB3's own path
            self.direct = False

    @staticmethod
    def known_layout(pol) -> bool:
        """True only for the exact policy structure `_direct` reproduces: obs -> flatten (no-op on a
        flat Box) -> actor MLP -> action_net -> clip. Subclasses or custom extractors are refused
        by type, not by sampling, since a sample cannot prove equality on every input."""
        import gymnasium as gym
        from stable_baselines3.common.distributions import DiagGaussianDistribution
        from stable_baselines3.common.policies import ActorCriticPolicy
        from stable_baselines3.common.torch_layers import FlattenExtractor

        from who_leads.envs.tidycarry.guess import GuessPolicy

        extractors = {pol.features_extractor, getattr(pol, "pi_features_extractor", None)}
        return (type(pol) in (ActorCriticPolicy, GuessPolicy)
                and all(type(e) is FlattenExtractor for e in extractors)
                and type(pol.action_dist) is DiagGaussianDistribution
                and not pol.squash_output
                and isinstance(pol.observation_space, gym.spaces.Box)
                and len(pol.observation_space.shape) == 1
                and isinstance(pol.action_space, gym.spaces.Box))

    def _predict(self, row: np.ndarray) -> np.ndarray:
        return self.model.predict(self.norm.normalize_obs(row), deterministic=True)[0]

    def _direct(self, row: np.ndarray) -> np.ndarray:
        x = np.clip((row - self.mean) / self.scale, -self.clip, self.clip).astype(np.float32)
        with self.torch.no_grad():
            out = self.head(self.actor(self.torch.as_tensor(x))).numpy()
        return np.clip(out, self.low, self.high)

    def act(self, row: np.ndarray) -> np.ndarray:
        """row: (1, inputs) float32, the partner's own view. Returns (1, 3) float32."""
        return self._direct(row) if self.direct else self._predict(row)


def load_pool(a) -> list[tuple]:
    """(name, FrozenPartner, Reader config) of every --pool partner, loaded once per worker."""
    out = []
    for name, path in pool_spec(a):
        model, norm, _ = load_partner(path)
        out.append((name, FrozenPartner(model, norm), run_cfg(path) or {}))
    return out


def lane_partners(a, lane: int, pool: list[tuple] | None):
    """A lane's partners: its own state (a pool partner's Reader, a scripted partner's
    personality) on the worker's shared models."""
    kind = lane_kind(a, lane)
    if kind == "pool":
        return [(name, actor, make_reader(cfg)) for name, actor, cfg in pool]
    if kind == "scripted":
        return [(f"s:{style}", Scripted(style), w) for style, w in scripted_spec(a)]
    return None


class Lane:
    """One lane: one env, its scene and partner draws, the learner's Reader, the reward and the
    guess targets. The one place where a lane's trips are defined: both vec envs drive it (the
    pipe worker `_worker_body` and the fast workers of fast_vec.py), so a change here changes
    both. `reset()` returns the learner's first observations; `step(actions)` returns (obs,
    reward, terminated, truncated, trip record, final obs, guess targets).

    partners: None (self-play, two learner seats), [(name, FrozenPartner, Reader | None), ...]
    (a pool lane) or [(name, Scripted, weight), ...] (a scripted lane); `lane_partners` builds
    them. ahead: trips to look ahead for scenes worth building early (`_plan`, `prefetch`); it
    never changes what a trip is.

    The order of every random draw and env call is the one of the worker loop before the speed
    work (commit fdd3e59); tests/test_tidycarry_speed.py keeps that loop and compares every
    number."""

    def __init__(self, a, lane: int, partners=None, ahead: int = 0):
        self.a, self.lane, self.partners, self.ahead = a, lane, partners, ahead
        self.params = train_params(a)
        kinds, probs = parse_scenes(a.scenes)
        self.p_start = None
        if a.ramp_from:
            k0, p0 = parse_scenes(a.ramp_from)
            kinds = list(dict.fromkeys(kinds + k0))
            p_end = np.zeros(len(kinds))
            for k, w in zip(*parse_scenes(a.scenes), strict=True):
                p_end[kinds.index(k)] += w
            self.p_start = np.zeros(len(kinds))
            for k, w in zip(k0, p0, strict=True):
                self.p_start[kinds.index(k)] += w
            probs = p_end
        self.kinds, self.probs = kinds, probs
        self.decisions = 0
        self.rng = np.random.default_rng([a.seed, lane])
        self.env = TidyCarryEnv(kinds[0], self.params)
        self.reader = make_reader(a)
        self.reward = Reward(a)
        self.radius = self.params.success_radius
        self.seats_total = transitions_per_step(a)
        self.prng = np.random.default_rng([a.seed, lane, 77])
        self.seat, self.partner, self.mirrored = 0, None, False
        self.flip = None  # self-play: the seat that plays this trip through the mirror
        self.self_mirror = getattr(a, "self_mirror", 0.0)
        self.scripted = bool(partners) and isinstance(partners[0][1], Scripted)
        self.weights = (normalized([p[2] for p in partners], "--scripted")
                        if self.scripted else None)
        self.jobs: dict = {}  # (kind, seed) -> the scene of a coming trip, or its unfinished build
        self.misses = 0  # trips whose scene was not ready (built on the spot)
        self._begin()

    # -- trips ------------------------------------------------------------------------------------

    def steps_done(self) -> int:  # PPO transitions so far (lanes step in lockstep)
        return self.decisions * self.seats_total

    def _set_noise(self) -> None:  # wrist noise 0 -> the run's value over the first N transitions
        a = self.a
        if a.noise_ramp:
            frac = min(1.0, self.steps_done() / a.noise_ramp)
            self.env.params = dataclasses.replace(
                self.params, wrist_noise_force=frac * self.params.wrist_noise_force,
                wrist_noise_moment=frac * self.params.wrist_noise_moment)

    def _draw(self, rng: np.random.Generator) -> tuple[str, int]:
        """One trip's scene kind and seed from `rng`, with the mix of kinds as it is now."""
        p = self.probs
        if self.p_start is not None:
            frac = min(1.0, self.steps_done() / max(1, self.a.ramp_steps))
            p = (1 - frac) * self.p_start + frac * self.probs
        kind = self.kinds[rng.choice(len(self.kinds), p=p / p.sum())]
        return kind, int(rng.integers(0, TEST_SEED_BASE))

    def _scene(self, kind: str, seed: int) -> Scene:
        job = self.jobs.get((kind, seed))
        if isinstance(job, Scene):
            return job
        self.misses += kind in EXAM_LIKE
        if job is None:
            return make_scene(kind, seed, self.params)
        while True:  # started but not finished: finish it now
            try:
                next(job)
            except StopIteration as done:
                return done.value

    def _plan(self) -> None:
        """Look `ahead` trips ahead on a copy of the scene stream and queue the scenes worth
        building early (the kinds with a route check)."""
        if not self.ahead:
            return
        peek, want = copy.deepcopy(self.rng), {}
        for _ in range(self.ahead):
            key = self._draw(peek)
            if key[0] in EXAM_LIKE and key not in want:
                want[key] = self.jobs.get(key) or make_scene_steps(*key, self.params)
        self.jobs = want

    def prefetch(self, depth: int) -> bool:
        """Do one slice of work on the scene `depth` trips ahead; False if it needs none."""
        if depth >= len(self.jobs):
            return False
        key = list(self.jobs)[depth]
        job = self.jobs[key]
        if isinstance(job, Scene):
            return False
        try:
            next(job)
        except StopIteration as done:
            self.jobs[key] = done.value
        return True

    def _new_episode(self):
        kind, seed = self._draw(self.rng)
        env = self.env
        env.task = task_of(kind)
        self._set_noise()
        obs, info = env.reset(scene=self._scene(kind, seed))
        self._plan()
        if self.reader:
            self.reader.reset()
        for p in self.partners or ():
            if not self.scripted and p[2] is not None:  # a pool partner's own Reader
                p[2].reset()
        return _obs(env, obs), info["goal_distance"], kind

    def _pick(self) -> None:  # after _new_episode(): a scripted partner draws from the scene
        prng, partners = self.prng, self.partners
        if not partners:
            self.flip = (int(prng.integers(2))
                         if self.self_mirror and prng.random() < self.self_mirror else None)
            return
        self.seat = int(prng.integers(2))
        if self.scripted:
            self.partner = partners[int(prng.choice(len(partners), p=self.weights))]
            self.partner[1].reset(self.env, 1 - self.seat, prng)
            self.mirrored = False
        else:
            self.partner = partners[int(prng.integers(len(partners)))]
            self.mirrored = bool(self.a.pool_mirror) and bool(prng.random() < self.a.pool_mirror)

    def _begin(self) -> np.ndarray:
        obs, self.dist, self.kind = self._new_episode()
        self._pick()
        self.pobs = obs
        self.phi = clearance_potential(self.env, self.a.r_clear, self.a.clear_dist)
        return obs

    def _trip_name(self) -> str:
        if self.partners:
            return f"{self.kind}@{self.partner[0]}{'~m' if self.mirrored else ''}"
        return f"{self.kind}~m" if self.flip is not None else self.kind

    def _mine(self, o: np.ndarray) -> np.ndarray:
        o = np.array(self.reader.obs(o) if self.reader else o, np.float32)
        if self.partners:
            return o[self.seat:self.seat + 1]
        if self.flip is not None:
            o[self.flip] = mirror_policy_obs(o[self.flip])
        return o

    def _guess_targets(self, act: np.ndarray) -> np.ndarray:
        if self.partners:
            return partner_in_my_frame(act[1 - self.seat])[None]
        return np.stack([partner_in_my_frame(act[1 - i], self.flip == i) for i in range(2)])

    # -- the two commands -------------------------------------------------------------------------

    def reset(self) -> np.ndarray:
        return self._mine(self._begin())

    def step(self, data: np.ndarray):
        a, env, partners, seat = self.a, self.env, self.partners, self.seat
        self.decisions += 1
        self._set_noise()
        if partners:
            if self.scripted:
                pa = self.partner[1].act(env)[None]
            else:
                _, actor, memory = self.partner
                po = mirror_obs(self.pobs) if self.mirrored else self.pobs  # the partner's view
                po = memory.obs(po) if memory else po
                pa = actor.act(po[1 - seat:2 - seat])
                pa = mirror_action(pa) if self.mirrored else pa
            act = np.zeros((2, 3), np.float32)
            act[seat], act[1 - seat] = data[0], pa[0]
            data = act
        else:
            data = np.array(data, np.float32).reshape(2, 3)
            if self.flip is not None:  # that seat chose its action in the mirrored world
                data[self.flip] = mirror_action(data[self.flip])
        o, _, term, trunc, info = env.step(data)
        guess = self._guess_targets(data)
        if self.reader:
            self.reader.push(o, data)
        if partners and not self.scripted and self.partner[2] is not None:  # in its own frame
            v = mirror_obs(o) if self.mirrored else o
            self.partner[2].push(
                v, np.stack([mirror_action(x) for x in data]) if self.mirrored else data)
        if a.timeout_terminal and trunc:
            term, trunc = True, False
        scale = min(1.0, self.steps_done() / a.penalty_ramp) if a.penalty_ramp else 1.0
        r = self.reward(self.dist, info, self.radius, scale)
        if a.r_clear:
            phi2 = 0.0 if term else clearance_potential(env, a.r_clear, a.clear_dist)
            r += a.gamma * phi2 - self.phi
            self.phi = phi2
        self.dist = info["goal_distance"]
        o = _obs(env, o)
        if term or trunc:
            ep = {"outcome": info["outcome"], "clean": bool(info["clean"]),
                  "kind": self._trip_name(),
                  "time": info["time"], "bump_decisions": info["bump_decisions"]}
            final = self._mine(o)
            return self._mine(self._begin()), r, term, trunc, ep, final, guess
        self.pobs = o
        return self._mine(o), r, False, False, None, None, guess


def _worker(conn, lane: int, args_dict: dict) -> None:
    a = argparse.Namespace(**args_dict)
    pool = None
    if lane_kind(a, lane) == "pool":
        import torch

        torch.set_num_threads(1)
        pool = load_pool(a)
    _worker_body(conn, lane, a, lane_partners(a, lane, pool))


def _worker_body(conn, lane: int, a, partners=None) -> None:
    """One lane behind a pipe (`--vec-env pipe`): answer "step" and "reset" from its Lane."""
    ln = Lane(a, lane, partners)
    while True:
        cmd, data = conn.recv()
        if cmd == "step":
            conn.send(ln.step(data))
        elif cmd == "reset":
            conn.send(ln.reset())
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
            obs_space = gym.spaces.Box(-np.inf, np.inf,
                                       (policy_obs_dim(args.reader, args.reader_long),), np.float32)
            act_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)
            super().__init__(sum(self.seats), obs_space, act_space)
            self._actions = None
            self.episodes: list[dict] = []
            # the guess head's data: per vec step, each learner seat's partner action (own frame)
            # and whether the trip ended; one rollout's worth (guess.GuessPPO reads it)
            self.guess_log: deque = deque(maxlen=args.n_steps)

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
            obs, rews, dones, infos, guess = [], [], [], [], []
            for c, n in zip(self.conns, self.seats, strict=True):
                o, r, term, trunc, ep, final, g = c.recv()
                obs.append(o)
                guess.append(g)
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
            self.guess_log.append((np.concatenate(guess), np.array(dones)))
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

    class FastVecEnv(VecEnv):
        """The fast lanes (fast_vec.py) as an SB3 vec env: the same data as LaneVecEnv."""

        def __init__(self):
            from fast_vec import FastLanes

            self.lanes = FastLanes(args, workers=args.workers, ahead=args.prefetch,
                                   spin_ms=args.spin_ms, pause_every=args.n_steps)
            obs_space = gym.spaces.Box(-np.inf, np.inf,
                                       (policy_obs_dim(args.reader, args.reader_long),), np.float32)
            super().__init__(self.lanes.n_seats, obs_space,
                             gym.spaces.Box(-1.0, 1.0, (3,), np.float32))
            self._actions = None
            self.episodes = self.lanes.episodes
            self.guess_log: deque = deque(maxlen=args.n_steps)

        def reset(self):
            return self.lanes.reset()

        def step_async(self, actions):
            self._actions = actions

        def step_wait(self):
            obs, rews, dones, infos, guess = self.lanes.step(self._actions)
            self.guess_log.append((guess, dones.copy()))
            return obs, rews, dones, infos

        def close(self):
            self.lanes.close()

        def get_attr(self, name, indices=None):
            return [None] * len(self._get_indices(indices))

        def set_attr(self, name, value, indices=None):
            pass

        def env_method(self, name, *a, indices=None, **k):
            return [None] * len(self._get_indices(indices))

        def env_is_wrapped(self, wrapper_class, indices=None):
            return [False] * len(self._get_indices(indices))

    if getattr(args, "vec_env", "fast") == "pipe":
        return LaneVecEnv(args.lanes)
    return FastVecEnv()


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


def warm_start_normalizer(args) -> dict:
    """Load --init-from's normalizer and map its inputs to this run's Reader layout (input_map).
    Returns {"norm", "imap", "fresh", "n_old", "n_new"} for warm_start_policy."""
    import pickle

    src = Path(args.init_from)
    vn_src = src.with_name(src.name.replace("model_", "vecnormalize_")).with_suffix(".pkl") \
        if src.name.startswith("model_") else src.with_name("vecnormalize.pkl")
    with open(vn_src, "rb") as f:
        old = pickle.load(f)
    fresh = np.where(old.obs_rms.var < 1e-6)[0] if args.fresh_reset else np.zeros(0, int)
    old.obs_rms.mean[fresh], old.obs_rms.var[fresh] = 0.0, 1.0
    n_old, n_new = old.obs_rms.mean.shape[0], policy_obs_dim(args.reader, args.reader_long)
    src_cfg = run_cfg(src)
    given = tuple(int(x) for x in args.init_layout.split(",")) if args.init_layout else None
    if given is not None and (len(given) != 2 or min(given) < 0):
        raise SystemExit(f"--init-layout must be SHORT,LONG windows, got {args.init_layout!r}")
    if src_cfg is not None:
        src_layout = reader_layout(src_cfg)
        if given is not None and given != src_layout:
            raise SystemExit(f"--init-layout {given} disagrees with {src}'s cmd.txt {src_layout}")
    elif given is not None:
        src_layout = given
    elif n_old == OBS_DIM + 1:  # no Reader inputs: nothing to place
        src_layout = (0, 0)
    else:  # width alone cannot tell short windows from long ones
        raise SystemExit(f"warm start: {src} has Reader inputs ({n_old} in all) but no cmd.txt "
                         f"to tell its layout; pass --init-layout SHORT,LONG")
    args.init_layout = f"{src_layout[0]},{src_layout[1]}"  # recorded in this run's cmd.txt
    imap = input_map(src_layout, reader_layout(args))
    if len(imap) != n_old:
        raise SystemExit(f"warm start: {src} has {n_old} inputs, its config says {len(imap)}")
    if n_old != n_new or not np.array_equal(imap, np.arange(n_new)):
        mean, var = np.zeros(n_new), np.ones(n_new)  # new inputs start silent
        mean[imap], var[imap] = old.obs_rms.mean, old.obs_rms.var
        old.obs_rms.mean, old.obs_rms.var = mean, var
    cap = getattr(args, "warm_norm_count", 0.0)
    if cap:  # opt-in only: a small count lets the first rollouts overwrite the saved statistics
        old.obs_rms.count = min(old.obs_rms.count, cap)
        old.ret_rms.count = min(old.ret_rms.count, cap)
    return {"norm": old, "imap": imap, "fresh": imap[fresh], "n_old": n_old, "n_new": n_new}


def warm_start_policy(model, args, warm: dict) -> None:
    """Copy --init-from's weights into `model`: first layers get each old input's column where
    that input now sits (new inputs: zero columns); a guess head may be added or dropped."""
    import torch
    from stable_baselines3.common.save_util import load_from_zip_file

    _, saved, _ = load_from_zip_file(str(args.init_from), device="cpu")
    state = saved["policy"]
    imap, n_old, n_new, fresh = warm["imap"], warm["n_old"], warm["n_new"], warm["fresh"]
    widened = []
    mine = model.policy.state_dict()
    moved = n_old != n_new or not np.array_equal(imap, np.arange(n_new))
    for key, w in mine.items():
        if key in state and key.endswith("0.weight") and moved:  # first layers: same inputs
            assert state[key].shape == (w.shape[0], n_old), key  # where they now sit, new = 0
            grown = torch.zeros(w.shape[0], n_new, dtype=state[key].dtype)
            grown[:, torch.as_tensor(imap)] = state[key]
            state[key] = grown
            widened.append(key)
        elif key in state:
            assert state[key].shape == w.shape, (key, state[key].shape, w.shape)
    new_head = [k for k in mine if k not in state]  # a guess head the source did not have
    dropped = [k for k in state if k not in mine]  # a guess head this run does not use
    assert all(k.startswith("guess_net.") for k in new_head + dropped), new_head + dropped
    state = {k: v for k, v in state.items() if k in mine}
    if widened or new_head or dropped:
        model.policy.load_state_dict({**mine, **state})
        print(f"warm start widened {widened} to {n_new} inputs; new {new_head}")
    else:
        model.set_parameters(str(args.init_from), exact_match=True, device="cpu")
    with torch.no_grad():
        for net in (model.policy.mlp_extractor.policy_net, model.policy.mlp_extractor.value_net):
            net[0].weight[:, fresh] = 0.0
    print(f"warm start from {args.init_from}: {len(fresh)} fresh channels {fresh.tolist()}")


def evaluate(model, vecnorm, kind: str, n: int, params: Params,
             mem: Reader | None = None) -> list[dict]:
    rows = []
    env = TidyCarryEnv(task_of(kind), params)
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
    ap.add_argument("--init-layout", default="",
                    help="warm start: SHORT,LONG Reader windows of the source when it has no "
                         "cmd.txt (read from its cmd.txt otherwise)")
    ap.add_argument("--warm-norm-count", type=float, default=0.0,
                    help="warm start: cap the source normalizer's sample count at N so it re-adapts "
                         "fast (0 = keep the saved count, the default; a cap of 1e4 made a frozen "
                         "16M policy drop from ~40%% to ~5%% success within 100k steps)")
    ap.add_argument("--fresh-reset", action="store_true",
                    help="warm start: reset channels constant in the source (see docstring)")
    ap.add_argument("--penalty-ramp", type=int, default=0, help="bump/strain/fail 0->full over N")
    ap.add_argument("--r-clear", type=float, default=0.0, help="clearance shaping weight")
    ap.add_argument("--clear-dist", type=float, default=0.5, help="m, shaping starts below this")
    ap.add_argument("--pool", default="", help="NAME=MODEL.zip,... frozen practice partners")
    ap.add_argument("--pool-lanes", type=int, default=0)
    ap.add_argument("--pool-mirror", type=float, default=0.0,
                    help="probability a pool trip's partner runs through the mirror")
    ap.add_argument("--self-mirror", type=float, default=0.0,
                    help="probability a self-play trip has one seat (random) play mirrored")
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
    ap.add_argument("--reader-long", type=int, default=0,
                    help="long Reader memory: windows of 1 s after the short ones (5 = 5 s)")
    ap.add_argument("--guess-coef", type=float, default=0.0,
                    help="guess head: predict the partner's next-second action (0 = off)")
    ap.add_argument("--guess-ahead", type=int, default=25, help="guess window in decisions")
    ap.add_argument("--guess-clone", type=float, default=1.0,
                    help="guess phase: weight of KL(policy before || after) that keeps the "
                         "robot's actions where they were (0 = the old, collapsing phase)")
    ap.add_argument("--std-set", default="",
                    help="F,L,T: set the action noise (standard deviations, not logs) after any "
                         "warm start")
    ap.add_argument("--std-max", type=float, default=None,
                    help="hold every action's noise (standard deviation) at or below S")
    ap.add_argument("--noise-ramp", type=int, default=0, help="wrist noise 0->full over N steps")
    ap.add_argument("--r-success", type=float, default=10.0)
    ap.add_argument("--r-fail", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--torch-threads", type=int, default=4, help="threads of the PPO update")
    ap.add_argument("--collect-threads", type=int, default=1,
                    help="torch threads while collecting (the policy on one small batch)")
    ap.add_argument("--vec-env", default="fast", choices=("fast", "pipe"),
                    help="fast: fast_vec.py (default); pipe: one process and pipe per lane (the "
                         "old way, same data, slower)")
    ap.add_argument("--workers", type=int, default=0,
                    help="fast lanes: worker processes (0 = allowed cores - 1, at most --lanes)")
    ap.add_argument("--prefetch", type=int, default=4,
                    help="fast lanes: build the scenes of this many coming trips ahead (0 = off)")
    ap.add_argument("--spin-ms", type=float, default=5.0,
                    help="fast lanes: ms a worker polls for its next command before it blocks "
                         "(0 = block at once)")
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
    check_output_dir(args)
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
    # read the source's layout before this run writes a cmd.txt (it may share the folder)
    warm = warm_start_normalizer(args) if args.init_from else None
    out = Path(args.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "cmd.txt").write_text(" ".join(sys.argv) + "\n" + json.dumps(vars(args), indent=1))
    (out / "lineage.json").write_text(json.dumps(trace, indent=1))

    venv = VecNormalize(make_vec_env(args), norm_obs=True, norm_reward=not args.no_norm_reward,
                        gamma=args.gamma)
    if warm:
        venv.obs_rms, venv.ret_rms = warm["norm"].obs_rms, warm["norm"].ret_rms
    ppo_kw = dict(n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs,
                  learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
                  ent_coef=args.ent_coef, seed=args.seed, verbose=0,
                  policy_kwargs={"net_arch": [int(x) for x in args.net.split(",")]})
    if args.guess_coef:
        from who_leads.envs.tidycarry.guess import GuessPolicy, GuessPPO
        algo = std_bounded(GuessPPO, args.std_max) if args.std_max is not None else GuessPPO
        model = algo(GuessPolicy, venv, guess_coef=args.guess_coef,
                     guess_clone=args.guess_clone,
                     guess_ahead=args.guess_ahead, guess_log=lambda: venv.venv.guess_log,
                     **ppo_kw)
    else:
        algo = std_bounded(PPO, args.std_max) if args.std_max is not None else PPO
        model = algo("MlpPolicy", venv, **ppo_kw)
    if warm:
        warm_start_policy(model, args, warm)
    apply_std_args(model, args)
    model.set_logger(configure(str(out), ["csv"]))
    start = time.time()

    class Log(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_log, self.next_ckpt, self.seen = args.log_every, args.checkpoint_every, 0
            self.t_start, self.t_end, self.update_s, self.stats = 0.0, 0.0, 0.0, None

        def _on_rollout_start(self) -> None:
            now = time.time()
            self.update_s = now - self.t_end if self.t_end else 0.0  # the update just done
            self.t_start = now
            torch.set_num_threads(args.collect_threads)

        def _on_rollout_end(self) -> None:  # the PPO update follows: it gets the cores
            torch.set_num_threads(args.torch_threads)
            self.t_end = time.time()
            log = model.logger
            log.record("speed/collect_s", self.t_end - self.t_start)
            log.record("speed/update_s", self.update_s)
            # the noise the lanes acted with (the row is written before the update that follows)
            for name, std in zip(ACTION_NAMES, model.policy.log_std.detach().exp().tolist(),
                                 strict=True):
                log.record(f"train/std_{name}", std)
            lanes = getattr(venv.venv, "lanes", None)
            if lanes is not None:  # fast lanes: where the collection time went (per rollout)
                now, was = lanes.stats(), self.stats
                d = {k: now[k] - was[k] if was else now[k] for k in now}
                self.stats = now
                log.record("speed/env_wait_s", d["step_wait_s"])
                log.record("speed/worker_step_s", float(d["worker_step_s"].sum()))
                log.record("speed/worker_step_max_s", float(d["worker_step_s"].max()))
                log.record("speed/prefetch_s", float(d["prefetch_s"].sum()))
                log.record("speed/scenes_not_ready", int(d["scenes_not_ready"].sum()))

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
        rows = evaluate(model, venv, kind, args.eval_n, params, make_reader(args))
        report["rows"] += rows
        report["summary"][kind] = summarize(rows)
    (out / "eval.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"]))
    venv.close()


if __name__ == "__main__":
    main()
