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
  + rest      optional (--r-rest C, default 0 = off): C for a decision with the bar centre inside
              the goal radius and its xy speed <= --rest-speed (default 0.05 m/s, the success
              rule), paid only when the current run of such decisions is the trip's longest so far
              and at most 2 s long (reward.Rest): at most 50 C per trip and 49 C without success
              (the 50th only on the success decision; a decision ending in a failure or timeout
              never pays), so it cannot be farmed; --r-hold already pays (uncapped) at the
              success condition;
              outcomes.jsonl rows get rest_sum and rest_mean (per trip)
  - axial     optional (--r-axial W, default 0 = off; PROPOSAL B6): W x max(0, -(f0 f1) - 16) /
              22^2 after every decision, f0, f1 = the true forces the two wrists put on the bar
              along its horizontal axis: only a tug of war along the bar (pulled apart or pushed
              together beyond 4 N each) costs; leading pulls and sideways forces are free
              (reward.Axial); outcomes.jsonl rows get axial_mean (per trip)
  - goal damp optional (--r-goal-damp K, default 0 = off; B6's separate second change): K x bar
              xy speed after every decision with the bar centre within --goal-damp-radius
              (default 0.35 m) of the goal (reward.GoalDamp); rows get goal_damp_mean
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
--route-margin M (default 0 = off: the scenes of before, none checked except the exam-like kinds):
every training scene of every kind has a route with room to spare. The pair (both bases and the
bar as one rectangle), grown by M metres on every side, can go from its start pose to the goal
without touching a wall or obstacle or leaving the arena (scene.has_roomy_route_steps: a fast
proof on a fine grid, else the exam's route search with every move checked, at margin M instead
of the exam's 0.05). The start yaw is drawn until the pair has max(0.10, M) of room at the start
pose; a scene without such a route is drawn again as a whole, on the same random stream, so a
seed whose scene already passes keeps that scene. Held-out test and validation scenes never use
it, and goal-approach scenes keep their own start clearance check instead. The checks run ahead
of time in the lanes' spare moments (--prefetch).
goal-approach (PROPOSAL B4, plays as T1): a T1e scene with the start 0.8-1.6 m from the goal on its
line, the bar yawed up to 20 deg, the pair already moving toward the goal at 0.15-0.40 m/s
(env.reset starts bar, bases and servos at that velocity), a 15 s trip whose time input is
(15 - t) / 45; a start closer than 0.2 m to a post or wall is redrawn (scenes.goal_approach_scene).

Night-1 options (Dec 18): --init-from MODEL.zip warm-starts weights and normalizer stats (a
checkpoint loads its own vecnormalize_<N>_steps.pkl); --penalty-ramp N scales bump, strain and fail
from 0 to full over the first N robot steps; --r-clear K adds potential-based clearance shaping
phi = -K * sum over robots and the bar of max(0, --clear-dist - gap to the nearest obstacle
surface), reward += gamma * phi' - phi (obstacles only, not walls; a box counts as its bounding
circle, so do not use it on T4 / T8).
--r-clear-true W (T148 plan 9.6, default 0 = off) with --clear-margin M (default 0.3 m): a cost
after every decision, -W * sum over the two bases and the bar of clip((M - d) / M, 0, 1)^2, d = the
signed distance (m) from that body's real footprint (base collision box 0.54 x 0.50 at its pose; the
bar: the hull of its 1.8 x 0.16 x 0.004 plate's 8 corners projected on the floor, so pitch and roll
count) to the nearest physical static: the outer and interior walls and every
obstacle as its real oriented box or disc (reward.ClearTrue). The other robot and the bar-to-robot
distance are not counted; start and goal are not bodies. Never positive, 0 when every body is at
least M from everything, at most 3 W per decision. Not a potential: it pays to keep the margin, and
also to spend less time inside it. Trip records get clear_true (the trip's cost), clear_min (the
closest any of the three came, m) and trip_reward (the trip's whole team reward, cost included);
outcomes.jsonl rows clear_true_mean, clear_min_mean and trip_reward_mean (per trip).
--r-brake W (team proposal B3, default 0 = off): a stopping-envelope cost on the same true geometry,
after every decision -W * sum over the two bases and the bar of max(0, v - v_safe(d))^2, d = that
body's signed distance to the nearest static (as --r-clear-true), v = its closing speed toward it
(m/s, -dd/dt with every body moved along its current velocity, the bar's rotation included, so a
swinging end counts), v_safe(d) = sqrt(2 * 0.5 m/s^2 * max(0, d - 0.05 m)) (reward.Brake). Zero in
open space, moving away or along a wall, and creeping slowly (inside 0.05 m any closing
speed costs). Independent of --r-clear-true (both may be on).
Trip records get brake (the trip's cost), brake_excess_max (largest v - v_safe, m/s) and
contact_speed (the closing speed of the body that first touches a static, after the decision
before that contact; None without one); outcomes.jsonl rows brake_mean, brake_excess_max_mean and
contact_speed_mean (over trips with a contact) and contact_trips.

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
--pool-goal-shift LO,HI and --pool-post-shift LO,HI (PROPOSAL B1, default off): on half the pool
trips (own stream) the partner sees an edited world: its goal moved by LO-HI m, or the first blocker
moved LO-HI m toward the side it would pass alone and grown as much (pool_edit.py).
Trip records gain goal_shift / post_shift (+ post_seen) when on.

Scripted partners (--scripted STYLE[:WEIGHT],... --scripted-lanes K): the K lanes after the pool
lanes pair the learner with a scripted partner (partners.py: easy, firm, wrong, mild, changer,
parker, offby, deform; offby replaces wrong in new mixes; deform = PROPOSAL B5), style drawn per trip by weight, its personality (compliance, speed, side) drawn per
trip, learner in a random seat, one seat per lane. Counted under "<kind>@s:<style>". One more
style, route (route_partner.py): a leader that plans the way round what has been sensed so far and
follows it, compliance 0-0.3; firm on a trip without a route. Not with --critic-lane.

Adaptive robots (Stage 2: lead or follow by feel; the earlier robots are "normal"):
--reader W adds W windows of 0.2 s of the robot's own touch history; --reader-long L adds L windows
of 1 s after them (5 = the last 5 s). --guess-coef C adds the guess head (guess.py): the robot also
predicts its partner's mean action over the next --guess-ahead decisions (25 = 1 s), trained as an
extra phase after each PPO update; never an input. --guess-shuffle is its control: the same phase
with the target rows permuted over the rollout, so a row's target is that of a row drawn at random
from the rollout, with the rollout-wide mean as its expected value; what is left of the partner is
what the rollout's mix of partners carries on average (progress.csv: guess/shuffle). --guess-feed
(needs --guess-coef > 0) makes the guess an input after all: the actor's last layer also gets the
guess head's output for the same observation, detached, through zero-initialized weights
(guess.GuessFeedPolicy), so a warm start acts exactly as its source at first. --self-mirror
P: in a self-play lane, with probability P per trip one seat (random) plays through the mirror, so
the robot meets itself with every left-right habit flipped; its trips count under "<kind>~m". A
pool partner with a Reader gets its own memory (in its own, possibly mirrored, frame).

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
to their roots (lineage.py); a run that would meet a TEST or a VALIDATION root of
docs/unified-env/strangers.json (matched on the seed part, so "s52" covers "s52/512,512/r5"), or
whose provenance cannot be traced, refuses to start. --allow-heldout (never for stranger-study
runs) starts it anyway but still records the real lineage, with "checked": false and the test,
validation or unknown roots met. The trace is written to OUTPUT/lineage.json.
--heldout-self continues one robot with itself only, allowed for any root (test and validation
roots included): it needs --init-from, and that model's lineage must have met only its own root
and its whole warm-start chain must be readable as plain self-play (no pool, scripted or mirror
setting in any run's cmd.txt; a run whose ancestor is not on this host counts only if its own
lineage.json is a --heldout-self record); the run may have no other model or partner at all
(no --pool / --pool-lanes / --pool-mirror, no --scripted / --scripted-lanes, no --self-mirror, no
--sight-pairs-pool-partner, not with --allow-heldout) and needs a new or empty --output-dir,
which it reserves (OUTPUT/heldout_self.claim) before writing anything. Every model path of the
chain must be its run folder's own (no symlinked model, checkpoints folder, run folder, cmd.txt
or lineage.json, no hard-linked model), so the history read is that of the file loaded. Its lineage.json is the warm start's
lineage with "checked": true and "heldout_self": true: the same root, met only that root (named
under test_roots_met / val_roots_met when it is one), so the result is still that test or
validation root to check_training, val_suite and cross_eval.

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
--prefetch-models (default off): the MuJoCo models of the coming trips (--prefetch of them) are
compiled ahead too, during the PPO update, so a trip's start no longer stops every lane for the
model build. The same model: reset takes the one built ahead only if it was compiled from the
same XML it would compile itself.
--native-step auto|require (default off): the env's substep loop (the servo, mj_step, the wrist
load checks; 20 substeps per decision) runs in C (envs/tidycarry/tidystep.c, built with the host's
C compiler on first use and checked against Python at load: native.py). Every number is the same
to the last bit; only the lanes get faster. auto falls back to the Python loop (and says so) when
the library cannot be built or fails a check; require refuses to start then.
--fast-collect (default off): collect rollouts with fast_collect.py, SB3's loop without its Python
overhead and with the same numbers (falls back to SB3's loop, with a note, for other layouts).

--critic-lane (team proposal B2, default off): a critic that knows the lane. The value network
also reads lane kind (self, self-mirror, pool, pool-mirror, scripted), scripted style, the scripted
partner's compliance and both seats' sight ranges (critic_lane.py), appended after the actor's
input; the actor reads only its usual input, and every model file written under the usual names is
the plain policy over that input (loads as a pool partner, in evaluations and as a warm start as
before); the full training model is kept in critic_lane/. Not with --reader-norm-init. Every run
(with the flag or not) logs critic/ev_self, critic/ev_pool, critic/ev_scripted in progress.csv: the
explained variance of the value per lane kind over each rollout (the B2 health check).

--teacher-input / --teacher MODEL --teacher-coef C (team proposal C2, default off): a teacher that
also reads the partner's physical state (base pose and velocity in the own frame, sight range),
then a student (the normal robot) that imitates it, weighted per row by how well the student's own
features already predict the teacher (ADVISOR), never in a trip's first --teacher-warmup seconds.
See teacher.py. The student's files are plain; the teacher's are wider and never deployed.

--sight-twins P (team proposal C1, default 0 = off) with --sight-twins-mode twins|plain: a share P of
self-play trips (self and self-mirror; never pool or scripted lanes) become sight twin trips: a T1e
scene from a twin pair (the post moved across the start-goal line so that the shorter detour
reverses), one seat seeing at --obstacle-range, the other blind; "plain" is the control (the same
draws and sight on the pair's unpaired original scene). Kinds T1tw / T1tp; trip records get "twin".
See twins.py. Not with --sight-ranges or --sight-pairs.

Writes into --output-dir: cmd.txt (arguments), progress.csv (SB3 logger), outcomes.jsonl (one row
per --log-every robot steps: episodes and outcome counts since the last row, the run board reads
it), checkpoints/model_<steps>_steps.zip + vecnormalize_<steps>_steps.pkl, model.zip +
vecnormalize.pkl at the end, and eval.json (self-play on fixed held-out scenes, both seat orders
are the same brain so one order is enough).

    python scripts/tidycarry/train_ppo.py --output-dir runs/x --scenes empty-short
"""

from __future__ import annotations

import argparse
import copy  # noqa: F401  (kept importable from train_ppo, as before the split)
import dataclasses  # noqa: F401
import json
import math
import multiprocessing as mp  # noqa: F401
import os
import sys
import time
from collections import deque  # noqa: F401
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

# the split (J3): every module-level name train_ppo had stays importable from it
import critic_lane  # noqa: E402
import teacher as teach  # noqa: E402
from lanes import (  # noqa: E402, F401
    PARTNER_FRAME,
    FrozenPartner,
    Lane,
    _obs,
    _worker,
    _worker_body,
    lane_kind,
    lane_partners,
    load_partner,
    load_pool,
    make_vec_env,
    partner_in_my_frame,
    pool_spec,
    run_cfg,
    scripted_spec,
    set_route_hint,
    transitions_per_step,
)
from noise import (  # noqa: E402, F401
    ACTION_NAMES,
    STD_RANGE,
    apply_std_args,
    clamp_std,
    std_args,
    std_bounded,
)
from pool_edit import parse_range  # noqa: E402
from reader import (  # noqa: E402, F401
    LONG_WIDTH,
    READER_WIDTH,
    TOUCH,
    TOUCH_DIM,
    TOUCH_SIGN,
    Reader,
    make_reader,
    mirror_policy_obs,
    policy_obs_dim,
)
from reward import (  # noqa: E402, F401
    BASE_REACH,
    CLEAR_MARGIN,
    GOAL_DAMP_RADIUS,
    STOP_SPEED,
    Reward,
    clearance_potential,
)
from sampling import check as check_sampling  # noqa: E402
from scenes import (  # noqa: E402, F401
    EMPTY_TRIPS,
    EXAM_LIKE,
    SCENE_KINDS,
    T1_AIDS,
    empty_scene,
    eval_kinds,
    make_scene,
    make_scene_steps,
    normalized,
    parse_scenes,
    run_params,
    task_of,
    train_params,
)
from sight import by_pair_type, by_sight  # noqa: E402
from sight import parse as parse_sight  # noqa: E402
from sight import parse_pairs as parse_sight_pairs  # noqa: E402
from twins import check as check_twins  # noqa: E402
from warm import input_map, reader_layout, warm_start_normalizer, warm_start_policy  # noqa: E402, F401

from who_leads.envs.tidycarry.env import TidyCarryEnv  # noqa: E402
from who_leads.envs.tidycarry.mirror import (  # noqa: E402, F401
    ACTION_SIGN,
    OBS_SIGN,
    mirror_action,
    mirror_obs,
)
from who_leads.envs.tidycarry.obs import OBS_DIM  # noqa: E402, F401
from who_leads.envs.tidycarry.params import TWIST_MODES, Params  # noqa: E402
from who_leads.envs.tidycarry.partners import STYLES, Scripted  # noqa: E402, F401
from who_leads.envs.tidycarry.scene import (  # noqa: E402, F401
    _TASK_CODE,
    TASKS,
    TEST_SEED_BASE,
    Scene,
    Shape,
    sample_scene,
    scene_from_seed,
    scene_from_seed_steps,
    task_count,
    wall_clear,
)

EVAL_KEY = 7  # fixed held-out scenes: seeds TEST_SEED_BASE + EVAL_KEY * 100_000 + i
SELECT_KEY = 8  # separate held-out scenes for picking a checkpoint (never the test scenes)
OUTCOMES = ("success", "detach", "drop", "collision", "timeout")


# ------------------------------------------------------------------------------------------------
# argument checks
# ------------------------------------------------------------------------------------------------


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
    if getattr(a, "guess_shuffle", False) and not coef:
        raise SystemExit("--guess-shuffle needs the guess head (--guess-coef > 0)")
    if getattr(a, "guess_feed", False) and not coef:
        raise SystemExit("--guess-feed needs the guess head (--guess-coef > 0)")
    std_args(a)


def check_rest_args(a) -> None:
    """Refuse bad --r-rest / --rest-speed before any worker starts."""
    c, v = getattr(a, "r_rest", 0.0), getattr(a, "rest_speed", STOP_SPEED)
    if not (math.isfinite(c) and c >= 0.0):
        raise SystemExit(f"--r-rest must be finite and >= 0, got {c}")
    if not (math.isfinite(v) and v > 0.0):
        raise SystemExit(f"--rest-speed must be finite and > 0 m/s, got {v}")


def check_clear_true_args(a) -> None:
    """Refuse bad --r-clear-true / --clear-margin before any worker starts."""
    w, m = getattr(a, "r_clear_true", 0.0), getattr(a, "clear_margin", CLEAR_MARGIN)
    if not (math.isfinite(w) and w >= 0.0):
        raise SystemExit(f"--r-clear-true must be finite and >= 0, got {w}")
    if not (math.isfinite(m) and m > 0.0):
        raise SystemExit(f"--clear-margin must be finite and > 0 m, got {m}")


ROUTE_MARGIN_MAX = 0.5  # m; beyond it most T8 scenes have no route at all


def check_route_margin_args(a) -> None:
    """Refuse a bad --route-margin before any worker starts."""
    m = getattr(a, "route_margin", 0.0)
    if not (math.isfinite(m) and 0.0 <= m <= ROUTE_MARGIN_MAX):
        raise SystemExit(f"--route-margin must be in [0, {ROUTE_MARGIN_MAX}] m (0 = off), got {m}")


def check_native_step(a) -> None:
    """--native-step: build and check the C loop once in the parent (the lanes' workers inherit
    it), before any run file is written. auto: say which loop runs; require: refuse without it."""
    mode = getattr(a, "native_step", "off")
    if mode == "off":
        return
    from who_leads.envs.tidycarry import native

    try:
        print(f"native step: on ({native.load().path})", flush=True)
    except native.NativeUnavailable as why:
        if mode == "require":
            raise SystemExit(f"--native-step require: the C loop is unavailable: {why}") from None
        print(f"native step: unavailable, using the Python loop ({why})", flush=True)


def check_axial_args(a) -> None:
    """Refuse bad --r-axial / --r-goal-damp / --goal-damp-radius before any worker starts."""
    w, k = getattr(a, "r_axial", 0.0), getattr(a, "r_goal_damp", 0.0)
    rad = getattr(a, "goal_damp_radius", GOAL_DAMP_RADIUS)
    if not (math.isfinite(w) and w >= 0.0):
        raise SystemExit(f"--r-axial must be finite and >= 0, got {w}")
    if not (math.isfinite(k) and k >= 0.0):
        raise SystemExit(f"--r-goal-damp must be finite and >= 0, got {k}")
    if not (math.isfinite(rad) and rad > 0.0):
        raise SystemExit(f"--goal-damp-radius must be finite and > 0 m, got {rad}")


def check_brake_args(a) -> None:
    """Refuse a bad --r-brake before any worker starts."""
    w = getattr(a, "r_brake", 0.0)
    if not (math.isfinite(w) and w >= 0.0):
        raise SystemExit(f"--r-brake must be finite and >= 0, got {w}")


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
    check_rest_args(a)
    check_clear_true_args(a)
    check_route_margin_args(a)
    check_axial_args(a)
    check_brake_args(a)
    teach.check(a)
    if getattr(a, "critic_lane", False) and getattr(a, "reader_norm_init", 0):
        raise SystemExit("--critic-lane with --reader-norm-init is not supported")
    check_twins(a)
    if a.lanes < 1:
        raise SystemExit("--lanes must be >= 1")
    if a.pool_lanes < 0 or a.scripted_lanes < 0:
        raise SystemExit("--pool-lanes and --scripted-lanes must be >= 0")
    for flag in ("pool_mirror", "self_mirror"):
        x = getattr(a, flag, 0.0)
        if not (math.isfinite(x) and 0.0 <= x <= 1.0):
            raise SystemExit(f"--{flag.replace('_', '-')} must be a probability in [0, 1], got {x}")
    scripted_spec(a)
    check_sampling(a)
    parse_sight(a)
    parse_sight_pairs(a)
    if a.scripted and a.scripted_lanes < 1:
        raise SystemExit("--scripted needs --scripted-lanes K >= 1")
    for flag in ("--pool-goal-shift", "--pool-post-shift"):  # pool_edit.py
        if parse_range(getattr(a, flag[2:].replace("-", "_"), ""), flag) is not None and \
                (a.pool_lanes < 1 or not a.pool):
            raise SystemExit(f"{flag} needs pool lanes (--pool, --pool-lanes K >= 1)")
    if a.scripted_lanes and not a.scripted:
        raise SystemExit("--scripted-lanes needs --scripted STYLE,...")
    k_pool = min(a.pool_lanes, a.lanes) if a.pool else 0
    if a.scripted and k_pool + a.scripted_lanes > a.lanes:
        raise SystemExit(f"{k_pool} pool + {a.scripted_lanes} scripted lanes exceed --lanes "
                         f"{a.lanes}")


# what --heldout-self refuses: (flag, set?) for every partner setting that brings in another model
# or a partner of any kind (a scripted partner, a mirrored seat)
HELDOUT_SELF_REFUSED = (
    ("--pool", lambda a: bool(a.pool)), ("--pool-lanes", lambda a: a.pool_lanes > 0),
    ("--pool-mirror", lambda a: a.pool_mirror > 0), ("--scripted", lambda a: bool(a.scripted)),
    ("--scripted-lanes", lambda a: a.scripted_lanes > 0),
    ("--self-mirror", lambda a: a.self_mirror > 0),
    ("--sight-pairs-pool-partner", lambda a: a.sight_pairs_pool_partner),
    ("--allow-heldout", lambda a: a.allow_heldout))


def check_heldout_self_args(a) -> None:
    """--heldout-self: refuse it without --init-from or with any other partner setting."""
    if not a.heldout_self:
        return
    if not a.init_from:
        raise SystemExit("--heldout-self needs --init-from MODEL.zip (the robot to continue)")
    bad = [flag for flag, on in HELDOUT_SELF_REFUSED if on(a)]
    if bad:
        raise SystemExit(f"--heldout-self is self-play with the warm start only: refused with "
                         f"{', '.join(bad)}")
    # a fresh folder only: writing into an ancestor's folder would rewrite the chain the lineage
    # is read from (A -> B -> A), and into any other run's would relabel its checkpoints
    out = Path(a.output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise SystemExit(f"--heldout-self needs a new or empty --output-dir; {a.output_dir} "
                         "already holds files")


HELDOUT_CLAIM = "heldout_self.claim"


def claim_heldout_output(a) -> None:
    """--heldout-self: reserve --output-dir before anything is written, so two launches that
    both passed the new-or-empty check cannot write into one folder: make it (os.mkdir fails if
    another launch made it first), then create OUTPUT/heldout_self.claim with O_CREAT|O_EXCL
    (fails if another launch holds it), then make sure the claim is all the folder holds (if not,
    remove this attempt's claim and refuse). main calls it after every read-only startup check
    (lineage, warm-start normalizer, norm_init), just before the first output write, so a refused
    startup leaves no claim; once run output exists the claim stays, and a retry is refused."""
    out = Path(a.output_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.mkdir(out)
    except FileExistsError:
        pass
    try:
        fd = os.open(out / HELDOUT_CLAIM, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"--heldout-self: {a.output_dir} is claimed by another launch") from None
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps({"pid": os.getpid(), "init_from": a.init_from}) + "\n")
    others = sorted(x.name for x in out.iterdir() if x.name != HELDOUT_CLAIM)
    if others:  # not ours to write into: drop only the marker this attempt made
        (out / HELDOUT_CLAIM).unlink()
        raise SystemExit(f"--heldout-self needs a new or empty --output-dir; {a.output_dir} "
                         f"already holds {others}")


def launch_trace(args, reg: dict | None = None) -> dict:
    """The lineage.json of a new run (lineage.py), or SystemExit if the held-out stranger check
    refuses it. reg: the stranger registry (default strangers.json)."""
    from lineage import check_self_only, check_training, seed_root

    if args.heldout_self:
        check_heldout_self_args(args)
        trace = check_self_only(args.init_from, reg)
        trace["root"] = trace["init_from"]["root"]
        return trace
    pool = [path for _, path in pool_spec(args)]
    # --allow-heldout still records the real lineage (and any test, val or unknown roots met)
    trace = check_training(args.init_from, pool, reg, allow=args.allow_heldout) \
        if (args.init_from or pool) else {"checked": True, "met": []}
    trace["root"] = trace["init_from"]["root"] if trace.get("init_from") else seed_root(vars(args))
    return trace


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
    layout = "eval" if (kind in TASKS or task_count(kind) is not None) and scenes == "spec" \
        else "train"
    return [make_scene(kind, base + i, params, layout) for i in range(n)]


def evaluate(model, vecnorm, kind: str, n: int, params: Params,
             mem: Reader | None = None, extra=None, route_hint: float = 0.0) -> list[dict]:
    """route_hint: the run's --route-hint, so the policy is scored on the input it trained on."""
    rows = []
    env = TidyCarryEnv(task_of(kind), params)
    for sc in eval_scenes(kind, n, params):
        obs, info = env.reset(scene=sc)
        set_route_hint(env, sc, route_hint)  # 0 = off (clears it)
        if mem:
            mem.reset()
        while True:
            o = mem.obs(_obs(env, obs)) if mem else _obs(env, obs)
            if extra is not None:  # --teacher-input: the teacher's partner-state columns
                o = np.concatenate((o, extra(env)), 1)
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
    ap.add_argument("--route-margin", type=float, default=0.0,
                    help="M (m): every training scene has a route for the pair grown by M on "
                         "every side (see docstring; 0 = off, the scenes of before; goal-approach "
                         "keeps its own 0.2 m start clearance check; --sight-twins scenes are exam "
                         "route-checked T1e scenes, also left as they are)")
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
    ap.add_argument("--reader-norm-init", type=int, default=0,
                    help="warm start: measure the inputs the source lacked over N robot steps "
                         "(policy acting, no update) and set their normalizer mean/var "
                         "(norm_init.py; 0 = off)")
    ap.add_argument("--penalty-ramp", type=int, default=0, help="bump/strain/fail 0->full over N")
    ap.add_argument("--r-clear", type=float, default=0.0, help="clearance shaping weight")
    ap.add_argument("--clear-dist", type=float, default=0.5, help="m, shaping starts below this")
    ap.add_argument("--r-clear-true", type=float, default=0.0,
                    help="W: per-decision cost -W * sum over both bases and the bar of "
                         "clip((M - d) / M, 0, 1)^2, d = distance to the nearest wall or obstacle "
                         "with true shapes (oriented boxes; reward.ClearTrue; 0 = off; for T4/T8)")
    ap.add_argument("--clear-margin", type=float, default=CLEAR_MARGIN,
                    help="M (m) of --r-clear-true: no cost at or beyond it (default 0.3)")
    ap.add_argument("--r-brake", type=float, default=0.0,
                    help="W: per-decision cost -W * sum over both bases and the bar of "
                         "max(0, v - sqrt(2 * 0.5 * max(0, d - 0.05)))^2, d = true distance to the "
                         "nearest static, v = closing speed toward it (reward.Brake; 0 = off)")
    ap.add_argument("--sight-twins", type=float, default=0.0,
                    help="share of self-play trips played as sight twins (twins.py; 0 = off)")
    ap.add_argument("--sight-twins-mode", default="twins", choices=("twins", "plain"),
                    help="twins: the twin scenes; plain: the control, same draws and sight on the "
                         "pair's original scene")
    ap.add_argument("--pool", default="", help="NAME=MODEL.zip,... frozen practice partners")
    ap.add_argument("--pool-lanes", type=int, default=0)
    ap.add_argument("--pool-goal-shift", default="",
                    help="LO,HI m: on half the pool trips (own stream) the partner sees its goal "
                         "moved by a radius in [LO, HI], angle uniform, fixed for the trip "
                         "(pool_edit.py; PROPOSAL B1, e.g. 0.10,0.30; default off)")
    ap.add_argument("--pool-post-shift", default="",
                    help="LO,HI m: on half the blocked pool trips the partner sees the first "
                         "blocker moved by d in [LO, HI] toward the side it would pass alone and "
                         "grown by d (pool_edit.py; B1's second arm, e.g. 0.2,0.4; default off)")
    ap.add_argument("--pool-mirror", type=float, default=0.0,
                    help="probability a pool trip's partner runs through the mirror")
    ap.add_argument("--self-mirror", type=float, default=0.0,
                    help="probability a self-play trip has one seat (random) play mirrored")
    ap.add_argument("--scripted", default="", help="STYLE[:WEIGHT],... scripted partners")
    ap.add_argument("--scripted-lanes", type=int, default=0)
    ap.add_argument("--partner-sampling", default="uniform", choices=("uniform", "failure"),
                    help="failure: draw pool / scripted partners by prior x max(1 - recent "
                         "success, --sampling-floor) (sampling.py)")
    ap.add_argument("--sampling-floor", type=float, default=0.1,
                    help="--partner-sampling failure: floor of a partner's weight")
    ap.add_argument("--allow-heldout", action="store_true",
                    help="skip the held-out stranger check (never for stranger-study runs)")
    ap.add_argument("--heldout-self", action="store_true",
                    help="continue --init-from (any root, test and validation roots too) in plain "
                         "self-play with no other model or partner; lineage.json keeps its root "
                         "(lineage.check_self_only)")
    ap.add_argument("--no-norm-reward", action="store_true")
    ap.add_argument("--timeout-terminal", action="store_true")
    ap.add_argument("--ramp-from", default="", help="start mix for gradual difficulty")
    ap.add_argument("--ramp-steps", type=int, default=0)
    ap.add_argument("--twist-mode", default="free_yaw", choices=TWIST_MODES)
    ap.add_argument("--contact-ends", action="store_true",
                    help="a collision (spec v3 rule) ends training trips")
    ap.add_argument("--wrist-noise", default="0.5,0.05", help="F,M sensor noise (N, N·m)")
    ap.add_argument("--obstacle-range", default="4", help="metres, or none")
    ap.add_argument("--sight-ranges", default="",
                    help="R1,R2,...: each trip each learner seat senses obstacles within a range "
                         "drawn from the list (sight.py; partners keep theirs)")
    ap.add_argument("--sight-pairs", default="",
                    help="A:B@w,...: each trip a range pair drawn by weight, in random seat order "
                         "(one learner seat: one value of the pairs; 0 = blind; sight.py)")
    ap.add_argument("--sight-pairs-pool-partner", action="store_true",
                    help="pool lanes: the partner gets the other value of the drawn pair, capped "
                         "at its trained range (arm H2b; needs --sight-pairs; sight.py)")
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
    ap.add_argument("--r-rest", type=float, default=0.0,
                    help="pay per rest decision at the goal, as a record per trip, capped at "
                         "50 C and at 49 C without success (reward.Rest; 0 = off). Note: --r-hold "
                         "already pays every decision at the success condition (uncapped)")
    ap.add_argument("--r-axial", type=float, default=0.0,
                    help="W: per-decision cost W * max(0, -(f0 f1) - 16) / 22^2, f0, f1 = true "
                         "wrist forces along the bar: a tug of war along it (reward.Axial; "
                         "0 = off; PROPOSAL B6)")
    ap.add_argument("--r-goal-damp", type=float, default=0.0,
                    help="K: per-decision cost K * bar xy speed within --goal-damp-radius of "
                         "the goal (reward.GoalDamp; 0 = off; B6's second change)")
    ap.add_argument("--goal-damp-radius", type=float, default=GOAL_DAMP_RADIUS,
                    help="m, near the goal for --r-goal-damp (default 0.35)")
    ap.add_argument("--rest-speed", type=float, default=STOP_SPEED,
                    help="m/s, 'at rest' for --r-rest (default: the success rule's 0.05)")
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
    ap.add_argument("--guess-shuffle", action="store_true",
                    help="control run: shuffle the guess targets across the rollout's rows")
    ap.add_argument("--guess-feed", action="store_true",
                    help="feed the guess head's output (detached) into the actor's last layer")
    ap.add_argument("--critic-lane", action="store_true",
                    help="the value network also reads lane kind, scripted style and compliance "
                         "and both sight ranges (critic_lane.py); the actor and saved models "
                         "are unchanged")
    ap.add_argument("--teacher-input", action="store_true",
                    help="C2 stage 1: the actor also reads the partner's base pose, velocity and "
                         "sight range (teacher.py; never deployed or judged)")
    ap.add_argument("--teacher", default="",
                    help="C2 stage 2: RUN/model.zip of a --teacher-input run to imitate where the "
                         "student can follow (ADVISOR; teacher.py)")
    ap.add_argument("--teacher-coef", type=float, default=0.0,
                    help="C2: weight C of the imitation KL (w = C exp(-alpha gap))")
    ap.add_argument("--teacher-alpha", type=float, default=1.0,
                    help="C2: alpha of the ADVISOR weight (larger = imitate only where the "
                         "advisor head already matches the teacher closely)")
    ap.add_argument("--teacher-warmup", type=float, default=2.0,
                    help="C2: no imitation in the first S seconds of a trip")
    ap.add_argument("--teacher-epochs", type=int, default=1,
                    help="C2: passes of the imitation phase per update")
    ap.add_argument("--std-set", default="",
                    help="F,L,T: set the action noise (standard deviations, not logs) after any "
                         "warm start")
    ap.add_argument("--std-max", type=float, default=None,
                    help="hold every action's noise (standard deviation) at or below S")
    ap.add_argument("--head-scale", default="",
                    help="t148-next: F,L,T = multiply the action head's outputs once after the "
                         "warm start (noise.scale_head)")
    ap.add_argument("--noise-rho", type=float, default=0.0,
                    help="t148-next: R in (0, 1) = action noise correlated in time (noise.correlate; "
                         "0.96 holds a push about 1 s). 0 = off, fresh noise every decision. Not "
                         "with --fast-collect")
    ap.add_argument("--noise-share", type=float, default=0.0,
                    help="t148-next: S in (0, 1] = the two robots of a self-play lane share their "
                         "action noise to this degree (noise.correlate; plain self-play runs only)")
    ap.add_argument("--route-hint", type=float, default=0.0,
                    help="t148-next: D > 0 = each robot's goal channels show the point D metres "
                         "ahead on a route it plans itself from the obstacles it has had in view "
                         "(lanes.set_route_hint; 0 = off, the goal itself)")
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
    ap.add_argument("--prefetch-models", action="store_true",
                    help="fast lanes: also compile the coming trips' MuJoCo models ahead "
                         "(during the PPO update; same models)")
    ap.add_argument("--native-step", default="off", choices=("off", "auto", "require"),
                    help="run the env's substep loop in C (same numbers; see docstring). auto: "
                         "fall back to Python if it cannot be built; require: refuse then")
    ap.add_argument("--workers", type=int, default=0,
                    help="fast lanes: worker processes (0 = allowed cores - 1, at most --lanes)")
    ap.add_argument("--prefetch", type=int, default=4,
                    help="fast lanes: build the scenes of this many coming trips ahead (0 = off)")
    ap.add_argument("--spin-ms", type=float, default=5.0,
                    help="fast lanes: ms a worker polls for its next command before it blocks "
                         "(0 = block at once)")
    ap.add_argument("--pin-lanes", choices=["off", "lanes", "all"], default="off",
                    help="fast lanes: every worker on a core of its own (lanes), and the trainer's "
                         "main thread on the cores left over while a rollout is collected (all); "
                         "the same numbers, only where processes run (default off)")
    ap.add_argument("--fast-collect", action="store_true",
                    help="collect rollouts with fast_collect.py: SB3's loop without its Python "
                         "overhead, the same numbers (default off)")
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
    check_heldout_self_args(args)
    check_output_dir(args)
    trace = launch_trace(args)
    check_native_step(args)

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.vec_env import VecNormalize

    torch.set_num_threads(args.torch_threads)
    # read the source's layout before this run writes a cmd.txt (it may share the folder)
    warm = warm_start_normalizer(args) if args.init_from else None
    if args.reader_norm_init:  # refused before any file is written when nothing is added
        import norm_init

        norm_init.check(args, warm)
    if args.heldout_self:  # after every read-only check, just before the first write
        claim_heldout_output(args)
    out = Path(args.output_dir)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "cmd.txt").write_text(" ".join(sys.argv) + "\n" + json.dumps(vars(args), indent=1))
    (out / "lineage.json").write_text(json.dumps(trace, indent=1))

    venv = VecNormalize(make_vec_env(args), norm_obs=True, norm_reward=not args.no_norm_reward,
                        gamma=args.gamma)
    if warm:
        venv.obs_rms, venv.ret_rms = warm["norm"].obs_rms, warm["norm"].ret_rms
        added = critic_lane.learner_obs_dim(args) - policy_obs_dim(args.reader, args.reader_long)
        if added:  # --critic-lane / --teacher-input / --teacher: mean 0 / var 1, source's count
            venv.obs_rms = critic_lane.widen_normalizer(venv.obs_rms, added)
    ppo_kw = dict(n_steps=args.n_steps, batch_size=args.batch_size, n_epochs=args.epochs,
                  learning_rate=args.lr, gamma=args.gamma, gae_lambda=args.gae_lambda,
                  ent_coef=args.ent_coef, seed=args.seed, verbose=0,
                  policy_kwargs={"net_arch": [int(x) for x in args.net.split(",")]})
    student = teach.stage(args) == "student"
    lane_critic = critic_lane.policy_class if args.critic_lane or student else (lambda p: p)
    if args.critic_lane or student:  # the actor reads the first policy_obs_dim inputs
        ppo_kw["policy_kwargs"]["actor_dim"] = policy_obs_dim(args.reader, args.reader_long)
    if student:  # C2 student: the critic too; the advisor head (teacher.py)
        ppo_kw["policy_kwargs"].update(critic_dim=ppo_kw["policy_kwargs"]["actor_dim"],
                                       advisor=True)
    advised = (lambda c: teach.with_advisor(c, args, teach.load_teacher(args), venv,
                                            ppo_kw["policy_kwargs"]["actor_dim"])) \
        if student else (lambda c: c)
    if args.guess_coef:
        from who_leads.envs.tidycarry.guess import GuessFeedPolicy, GuessPolicy, GuessPPO
        algo = advised(std_bounded(GuessPPO, args.std_max) if args.std_max is not None
                       else GuessPPO)
        policy = GuessFeedPolicy if args.guess_feed else GuessPolicy  # --guess-feed
        model = algo(lane_critic(policy), venv, guess_coef=args.guess_coef,
                     guess_clone=args.guess_clone, guess_shuffle=args.guess_shuffle,
                     guess_ahead=args.guess_ahead, guess_log=lambda: venv.venv.guess_log,
                     **ppo_kw)
    else:
        algo = advised(std_bounded(PPO, args.std_max) if args.std_max is not None else PPO)
        model = algo(lane_critic("MlpPolicy"), venv, **ppo_kw)
    if warm:
        warm_start_policy(model, args, warm)
    if args.head_scale:
        from noise import scale_head

        scale_head(model, args.head_scale.split(","))
    apply_std_args(model, args)
    if args.noise_rho > 0 or args.noise_share > 0:
        if args.fast_collect:
            raise SystemExit("--noise-rho/--noise-share need SB3's own collection loop "
                             "(no --fast-collect)")
        if args.noise_share > 0 and (args.pool or args.scripted):
            raise SystemExit("--noise-share is for plain self-play runs")
        from noise import correlate

        correlate(model, args.noise_rho, args.noise_share)
    if args.reader_norm_init:
        norm_init.init_added_channels(args, model, venv, warm, out)
    model.set_logger(configure(str(out), ["csv"]))
    if args.fast_collect:
        import fast_collect

        fast_collect.install(model)
    export = critic_lane.Export(model, venv, args) if args.critic_lane or student else None

    def save(model_path: Path, norm_path: Path) -> None:  # --critic-lane: the plain files
        if export is not None:
            export.save(model_path, norm_path)
        else:
            model.save(model_path)
            venv.save(str(norm_path))

    start = time.time()
    if args.partner_sampling == "failure":
        from sampling import Board

        board = Board(args)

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
            if args.partner_sampling == "failure":
                board.record(log, venv.venv.episodes)
            buf = model.rollout_buffer  # B2 health check: value fit per lane kind
            for k, ev in critic_lane.ev_by_lane_kind(args, buf.values, buf.returns).items():
                if ev is not None:
                    log.record(f"critic/ev_{k}", ev)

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
                if args.r_rest:  # --r-rest: its pay summed over the trips of this row
                    row["rest_sum"] = round(sum(e["rest"] for e in eps), 6)
                    row["rest_mean"] = round(row["rest_sum"] / len(eps), 6) if eps else None
                for k, on in (("axial", args.r_axial), ("goal_damp", args.r_goal_damp)):
                    if on:  # --r-axial / --r-goal-damp: its cost, per-trip mean of this row
                        row[f"{k}_mean"] = (round(sum(e[k] for e in eps) / len(eps), 6)
                                            if eps else None)
                if args.r_clear_true:  # --r-clear-true: per-trip means over the trips of this row
                    for k in ("clear_true", "clear_min", "trip_reward"):
                        row[f"{k}_mean"] = (round(sum(e[k] for e in eps) / len(eps), 6)
                                            if eps else None)
                if getattr(args, "r_brake", 0.0):  # --r-brake: per-trip means over this row
                    for k in ("brake", "brake_excess_max"):
                        row[f"{k}_mean"] = (round(sum(e[k] for e in eps) / len(eps), 6)
                                            if eps else None)
                    hit = [e["contact_speed"] for e in eps if e["contact_speed"] is not None]
                    row["contact_trips"] = len(hit)
                    row["contact_speed_mean"] = round(sum(hit) / len(hit), 6) if hit else None
                row["by_kind"] = {k: [sum(e["kind"] == k for e in eps),
                                      sum(e["kind"] == k and e["outcome"] == "success"
                                          for e in eps)]
                                  for k in sorted({e["kind"] for e in eps})}
                if args.sight_ranges:
                    row["by_sight"], row["by_sight_pair"] = by_sight(eps)
                if args.sight_pairs:
                    row["by_sight"], row["by_sight_pair"] = by_sight(eps)
                    row["by_sight_pairs"] = by_pair_type(eps)
                with open(out / "outcomes.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if n >= self.next_ckpt:
                self.next_ckpt += args.checkpoint_every
                save(out / "checkpoints" / f"model_{n}_steps.zip",
                     out / "checkpoints" / f"vecnormalize_{n}_steps.pkl")
            return True

    model.learn(total_timesteps=args.robot_steps, callback=Log())
    save(out / "model.zip", out / "vecnormalize.pkl")
    venv.training = False
    actor, actor_norm = export.sync() if export is not None else (model, venv)
    actor_norm.training = False

    params = run_params(vars(args), "spec")
    report = {"rows": [], "summary": {}}
    for kind in eval_kinds(args.scenes):
        extra = None
        if teach.stage(args) == "teacher":  # both seats' partner state, as in the lanes
            def extra(env):
                return teach.partner_state(env.raw_state(), teach.seat_ranges(env.params), (0, 1))
        rows = evaluate(actor, actor_norm, kind, args.eval_n, params, make_reader(args), extra,
                        route_hint=args.route_hint)
        report["rows"] += rows
        report["summary"][kind] = summarize(rows)
    (out / "eval.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"]))
    venv.close()


if __name__ == "__main__":
    main()
