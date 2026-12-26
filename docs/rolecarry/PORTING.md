# Porting the 2D recipe to TidyCarry: every change and why

The 2D agent (zsc-carry, VMAS) and the 3D world (TidyCarry, spec v3) differ in the robot, the actions, the
timing and the scale. This page lists every place where the port had to choose a translation, so it can be
checked and changed. Code: `src/who_leads/rolecarry/`.

## World

| | 2D (VMAS DemoCarry) | 3D (TidyCarry, spec v3) | Consequence |
|---|---|---|---|
| Body | point agents, r = 0.033 | 46 kg holonomic bases, 0.54 × 0.50 m | the pair rectangle (2.14 × 0.50 m) must fit through gaps |
| Object | rigid rod 0.5, pinned at both ends (free rotation) | 1.8 m, 1.92 kg bar on compliant 6-axis wrists; soft only about the vertical axis (option c) | turning about the vertical is free, like the 2D pins; pushing/pulling past 22 N or tilting past 3.8 N·m detaches |
| Action | 2D force on the own rod end | (vx, vy, turn) in the own bar frame → velocity servo (1150 N/(m/s), cap 65 N) | see "Partners" and "Reward" below |
| Decision rate | 10 Hz | 25 Hz (spec, fixed) | all times are converted to seconds |
| Episode | 120 s | 45 s | trips are 6–10 m at ≤ 0.5 m/s |
| Failure | none (the rod cannot break) | detach, drop, collision (≥ 0.15 m/s or > 1 s) end the episode | a failure penalty is added |
| Seats | seat 1 trained, seat 0 by mirroring | the env is symmetric under a 180° turn; one policy sits in either seat | no seat id; the learner's seat is random per episode |
| Scenes | bottom → top, fixed start and goal, layout bank | start and goal zones (left ↔ right, trip ≥ 6 m), T1 / T4 / T8 / Maze | route fields work in the *trip frame* of each scene |

## Lengths and times

**Lengths.** 1 unit in 2D is LENGTH_SCALE = **3.6 m** in 3D: bar 1.8 m / rod 0.5. Geometric thresholds
are scaled by it:
- PRE / MID / POST change-of-mind phases: −0.45, −0.55, 0.05 units → −1.62, −1.98, 0.18 m;
- progress reward: 1 per 3.6 m of route;
- shaping-clip slack: 3 mm.

**Times.** 2D step counts × 0.1 s are written in **seconds**; the 3D code converts them with dt = 0.04 s.

| Quantity | 2D | 3D |
|---|---|---|
| Patience of a leader | 20–60 steps | 2–6 s |
| Patience of a hesitant partner | 5–20 steps | 0.5–2 s |
| Segment length | 30–600 steps, log-uniform | 3–60 s |
| Passive takeover | after 50–250 steps | after 5–25 s |
| Tap period | 4–12 steps (val: 15–30) | 0.4–1.2 s (val: 1.5–3 s) |
| Reaction delay, training | 0–5 steps | 0–0.5 s |
| Reaction delay, val | 7–9 steps | 0.7–0.9 s |
| Off-goal drag | 40–200 steps | 4–20 s |
| Wrong keys | 0.02 per step, each 1–3 steps | 0.2 per second, each 0.1–0.3 s |
| Role-tug grace + ramp | 10 + 20 steps | 1 + 2 s |
| Switch time in E2 | 150–350 steps | 15–35 s |
| Fast switch back | val: 15–30 steps; test: 5–15 steps | val: 1.5–3 s; test: 0.5–1.5 s |
| Force traces | EMA 1/10 and 1/30 per step | τ = 1 s and 3 s |
| Force history | 10 × 0.1 s | 10 samples, 3 decisions apart (1.2 s) |
| γ, λ | 0.995, 0.95 per step | 0.998, 0.98 per decision (same per second) |

Per-step reward terms become per-second rates × dt:
- time 0.001 per step → 0.01 / s;
- contact 0.01 per step → 0.1 / s;
- role tug 0.02 per step → 0.2 / s.

**Speeds** do not scale with length (the dynamics differ), so they are set relative to the 0.5 m/s cap:
- a follower sees motion above **0.1 m/s**;
- a leader counts as blocked below **0.15 m/s** of progress on its route.

## Partners: force → velocity (the biggest change)

A 2D partner pressed keys: a force of magnitude gain in one of 8 directions. Zero keys meant zero force,
and a zero-force agent is a dead weight that the other one can drag.

In 3D a robot commands a velocity, and its servo holds it with up to 65 N, more than the 22 N grip. A
partner that "presses nothing" would command zero velocity and become a wall. So every scripted partner
has a **wish** (`partners.py`) that runs through the 2D logic unchanged:
- lead along the route field, follow the bar's motion, hesitate, drag, tap;
- speed = gain, as a fraction of 0.5 m/s; direction = one of 8 world directions (arrow keys on a top-down
  view; continuous in the val tier);
- reaction delay and wrong keys apply to the wish.

A **Driver** (`driver.py`, below) turns the wish into an action. With c drawn per family, the command is

`(1 − c) × smoothed wish + c × the bar's velocity + a small correction toward the bar's pull`

| Family | c |
|---|---|
| leader | 0.05–0.3 (≤ 0.15 if it never yields) |
| steer | 0.3–0.8 |
| assist | 0.6–1 |
| passive | 0.85–1 |
| hesitant | 0.3–0.7 |
| any family, after it yields | 1 |

- No key held (tap off, not pressing): the wish is the bar's own velocity, i.e. go with the bar.
- **Passive** wishes to stand still, but follows by its share c: a heavy, lazy follower. This is the 3D
  version of the 2D dead weight. The demo will need the same for a human who presses nothing (an open
  decision, `README.md`).

Leading scripts slow down near obstacles: speed × 0.4 at the edge of the free cells, full speed from 0.6 m
of clearance. In the final stretch they slow down into the goal and hold the bar still (success needs 2 s
stopped within 0.25 m).

The partners stay **map-aware scripts**. They read the route fields and the bar's world state, as a person
who sees the map would. They are partners, not the policy under test.

## Scripted drivers: what the 3D physics demands (`driver.py`)

Before any training, two scripts that want exactly the same thing still tore the bar out of the wrists:
geo + geo detached in 14 of 16 T1 episodes. The reason is that the world is unforgiving:
- the wrists are 1200 N/m and let go at 22 N, so the grasp points must agree within about 2 cm;
- a velocity mismatch of 0.1 m/s detaches in about 0.2 s;
- each robot ramps at 0.5 m/s².

The Driver has four rules, each found by measurement:

1. **Smooth the wish.** At most 0.25 m/s² (half the robot's ramp), so a partner reacting one decision
   late can keep up. A full-speed step leaves the follower 0.02 m/s behind during the whole ramp, which is
   2 cm after 1 s.
2. **Follow by feed-forward, correct by force.** The follower's command is the bar's own velocity; the
   force term only corrects position (1/150 of the cap per N, a loop gain of 0.16 at 25 Hz). A pure
   force-admittance follower is either unstable (gain too high for the 40 ms loop) or too slow (it reaches
   22 N before it reaches full speed).
3. **Keep the bar rigid.** |v| + 2.5 |turn| ≤ 1 (fractions of the caps). Otherwise the grasp-speed cap
   shrinks the translation, but in free-yaw mode not the base's yaw rate. The base then out-turns the bar
   and the arm reaches its ±120° limit (`detach: arm_limit`).
4. **Unwind the arm.** The turn command is also the base's yaw rate. Beyond ±1 rad of base-vs-bar yaw
   (own proprioception), the turn is corrected back.

**Lengthwise alignment.**
- The RouteAgent turns the bar lengthwise along its route; with both seats doing it, geo + geo reaches the
  goal 16/16 on T1.
- A one-sided alignment (a scripted leader with a follower that only follows) lags and swings the
  follower's end into posts, so scripted leaders do not align (`ALIGN_GAIN = 0`).
- A trailing turn for followers made things worse: it fought the leader's alignment.

The baseline table after these fixes is in `EVAL.md`. These constraints apply to learned policies too: a
policy must lead gently and follow by matching the bar's motion. This is the 3D form of the 2D lesson
"resist a little, then yield".

## Route fields and decisions

The 2D bank computed, per layout:
- a geodesic field of the rod centre, for a level rod;
- per obstacle and side, a constrained field (a horizontal virtual wall ray);
- the real decisions (both sides possible and about as long).

In 3D (`routes.py`):
- A cell is free if the **pair rectangle** fits there at one of 12 bar yaws. The pair can turn the bar to
  fit, so no orientation is privileged; 2D used ±30° tilts of a horizontal rod.
- Each scene has its own **trip frame**: u = start → goal, r = its right normal. Side −1 = passing an
  obstacle on its left seen along the trip, as in 2D. Virtual walls are rays along ∓r from the obstacle's
  extreme point.
- Field v2 is unchanged:
  - outward fill with β = 2 inside blocked cells;
  - virtual walls are ridges, so no gradient points through them.
- Decisions:
  - the obstacle centre must lie between the start and the goal along u (in 2D they always did);
  - the decision rule is unchanged (both sides exist, lengths within 20 %, better side within 5 % of the
    shortest route);
  - at most 4 decisions, ordered along u.
- Clusters: obstacles closer than 0.6 m (the pair cannot pass between them) form one decision. T4 / T8
  obstacles may overlap; in 2D they were spaced. A decision that repeats the previous one (a row of posts
  across the trip) is dropped.
- Free space is computed in this order, stopping at the first that connects the start to the goal:
  - 0.25 m margin and ≥ 4 of 12 yaws fitting (scripts with keys and lag do not graze);
  - 0.25 m margin at any yaw;
  - 0.05 m margin, as in the spec's route check.
- The last stored field is the clearance from the nearest blocked cell; scripts slow down with it.
- Grid: 0.1 m. Banks store fields as uint16 at 5 mm. A field takes 1–3 s per scene, so training uses
  precomputed banks.

## Observation

- The 2D observation had: own position, velocity, goal, obstacle slots, force + 10-step history, rod
  angle, rod direction to the partner, seat id, and force traces.
- The 3D observation (`features.py`) = the **spec's reference observation** (93 numbers), plus a force
  history (60) and force traces (7).
  - The reference observation already holds the own heading and velocity, the bar pose and velocity, the
    own sensed wrench, the goal, and 8 obstacles within 4 m. The bar's long axis points from the own end
    to the partner's end, which replaces the 2D rod direction.
  - The force history and the traces are taken in the **own bar frame** (x toward the partner). They stay
    meaningful when the base turns under the free-yaw wrist.
- No seat id: the env is seat-symmetric.
- The 2D absolute position is gone; the reference observation is egocentric (spec v3 section 4).

## Reward

The structure of the 2D reward is kept. New terms:
- a **failure** penalty for detach, drop and collision;
- the 2D internal-force penalty became a **strain** penalty on the own horizontal wrist force.

The 2D wall penalty is dropped: walls are physical in 3D, and touching them is a contact or a collision.

Values are in `RECIPE.md`.

## What was not ported

- **VMAS environments, GPU batching and the mirror trick.** TidyCarry is a per-instance CPU simulator; we
  use worker processes instead.
- **2D checkpoints.** They have different observations, actions and physics. They stay in zsc-carry.
- **The pygame demo.** The 3D demo will be rebuilt on MuJoCo rendering. Its design from 2D is in
  `zsc-carry/docs/17`: partner switcher, experimenter marks that never reach the policy, and the role
  panel from the head.
- **The cron watchdog and the meow2 GPU queue.** These are host-specific; a simpler runner will be added
  when training starts.
