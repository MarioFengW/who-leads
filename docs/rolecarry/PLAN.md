# rolecarry — overall plan

Owner: uuuu9923. Living document: change it when a decision changes. Day-to-day status is in
`PROGRESS.md`; hand-over notes for a new session are in `HANDOVER.md` (written on request).

## Question

Two TidyBots carry a 1.8 m bar and feel each other only through it (spec v3). **Who decides the
direction, and can one policy tell whether its partner is leading and complement it?** It should yield
to a persistent intent, take the lead when the partner is passive, and switch when the partner switches,
whatever seat it sits in.

This continues the 2D zsc-carry line (`legacy-2d/`) in the team's 3D world. The team's title is "who
leads".

## Framing decision (Dec 19)

**One axis — who decides (leader ↔ follower) — plus role switching.** This replaces the 2D four-quadrant
role map (authority × effort). Why:
- In 3D the effort axis is physically weak:
  - each 46 kg base drives itself, and the bar (1.92 kg) is held by stiff wrists, so both robots move at
    one velocity;
  - "who does the work" mostly collapses into "whose intent dominates", which is authority again;
  - in the port, assist and passive partners differ by one following-share parameter.
- The team's question and Mario's metrics (heading authority, yield latency) live on this axis.
- Fewer moving parts while the 3D physics itself is still being tamed.

**What is kept from the quadrants: leaders differ in how strongly they show their intent.**
- In 2D, a pool whose leaders always pushed at full strength (v6) taught "weak push = no authority".
  Held-out slow taps were then followed 0.05 of the time.
- Adding weak and tapping leaders (v7) fixed it: 0.84.
- A human with a keyboard taps, hesitates and reacts late, so the demo will meet weak leaders.

The 2D four-cell pool is still in the code (`--pool quad`) for a later comparison.

## Batch 1 (night of Dec 19)

Two arms × 3 seeds, everything else identical:

| Arm | `--pool` | Leaders in the training pool |
|---|---|---|
| **A** (main) | `axis` | half strong (intent 0.6–1, steady); half weak (steady 0.15–0.5, or full-speed taps on 15–50 % of 0.4–1.2 s) |
| **B** (control) | `binary` | always full strength, steady |

Both arms:
- followers 35 % (lazy followers, half take over after 5–25 s), hesitant 15 %;
- switching, changes of mind (PRE / MID / POST), yielding after 2–6 s blocked (never if a ≥ 0.8), drags;
- `--p-dead-end 0.15` (the open 2D v7b fix: 15 % of episodes end with a partner passive for good);
- role head on partner authority only (`--role-targets a`, aux 0.2);
- privileged critic, min-std 0.1, μ penalty 1.0;
- the reward and PPO settings of `RECIPE.md`;
- spec rules during training (collisions end the episode);
- scene banks T1 / T4 / T8 × 512, equal weights;
- seeds 1, 2, 3 (`B1_axis_s1`, `B1_binary_s1`, ...).

Steps: each run gets an equal share of meow2's free cores. Up to 100M decisions if the throughput allows
it before morning, at least 40M; checkpoints every 25 iterations. The numbers actually used are in
`PROGRESS.md`.

Compute:
- the simulation runs on CPU worker processes;
- a GPU is used only if the benchmark shows it saves ≥ 20 % wall time, and then all runs share one card;
- a cron watchdog (`scripts/rolecarry/watchdog.sh`) restarts dead runs from `latest.pt` and keeps the
  night's GPU use within the budget the user gave (16 GPU-h; the guard stops GPU use at 14 h).

### What batch 1 should answer

Evaluated on our validation scenes (key 1), validation tier, both seats.

| Question | Measure | Read |
|---|---|---|
| Does it learn the task at all in 3D? | spec self-play success; success with a lazy follower | first sanity check |
| Does it follow a strong leader? | `leader_strong` partner authority, resistance by lead time, paired follow (base) | A ≈ B expected |
| **Does it follow a weak or tapping leader?** | `leader_weak`, `leader_tap` authority; paired follow (weak, tap_slow) | **A > B is the 2D result; this is the batch's main comparison** |
| Does it lead a passive partner to the goal? | `follower` success; `leader>follower` success | must be high in both arms |
| Does it switch? | latency on `leader>follower`, `follower>leader`, `leader>mind` | |
| Seed spread | all of the above, per seed | 2D had one bad seed in three |

### Decision rules (written before looking)

1. **A beats B on weak/tap following** (≥ 0.15 absolute on paired follow weak/tap_slow, seed means, with
   no loss on passive success) → the strength-diversity result carries to 3D. Keep the axis framing;
   batch 2 goes to robustness and the demo.
2. **A ≈ B** → in 3D the strength of the intent matters less (the wrists may make intent obvious
   whatever the strength). That is a result too; keep the simpler pool and report it.
3. **Neither learns the task** (spec self-play success < 0.3 on T1) → fix learning first (curriculum,
   `--soft-contacts`, reward scale) before any role question.
4. **Leading a passive partner fails** (< 0.8) → raise `--p-dead-end` or tune the lazy follower; this
   was the 2D failure too.
5. The four-quadrant pool (`quad`) is tried when compute is free and the axis result is in, or if A
   shows a gap the effort axis could explain (it follows weak leaders but works against an assisting
   partner).

### What batch 1 actually was and what it showed (Dec 19)

- 2 arms × **2** seeds, not 3: the user's cgroup allows 16 CPUs. 15.6–17.0M decisions per run.
- Rules 3 and 4 fired: spec self-play success 0, passive-partner success 0. Axis vs binary is not
  readable. Details in `results/rolecarry/batch1/SUMMARY.md`.

## Diagnosis (Dec 19) and what it changes

Full tables: `results/rolecarry/diag/SUMMARY.md`. Two separate problems:

1. **The policy does not learn to lead**, although leading is feasible (geo 0.79 on the training
   passive pool) and correctly rewarded. This is exploration / optimisation: the std collapsed with
   entropy coefficient 0, and half of the episodes are near-unwinnable (point 2), which drowns the
   signal.
2. **The scripted leaders are bad leaders in 3D.** An ideal follower reaches only 0.08–0.34 with
   them, because the leader's own robot hits obstacles. Geo leads the same follower to 0.79. A
   follower cannot learn "yield to the leader" from episodes the leader loses anyway.

Proposed order (to agree with the user):
1. Training ablations `D_*` (running): passive pool ± entropy ± soft contacts, and axis + entropy.
   They show whether PPO can learn to lead at all, and with what.
2. **Fix the scripted leader** so that a lazy follower (`lazy0.9`) reaches ≥ 0.7 with a strong leader.
   This is a change to the partner pool, so it is a framing-level change: check it against the
   one-axis framing, and do not patch case by case. Candidate: drive the leader with the same
   controller as geo (field, alignment, no own following share), keeping intent strength and timing
   as the only role variables.
3. A curriculum: lead a passive partner first, then the full pool. Or warm-start from the `D_pass_*`
   winner.
4. Then rerun batch 1 (axis vs binary), and the quad arm only if compute is free.

### Decision (Dec 19, 14:10): stay with pure RL; speed up exploration, not imitation

The `D_*` ablations (passive pool, 8M decisions) did not learn to lead: entropy and soft contacts do
not help. The user chose to stay with pure RL as in the 2D line (no behaviour cloning / DAgger) and
to try two training-only changes that do not touch the env, the observation, the reward or the
evaluation:

1. **Action repeat** (`--action-repeat 3`): the policy holds each action for 3 decisions (0.12 s).
   The env still runs at 25 Hz. This puts the policy back near the 2D time scale (0.1 s steps):
   episodes are 3× shorter in actions, and exploration noise is no longer averaged away at 25 Hz.
   γ and λ stay per decision (PPO uses γ³, λ³). The checkpoint stores k; `RoleCarryAgent` holds its
   actions the same way in evaluation.
2. **Reverse start curriculum** (`--start-curriculum`, `curriculum.py`): 75 % of training episodes
   start 80 % of the way along the route (field 0, a pose that touches nothing); each worker moves the
   start back by 0.1 whenever 20 curriculum episodes succeed ≥ 50 %. 25 % always start at the scene's
   own start. The start comes from the route map, not from anyone's actions; evaluation always uses
   the scene's start.

Runs `E_rep3` (1) and `E_rep3_rev` (1 + 2): passive pool, entropy 0.005, seed 11, 7 workers each,
8M decisions, val evaluation as for `D_*`. Gate: training success from the scene's own start
(`success_full`) ≥ 0.3 → carry the recipe to the full pool once the scripted leader is fixed.

## Timeline

| Date | Milestone |
|---|---|
| Dec 19 (night) | batch 1 trained and evaluated (CPU eval in the morning) |
| Dec 19 | batch 1 read: neither arm learned. Diagnosis (scripted leaders, exploration); `D_*` ablations |
| Dec 19–20 | fix the leader script + learning recipe; rerun batch 1; team cross-play with Lucas's agents (adapter) |
| Dec 21 | soft poster deadline: 2D story + first 3D numbers + figures (role results, resistance over lead time, replays) |
| Dec 22–27 | 3D demo app (MuJoCo first and third person, keyboard partner, role display), final checkpoints, sealed tests |
| Dec 28 | poster and demo |

## Later work (not batch 1)

- Sealed tests after a checkpoint is chosen: test tier, team test set (key 0), detour test (E6, to port).
- POST (change of mind after commit) as an evaluation set.
- Cross-play adapter for Lucas's SB3 agents.
- 3D demo; what the human robot does with no keys pressed (a lazy follower, like the passive partner).
- Throughput work if needed (the partner, Driver and features are pure Python, about 1.2 ms per decision).

## Decision (Dec 19, 16:00): make the finish learnable, as an ablation

The replay diagnosis (`results/rolecarry/diag/SUMMARY.md` section F) found that the bottleneck is
the success rule's still 2 s hold, not travel. The critic never learned the success reward, and the
curriculum never moved. Principle: the reward and the critic must see what the success rule sees.
The actor's observation stays as it is: holding still needs no memory, so no actor hold timer.

Three runs, same seed, passive pool, action repeat 3, 12M decisions, one change added at a time:

| run | change |
|---|---|
| `F_cur` | B: curriculum threshold `up` 0.5 -> 0.3 (Florensa's 0.1-0.9 band of good starts) |
| `F_cur_cg` | B + A2: the critic also sees the bar centre to the goal and `time_in_goal` (`--critic-goal`) |
| `F_cur_cg_hold` | B + A2 + A1: potential-based hold shaping, phi = time_in_goal / 2 s, weight 1 (`--r-hold-potential 1`); needs A2 so the potential is in the critic's state |

What to read: success near the goal, whether `cur_level` moves back, `success_full`, the critic's V
on geo's hold states (`F_trace/critic_probe.py`), and val against geo. Gate as before:
`success_full >= 0.3`.

## Decision (Dec 19, 22:30): the mean action over-pulls; act the expected action, then anneal

The user chose to fix the over-pulling deterministic action first (route following later).

Diagnosis (`F_cur_cg_hold`, 48 real starts, passive partner): the mean action detaches 0.71, the
sampled policy 0.15. Scaling the sampled noise by 0.25 / 0.5 / 0.75 gives detach 0.42 / 0.15 / 0.06.
The policy pulls with mu near the bound (a0 about -0.9) and trains on clipped Gaussian samples, so
the command the env executed on average, E[clip(a, -1, 1)], is weaker than clip(mu). Acting
E[clip(a)] deterministically gives detach 0.21 and success 0.29 (best so far from real starts).

Changes:
- `RoleCarryAgent` deterministic mode now acts `Actor.expected_action` (E[clip(a)]); `raw_mean=True`
  / `--raw-mean` (evaluate.py, trace.py) reproduces the old clip(mu). Results before Dec 19 22:30
  labelled deterministic used clip(mu).
- Training side: `train.py --init CKPT` (new run from a checkpoint's actor + critic) and
  `--std-anneal FROM,TO` (log-linear cap on the std over the run), so the policy must keep its
  force in check without its exploration noise.

Runs (from `F_cur_cg_hold/final.pt`, real starts, passive pool, critic goal + hold 1, 8M decisions,
CPU because the GPU quota is below the keeper's guard):

| run | difference |
|---|---|
| `G_cont` | control: same settings, ent 0.005, std free |
| `G_anneal` | ent 0, std capped 0.45 -> 0.15 |

Read: training success / detach on real starts (the noise shrinks in `G_anneal`, so its training
numbers become those of the near-deterministic policy); val follower deterministic (expected
action) vs `F_cur_cg_hold` with the same action; `G_anneal` sampled vs deterministic should
converge. Gate unchanged: `success_full >= 0.3`.

## Decision (Dec 20, 01:20): route starts, overnight protocol

The user chose to fix the start-of-route collisions by starting part of the training episodes at
random points along the route. Not allowed (user: cheating): any route direction or subgoal in the
actor's observation. Route fields stay on the training side (start states, reward, critic).

Implementation: `StartCurriculum` gains a fixed `uniform` mode (with probability `p_normal` the
scene's own start, otherwise skip ~ U(lo, hi) down field 0 via `advanced_start`, which keeps the
bar's yaw relative to the route); the training log adds real-start outcome rates
(`collision_full`, `detach_full`, `timeout_full`).

Night runs (from `G_cont/final.pt`, std 0.41; passive pool, critic goal, hold 1, action repeat 3,
12M decisions, ent 0, std annealed 0.41 -> 0.15):

| run | starts | seed |
|---|---|---|
| `H_ctrl` | real starts only | 13 |
| `H_route` | half real, half U(0.05, 0.8) along the route | 13 |
| `H_route_s2` | same as `H_route` | 14 |

Pre-registered reading: primary = real-start collision and `success_full` over the last 2M
decisions; secondary = real-start traces (n 48: collision, route vs straight cosine). Route starts
"help" only if both seeds beat `H_ctrl` by more than the noise (training rates +-0.03, val +-0.1).
Each run gets one val evaluation (key 1, tier val); selection uses training-scene metrics only.

Overnight protocol (user): keep 8 GPU-h for the day (keeper `gpu_guard` 30,600 s); if the runs
fail, diagnose (step through replays when the cause is unclear) and try an improvement directly;
a change of direction is allowed if the method itself fails; the four-quadrant role training and
evaluation of the original plan is the last resort. Everything is reported in the morning with the
reasoning.

## Decision (Dec 20, 03:35): route starts do not help; give the actor near-field perception

Reading of the route-start runs, as pre-registered: no help beyond the noise (`H_route_s2` equals
`H_ctrl` in training; val within 0.1), and the beeline is unchanged (cosine with the route where it
and the straight line differ: 0.49-0.54, geo 0.98). Collision stays at about 0.30.

Why (`results/rolecarry/diag/SUMMARY.md` section J): the learner's own base drives into obstacles
at full command without slowing; its action does not depend more on the obstacle slots when one
is close, and the clearance around its base is not decodable from the actor's hidden layer. The
actor sees the goal direction and only local obstacles, so "head for the goal, go around what is
in the way" is the right local strategy; what is missing is the "go around" part, i.e. near-field
avoidance. Covering more route states cannot teach it.

Two candidate causes, tested as a 2x2 from `H_route/final.pt` (12M decisions each, seed 15,
route starts kept, std cap 0.2 -> 0.1):

| run | rays | proximity cost |
|---|---|---|
| `I_ctrl` | - | - |
| `I_ray` | 16 | - |
| `I_prox` | - | 1 per s within 0.2 m |
| `I_ray_prox` | 16 | 1 per s within 0.2 m |

- Perception: `--feat-rays 16` appends a range sensor recoded from the 8 obstacle slots the
  actor already has (free distance from the base footprint's edge along 16 directions, capped at
  2 m). Same information, no route, no partner: a lidar-like coding an MLP can use directly.
- Signal: `--r-proximity-per-s` adds a training-side cost while either base or the bar is within
  the margin of a wall or obstacle, so the policy is told it is getting close before the -1 at the
  touch.

Reading: primary = real-start collision and `success_full` over the last 2M decisions against
`I_ctrl`; an arm helps if collision drops by more than 0.05 (training noise about 0.03) without
losing success. Secondary: traces (n 48) with `approach.py` / `obstacle_probe.py` (does the action
now react to a close obstacle?), then one val evaluation each.

Update (04:38): at 4.5M the 2x2 arms do not differ and the ray columns of the warm-started actor
are still near zero (norm 0.06 vs 1.5 for the obstacle slots): the test is inconclusive, not
negative. The proximity arms stop; a from-scratch pair takes their slots: `S_base` (the
`F_cur_cg_hold` recipe, seed 16) and `S_ray` (the same + rays), until 08:00. Reading: real-start
collision and success at matched decisions (from scratch, collision should first appear once the
curriculum reaches the real starts, about 6M in `F_cur_cg_hold`).

## Decision (Dec 20, 08:40): keep the rays; the next step is for the user to choose

Result (`results/rolecarry/diag/SUMMARY.md` J4): rays lower collisions in three independent
comparisons. Val follower collision falls from 0.32 to 0.21 (warm start, 12M), from 0.34 to 0.20
(warm start, new seed), and from 0.30 to 0.06 (from scratch); follower success rises by 0.13 to
0.22. Only the from-scratch actor wires the rays in fully and reacts more to close obstacles; it
stops more instead of going round (timeout 0.33). Leading is unchanged (about 0). One seed per
from-scratch arm.

`--feat-rays 16` becomes part of the actor input for new runs (it recodes information the actor
already has; no route, no partner state). The proximity cost stays an untested option.

Options, not started (the user picks):

1. From scratch with rays plus the `G_anneal` recipe (expected action, std annealing), longer
   than 15M, 2 seeds; `S_ray/final.pt` can be the warm start of one.
2. Seed replicate of the `S_base` / `S_ray` pair, to make the from-scratch result two-seed.
3. Back to leading: the scripted leader fix and active-leader partners (open since Dec 19);
   rays do not change the leading results.

## Decision (Dec 20, 09:40): from scratch with rays + proximity cost + annealing (user's choice)

Why the proximity cost now: in the `I_*` traces, 22 of 32 `I_ctrl` collisions earn route progress
until the touch (the route field is for the bar centre and accepts a cell if the pair fits at 4
of 12 yaws, so it says nothing about the own base's footprint); the rest close on the goal off the
route, where the reward already penalises. Rays remove most of the first kind (9 of 26 in
`I_ray`); the reward still carries no footprint signal before the touch. In the 2D line the same
gap did not matter because a contact did not end the episode and the point agents slid off round
obstacles (0.3-1.8 contacts per successful-policy episode); in 3D a soft contact detaches instead
(`D_pass_soft`), so the policy has to avoid ahead of time.

`K_ray_prox`: the `S_ray` recipe (reverse start curriculum, critic goal, hold 1, ent 0.005, rays
16) + `--r-proximity-per-s 1 --r-proximity-margin 0.2` + std cap annealed 0.6 -> 0.15 over 30M
(expected action in evaluation is the default). The cap starts at the from-scratch std (0.6)
instead of `G_anneal`'s 0.45; ent 0.005 is kept so that the std sits at the cap and follows the
schedule. Seed 18, 10 workers x 16 envs (same 160 envs as `S_ray`), alone on GPU 0. Leading is not
touched. Val as before when done.

Reading: against `S_ray` at matched decisions (training, real starts) and in val: collision,
timeout and success. Confounded: prox and annealing change together (one run, by the user's
choice); a split needs `S_ray` + annealing alone.

Update (10:45): at 8M `K_ray_prox` trails `S_ray` (success 0.01-0.05 vs 0.17-0.18, timeout 0.90-0.93
vs 0.61-0.62, curriculum stuck at skip 0.6). Likely cause: the cost scale. 1 per s near an
obstacle is 7x the progress rate at full speed (0.14 per s), so squeezing through a narrow passage
pays less than stopping. `K_ray_prox02` (user's choice): the same run with
`--r-proximity-per-s 0.2` (the order of progress and of the 0.1 per s contact cost), seed 18, 8
workers x 20 envs (same 160 envs), beside `K_ray_prox` on GPU 0 (spare CPU; the quota is charged
per GPU, not per process). Reading: `K_ray_prox02` vs `K_ray_prox` vs `S_ray` at matched decisions,
then val.

## Decision (Dec 20, 14:30): follower recipe first; replicate, sweep, select (pre-registered)

The user's priority is the follower policy's performance. Leading waits until the follower recipe is
stable. Training moves to the CPU workstations ws1-ws10 (`ws_sync.sh`, `ws_dispatch.sh`; queue
lines `NAME|wsN|args`), CPU only, no GPU quota.

Base recipe = `K_ray_prox02`: from scratch, passive pool, reverse start curriculum, critic goal,
hold potential 1, ent 0.005, rays 16, proximity 0.2 per s within 0.2 m, std cap 0.6 -> 0.15 over
the run, action repeat 3, 160 envs, seg 128, 30M decisions.

Stages (one variable at a time; each arm at least 2 seeds, new seeds only):

| Stage | Arms | Seeds |
|---|---|---|
| R: reproducibility | base | 3 new seeds |
| L: length | 60M, std cap 0.6 -> 0.15 over the full 60M | 2 |
| B: batch (separate experiment) | 640 envs (seg 128), 30M | 2; control = the R seeds |
| P: proximity (after L and B) | 0.1, 0.4 per s (0.2 = the R seeds) | 2 each |

- P uses the base, unless L or B wins by the rule below; then P uses that setting, with its own
  0.2 arm.
- B is read only against its control (same recipe, 160 envs) and never mixed into the other
  comparisons.

Evaluation of every run: `final.pt`, val (key 1, tier val, base variant), n = 96 per row, the same
command as before. Never the sealed test tier, key 0 or E6.

Selection rule (written before any of these results):
- Primary: val follower success, mean over seeds.
- An arm beats the base only if its mean is higher by more than max(0.05, 2 x the standard error
  of the difference, from the seed spread).
- If no arm beats the base, the base stays. Ties go first to lower follower collision + timeout,
  then to higher leader_tap success.
- `K_ray_prox02` itself (seed 18) counts as one more seed of the base, already seen. It is
  reported, but the rule is read on the new seeds.
- Best checkpoint for the diagnosis: for the selected recipe, evaluate the checkpoints of its
  last third. Use the best by val follower for traces, `obstacle_probe` and replays only. This is
  a diagnostic choice, not a claimed number.

Gate for going back to leading: seed-mean val follower success >= 0.75 (every seed >= 0.65),
follower collision <= 0.10 seed mean. The user's provisional 0.7 is raised by 0.05 because one
seed of 96 episodes has a standard error of about 0.05. The final target is higher.

User's standing direction (Dec 20, 15:05), recorded as said:
- The aim is the policy's performance. When needed, the whole line may be restarted from scratch.
- A layout with many more workers per run (faster per run) is welcome **if** it does not quietly
  change the recipe. Not needed now (the current runs are fine). If tried, it is its own
  experiment against the base:
  - the curriculum must stop depending on the worker layout, e.g. one shared curriculum state
    across workers, or `window` scaled to the envs per worker;
  - compare its val (same rule) with the 8 x 20 base, at least 2 seeds.
- Cheating check at 15:05, every queued run:
  - The actor sees only `robot_view` features (reference observation, own-wrench history and
    traces) plus rays recoded from that view's own obstacle slots; config `features` = history 10,
    stride 3, rays 16; obs_dim 176.
  - Route information is used only by the start curriculum, the reward (progress, proximity) and
    the critic.
  - Evaluations use scene key 1, tier val (no `--official`, no `--unseal`).
  - `test_features_hold_no_partner_information` and `test_slot_rays_match_ray_marching` pass.
