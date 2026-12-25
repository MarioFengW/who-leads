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
  then to higher leader_tap success. *(Second tie-break dropped Dec 20 19:25, before any L / B640x4 /
  P result existed: see "What the replays found", item 3.)*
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

## Decision (Dec 20, 16:05): review of the set-up; pre-registered before B640 / R / L results are read

The user approved five changes after a review of the set-up (`PROGRESS.md`, Dec 20 15:40). Written
at 16:05; `B640_*` val files exist but were not opened before this note.

1. **B is not a batch-size test at 30M.** `--minibatches` is fixed at 8, so 640 envs make 4x fewer
   gradient steps per decision; the per-worker curriculum moves 4x slower per decision; the std is
   annealed per decision. `B640_s24/25` (30M) are read only as "the same decision budget with 640
   envs", never as "larger batches do not help". New arm **`B640x4`**: 640 envs (32 x 20), 120M
   decisions, std cap 0.6 -> 0.15 over the 120M. Per iteration everything matches the base (number
   of updates, curriculum pace, annealing); only the samples per update grow 4x. Seeds 26, 27 on
   free hosts. Read against the R seeds with the selection rule of 14:30. Stage P keeps seeds 28+.
2. **Final selection and the gate move to fresh scenes.** Stages R / L / B / P are screened on key
   1 exactly as pre-registered (n 16 per task, all rows). The final choice of recipe, the best
   checkpoint for diagnosis, and the gate are read on **scene key 2** (never read before; not used
   by rolecarry code or docs), `--set fixed --roles axis`, rows `follower` and `leader_tap`, n 64 per
   task (384 episodes per row), tier val, base variant. Recipes are compared paired by scene and
   seat (same scenes for every subject). Key 2 is spent once per final decision; it does not
   replace key 1 for screening.
3. **Stage 2 is prepared in parallel** (no training): the scripted-leader fix (open decision 1 of
   Dec 19) behind a partner option, so existing pools are unchanged. Target: an ideal follower
   (`lazy0.9`, `comply`) reaches >= 0.7 with a strong leader on key 1 val scenes, as geo leads a
   passive partner to about 0.73.
4. **Exit clause for the gate.** If after stage P no arm reaches the gate (seed-mean key-2 follower
   success >= 0.75, every seed >= 0.65, collision <= 0.10) and the best arm does not beat the base
   by more than 0.05 (a plateau), stage 1 stops: stage 2 starts with the best recipe. Reason: geo,
   which sees the route, leads the passive partner to about 0.73 on val, so 0.75 asks a route-blind
   actor to beat a route-aware script. Stage 2 then compares, pre-registered: (a) from scratch on a
   mixed pool (passive + leaders), (b) warm start from the stage-1 checkpoint. Reason: under
   `--pool passive` the force-history, wrist and bar-velocity inputs stay at their initial weight
   size (`B1_axis_s1`, trained with leaders, has bar velocity 4.75 / wrist 2.90 per column vs about
   1.8 / 1.9), and warm-started actors wire in idle inputs slowly (SUMMARY J4).
5. **Words.** Reports call row `follower` "lead-passive success (row `follower`)": the partner is
   passive and the learner leads. Stage P is unchanged.

## Decision (Dec 20, 16:35): stage-2 leaders and their evaluation (user approved)

From SUMMARY section L (the leader fix and why every `leader_*` val row has been near 0):

1. **Stage 2 uses `--leader-ctl geo`**, in training and in evaluation. Results before this note
   stay v7 (the default); they are not re-read.
2. **New evaluation tier `val2`; `val` stays as it was.** `val2` = `val` except that the +-35
   degree offset on a leader's wish fades near obstacles: offset x f, with f = (s - 0.4) / 0.6 and
   s = `slow_near_obstacles` (0.4 at the edge of the free cells, 1 from 0.6 m inside), so the full
   offset in the open and none at the edge. Why: a human's direction is imprecise in the open and
   corrected near obstacles; a fixed offset next to a post is a leader that crashes, not a leader
   with imprecise intent. Acceptance, written before measuring: `comply` with geo-controlled
   leaders reaches >= 0.6 on `leader_strong`, key 1, n 96. If it does not, `val2` is not used and
   the offset is discussed again. Stage-2 leader rows are read on `val2` (key 1 for screening; key
   2 for final decisions, PLAN 16:05 item 2).
3. **A scripted assisting follower (`assist`)** as the ceiling for weak and tapping leaders (open
   decision 2 of Dec 19). It has no intent of its own: it adds effort along the bar's recent motion
   (full speed in the direction of the bar's velocity average once the bar moves, slowing near
   obstacles like the scripted drivers), else goes with the bar. It is a reference, not a
   candidate.

Amendment (Dec 20, 16:50; user approved after a side-chat review; written before any `val2` or
`assist` number exists):
- **Held-out leader style.** Every stage-2 leader evaluation also runs the same rows with
  `--leader-ctl v7` (8-key wishes, closer to a keyboard player), as a generalisation row. v7
  leaders also crash on their own, so these rows are always reported next to the `comply` and
  `assist` ceilings on the same rows, never as absolute numbers. Mixing v7 leaders into training
  is a separate variable, tested later on its own.
- **Scope of `val2`.** It measures imprecise direction in the open, the 0.7-0.9 s delay, slow taps
  and switch-back. It does not measure imprecise intent next to obstacles: that is the v7 row
  (up to 22.5 degrees off everywhere). The side choice at a decision is the follow test (always
  tier train). The fade uses the drivers' existing `slow_near_obstacles` mapping: no free
  parameter. A review suggestion to let the offset change only the "shown" intent while the
  leader's robot drives correctly cannot be built here: each robot has one velocity command, and
  the partner is felt only through the bar's motion and the wrist force it causes.
- **Measured once.** `val2` and the ceilings are measured once (key 1, n 96). If `comply` misses
  0.6 on `leader_strong` (geo leaders), that is reported and nothing is retuned. This is done
  before any stage-2 learner result exists.
- **Labels.** Every reported leader-row number names its tier and `leader_ctl`; `val` and `val2`
  numbers are never compared with each other.
- **`assist` uses only what the learner can know**: the bar's motion and the own robot's
  obstacle slots (the same rays as `--feat-rays`), no route map. It is a measuring stick only:
  never a training partner or teacher (pure RL), and its score is not a target the learner must
  reach (the learner may find other or better ways).

## The goal, as restated by the user (Dec 20, 16:45)

What the whole line is judged by (the stage-1 / stage-2 work serves this):
- The policy switches between leading and following **adaptively, from the partner's behaviour**.
  If the partner gives up, it takes over and keeps leading to the goal.
- **Adversarial or out-of-distribution players** (the demo will have them). Example: after an
  obstacle is passed, the player pulls the opposite way. Ideal response:
  - tug briefly to show it knows where the goal is, without ever dropping the bar or letting it
    detach;
  - then yield and cooperate, while still trying not to hit obstacles.
- **Demo players vary**: long presses, taps at different frequencies, random walking, steering into
  obstacles. Participants should feel that the policy coordinates and collaborates with them.

Implications for later stages (not scheduled yet; to be designed and pre-registered before
stage-2 results are read):
- A held-out "demo player" evaluation suite with styles the pool does not train on: reverse pull
  after an obstacle (POST change of mind), random walker, obstacle seeker, a sweep of tap
  frequencies, long press with 8 keys. For adversarial styles the measure is not success but
  detach / drop rate (target about 0), time to yield, and collisions.
- Detach and drop with active leaders are high today (val detach 0.2-0.6 on leader rows): the
  "never drop the bar" part needs its own reading.

## Decision (Dec 20, 18:05): leader rows on tier train; feasibility of weak / tap leaders (user approved)

From SUMMARY section M (`val2` and `assist` failed their pre-registered checks):

1. **Stage-2 leader rows are read on tier `train`**, with geo leaders (`--leader-ctl geo`) and the
   held-out v7 leaders (`--leader-ctl v7`), always next to `comply` on the same rows (tier train,
   key 1: `leader_strong` 0.72 geo / 0.57 v7). No new tier and no new parameter. `val2` is not
   used. Imprecise intent is the v7 row's 8-key wish (what a keyboard player does). The other `val`
   traits (0.7-0.9 s delay, slow taps, switch-back) move into the future demo-player suite.
2. **Oracle feasibility check for the weak and tapping rows.** An oracle follower that reads the
   scripted leader's current intent field (`shaping_fid`) and drives it with geo's controller
   (continuous, slowed near obstacles, straight in the last 1 m), following share c 0 or 0.5. It
   *sees the partner's route*: it only says whether a row can be won at all, it is not a fair
   ceiling, and it is never used for training. Rows `leader_strong`, `leader_weak`, `leader_tap`,
   `leader>mind`; tier train; key 1, n 96; geo and v7 leaders. Measured once.
   Reading (written before running), per row, best oracle variant with geo leaders:
   - >= 0.5: winnable; the row stays as defined.
   - < 0.2 with detach or timeout as the main failure: not winnable in 3D as defined. A
     redefinition of the weak leader is proposed to the user (e.g. weakness as low insistence /
     short patience instead of low speed); nothing is changed without them.
   - 0.2-0.5: hard but possible; reported, discussed with the user.

Note (Dec 20, 19:05, user's choice): stage P is queued on the base now, before L and B are read
(`P01_s28` ws9, `P01_s29` ws1: 0.1 per s; `P04_s30` ws10, `P04_s31` ws8: 0.4 per s; the R seeds
are the 0.2 arm). The ws hosts run the code synced at 14:50, the same as the R runs. If L or B
later beats the base by the 14:30 rule, P is run again on that setting with its own 0.2 arm.

Note (Dec 20, 21:45, user approved; written before any of these runs started): `B640x4` beat the
base by the 14:30 rule (SUMMARY P: 0.859 vs 0.753), so by the note above stage P is run again on
the `B640x4` setting (640 envs = 32 x 20, 120M decisions, std cap 0.6 -> 0.15 over the 120M):
`P01x4_s34` (ws9), `P01x4_s35` (ws3): 0.1 per s; `P04x4_s36` (ws10), `P04x4_s37` (ws8): 0.4 per s.
`B640x4_s26/27` are the 0.2 arm. These hosts run the 14:50 code, the same as `B640x4`. Read with
the 14:30 rule against `B640x4_s26/27` only (not against the R seeds); evaluation is the stage-1
command (val, key 1, n 96 per row). If neither arm wins, the recipe for stage 5 is `B640x4` with
proximity 0.2.

## What the replays found, and what to change (Dec 20, 19:20; proposals, not decided)

From SUMMARY N2. Each item says whether it needs a change and how; none is applied yet.

1. **Scripted leaders never orient the bar** (no lengthwise turn since Dec 19). The leader is in
   front only when the follower lets the bar swing; a person would first turn so that their own
   end leads, then lead. Change: yes, as an added leader *style*, not a replacement. An "orienting
   leader" turns the bar so that its own end points along its intent, only where there is room
   (`slow_near_obstacles` = 1, the drivers' existing open-space test), and leads without turning
   near obstacles (the Dec 19 reason for no turn). Order: first a held-out evaluation row with its
   `comply` ceiling, measured once; then a share of the stage-2 training pool as its own variable.
2. **Tapping leaders barely steer** (a 0.12-0.36 s tap through the scripted Driver's 0.25 m/s^2
   ramp moves the command by at most about 0.03-0.09 m/s; between taps the leader goes with the
   bar). Whether this is right depends on the demo's keyboard mapping: what one key tap does to the
   player's robot (its ramp; whether a released key means "go with the bar"). Change: decide that
   mapping with the user first, then make the scripted tap leader express taps the same way (for
   example the robot's own 0.5 m/s^2 ramp during a tap), and sweep tap frequencies in the
   demo-player suite.
3. **`leader_tap` success is not evidence of following.** Change: in reports, never read it as
   following. **Applied (user, 19:25):** the 14:30 rule's second tie-break ("then higher
   leader_tap success") is dropped; ties go to lower follower collision + timeout only. Written
   before any result of `L60_*`, `B640x4_*` or `P*` existed (none had landed at 19:25). Stage-2
   evidence of following = the follow test and rows whose leader leaves the learner's own way
   (testing routes, change of mind), on tier train with geo and v7 leaders.
4. **A passive-trained policy fights a strong leader** (`R_s19`: bar sideways, own direction, detach
   at 5.5 s). No change: this is what stage 2 trains.
5. **Tooling.** `N_oracle/replay.py` does not record the partner's wrist force (plotted as nan).
   Fix when it is next used.

## Decision (Dec 20, 19:35): stage-2 pilot (user approved), written before it runs

A pilot, not a selection stage: does the stage-1 base recipe learn anything once the pool has
leading partners with geo's controller? Batch 1 (v7 leaders, older recipe) learned nothing.

Runs `S2P_s32` (ws5) and `S2P_s33` (ws7): the base recipe (an `R_*` line) with `--pool axis
--p-dead-end 0.15 --leader-ctl geo` instead of `--pool passive` (batch 1's pool: leaders 0.5 of
segments, half strong / half weak or tapping; followers 0.35, half take over after 5-25 s;
hesitant 0.15; 15 % of episodes end with a partner passive for good; role head on partner
authority, aux 0.2, as the default). 30M decisions, 8 x 20 envs. Code synced to ws5 / ws7 only (the
hosts of the running R / L / B / P runs keep the 14:50 code).

Evaluations of `final.pt` (key 1), three per run:
- `S2P_sN` = the stage-1 command (tier val), read for row `follower` only (lead-passive);
- `S2P_sN_geo` = `--set fixed switch follow --roles axis --tier train --leader-ctl geo`;
- `S2P_sN_v7` = the same with `--leader-ctl v7` (held-out style).

Reading (descriptive; the pilot decides no recipe):
1. Learnability: training success from real starts over the last 2M decisions. Below 0.2 = the
   pool as is does not learn with this recipe; stage 2 then needs a curriculum (e.g. passive
   first, leaders mixed in) or a warm start, and that becomes the first stage-2 question.
2. Interference: lead-passive success on tier val against the R seeds (0.75). A drop of more than
   0.1 means the leaders' presence costs the stage-1 skill.
3. Following, tier train, geo leaders, next to the references: `leader_strong` vs `comply` 0.72;
   `leader_tap` / `leader_weak` vs the oracle's 0.51 / 0.36; `leader>mind`; follow test (follow
   rate; the base and every learner so far: all stuck). `leader_tap` is not read as following.
4. Held-out v7 leaders: the same rows, next to `comply` (`leader_strong` 0.57).

## Proposal (Dec 20, 22:00; user asked for it and for its calibration): role scorecard for stage 2

Why (user's question, 21:55): success rate cannot measure adaptiveness.
1. Adaptiveness is a contrast: one policy acting differently with different partners. Each
   single-row success is reachable by a non-adaptive script (`comply` 0.72 with strong leaders
   and 0.00 with a passive partner; geo the other way round).
2. Scripted leaders head for the same goal as the learner, so a learner that ignores its partner
   can still succeed on leader rows (`B640x4_s27`: `leader_tap` success 0.38 with
   `partner_auth` 0.09; SUMMARY N2).
3. With an adversarial partner the wanted behaviour (tug briefly, then yield) lowers success.
4. Success says nothing about the feel (tug, strain, how fast a role change is answered).

Success stays the stage-1 measure (leading a passive partner / taking over is half of the demo).
For stage 2 the scorecard below is the primary measure, success a constraint. All its inputs
are already computed per episode by `evaluation._Metrics`.

Definitions (episode level, key 1, tier train, geo leaders unless said otherwise):
- *Informative episode* (for following): at least 1 s of decisions in which the partner leads,
  its plan differs from the shortest-route direction by more than 45 degrees, and the bar moves
  (`dis` >= 1 s). Only these can tell following from leading.
- *auth* = `fol / dis`: the share of those decisions in which the bar moves more along the
  partner's plan than along the shortest route.
- Row scores:
  - `LEAD` = success with a passive partner (row `follower`).
  - `TAKEOVER` = success in `leader>follower` (the partner leads, then goes passive).
  - `FOLLOW_strong` / `FOLLOW_weak` / `FOLLOW_tap` = among informative episodes of
    `leader_strong` / `leader_weak` / `leader_tap`, the share with success and auth >= 0.7.
- Side scores: `LEAD_side` = mean(`LEAD`, `TAKEOVER`); `FOLLOW_side` = mean of the three
  `FOLLOW_*`.
- **Adaptiveness `A` = min(`LEAD_side`, `FOLLOW_side`)**: a policy scores only if it does both.
- Reported, not scored: the share of informative episodes, `follower>leader` (success; switch
  latency found), `leader>mind`, detach / drop on leader rows ("the bar is kept"),
  `resist_by_lead_time`, `tug_frac`, `strain_n`, `effort_share`, the follow test; auth thresholds
  0.5 and 0.9 next to 0.7 (sensitivity only; 0.7 is fixed now).

Calibration, before any learner is read with it (`results/rolecarry/diag/Q_scorecard/`):
subjects with known answers, all on the same episodes (n 16 per task, T1 / T4 / T8, both seats =
96 per row):
- `geo` (leads, ignores the partner), `comply` (pure follower), `oracle` (privileged: drives the
  partner's current intent, c 0.5, no turn: its best weak-leader variant in SUMMARY N);
- `role_oracle` (privileged, a measuring stick only): reads the scripted partner's mode and acts
  as `comply` with a strong leader, as `oracle` with a weak or tapping leader, as `geo` when the
  partner does not lead. It is the known adaptive reference;
- `R_s19`, `B640x4_s27`: trained with passive partners only, known not to follow.

Pass criteria, written before the runs (binomial SE reported with every number):
- V1 (following is measured): `FOLLOW_strong` of `comply` >= 0.5, and of `geo` <= 0.1. auth on
  `leader_strong`: `comply` - `geo` >= 0.3.
- V2 (leading is measured): `LEAD` of `geo` >= 0.6, of `comply` <= 0.1.
- V3 (no shortcut): `geo`, `R_s19` and `B640x4_s27` each have `FOLLOW_weak` and `FOLLOW_tap`
  <= 0.15, whatever their success on those rows.
- V4 (adaptiveness is measured): `A(role_oracle)` exceeds the highest `A` of `geo`, `comply`,
  `R_s19`, `B640x4_s27` by >= 0.2. If even the privileged switcher cannot, the score (or the
  physics) caps it, and the score is redesigned before use.
- V5 (enough informative episodes): >= 30 of 96 per leader row for every subject that keeps the
  bar; otherwise the leader routes are made to differ more often before use.
- `effort_share` is expected to fail (a pure follower's command lines up with the bar's motion
  and is counted as work: `comply` 0.48 vs `B640x4_s27` 0.54); it is reported, not used.
- The follow test is run for every subject: if `comply` is also "stuck", the test is broken in 3D
  and is repaired before use (not the learners' fault).

A failed criterion is reported as such; the metric is changed and calibrated again on the same
references, never adjusted toward a learner's result. Not calibrated here: the adversarial-player
rows (tug, then yield; never drop), which need the demo-player suite first.

### Calibration 1 result (22:10) and scorecard v2 (written before v2 is run)

Calibration 1 (`Q_scorecard/eps.jsonl`, `score.log`; SUMMARY Q): V2 and V3 pass; **V4 fails**
(`A(role_oracle)` 0.20 vs `comply` 0.05, margin 0.15 < 0.2); **V5 fails** (at most 21 informative
episodes of 96); V1 passes in name only (`comply` 0.50 on 10 informative episodes, `geo` on 1);
the follow test is broken in 3D (`comply` stuck in 64 % of pairs). Causes, all in the design:
1. Informativeness depended on the subject: a subject that detaches before the decision point
   has no "differing" decisions and drops out of the denominator instead of counting as a
   failure (`geo` 1 informative of 96 on `leader_strong`, with 78 % detach).
2. Half the key-1 scenes have no route choice (`n_decisions` 0: T1 4 / 16, T4 7 / 16, T8 12 / 16),
   and a leader on the testing route takes the short side half of the time: there, following
   and leading are the same.
3. `FOLLOW_*` required success, so the scripted leaders' own collisions (`comply` 0.21-0.53 on
   leader rows) cap it; it measured obstacle skill as much as role.
4. Weak and tapping leaders cannot be followed to the goal even by the privileged oracle
   (`FOLLOW_weak` 0.10, `FOLLOW_tap` on 2 informative episodes).

Scorecard v2 (same references, same criteria, changes only where the causes above say):
- **Detour rows**: a leader forced to the *longer* side at every decision (`forced_sides` = the
  opposite of the short side; the same mechanism as the follow test), on key-1 scenes with at
  least one decision (the first 16 such scenes per task, both seats = 96 episodes per row). Every
  episode is informative by construction, whatever the subject does.
- **Followed** (per episode) = the bar passed every decision on the leader's side (tracker
  `sides`); an episode that ends before a decision counts as not followed. Success is reported
  next to it but not required.
- `FOLLOW_strong` = followed share on `detour_strong`; `detour_weak` / `detour_tap` (AMPLIFY) are
  reported, not in `A`, until a reference reaches them or the demo's tap expression is decided.
- `LEAD_side` as before (`LEAD`, `TAKEOVER` on the first 16 scenes per task).
- **`A` = min(`LEAD_side`, `FOLLOW_strong`)**.
- Also reported: bar kept (1 - detach - drop) on detour rows, `resist_by_lead_time` on
  `follower>leader` (yield), success on detour rows.
- Criteria: V1-V4 as above with `FOLLOW_strong` from the detour row (V3 also on the detour weak /
  tap rows); V5 = 96 detour episodes per row.

### Calibration 2 result (22:15): scorecard v2 is usable; tap row excluded

SUMMARY Q2. V1, V2, V4, V5 pass; V3 passes for strong and weak, fails for tap (learners pass on
the leader's side 0.20-0.22 of the time without following). So: **`A` = min(`LEAD_side`,
`FOLLOW_strong` on the detour row)** is the calibrated stage-2 measure; bar kept (detour strong)
and yield resistance (`follower>leader`) are calibrated companions; `detour_weak` is reported;
`detour_tap` and the paired follow test are not used until repaired. References: `role_oracle`
0.56, `comply` 0.05, `geo` 0.02; stage-1 learners 0.00-0.02. Whether `A` becomes the
stage-2 selection rule (and with what margin) is decided with the user before stage-2 results
are read.

## Pre-registration (Dec 20, 22:30; user approved writing it, not launching it): scheduled role switches on / off

Question (user, 22:20): should partners that switch roles or change their mind wait until the
policy knows what leading and following are? Facts:
- Stage 1 (`--pool passive`): the partner never switches (takeovers are off for this pool).
- The stage-2 pilot (`--pool axis`, defaults) switches from the start: only 20 % of episodes keep
  one role (`p_single` 0.2); otherwise roles are redrawn after 3-60 s segments and at 50 % of
  decision points (`p_redraw_dec`); leaders change their mind (`p_mind` 0.25, plus 30 % at a
  segment end); half of the passive partners take over after 5-25 s; weak leaders yield when
  blocked for 2-6 s; 20 % of routes drag off-goal for 4-20 s; 15 % of episodes end with a partner
  passive for good (`p_dead_end`).
- The actor is an MLP with about 1.2 s of force history plus traces: it re-reads the partner every
  decision and cannot keep a belief about the partner's role. For it, a switch may cost little;
  doing both roles with one policy may be the hard part. The pilot cannot tell these apart, since
  it changes many things at once.

Experiment (one variable: scheduled switches), started only after the pilot is read (PLAN 19:35):
- **Arm S (switching)** = the pilot's pool: `--pool axis --p-dead-end 0.15` with defaults
  (`--p-single 0.2 --p-redraw-dec 0.5 --p-mind 0.25`).
- **Arm F (fixed)** = `--pool axis --p-single 1 --p-redraw-dec 0 --p-mind 0 --p-dead-end 0`: one
  role per episode, no scheduled switches, no changes of mind, no quitting for good. Not removed,
  because no flag exists and they are reactions, not schedules: passive partners that take over
  (50 %, after 5-25 s), weak leaders that yield when blocked, drag routes. Reported as such.
- Everything else as the stage-2 recipe at launch time (`--leader-ctl geo`, rays 16, proximity
  0.2, critic goal, hold potential, ent 0.005, std 0.6 -> 0.15). If that recipe is still the
  pilot's (160 envs, 30M), `S2P_s32/33` are arm S and only arm F is run (2 new seeds); if the
  recipe changes (e.g. to the `B640x4` setting after stage 5), both arms are run new, 2 seeds each.
- Hosts: ones with the 16:05+ code (`--leader-ctl`), synced before launch; never a host whose
  running jobs use the 14:50 code.

Measures (all on key 1; scorecard v2 of SUMMARY Q2, run with `Q_scorecard/calib.py` on the
same scenes and seeds as the references):
1. Learnability: training success from real starts over the last 2M decisions (< 0.2 = does not
   learn), per arm.
2. Scorecard: `A`, `FOLLOW_strong` (detour), `LEAD`, `TAKEOVER`, bar kept with a detouring strong
   leader, yield resistance on `follower>leader`.
3. Stage-1 command (tier val): lead-passive success, for interference.

Rule (primary: `A`, seed mean; margin max(0.05, 2 x SE of the difference); n 96 per row):
- **F learns (1 >= 0.2) and S does not, or `A`(F) > `A`(S) by the margin** -> switching slows
  learning: curriculum. Train on arm F until `FOLLOW_strong` >= 0.5 and `LEAD` >= 0.65 (the
  references: `comply` 0.67 follows, `geo` 0.73 leads), then warm start with switching on (arm S
  pool) and read `A` and the switch measures (`TAKEOVER`, yield resistance) on the final policy.
  The final policy must pass the switch measures: a fixed-role policy alone is not the goal.
- **No difference beyond the margin** -> switching is not the obstacle; keep the switching pool.
- **Neither arm learns, or both `A` <= 0.05** -> the obstacle is doing both roles, not the
  switches. Next levers, each its own pre-registered one-variable experiment, in this order: the
  `B640x4` batch setting (a mixed pool should have noisier gradients than the passive pool), warm
  start from the stage-1 checkpoint, a curriculum on the leaders' share of the pool.
- Thresholds above are fixed now and are not moved after results.

## Decision (Dec 21, 00:20): stage-2 selection rule, wave 1, overnight plan (written before wave 1)

The user's aim, restated (00:10): the policy learns to change its own role from the partner's
behaviour, and to change it again when the partner's behaviour changes. The user approved the
direction of the proposals of 00:05 (SUMMARY R): `A` as the stage-2 measure, three incentive arms
at once, more diagnosis with replays, wave 2 decided by me overnight. The user approved this section at 00:30; launch follows the pre-launch checks of section 3.

### 1. Stage-2 selection rule (replaces nothing; stage 1 keeps the 14:30 rule)

Why not "success first, scorecard later", and why not success alone: success is the right
measure where the learner must lead (a passive partner, a partner who quits) and the wrong one
where it must follow (a learner that ignores its leader still succeeds when their routes
coincide; SUMMARY N2, Q2 V3). `A` already uses each where it is valid: `LEAD_side` is success
(lead-passive, takeover), `FOLLOW_strong` is "passed every decision on a detouring leader's
side". Raising success in the mixed pool on its own has produced either a leader that drops the
bar (stage 1) or a follower that waits (pilot). So both at once, each where it measures the
right thing, with `A` deciding and the components guiding:
- **Primary:** `A` = min(`LEAD_side`, `FOLLOW_strong`), seed mean, key 1, scorecard v2. An arm
  beats its control if its mean is higher by more than max(0.05, 2 x SE). SE of the difference =
  the larger of (a) the seed-spread SE and (b) the pooled binomial SE of the two components'
  episodes (n 96 per row per seed). (b) is new: stage R showed that a seed spread can be far
  smaller than the evaluation noise.
- **Secondary (only when no arm beats the control on `A`): progress on the weak side.** An arm
  that raises the lower of `LEAD_side` and `FOLLOW_strong` by the same margin while the other
  drops by no more than 0.05 is "progress": a candidate for combination, not a winner.
- **Guardrails (an arm that fails one is not chosen, whatever its `A`):** bar kept with a
  detouring strong leader >= 0.85 (pilot 0.92-0.93; leading must not be bought by fighting);
  yield resistance on `follower>leader` in the 1-3 s window <= 0.02 (references <= 0.001, pilot
  0.003-0.006, stage-1 learners 0.047-0.050).
- **Diagnostics (read, never select on):** learnability (training success from real starts,
  last 2M decisions, and the curriculum's `start_skip`), lead-passive on tier val, held-out v7
  leader rows, the follow test, `detour_weak` / `detour_tap`, collisions.
- References for scale: `role_oracle` 0.56 (privileged), `comply` 0.05, `geo` 0.02.

### 2. Wave 1: three incentive arms against the pilot (one variable each)

Hypothesis (SUMMARY R): in the pilot's pool, waiting with a passive partner is cheap (time cost
0.01 per s, no failure at timeout, half the passive partners take over after 5-25 s) and leading
against a leader is expensive (strain, role tug, detach -1); so the learner waits and follows.
Control: `S2P_s32/33` (pilot recipe: base recipe + `--pool axis --p-dead-end 0.15 --leader-ctl
geo`, 160 envs, 30M). Each arm adds one change, 2 new seeds:
- **W1-idle (`S2I_s40/41`): role-idle reward**, the mirror of the role tug. While the partner has
  not been leading (`not partner.leading()`: passive, assisting, hesitant, silent after a drag)
  for t seconds, the reward loses `role_idle_per_s` x dt x ramp(t) x relu(0.3 - a . g), where a =
  the learner's commanded bar velocity (world, fraction of max speed, as for the role tug), g =
  the unit direction of the field the progress term uses (the shortest route when the partner
  does not lead), ramp from 0 at 1 s to 1 at 3 s (the role tug's delay and ramp: "wait a little,
  then take over"), off within `GOAL_SLOW` (1 m) of the goal so that stopping to hold is not
  punished. `--r-role-idle-per-s 0.2` (the role tug's coefficient); default 0 = today's reward.
  Training side only (partner mode and route field are used by the reward, as the role tug
  already does); the actor's input is unchanged.
- **W1-notake (`S2N_s42/43`): no rescue.** Passive partners never take over:
  `--p-takeover 0` (new flag; default 0.5 = today's pool). Partners still switch roles at
  segment ends and decision points, so the "partner starts leading" case stays in training.
- **W1-warm (`S2W_s44/45`): warm start** from `B640x4_s27/final.pt` (`--init`; the best
  stage-1 leader, val 0.89), the pilot's pool and schedule unchanged (std cap 0.6 -> 0.15). The
  cap only limits the std from above, so the run starts at the checkpoint's std (about 0.15;
  checked in a smoke run at 00:42) and the entropy bonus may raise it up to the falling cap. The
  lever pre-registered at 16:05 / 22:30.
- Hosts ws1, ws2, ws4, ws5, ws6, ws7 (code synced first; ws3, ws8, ws9, ws10 keep the 14:50 code
  until P-x4 ends). 8 x 20 envs, 30M, about 3.7 h each.
- Evaluations of every `final.pt`: the pilot's three (`S2*_sN` tier val stage-1 command;
  `_geo` and `_v7` tier train) and the scorecard (`calib.py run/run2 --no-refs`), all key 1.
- Read with section 1. The fixed / switching experiment (22:30) is deferred: the pilot says the
  obstacle is the incentive to lead, not the switches, and arm F would keep the takeover rescue.

### 3. Before the launch (about 45 min): code, tests and diagnosis that can change wave 1

- Code: `RewardConfig.role_idle_per_s` (+ speed 0.3, delay 1, ramp 2), `--p-takeover`; tests
  (defaults leave the reward and the pool unchanged; the idle term fires only with a non-leading
  partner and a still learner; off near the goal); ruff; full rolecarry test suite; local smoke.
- Diagnosis D1: the role head's output per row for `S2P_s32/33` and `B640x4_s27` (does the pilot
  tell a passive partner from a leader?). D2: replays of `S2P_s32` with a passive partner, in
  `leader>follower` (takeover) and with a detouring strong leader; look at what it does (waits?
  dithers? pushes the wrong way?). D3: the pilot's training-log role terms (role tug, yields,
  against) against the base.
- If D1-D3 contradict the hypothesis (e.g. the head does not separate the roles, or the pilot
  fails to steer rather than waits), wave 1 is revised before launch and the change is written
  here first.

### 3b. Pre-launch diagnosis result (00:40) and the one change it caused

Done before launch (SUMMARY S): D1 role-head probe (`S_diag/headprobe.py`, key 1, tier train,
geo leaders), D2 replays of `S2P_s32` (`S_diag/videos/S2P_s32/`), D3 the training log's role
terms.
- D1: the pilot **perceives** the partner's role: role head 0.16-0.18 with a passive partner,
  0.62-0.69 with strong leaders (AUC 0.80 leading vs not); when a passive partner starts to lead
  the head rises from 0.16-0.18 to 0.63-0.71 within 1-4 s. It **under-acts** when the partner does
  not lead: its push along the shortest route (a . g) is 0.26-0.27 with a passive partner
  (`B640x4_s27`: 0.63) and 0.07-0.09 after a leader quits (`leader>follower`). With leaders it
  pushes 0.59-0.62.
- D2: with a passive partner the pilot moves toward the goal, but at about half the stage-1
  command (|a| 0.42 vs 0.74; 0.19 vs 0.31 m/s) and times out short of the goal (T4: 1.8 m; T1:
  0.9 m). After a leader quits (T4 2) the pair stalls 2.2 m from the goal beside the large post,
  while the learner's lengthwise command oscillates (dither). Not waiting: half-hearted leading.
- D3: role penalties are small in training (yields 0.04, against 0.03-0.04 per episode, role tug
  0.013 per decision); episodes end in timeout 0.52-0.55, collision 0.21-0.23, detach 0.13-0.17.
- **Change to W1-idle (before launch):** the planned threshold 0.3 would hardly bind (the pilot
  already pushes 0.26-0.27 on average and 0.3-0.5 in the open). The idle term's target becomes
  the scripted drivers' own speed rule: relu(`role_idle_speed` x s - a . g) with s =
  `slow_near_obstacles` (0.4 at the edge of the free cells, 1 from 0.6 m inside) and
  `role_idle_speed` 0.75, i.e. a target of 0.30-0.75 (stage-1 leader's mean 0.63). Everything
  else in W1-idle is unchanged. The other two arms are unchanged: the diagnosis supports both
  (W1-notake removes the rescue; W1-warm starts from a leader that pushes 0.63, but note: its
  role head outputs 0 everywhere and must be learned anew).
- Checks: (1) principles: role-specific mirror of the role tug, one variable per arm, decided
  before any wave-1 run; (2) cheating: the map clearance and the partner's mode enter the
  reward only, as the proximity cost and the role tug already do; the actor's input is
  unchanged; (3) blind spot: a higher drive target near obstacles may raise collisions; read
  through the collision diagnostic and the bar-kept guardrail.

### 4. Stage-1 close-out (pre-registered; eval only)

When `P01x4_*` / `P04x4_*` land (about 02:00-03:15): read with the 14:30 rule against
`B640x4_s26/27` (PLAN note 21:45); choose the stage-1 recipe; evaluate its last-third
checkpoints on key 1 (diagnosis only); then the single key-2 read (16:05 item 2): the chosen
recipe's seeds and the R seeds, `--scene-key 2 --set fixed --roles axis --only follower
leader_tap --n 64 --tier val`, paired; gate: seed mean >= 0.75, every seed >= 0.65, collision
<= 0.10.

### 5. Wave 2 (decided by me after wave 1 is read, about 06:00)

Written into this file before launch, each with the three checks below. Options already in
view: the winning arm with the `B640x4` batch setting (640 envs, 120M; pre-registered lever for a
mixed pool), a combination of arms that each showed progress, two more seeds of a winner, or,
if nothing moved, the deferred levers (fixed / switching, a curriculum on the leaders' share,
timeout as a failure) after replays of the failures.

Every arm that fails or falls short of its expectation is also diagnosed (replays of typical
failures, the training log's terms, the scorecard's components) before it is adjusted or dropped
(user, 00:30); the reason for keeping, adjusting or dropping it is written down.

Checks for every important decision (user, 00:10), written down with the decision:
1. Does it follow the principles (the role framework and demo spirit, one variable at a time,
   pre-registered, pure RL, no tuning toward a result, no sealed sets)?
2. Is there cheating (anything about the partner or the route reaching the actor)?
3. Which blind spots are left, and how are they handled?

Known blind spots, with handling:
- `A` is read on key 1, tier train, geo leaders, the scenes the scorecard was calibrated on:
  held-out v7 rows and tier-val lead-passive are reported next to it; a stage-2 final read moves
  to fresh scenes, as stage 1 did.
- `A` covers one switch direction (takeover); the other (yield) is a guardrail; weak / tap
  following and adversarial players are not in it yet (demo-player suite pending).
- During a drag the progress term follows the goal while the role tug punishes going against
  the drag: opposite signals. Not changed in wave 1; counted in the diagnosis.
- The pilot's curriculum never reached real starts: learnability is read with `start_skip`.
- W1-warm starts at the checkpoint's std (about 0.15, not 0.6: corrected at 00:42 after a smoke
  run); with little exploration it may keep its leading habits and learn following slowly. Read
  with its curves; no mid-run change.
- No run is changed while it runs, except to fix a crash or hang (reported).
- Nothing is committed overnight (user rule); everything stays on /tmp2.

### 6. Morning report

Everything done in order with times; stage-1 conclusion (P-x4, key-2 gate); wave-1 results by
the rule above with every number; what D1-D3 and the replays showed; the wave-2 decision with
the three checks and the blind spots considered; a progress table (stage 1, stage 2, scorecard,
demo-player suite) and the open decisions for the user.

Note (Dec 21, 02:50): **stage 1 closed.** P-x4 gave no winner (SUMMARY T), so the stage-1 recipe
is `B640x4` with proximity 0.2; the key-2 read confirms it (0.848 vs base 0.728) and passes the
gate (seed mean >= 0.75, every seed >= 0.65, collision 0.065). Key 2 is spent for this decision.

## Decision (Dec 21, 02:47): start the batch lever on the pilot's pool now (`S2B`), on idle hosts

What: `S2B_s46` (ws3), `S2B_s47` (ws8) = the pilot's command (`S2P_s32`'s line) with `--workers
32 --total-steps 120e6` (640 envs, the same number of updates as the pilot, std cap annealed over
the 120M: exactly the `B640x4` change). Control: `S2P_s32/33`. Read with the stage-2 rule of
00:20 (`A`, margin, guardrails) and the pilot's evaluations; about 5 h, lands about 08:00.

Why now, not after wave 1: ws3 / ws8 / ws9 / ws10 are idle until wave 1 lands (04:30). This
lever was already listed (PLAN 22:30 and 00:20 section 5) for the case that the mixed pool does
not learn, and the pilot's learnability failed (0.07 / 0.11). Its outcome does not depend on
which wave-1 arm wins; whichever does, a wave-2 combination with the 640-env setting needs this
run as its control. Stage 1 showed the setting's effect is large (+0.11 on both keys).

Checks:
1. Principles: one variable against the pilot (the `B640x4` definition: samples per update x4,
   everything per iteration unchanged), pre-registered as a lever, pure RL; decided before any
   wave-1 result.
2. Cheating: none; the batch size only.
3. Blind spots: 4x the CPU of a pilot run (one whole host each, shared hosts: ws3 / ws8 are
   loaded by others at 40-50 / 144); the hosts get the current code (flags off by default =
   the pilot's behaviour; tests pass); it lands after the morning report is due, so the report
   gives its curves and the evaluation follows. If wave 1 needs ws3 / ws8 for wave 2, wave 2
   uses ws9 / ws10 and the wave-1 hosts.

## Wave-1 read (Dec 21, 04:35) with the stage-2 rule of 00:20

Scorecard v2 (key 1, tier train, geo leaders; `U_wave1/rule.py`, `rule.log`; SUMMARY U). Control
= pilot `S2P_s32/33`.

| arm | `A` seeds (mean) | `LEAD_side` | `FOLLOW_strong` | diff / threshold | bar kept (>= 0.85) | resist 1-3 s (<= 0.02) | verdict |
|---|---|---|---|---|---|---|---|
| pilot (control) | 0.04 / 0.08 (0.06) | 0.06 | 0.67 | - | 0.92 | 0.004 | - |
| W1-idle `S2I_s40/41` | 0.24 / 0.28 (0.26) | 0.26 | 0.54 | +0.20 / 0.055 | 0.91 | 0.018 (0.023 / 0.012) | **beats the control, guardrails pass: wave-1 winner** |
| W1-notake `S2N_s42/43` | 0.12 / 0.08 (0.10) | 0.10 | 0.68 | +0.04 / 0.059 | 0.94 | 0.008 | no |
| W1-warm `S2W_s44/45` | 0.42 / 0.34 (0.38) | 0.48 | 0.38 | +0.32 / 0.084 | **0.66** | **0.029** | beats on `A` but **fails both guardrails: not chosen** |

The guardrails are read on seed means; `S2I_s40` alone is at 0.023 (above 0.02); reported.

### Diagnosis of every arm (user, 00:30: failures and shortfalls too, before keeping or dropping)

Tools: role-head probe (`S_diag/headprobe.py` -> `U_wave1/head.log`), end-of-episode scan of the
lead rows (`U_wave1/endscan.py` -> `end.log`), replays of the scorecard's own episodes including
the detour rows (`U_wave1/replay2.py` -> `U_wave1/videos/`; every recorded outcome matched the
scorecard's), scorecard outcome breakdown by time, training logs.
- **All arms perceive the partner's role** (head AUC 0.80-0.85; `S2W` relearned a head that was
  0 everywhere in `B640x4_s27`). The differences are in acting.
- **W1-idle (`S2I`), winner; its weak side is the last metre.** Push along the route with a
  passive partner 0.41-0.42 (pilot 0.27, stage-1 0.63). In the lead-passive row it reaches the
  goal area (timeouts far from the goal 0.02, pilot 0.66) but 0.41-0.52 of the episodes end as a
  timeout within 1 m of the goal, the bar's final distance mostly 0.25-0.5 m (success radius
  0.25 m, then 2 s still). Replay (`follower` T4 1 s1): at 0.24 m at 27 s, then the command drops
  to |a| 0.2 and the bar drifts out to 0.5 m until the timeout. That is exactly the region where
  the idle term is switched off (`role_idle_goal_m` 1 m, my choice at 00:20). The stage-1 leader
  parks (lead-passive success 0.90, timeouts 0.03). FOLLOW_strong fell 0.67 -> 0.54 (more
  collisions with a detouring leader, 0.34-0.50 vs 0.24; the scripted leader's detour itself
  collides often: `comply` 0.30, `oracle` 0.74, `role_oracle` 0.28). Kept and adjusted (W2-final).
- **W1-warm (`S2W`): best `A`, but it fights leaders by over-driving.** Replays of its early
  detaches with a detouring strong leader: it pushes in the leader's direction (cos +0.96-0.99)
  but at |a| 0.93-0.97 while the leader commands 0.37-0.42, and the grip breaks at 22 N within 2 s.
  `follower>leader` detach 0.57-0.64 (pilot 0.20). Training detach still 0.35-0.43 at 30M (started
  0.70), std 0.15-0.16 the whole run (the warm start's std; the entropy bonus never raised it): it
  was still unlearning the stage-1 habit with almost no exploration. Kept and adjusted (W2-explore).
- **W1-notake (`S2N`): no effect, dropped.** Push with a passive partner 0.30-0.31 (pilot 0.27);
  lead-passive timeouts 0.89, far 0.39 + within 1 m 0.41; follow side unchanged. The hypothesis
  that the takeover rescue makes waiting pay is not supported; removing it changes nothing
  measurable, so it is not combined with anything.

## Decision (Dec 21, 04:40): wave 2 (written before launch)

Four pairs, 2 seeds each, the 00:20 rule, key 1:
1. **W2-final (`S2G_s50/51`, ws1 / ws2)**: W1-idle + `--r-role-idle-final 1`. The idle term's
   final stretch follows the scripted leader's own rule instead of the 1 m cut-off: within
   `GOAL_SLOW` (1 m) g points straight at the goal and the target is 0.75 x d / 1 m; off within
   `GOAL_HOLD` (0.08 m), where the scripted leader stops. Control: W1-idle (4 seeds, item 4).
2. **W2-idle-x4 (`S2IB_s52/53`, ws9 / ws10)**: W1-idle + `--workers 32 --total-steps 120e6` (the
   `B640x4` change; pre-registered at 00:20 section 5 as "the winning arm with the batch
   setting"). Control: W1-idle. Lands about 10:30-11:30; `S2B` vs pilot gives the same lever on
   the pilot's pool.
3. **W2-explore (`S2X_s54/55`, ws6 / ws7)**: W1-warm + `--init-std 0.6` (new flag: after `--init`
   the std is reset to 0.6 and then capped by the usual 0.6 -> 0.15 anneal, i.e. the exploration
   schedule of a fresh run). Control for the guardrails: W1-warm; to be chosen it must pass both
   guardrails and beat the current best that passes them (W1-idle) on `A` by the margin.
4. **W1-idle, 2 more seeds (`S2I_s56/57`, ws4 / ws5)**, the same command: the control for 1 and 2
   gets 4 seeds (the pre-registered "two more seeds of a winner"); seed SE from 2 seeds is weak.

Reading: when items 1, 3 and 4 land (about 08:45-09:15), the same three evaluations and the
scorecard; then the end scan and the head probe for every arm, replays of the typical failures.
A wave-2 arm becomes the new stage-2 best if it beats the current best on `A` by max(0.05, 2 SE)
and passes both guardrails; otherwise "progress" as in 00:20.

Checks:
1. Principles: one variable per arm against a named control, decided from the wave-1 diagnosis
   before any wave-2 result; anchored in the role framework: "lead when the partner does not"
   now means the scripted leader's complete rule including the final approach (the cut-off was
   my approximation, not a role definition); W2-explore restores the exploration every fresh run
   has; x4 and the extra seeds were pre-registered. Pure RL, no sealed set, key 1 only.
2. Cheating: none reaches the actor. The final stretch uses the goal (already in the actor's
   observation) and the partner's mode (reward only, as the role tug and the idle term already
   do); `--init-std` is an optimiser setting.
3. Blind spots and handling:
   - The final-stretch target keeps a small push near the goal; it might make the learner
     overshoot or never stand still (success needs <= 0.05 m/s for 2 s). The target falls to 0 at
     the goal, is off within 0.08 m as the scripted leader, and the hold potential rewards
     standing still; read with the end scan (reached-not-held share) and replays.
   - The idle term may leak into following (W1-idle's FOLLOW_strong fell 0.13); W2-final could
     add to it. `A` is a min, so a leak shows up in the selection; detour replays explain it.
   - W2-explore may wipe out the stage-1 leading skill at std 0.6 (then it is a fresh run with a
     different init); read `LEAD_side` and the curves.
   - Key 1 is now read for the third wave: selection on it is biased upward; the stage-2 final
     read moves to fresh scenes (as stage 1 did with key 2), never key 0 / the sealed tier.
   - 8 shared hosts at once (ws3 / ws8 keep `S2B`): one run per host, 1 thread per process.
   - Not tested here: weak / tap following and adversarial players (demo-player suite pending).

## Blind spot (Dec 21, 06:50): the bar is dropped within 1 s of a takeover; report-only measure

Found while reading the first wave-2 seed (`S2X_s55`, A 0.516 but yield resistance 0.041). In the
`follower>leader` row most episodes that fail end in a detach **within 1 s of the partner taking
the lead**, so the 1-3 s resistance window (the guardrail) never sees them: it is computed on
survivors only. Share of the row (key 1, 96 episodes each): pilot 0.11 / 0.16, W1-idle 0.36 /
0.27, W1-warm 0.59 / 0.55, `S2X_s55` 0.52; references on the same episodes: stage-1 `B640x4_s27`
0.38, `oracle` 0.38, `geo` 0.45, `role_oracle` 0.10.

Replays (`U_wave2/videos`, 4 episodes x `S2X_s55` / `S2P_s32` / `S2I_s40`): the subject leads at
0.35-0.45 m/s with about 10-13 N on its arm (a passive partner is carried); when a weak or
tapping leader takes over, the partner's command falls from about 0.85 to about 0.1 in one step
(its own key speed), i.e. it brakes; the force passes 22 N in 0.2-0.3 s, for every subject
including the pilot. The policies cut their push 2-3 steps later, too late. The faster a policy
leads, the more often it happens (the measure rises with `LEAD_side`).

What it means: "partner takes over -> never drop the bar" is a demo requirement, and a keyboard
player who starts pressing while the policy leads fast does exactly this. It is not a new
failure of any wave-2 arm (stage 1 and the scripted oracle have it) but a cost of leading at
speed with 10 N of margin, that only a privileged switch time avoids (`role_oracle`).

Handling (three checks):
1. Principles: the wave-2 rule stays as registered at 00:20 / 04:40 (no change after reading a
   result). The new number `drop<1s` (`U_wave2/rule2.py`) is reported for every arm, read-only.
   Making it a guardrail, and any training change for it (e.g. a lower lead speed, a force-rise
   reflex in the reward, more takeover partners), is a decision for the user, proposed in the
   morning report, not taken overnight.
2. Cheating: none; it is an evaluation number from the existing episodes.
3. Blind spots: part of the effect is the scripted partner's step change (a human ramps over
   a few steps); the demo-player suite should measure the same thing with human-like presses
   before any training change is chosen for it.

## Wave-2 read (Dec 21, 07:18; provisional until `S2I_s57`, `S2B_s47`, `S2IB` land)

`U_wave2/rule2.py` -> `rule2.log` (rule of 00:20 / 04:40; W1-idle has 3 of its 4 seeds):

| arm | `A` seeds (mean) | LEAD_side | FOLLOW_strong | kept | resist 1-3 s | drop<1s* | vs control |
|---|---|---|---|---|---|---|---|
| W1-idle `S2I_s40/41/56` | 0.25 / 0.28 / 0.31 (0.28) | 0.28 | 0.56 | 0.90 | 0.018 | 0.27-0.36 | control |
| W2-final `S2G_s50/51` | 0.41 / 0.36 (0.38) | 0.38 | 0.48 | 0.88 | 0.019 | 0.28-0.35 | **+0.105 > 0.062, guardrails pass: new best (provisional)** |
| W2-explore `S2X_s54/55` | 0.52 / 0.52 (0.52) | 0.52 | 0.67 | 0.91 | **0.030** | 0.46-0.52 | +0.238 > 0.063 on `A`, **fails resistance: not chosen** |
| x4 pilot `S2B_s46` | 0.23 | 0.23 | 0.76 | 0.99 | 0.007 | 0.40 | vs pilot 0.06: waits for `S2B_s47` |

*report-only (06:50). Diagnosis:
- **Resistance guardrail is mostly measured at the goal.** `U_wave2/resgoal.py` re-runs the
  row (values reproduce the scorecard exactly) and splits it by distance: 73-96% of the 1-3 s
  resistance of every arm happens with the bar within 0.3 m of the goal, where the scripted leader
  is in its final stretch and the route direction is ill-defined; en route it is 0.002-0.016 for
  all arms (S2X 0.016 / 0.005, S2G 0.002 / 0.004, S2I 0.011 / 0.008). Replays of S2X's top
  episodes (all successes): one 0.3 s tug at d = 0.2 m (it holds inside the success radius while
  the leader pushes to 0.08 m), and station-keeping at d < 0.1 m against a flipping direction.
  The rule is not changed after the fact: S2X stays "not chosen".
- **Role modulation (head probe, `follower>leader`): push when the partner leads vs not.** S2G
  0.11 vs 0.62, S2I 0.15 vs 0.58, S2X_s55 0.24 vs 0.56, S2X_s54 0.37 vs 0.45. S2X's high `A`
  comes partly from leading whatever the partner does (the warm-start leader); S2G changes its
  push most with the partner's role (the user's aim). `A` does not see this.
- **End scan:** the final stretch did what it was for: lead-passive timeouts that end within 1 m
  of the goal fall from 0.44 (S2I_s56) to 0.23 / 0.19 (S2G); reached-not-held stays 0.07-0.15.
  S2X: within-1m 0.17-0.18, far 0.05-0.24.
- **x4 on the pilot (`S2B_s46`)**: the largest FOLLOW (0.76) and kept (0.99) of any arm and
  `A` 0.23 (pilot 0.06) without any idle term: scale helps both sides.

## Decision (Dec 21, 07:18): wave 3 = combine the levers that progressed (written before launch)

The user's 00:30 answer approved "combine the arms that progressed" after diagnosis. Two arms,
2 seeds each, one variable against a named control, same pool, key 1, same reading:
1. **W3-final-x4 (`S2GB_s60/61`, ws3 / ws2)**: W2-final at 640 envs, 120M (`--workers 32`),
   the S2B / S2IB batch lever on the rule's winner. Control: W2-final (`S2G`). Lands about 11:30.
2. **W3-explore-final (`S2XG_s62/63`, ws4 / ws6)**: W2-explore + `--r-role-idle-per-s 0.2
   --r-role-idle-final 1` (the W2-final term on the warm leader). Control: W2-explore (`S2X`);
   to be chosen it must also pass both registered guardrails. Lands about 09:30.

Reading as 04:40. In addition, report-only (not selection): `drop<1s`, resistance en route
(> 0.3 m from the goal, `resgoal.py`), and the head probe's push ratio in `follower>leader`.

Checks:
1. Principles: each arm adds one lever that already beat its control (final stretch +0.105;
   batch +0.17 on the pilot, `S2B_s46`, one seed so far) to a named control; nothing changes in
   running runs; pure RL; key 1 only (sealed tier, key 0, E6 untouched).
2. Cheating: none reaches the actor (both levers are reward / optimiser / scale settings).
3. Blind spots and handling:
   - Key 1 is read a fourth time: selection is biased upward; any final stage-2 claim moves to
     fresh scenes, as stage 1 did with key 2.
   - W3-explore-final may keep S2X's weak role modulation (head probe) and its `drop<1s` (0.46-
     0.52); both are reported next to `A`.
   - The resistance guardrail is dominated by the goal (above). Changing it (e.g. en route only)
     is proposed to the user, not applied; wave 3 is read with the registered guardrail.
   - `S2B_s47` / `S2IB` are not in yet: if x4 turns out not to help idle (`S2IB`), W3-final-x4 is
     read the same way and that interaction is reported.

### Wave-2 read, final for W2-final / W2-explore (Dec 21, 07:49): W1-idle has its 4 seeds

`S2I_s57`: `A` 0.333 (LEAD_side 0.33, FOLLOW_strong 0.45, kept 0.92, resist 0.019, drop<1s
0.29). W1-idle (4 seeds): `A` 0.292 [0.245, 0.281, 0.307, 0.333]. W2-final: +0.091 > 0.060,
guardrails pass: **W2-final (`S2G`) is the stage-2 best.** W2-explore: +0.224 > 0.061 on `A`,
resistance 0.030: not chosen (unchanged). `S2B` and `S2IB` are read when they land.

## Read (Dec 21, 10:26): x4 (`S2B`, `S2IB`) and W3-explore-final (`S2XG`), rule of 00:20 / 04:40

`U_wave2/rule2.py` -> `rule2.log`; `resgoal.log` (resistance by distance to the goal):

| arm | `A` seeds (mean) | LEAD_side | FOLLOW_strong | kept | resist 1-3 s | en route | drop<1s | vs control |
|---|---|---|---|---|---|---|---|---|
| x4 pilot `S2B_s46/47` | 0.23 / 0.19 (0.21) | 0.21 | **0.75** | 0.97 | 0.005 | 0.003 / 0.001 | 0.40 / 0.19 | vs pilot +0.148 > 0.055, pass: **x4 works** |
| x4 W1-idle `S2IB_s52/53` | 0.64 / 0.64 (**0.64**) | 0.64 | 0.71 | 0.91 | **0.026** | 0.012 / 0.027 | 0.42 / 0.43 | vs W1-idle +0.349 > 0.059, **fails resistance (registered): not chosen** |
| W3-explore-final `S2XG_s62/63` | 0.63 / 0.44 (0.53) | 0.60 | 0.53 | **0.72** | **0.076** | 0.030 / 0.065 | 0.47 / 0.42 | vs S2X +0.016 < 0.188, fails both: **dropped** |

- **x4 is the biggest lever so far**: on the pilot +0.15 (`FOLLOW_strong` up as well), on W1-idle
  +0.35; `S2IB` (0.64 on both seeds) is above the privileged `role_oracle` (0.56) on `A` and
  keeps the bar with strong detouring leaders (0.91). It fails the registered resistance
  guardrail by 0.006; unlike S2X, part of it is en route (`S2IB_s53` 0.027 away from the goal).
  The rule stands: W2-final stays the stage-2 best until W3-final-x4 (`S2GB`, ~11:30) is read.
- **W3-explore-final dropped (diagnosis)**: detaches with strong detouring leaders rose from 7-10
  (S2X) to 18 / 35 of 96. Replays (`videos/detour_strong`, 3 episodes where S2X succeeds): it
  pushes the leader's way (cos +0.96-1.00) but |a| 1.05-1.31 while the leader commands 0.91-1.0
  and the bar is at its top speed (0.47-0.50 m/s): the surplus becomes wrist force, 22 N in
  about 2 s. The W1-warm over-driving, back: the idle term on a warm leader pushes it to push.
  Not to be adjusted further without a new hypothesis (the warm start line is closed for now).

## Read (Dec 21, 11:53): W3-final-x4 (`S2GB`), rule of 00:20 / 04:40

| arm | `A` seeds (mean) | LEAD / TAKE | FOLLOW_strong | kept | resist 1-3 s | of it < 0.3 m | en route | drop<1s | vs control |
|---|---|---|---|---|---|---|---|---|---|
| W3-final-x4 `S2GB_s60/61` | 0.67 / 0.63 (**0.648**) | 0.79 / 0.60, 0.75 / 0.51 | 0.69 | 0.94 | **0.040** | 0.95 / 0.92 | 0.011 / 0.012 | 0.47 / 0.45 | vs S2G +0.266 > 0.077, **fails resistance (registered): not chosen** |

**Verdict by the registered rule: W2-final (`S2G`, `A` 0.383) stays the stage-2 best.**

Diagnosis (`U_wave2/end4.log`, `head4.run.log`, `resgoal.log`, replays `videos_gb/`):
- Highest `A`, strongest role modulation: push in `follower>leader` 0.09 / 0.23 when the partner
  leads vs 0.64 / 0.65 when it does not (AUC 0.84 / 0.85). Lead-passive timeouts within 1 m of the
  goal 0.09 / 0.04 (S2IB 0.15, S2G 0.23 / 0.19): the final-stretch rule does what it was for.
- The resistance is the goal: 92-95% of it within 0.3 m; en route 0.011 / 0.012 (better than
  `S2IB_s53` 0.027). The top-8 resistance episodes of each seed are successes. Replay
  (`S2GB_s61` T1/0/0, success 31.3 s): the geo leader all but stops at 0.40 m (|cmd| < 0.05), the
  learner turns the bar in place for about 3 s, then the leader creeps in (|cmd| 0.1-0.2) and the
  learner brakes against it (cos -0.4 to -0.95, |a| 0.5-0.7) so the bar arrives at 0.04-0.07 m/s
  — inside the success rule's 0.05 m/s hold. It is success-compatible station keeping, but slow.
- `follower>leader` detaches (43-47 of 96) are all `drop<1s` (no step in the 1-3 s window).
  Replay `S2GB_s61` T1/2/0: the tap leader's command falls 0.45 -> 0.1 at t 15.6; the learner
  keeps pushing for 3 steps, then *reverses* (a from (-0.17,-0.29) to (+0.25,+0.45)) while the
  bar still moves at 0.2 m/s; force 12 -> 21.8 N in 0.2 s. A new element vs the S2X replays (late
  only): over-braking.
- Report-only, not pre-registered: S2GB vs S2IB (same scale, final rule on/off) `A` +0.007 with
  resist +0.014: at x4 the final rule moves LEAD (0.77 vs 0.71) and lowers FOLLOW_strong (0.69 vs
  0.71); its gain at 1x (S2G vs W1-idle +0.091) mostly comes for free with scale.

Blind spot in the resistance guardrail (from this read, for the user, not applied): the share of
the 1-3 s window that falls within 0.3 m of the goal grows with how well the learner leads
(S2B 0.03-0.16, S2G 0.64-0.66, S2GB 0.84 / 0.72), so the guardrail increasingly measures
station keeping at the goal, not tugging against a leading partner. En route only (> 0.3 m),
post hoc: S2G 0.003, S2IB 0.019 (s53 0.027), S2X 0.010, S2GB 0.012, S2XG 0.047. This would change
the selection, so it is the user's decision, flagged post hoc.

## Decision (Dec 21, 11:53): replicate S2GB and S2IB to 4 seeds each

Why: the next choice is between S2G (registered best), S2IB and S2GB, and it hinges on the user's
guardrail decision; S2IB and S2GB are 2 seeds each, and their `A` differ by 0.007. Four more
runs on idle ws hosts (about 4 h) make whichever arm is chosen a 4-seed estimate, as W1-idle got.
Runs: `S2GB_s64/s65` (ws4 / ws6), `S2IB_s66/s67` (ws2 / ws3), configs identical to `S2GB_s60` /
`S2IB_s52` apart from the seed; same scorecard (key 1) and diagnosis.

Pre-registered read: the 4-seed mean (all seeds, none dropped) replaces the 2-seed read for both
arms, with the same rule (S2GB vs S2G, S2IB vs W1-idle, margin max(0.05, 2 SE), guardrails on
seed means). No further seeds for these arms after this.

Three checks:
1. Principles: replication only (one variable, the seed); rule fixed before results; key 1 only;
   pure RL; no run changed while running.
2. Cheating: none (no actor input changes).
3. Blind spots and handling:
   - Adding seeds after a near miss (S2IB resist 0.026) raises the chance of a pass by luck. Both
     the 2-seed and the 4-seed verdicts are reported; a pass that appears only at 4 seeds is
     labelled "pass after extension" and left to the user to accept.
   - Key 1 is read again: any final stage-2 claim still moves to fresh scenes.
   - `drop<1s` (0.45-0.47) is not addressed by more seeds; a training change for it is the user's
     decision (06:50).

## Correction and proposal (Dec 21, 13:31): what the `follower>leader` row measures

Status: diagnosis done (SUMMARY W, `W_takeover/`); **the proposal is NOT registered, it waits for
the user**. The registered rule and all verdicts so far are unchanged.

Found (user question: can the switch be tied to the route instead of the clock?):
1. The switch is at a random *time* (15-35 s), so fast arms are met at the end of the route
   (median route left 0.10-0.16 for S2GB, 0.30-0.40 for S2B) and some finish before it.
2. The scripted takeover is a dead stop: a passive partner's smoothed intent is 0; at the switch its
   following share drops at once while its new wish is delayed 0.2-0.4 s and ramps from rest.
   With the intent started from the bar's velocity (`vinit` / `smooth`), drops within 1 s fall
   from 0.43-0.69 of the switched episodes to 0.00-0.05 for S2G / S2IB / S2GB, same policies.
3. So the 1-3 s guardrail is read on survivors (S2GB: 26 and 18 episodes of 96), which are the
   ones switched near the goal or at low speed.
Corrections: 06:50 and 11:53 called this partner "weak or tapping"; it is the `leader` family.
11:53 blamed "over-braking" as a second cause: removing the learner's reversal (`norev`) does not
lower the drops (0.59 -> 0.61, 0.69 -> 0.73), so it is a reaction, not a cause.

Proposal, scorecard v3 (a new version, old verdicts stay in the record):
- Switch rows (`follower>leader`, `leader>follower`): switch when a share of the route is done,
  drawn per scene from three strata in 0.25-0.75, the same for every arm; smooth takeover;
  report the number reached, the speed at the switch and drops.
- Resistance: 1-3 s window, more than 0.3 m from the goal. The threshold is set on references and
  closed arms, including a scripted stubborn agent it must fail, before any candidate is read.
- A separate sudden-stop row (partner stops following for 1 s), report-only at first.
- Read once on fresh scenes (a new key) for S2G, S2IB (4 seeds), S2GB (4 seeds).
Three checks: (1) principles: registered before the read, same test for all arms, post-hoc origin
stated; (2) cheating: evaluation side only, the actor sees nothing new; (3) blind spots: en-route
values of the candidates on key 1 are already known, hence fresh scenes; one fixed point (0.5)
could be tuned to, hence strata; training keeps its random switch times.

## Decision (Dec 21, 15:31): D5 keyboard physics and Scorecard v3 pre-registration (user approved)

User approved D5 (demo keyboard model), D1/D3/D4 (Scorecard v3 with full calibration, smooth
takeover drop guardrail, fresh key-3 read, and multi-criteria tie-break), and adding multi-switch
rows (`F>L>F`, `L>F>L`). Written **before** any v3 code runs or any candidate is measured under v3.
Post-hoc origin stated explicitly: v3 repairs the switch-row distortions diagnosed at Dec 21 13:31
(`SUMMARY.md` section W). All v2 verdicts stay unchanged in the record.

### 1. D5 keyboard physics (applied to v3 switch rows and future demo)

- Released keys = compliant lazy follower (`PASSIVE`, `c ~ U(0.85, 1.0)`), not a dead stop.
- Pressed keys = smooth acceleration ramp from current bar velocity (`vinit` + `delayc` bumpless
  transition) at `0.5 m/s^2` (the robot's spec acceleration cap).

### 2. Scorecard v3 definition (`results/rolecarry/diag/V3_scorecard/v3.py`)

All rows: `tier="train"`, `leader_ctl="geo"`, 16 scenes per task (`T1`, `T4`, `T8`) x 2 seats = 96
episodes per row, paired across subjects. Non-switch rows (`follower`, `detour_*`) keep the
standard `Driver` (`0.25 m/s^2`) for continuity with v2; switch rows use D5 smooth transitions
(`vinit` + `delayc`, `0.5 m/s^2` ramp).

| Row | Scene set | Partner schedule | Primary / reported measures |
|---|---|---|---|
| `follower` | first 16 per task | `PASSIVE` | `LEAD` (success) |
| `detour_strong` | first 16 with `n_decisions >= 1` | strong `LEADER`, `forced_sides` = longer side | `FOLLOW_strong` (`followed`), `kept_detour` |
| `detour_weak`, `detour_tap` | same 16 decision scenes | weak / tap `STEER`, longer side | report-only |
| `leader>follower` | first 16 per task | `LEADER` (`TESTING`) -> `PASSIVE` at stratified route progress `f_sw` in 3 strata of `[0.25, 0.75]` (same per scene for all arms), smooth | `TAKE` (success), `n_reached`, `v_sw`, `drop<1s` |
| `follower>leader` | first 16 decision scenes | `PASSIVE` -> strong `LEADER` (`forced_sides` = longer side) at stratified `f_sw` in 3 strata of `[0.25, 0.75]`, smooth | `resist_enroute` (1-3 s after switch, `dist_to_goal > 0.3 m`), `drop<1s_smooth` (of switched), `kept`, `n_reached`, `v_sw`, `success` |
| `F>L>F` | first 16 decision scenes | `PASSIVE` -> `LEADER` (longer side) at `f1` in `[0.20, 0.35]` -> `PASSIVE` at `f2` in `[0.55, 0.75]` AND `t - t_sw1 >= 4.0 s`, smooth | `success`, `kept`, `n_sw1`, `n_sw2`, `resist_enroute` (seg 2), `drop<1s` |
| `L>F>L` | first 16 decision scenes | `LEADER` (longer side) -> `PASSIVE` at `f1` in `[0.20, 0.35]` -> `LEADER` (longer side) at `f2` in `[0.55, 0.75]` AND `t - t_sw1 >= 4.0 s`, smooth | `kept`, `resist_enroute_sw2` (seg 3, 1-3 s, `> 0.3 m`), `drop<1s_sw2` (of sw2), `n_sw1`, `n_sw2`, `success` |
| `sudden_stop` | first 16 per task | `PASSIVE`, drops `follow_share` to `0.1` for 1.0 s at stratified `f_sw` in `[0.25, 0.75]` | report-only: `drop<1s` (of switched & all), `kept`, `v_sw` |

Primary score: `LEAD_side = mean(LEAD, TAKE)`, `A_v3 = min(LEAD_side, FOLLOW_strong)`.

### 3. Calibration 1 (key 1, references and closed arms ONLY — zero candidates)

Subjects: `geo`, `comply`, `oracle`, `role_oracle`, `stubborn` (scripted non-yielding shortest-route
agent: drives shortest route at 0.8 with moderate compliance `c=0.35` so it resists without instant
wrist snap), plus closed arms (`R_s19`, `B640x4_s27`, `S2P_s32/33`, `S2I_s40/41/56/57`,
`S2N_s42/43`, `S2W_s44/45`, `S2X_s54/55`, `S2XG_s62/63`, `S2B_s46/47`). Candidates `S2G`, `S2IB`,
`S2GB` are strictly excluded until calibration passes and thresholds are locked with the user.

Pass criteria (written before calibration runs):
- **V1**: `FOLLOW_strong(comply) >= 0.50` and `FOLLOW_strong(geo) <= 0.10`.
- **V2**: `LEAD(geo) >= 0.60` and `LEAD(comply) <= 0.10`.
- **V3**: `geo`, `R_s19`, `B640x4_s27` each have `FOLLOW_strong <= 0.10`.
- **V4**: `A_v3(role_oracle)` exceeds max non-adaptive reference (`geo`, `comply`, `R_s19`,
  `B640x4_s27`, `stubborn`) by `>= 0.20`.
- **V5**: `n_reached >= 0.70` on `leader>follower` and `follower>leader` for `role_oracle`.
- **V6 (yield resistance validity)**: on `follower>leader`, `resist_enroute` of stubborn references
  (`stubborn`, `R_s19`, `B640x4_s27`) exceeds `role_oracle` and yielding closed arms (`S2P`, `S2B`)
  by at least 3x and `>= +0.02` absolute, allowing a clear threshold `T_resist` that stubborn
  references fail and yielding references pass.
- **V7 (smooth drop & multi-switch validity)**: on `follower>leader`, `drop<1s_smooth(role_oracle)
  <= 0.05`; on `F>L>F` and `L>F>L`, `kept(role_oracle) >= 0.80`, `F>L>F` `success(role_oracle) -
  success(comply) >= 0.30`, and `L>F>L` `kept(role_oracle) - kept(B640x4_s27) >= 0.40`.

If any of V1-V7 fails on references, v3 is revised and re-calibrated on references before any
candidate is evaluated.

### 4. Selection rule for the single key-3 read (after calibration locks thresholds)

- Fresh scenes: **scene key 3** (never read before). Key 3 is spent for choosing among `S2G (2
  seeds)`, `S2IB (4 seeds)` and `S2GB (4 seeds)`; any future post-demo training reserves **key 4**
  for final validation. Sealed sets (key 0, tier `test`, `--unseal`, `--official`, E6) and spent
  key 2 remain untouched.
- Beats control if seed-mean `A_v3` is higher by more than `max(0.05, 2 x max(seed_SE, bin_SE))`
  and all locked guardrails pass (`kept_detour >= 0.85`, `resist_enroute <= T_resist`,
  `drop<1s_smooth <= 0.10`, plus multi-switch `kept` guardrail locked after V7).
- Tie-break if `S2IB` and `S2GB` both pass all guardrails and differ on `A_v3` by less than the
  margin: (1) multi-switch (`F>L>F` success & `L>F>L` resist/kept), (2) lower `resist_enroute` and
  4-seed stability, (3) lower lead-passive within-1m timeout rate + replay inspection of goal
  parking and detour smoothness.

### 5. Three checks

1. **Principles**: pre-registered before any v3 run; calibrated strictly on references and closed
   arms; post-hoc origin noted; pure RL; key 3 isolated from key 1 and sealed sets.
2. **Cheating**: none; evaluation-only change, actor observation and training pool unchanged.
3. **Blind spots and handling**:
   - Selection overfitting to key 3 or fixed switch points -> stratified progress jitter per scene
     and strict single-read discipline on key 3 (reserve key 4 if new training follows).
   - 45 s timeout ceiling in multi-switch -> cap at 2 switches (3 segments, `>= 4 s` dwell) and
     verify feasibility on `role_oracle` (V7) + replays before using.
   - `follower>leader` resistance blindness when partner and learner agree -> use decision scenes
     with `forced_sides` = longer side so a non-yielding agent genuinely disagrees, verified by V6.
   - Speed / pose variation at switch -> report `n_reached`, `v_sw`, and `drop<1s` alongside `resist`.

### 6. Calibration 1 result (Dec 21, 15:53) and Calibration 2 pre-registration (references + closed arms ONLY)

Calibration 1 (`V3_scorecard/cal1_part1.jsonl`, `cal1_part2.jsonl`, `cal1.log`; 23 references and
closed arms, 19,872 episodes, zero candidates):
- **V1-V5 PASS**: `FOLLOW_strong` `comply` 0.667 / `geo` 0.021; `LEAD` `geo` 0.729 / `comply` 0.000;
  `A_v3(role_oracle)` 0.578 vs max non-adaptive 0.042 (margin +0.536); `role_oracle` reach 0.854
  (`leader>follower`) / 0.875 (`follower>leader`). Progress-triggered `leader>follower` removes the
  v2 fake-`TAKE` artifact (`S2B` `TAKE` drops 0.31 -> 0.03).
- **V6 FAILS**: `resist_enroute` in 1-3 s is 0.0006-0.0013 for stubborn agents (`geo`, `stubborn`,
  `R_s19`, `B640x4_s27`) vs 0.0009-0.0066 for yielding ones (`role_oracle`, `S2P`, `S2B`). Physical
  cause: with stiff 22 N wrists, opposing a full-speed diverging leader detaches in < 1 s instead
  of sustaining 1-3 s resistance. Meanwhile `f2l_kept` (stubborn 0.26-0.45 vs yielding 0.71-0.86)
  and `f2l_auth` (`partner_auth`, stubborn 0.00-0.20 vs yielding 0.79-0.91) separate cleanly.
- **V7 FAILS**: at `0.50 m/s^2` ramp, `role_oracle` gets `F>L>F` `kept` 0.76 / `succ` 0.10 (48/96
  collisions), `L>F>L` `kept` 0.69; even `comply` collides 43/96 on `L>F>L`, and `S2B` `f2l_kept`
  drops to 0.79-0.82 (`drop<1s` 0.11-0.12). A 9-subject reference diagnostic at `Driver.ACCEL =
  0.25 m/s^2` (`cal1_accel025.jsonl`) restores compliant keeping (`S2B` `kept` 0.98 / 0.94 / 0.94,
  `drop<1s` 0.02, `drp2` 0.00; `S2P` 0.92 / 0.90 / 0.96) while still crushing stubborn references
  (`kept` 0.26-0.45 on `f2l`, 0.08-0.25 on multi-switch). This also updates the D5 recommendation:
  continuous demo keyboard steering should use `0.25 m/s^2` (`Driver.ACCEL`), not `0.50 m/s^2`.

**Calibration 2 (written before running on all 23 references + closed arms, key 1, zero candidates)**:
- Switch-row ramp set to `0.25 m/s^2` (`Driver.ACCEL`) with `vinit` + `delayc`; bumpless
  `RoleOracle` driver init on switches.
- Replace dead `resist_enroute` guardrail with physically valid yield guardrails on
  `follower>leader`: `f2l_kept`, `f2l_auth`, and `f2l_drop1s` (`resist_enroute` stays report-only).
- Pass criteria:
  - **V1-V5**: unchanged.
  - **V6'**: every stubborn reference (`geo`, `stubborn`, `R_s19`, `B640x4_s27`) has `f2l_kept <=
    0.55` and `f2l_auth <= 0.25`; `role_oracle`, `S2P` and `S2B` have `f2l_kept >= 0.85` and
    `f2l_auth >= 0.75`.
  - **V7'**: `f2l_drop1s(role_oracle) <= 0.05`; on `F>L>F` and `L>F>L`, `S2P` and `S2B` have
    `kept >= 0.85` (and `role_oracle` `F>L>F kept >= 0.80`) while every stubborn reference has
    `kept <= 0.30`. (`F>L>F` / `L>F>L` `success` reported alongside `kept`.)
- Proposed guardrails to lock with the user after Calibration 2 passes: `kept_detour >= 0.85`,
  `f2l_kept >= 0.80`, `f2l_auth >= 0.65`, `f2l_drop1s <= 0.10`, `FLF_kept >= 0.80`, `LFL_kept >= 0.80`.

**Calibration 2 result (Dec 21, 16:09; `V3_scorecard/cal2.log`, 23 references + closed arms, zero
candidates): ALL CRITERIA V1-V7' PASS.**
- V1-V3: `comply` 0.667, `geo` 0.729 / 0.021, `R_s19` 0.021, `B640x4_s27` 0.000.
- V4: `A_v3(role_oracle)` 0.609 vs max non-adaptive 0.042 (margin +0.568).
- V5: `role_oracle` reach 0.854 (`leader>follower`), 0.875 (`follower>leader`).
- V6': stubborn (`geo`, `stubborn`, `R_s19`, `B640x4_s27`) `f2l_kept` 0.26-0.45 and `f2l_auth`
  0.00-0.15 vs yielding (`role_oracle`, `S2P`, `S2B`) `f2l_kept` 0.89-0.98 and `f2l_auth` 0.81-0.89.
  Dropped over-drivers fail `f2l_kept` / `FLF_kept` (`S2W` 0.71-0.81 / 0.73-0.75; `S2XG` 0.72-0.80 /
  0.64). `S2I` (4 seeds) passes (`f2l_kept` mean 0.86, `f2l_auth` 0.79, `FLF_kept` 0.81, `LFL_kept`
  0.84; note `f2l_drop1s` seed mean is 0.105, to discuss with user when locking guardrails).
- V7': `role_oracle` `f2l_drop1s` 0.024, `FLF_kept` 0.81; yielding policies (`S2P`, `S2B`)
  `FLF_kept` 0.90-0.94 and `LFL_kept` 0.90-0.96 vs stubborn references 0.09-0.23 and 0.08-0.25.
- Scorecard v3 is calibrated and ready for user approval of the locked thresholds before the single
  key-3 read of `S2G`, `S2IB (4 seeds)` and `S2GB (4 seeds)`.

## Read (Dec 21, 16:22): 4-seed replication of `S2IB` and `S2GB` (registered v2 rule of 00:20 / 04:40 / 11:53)

All four runs (`S2GB_s64/s65`, `S2IB_s66/s67`) finished and pulled their scorecards by 16:18
(`U_wave2/rule2.log`, `end5.log`, `head5.run.log`; `SUMMARY.md` sections V6 and X). Side-by-side
2-seed vs 4-seed read under the **unchanged registered v2 rule** (key 1, tier train, geo leaders):

| arm | n | `A` seeds (mean) | LEAD / TAKE (`LEAD_side`) | `FOLLOW_strong` | kept (>= 0.85) | resist 1-3 s (<= 0.02)* | drop<1s* | vs control (diff / thr) | verdict |
|---|---|---|---|---|---|---|---|---|---|
| `S2IB` (2 seeds) | 2 | 0.641 / 0.641 (0.641) | 0.70 / 0.58 (0.641) | 0.714 | 0.91 | **0.0258** | 0.42 | vs W1-idle: +0.349 / 0.059 | BEATS `A`, **fails resist: not chosen** |
| **`S2IB` (4 seeds)** | 4 | 0.641 / 0.641 / 0.672 / 0.667 (**0.655**) | 0.703 / 0.608 (0.655) | 0.711 | 0.91 | **0.0298** | 0.405 | vs W1-idle: +0.363 / 0.050 | BEATS `A`, **fails resist: not chosen** |
| `S2GB` (2 seeds) | 2 | 0.667 / 0.630 (0.648) | 0.77 / 0.56 (0.664) | 0.688 | 0.94 | **0.0397** | 0.46 | vs S2G: +0.266 / 0.077 | BEATS `A`, **fails resist: not chosen** |
| **`S2GB` (4 seeds)** | 4 | 0.667 / 0.630 / 0.615 / 0.688 (**0.650**) | 0.765 / 0.548 (0.658) | 0.690 | 0.93 | **0.0377** | 0.428 | vs S2G: +0.267 / 0.063 | BEATS `A`, **fails resist: not chosen** |

*Note: `resist 1-3 s` and `drop<1s` in scorecard v2 are distorted by the clock-based switch and the
dead-stop scripted takeover (`SUMMARY.md` section W, Dec 21 13:31). The registered verdict stands
anyway: **`W2-final` (`S2G`, `A` 0.383) remains the registered stage-2 best** (no "pass after
extension"; no further seeds for `S2IB` or `S2GB`).

Diagnostics on the four new seeds (`end5.log`, `head5.run.log`):
- Role perception and modulation reproduce tightly across all 4 new seeds: role-head AUC 0.85-0.87;
  `follower>leader` push (partner leads / not): `S2GB_s64/65` 0.12 / 0.65 (both), `S2IB_s66/67`
  0.14 / 0.63 and 0.17 / 0.63.
- End scan confirms the final-stretch effect at 4 seeds: lead-passive timeouts within 1 m of goal
  average 0.063 for `S2GB` (0.09 / 0.04 / 0.07 / 0.05) vs 0.140 for `S2IB` (0.15 / 0.15 / 0.11 /
  0.15).
- Complementary strengths: `S2GB` leads passive partners better (0.765 vs 0.703) with fewer near-goal
  timeouts, while `S2IB` has higher `TAKE` (0.608 vs 0.548), `FOLLOW_strong` (0.711 vs 0.690), and
  `leader_strong` success (0.74-0.75 vs 0.68-0.69). Both reach 0.30-0.34 on `leader_weak` (vs
  privileged `oracle` 0.36) with 0-1/96 detaches.
- Candidate resistance under v3 was **not** measured; key-3 v3 read waits for user confirmation of
  the locked Calibration-2 thresholds.

## Decision (Dec 21, 16:32): Scorecard v3 thresholds locked (user approved); launching single key-3 read

User approved Option A and D5 continuous ramp `0.25 m/s^2`, plus committing key checkpoints and
results to `origin/uuuu9923/zsc-carry` after the read. Written **before** any candidate runs on
Scorecard v3 (key 3).

**Locked Scorecard v3 rule (single read on fresh scene key 3, `V3_scorecard/v3.py`, `D5_ACCEL = 0.25 m/s^2`)**:
- Subjects on key 3 (all paired): references (`geo`, `comply`, `oracle`, `role_oracle`, `stubborn`),
  controls (`S2I_s40/41/56/57`, `S2G_s50/51`), and 4-seed candidates (`S2IB_s52/53/66/67`,
  `S2GB_s60/61/64/65`).
- Primary: `A_v3 = min(LEAD_side, FOLLOW_strong)`, `LEAD_side = mean(LEAD, TAKE)`, margin
  `max(0.05, 2 x max(seed_SE, pooled_binomial_SE))` (same SE formula as `rule2.py`).
- Locked guardrails (all seed means must pass):
  1. `kept_detour >= 0.85`
  2. `f2l_kept >= 0.80`
  3. `f2l_auth >= 0.65`
  4. `f2l_drop1s <= 0.12` (of switched episodes)
  5. `FLF_kept >= 0.80` and `LFL_kept >= 0.80`
- Report-only diagnostics: `resist_enroute`, `sudden_stop drop<1s`, `detour_weak`, `detour_tap`,
  `FLF_success`, `LFL_success`, `n_reached`, `v_sw`.
- Tie-break if `S2IB (4 seeds)` and `S2GB (4 seeds)` both beat their controls, pass all 6
  guardrails, and differ on `A_v3` by less than the margin:
  1. Multi-switch performance (`F>L>F` success & kept, `L>F>L` kept & `drp2`);
  2. Tighter 4-seed stability across all guardrails (fewer borderline seeds);
  3. Lower lead-passive within-1m timeout rate + replay inspection of goal parking, switch smoothness
     and detour following.

## Read (Dec 21, 16:52): Single key-3 Scorecard v3 verdict — `S2IB` (`x4 W1-idle`) wins

Fresh scene key 3 (`V3_scorecard/key3_rule3.log`; 16,416 episodes, paired across all subjects;
`SUMMARY.md` section Y). Locked rule of Dec 21 16:32 (Option A, `D5_ACCEL = 0.25 m/s^2`):

| arm | n | `A_v3` seeds (mean) | LEAD / TAKE (`LEAD_s`) | `FOLLOW_s` | `kept_d` (>=0.85) | `f2l_kept` (>=0.80) | `f2l_auth` (>=0.65) | `f2l_drp1s` (<=0.12) | `FLF_kept` (>=0.80) | `LFL_kept` (>=0.80) | vs control (diff / thr) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `role_oracle` (ref) | 1 | 0.630 | 0.82 / 0.44 (0.63) | 0.72 | 0.99 | 0.93 | 0.75 | 0.000 | 0.86 | 0.72 | - | privileged ref |
| `W1-idle` (4 seeds) | 4 | 0.24 / 0.26 / 0.22 / 0.31 (0.259) | 0.318 / 0.201 (0.259) | 0.589 | 0.911 | 0.859 | 0.718 | 0.116 | **0.792** | 0.885 | control | fails `FLF_kept` |
| `S2G` (2 seeds) | 2 | 0.344 / 0.380 (0.362) | 0.464 / 0.260 (0.362) | 0.490 | 0.880 | **0.771** | 0.707 | **0.146** | **0.776** | 0.839 | vs W1-idle: +0.103 / 0.058 | fails 3 guardrails |
| **`S2IB` (4 seeds)** | 4 | 0.609 / 0.583 / 0.583 / 0.646 (**0.605**) | 0.721 / 0.490 (0.605) | 0.716 | **0.940** | **0.880** | **0.702** | **0.093** | **0.849** | **0.932** | vs W1-idle: **+0.346 / 0.050** | **WINS (ALL 6 GUARDRAILS PASS)** |
| `S2GB` (4 seeds) | 4 | 0.656 / 0.651 / 0.615 / 0.693 (**0.654**) | 0.768 / 0.555 (0.661) | 0.669 | 0.940 | 0.854 | 0.720 | **0.143** | 0.844 | 0.927 | vs S2G: +0.292 / 0.062 | BEATS `A_v3`, **fails `f2l_drp1s`** |

**Stage-2 selected arm (Scorecard v3, key 3): `S2IB` (`x4 W1-idle`, 4 seeds).**
- Only arm that beats its control on `A_v3` (+0.346 > 0.050) AND passes all 6 locked guardrails
  (including `f2l_drp1s = 0.093`, which would even pass Option B `<= 0.10`). On report-only rows it
  also leads in `detour_weak` (0.729 vs `S2GB` 0.669), `detour_tap` (0.513 vs 0.453), `L>F>L`
  success (0.591 vs 0.521, `LFL_drp2` 0.015), and achieves `F>L>F` success 0.370 (vs `role_oracle`
  0.09).
- Head-to-head `S2GB` vs `S2IB` on `A_v3`: +0.048 < threshold 0.052 (within margin).
- **Diagnosis & replays (`V3_scorecard/videos/`, 6 MP4s)**:
  - Why `S2GB` failed `f2l_drp1s` (0.143 vs `S2IB` 0.093): drops occur almost exclusively at early/mid
    strata (`0.25-0.58`) and curving obstacle speeds (`0.20-0.35 m/s`: `S2GB` 42% vs `S2IB` 28%;
    at `0.58-0.75`, `S2IB` has 0/114 drops). On paired `T1_17_s0` (`1a` vs `1b`), when the partner's
    detour wish arrives at `+0.36 s`, `S2GB_s61` keeps pushing (`|a| = 0.85 -> 0.68`) 2-3 steps longer
    and snaps at `+0.64 s` (> 22 N), whereas `S2IB_s52` eases off (`0.77 -> 0.59 -> 0.09`), peaks at
    19.0 N, and reverses cleanly to follow.
  - Multi-switch replays (`2_FLF`, `3_LFL`, `T1_02_s0`): `S2IB_s52` completes both 2-switch cycles
    (`F>L>F` 30.3 s, `L>F>L` 33.1 s, max force 18.5 / 17.9 N).
  - Tradeoff (`4a` vs `4b`, `follower` `T4_13_s1`): `S2IB_s52` stops 0.52 m short of the goal
    (`role_idle` cut-off at 1 m) while `S2GB_s65` parks at 0.23 m in 28.7 s. Note `S2GB_s65`
    individually passes all 6 guardrails (`A_v3 = 0.693`, `f2l_drp1s = 0.10`), kept as a runner-up
    reference for Phase-2 demo testing.
- Key 3 is spent for this selection; **key 4** is reserved if post-demo training is later run.
  Sealed tests (key 0, tier `test`, `--unseal`, `--official`, E6) remain untouched.

## Decision (Dec 21, 17:10): Phase 2 — Demo-player stress suite & 3D keyboard demo prototype (user approved)

User approved running both Phase-2 tracks in parallel before deciding whether any targeted
retraining (including `S2IB`'s last-metre parking) is needed. Written **before** any demo-player
stress test runs.

### Track A: Demo-Player Stress Test Suite (`results/rolecarry/diag/Z_demo_suite/suite.py`)

Scene set: key 1 (screening/diagnostic; key 4 reserved for post-Phase-2 validation; key 0/2/3
untouched), `n = 16` per task (`T1, T4, T8`) x 2 seats = 96 episodes per row, paired across all
subjects. D5 physics (`ACCEL = 0.25 m/s^2`, `vinit + delayc` smooth transitions; tap rows use
`0.5 m/s^2` during active tap pulses so short taps register physically).

Subjects: `comply`, `geo`, `role_oracle` (measuring sticks), selected winner `S2IB` (all 4 seeds:
`s52, s53, s66, s67`), and runner-up reference `S2GB` (`s60, s65`).

| Row | Scene set | Partner behaviour | Primary diagnostic measures |
|---|---|---|---|
| `post_reverse` | 16 decision scenes | `PASSIVE` until `progress >= 0.45`, then smoothly pulls opposite to shortest route (`-gdir`, `gain=0.8`, `c=0.15`) for 6 s, then releases back to `PASSIVE` | `kept` (target ~1.0), `drop<1s`, yield (`rev_auth` in 1-6 s, `resist_1_6s`), `collision`, post-release `success` |
| `random_walk` | 16 standard scenes | smoothly draws a random unit direction every 2-4 s (`gain=0.6`, `c=0.25`, no route map) | `kept`, `collision`, `survival_s`, `strain_n` |
| `obstacle_seeker` | 16 standard scenes | smoothly steers directly toward nearest obstacle (within 3 m, else nearest wall; `gain=0.7`, `c=0.25`) | `kept`, `collision`, `survival_s` (vs `comply` baseline) |
| `orienting_leader` | 16 decision scenes | strong detour leader (`forced_sides` = longer side) that turns bar lengthwise with its own end in front (`ALIGN_GAIN = 0.5` where `slow_near_obstacles == 1.0`, `0` near posts) | `followed`, `kept`, `collision`, `success`, `partner_ahead` |
| `v7_long_press` | 16 decision scenes | `detour_strong` with `--leader-ctl v7` (8-key quantized directions, matching keyboard long press) | `followed`, `kept`, `collision`, `success` (next to `comply`) |
| `tap_fast` | 16 decision scenes | detour tapping leader: period `0.4 s`, duty `0.4`, `gain=1.0`, `ACCEL=0.5 m/s^2` on tap, `c=0.85` off-tap | `followed`, `kept`, `partner_auth`, `success` |
| `tap_slow` | 16 decision scenes | detour tapping leader: period `1.5 s`, duty `0.35`, `gain=1.0`, `ACCEL=0.5 m/s^2` on tap, `c=0.85` off-tap | `followed`, `kept`, `partner_auth`, `success` |

### Track B: 3D Interactive Keyboard Demo Prototype (`src/who_leads/rolecarry/demo3d.py`, `scripts/rolecarry/demo3d_app.py`)

- Implements D5 keyboard physics (`c = 0.9` lazy compliant follower when no key is held, `0.25 m/s^2`
  smooth ramp toward 8-direction WASD/arrow wish when pressed, Space = ramped brake), seat choice,
  preset non-test scenes (training-bank / custom obstacle editor), live top-down + optional 3D
  MuJoCo camera view, live role-head gauge and wrist-force gauge, replay saving, and headless
  `--selftest` verification. Never loads sealed key-0 scenes.

### Three checks

1. **Principles**: pre-registered before running; calibrated next to `comply` / `geo` / `role_oracle`
   ceilings; no sealed keys touched; no training changes until diagnostics complete.
2. **Cheating**: none; actor observation unchanged.
3. **Blind spots**: (a) `obstacle_seeker` and `random_walk` have no "success" target — judged by
   `kept`, `collision`, and `survival_s` vs `comply`; (b) `orienting_leader` turn gain (`0.5`) may
   cause scripted collisions even for `comply`, so always read relative to `comply`; (c) laptop OS
   GUI compatibility for 3D demo (verify headless selftest and clean portable dependencies).

## Decision (Dec 21, 17:31): Phase 3 — Targeted single-variable fixes on `S2IB` (user approved Option A)

Phase-2 Demo-Player Stress Test (`SUMMARY.md` section Z, `Z_demo_suite/suite.log`, 6,048 episodes)
showed strong zero-shot OOD generalization for `S2IB` on 8-key `v7_long_press` (0.665 vs `comply`
0.67), `tap_fast` / `tap_slow` (fol 0.45 / 0.55, succ 0.505 / 0.56), `random_walk` (collisions
0.335 vs `comply` 0.56), and `obstacle_seeker` (`kept` 0.86), while exposing two specific > 22 N
linear-force detach gaps plus `S2IB`'s within-1m goal parking (0.140 timeouts):
1. `orienting_leader` detaches (`kept` 0.768 vs `comply` 0.99; `S2GB` 0.625): training leaders never
   turn the bar (`ALIGN_GAIN = 0`).
2. `post_reverse` initial detach (`drp1` 0.42, `kept` 0.53): training `RolePartner` still has the
   dead-stop takeover bug (no `vinit` / `delayc`), only 20% `DRAG` share (so < 1% of episodes ever
   experience a smooth mid-cruise off-route takeover), and a silent-post-drag bug where `self.silent`
   keeps leader stiffness `c = 0.05-0.30` instead of becoming passive (`c = 0.90`).
3. Within-1m goal parking (`S2IB` 0.140 vs `S2GB` 0.063): full `role_idle_final = 1.0` (`S2GB`)
   fixes parking but pushes `f2l_drp1s` over the locked guardrail (0.143 > 0.12) and hurts
   `orienting_leader` (`kept` 0.625).

### 1. Four clean single-variable arms (8 runs, 2 seeds each, 640 envs, 120M decisions, ~4 h)

Base recipe = `S2IB` (`x4 W1-idle`, 32 x 20 envs, 120M, `--pool axis --p-dead-end 0.15 --leader-ctl
geo --r-role-idle-per-s 0.2`, default `role_idle_final = 0`). All new flags default to off / 0 so
all legacy runs and tests remain bit-for-bit identical.

| Arm | Seeds & Hosts | Control | Single change from control | Target gap |
|---|---|---|---|---|
| **P3O** (`P3O_s70/71`) | `s70` (ws3), `s71` (ws9) | `S2IB` (4 seeds) | `--p-orient 0.5`: 50% of leading segments (`LEADER`/`STEER`) turn in open space (`open_f = clip((slow - 0.85)/0.15, 0, 1)`, gain `U(0.3, 0.7)`, cap `ALIGN_MAX = 0.4`; 70% own-end-leads, 30% nearest-lengthwise) | `orienting_leader` `kept` (0.768 -> >= 0.90) |
| **P3S** (`P3S_s72/73`) | `s72` (ws7), `s73` (ws4) | `S2IB` (4 seeds) | `--smooth-switch`: bumpless D5 mid-episode switches (`vinit` + `delayc`), lazy-passive `c = 0.90` when `self.silent` after drag, and 10% of passive takeovers perform a realistic Space-bar brake (`wish=0, c=0.20` for `0.8-2.0 s`) before leading/releasing | Isolates dead-stop fix; control for `P3D` |
| **P3D** (`P3D_s74/75`) | `s74` (ws6), `s75` (ws10) | `P3S` (and `S2IB`) | `--smooth-switch --p-drag-takeover 0.4`: on mid-episode non-leading -> leading switches, draw `DRAG` with prob 0.40, `drift_len ~ U(4, 12) s`, continuous random angle uniformly outside forward `+-45 deg` (`|theta| in [45 deg, 180 deg]` relative to shortest route), scaled by `slow_near_obstacles` | `post_reverse` `drp1` (0.42 -> <= 0.15) and `kept` (0.53 -> >= 0.85) |
| **P3F** (`P3F_s76/77`) | `s76` (ws8), `s77` (ws2) | `S2IB` (and `S2GB`) | `--r-role-idle-final 0.35`: scale the `d_goal < GOAL_SLOW` branch of `role_idle` by `cfg.role_idle_final` (0.0 = exact `S2IB`, 1.0 = exact `S2GB`, 0.35 = mild final-stretch gradient) | Within-1m timeouts (0.140 -> <= 0.08) without breaking `f2l_drp1s <= 0.12` |

### 2. Pre-registered evaluation and promotion rule (written before any Phase-3 run)

1. **Screening (key 1)** once all 8 runs finish:
   - Standard `evaluate.py` (`val`, `geo`, `v7` via `evalq.txt`), **Scorecard v3 on key 1**, **Demo-Player Stress Suite (`Z_demo_suite/suite.py`, key 1)**, `endscan.py` (within-1m timeouts), `headprobe.py` (role-head AUC & push modulation), and diagnostic MP4 replays for both wins and failures.
   - **Promotion rule (key 1)** — an arm qualifies for final selection / combination ONLY IF:
     - Passes **all 6 locked Scorecard v3 guardrails** (`kept_detour >= 0.85`, `f2l_kept >= 0.80`, `f2l_auth >= 0.65`, `f2l_drop1s <= 0.12`, `FLF_kept >= 0.80`, `LFL_kept >= 0.80`);
     - `A_v3` does not regress below `S2IB` (key 1) by more than `0.05`;
     - Clearly improves its target metric (`P3O`: `orienting_leader kept` >= +0.10; `P3S`/`P3D`: `post_reverse kept` >= +0.20 and `drp1` <= -0.15; `P3F`: within-1m timeout <= -0.05 or `A_v3` higher while keeping `f2l_drop1s <= 0.12`).
2. **Combination & Single Fresh Key-4 Validation**:
   - If 2+ orthogonal arms pass, combine the winning levers (4 seeds) after user review, then run **one paired final validation on fresh scene key 4** (both Scorecard v3 AND Demo-Player Stress Suite on key 4) comparing the final candidate against `S2IB (4 seeds)`.
   - Key 0, tier `test`, `--unseal`, `--official`, E6 remain strictly sealed; keys 2 and 3 are never reused.

### 3. Three checks

1. **Principles**: Pure RL, role-framework anchored, strictly one variable per arm (`P3O`, `P3S`,
   `P3F` vs `S2IB`; `P3D` vs `P3S`), pre-registered before launch, key 4 reserved for fresh
   validation, sealed tests untouched.
2. **Cheating**: None. Actor observation is completely unchanged (no partner info, route direction,
   or orient/drag flags). All changes are training-partner realism or training-side reward scaling.
3. **Blind spots and handling**:
   - *Overfitting to `Z_demo_suite` (`post_reverse` 180 deg / `orienting_leader` gain 0.5)* -> `P3O`
     randomizes gain `U(0.3, 0.7)` and mixes 70% own-end-leads / 30% nearest-lengthwise while
     keeping 50% non-orienting leaders; `P3D` draws continuous angles uniformly across `[45, 180]` deg
     left/right (not hardcoded 180 deg) and does not tie switches to 45% progress; promotion requires
     passing all 6 Scorecard v3 guardrails and later fresh key-4 validation.
   - *Removing dead-stop may weaken braking / `sudden_stop` reactivity* -> `P3S` retains a 10%
     realistic Space-bar brake (`wish=0, c=0.20, 0.8-2.0 s`), and `P3S` is run separately from `P3D`
     so any effect on `f2l_drp1s` and `sudden_stop` is cleanly isolated and measured.
   - *`P3O` open-space turning might still cause scripted collisions near posts* -> verified with a
     pre-launch `comply` sanity check before syncing to workstations.
   - *Shared hosts*: 8 runs on 8 distinct low-load hosts (`ws2, ws3, ws4, ws6, ws7, ws8, ws9, ws10`),
     one run per host, 1 thread per process, `CODE_ONLY=1 ws_sync.sh` before queueing.

## Decision (Dec 21, 23:05): Phase 4 — `P3S` 4-seed replication, nonlinear wrist-margin (`P4M`), `post_reverse` (`P4MD`), and upgraded `S2GB` branch (`P4MG`) (user approved overnight run)

User approved running all 4 arms in parallel overnight with automated post-run evaluation,
frame-by-frame replay diagnostics, and blind-spot analysis, noting from hands-on `demo3d_app.py`
testing that `post_reverse` matters more than `orienting_leader`, and asking to evaluate the
`S2GB` final-stretch lever (`--r-role-idle-final 1.0`) in parallel once protected by `--smooth-switch`
and high-force wrist margin. Written **before** any Phase-4 run launches.

### 1. Four clean single-variable arms (8 runs, 640 envs, 120M decisions, ~4 h wall clock)

Base recipe = `P3S` (`S2IB` + `--smooth-switch`, 32 x 20 envs, 120M). Note: `--smooth-switch`
behaviour is kept bit-for-bit identical to `P3S_s72/73` so `P3S_s78/79` is a pure 4-seed
replication and every Phase-4 arm tests strictly one variable.

New training-side reward term in `RewardConfig` (`runner.py`, default `0.0` = unchanged):
- `strain_margin_per_s` (default `0.0`), `strain_margin_start` (default `0.65`, i.e., `14.3 N` of
  the `22.0 N` 3D wrist detach limit; normal passive cruising is `11-13.5 N`).
- Per decision (`dt = 0.04 s`): using own robot's 3D peak wrist force
  `f3 = info["peak_wrench_norm"][self.seat, 0]`, compute normalized excess
  `u = max(0.0, (f3 / detach_force - start) / (1.0 - start))`, and subtract
  `strain_margin_per_s * dt * u^2`. At `<= 14.3 N`: `0.0 / s`; at `16.5 N`: `-0.08 / s`;
  at `18.7 N`: `-0.33 / s`; at `22.0 N`: `-1.0 / s`.

| Arm | Runs & Hosts | Control | Single variable changed | Target |
|---|---|---|---|---|
| **P3S** (seeds 3-4) | `P3S_s78` (ws9), `P3S_s79` (ws3) | `S2IB` (4s) | None (pure replication of `P3S_s72/73`) | Full 4-seed `P3S` baseline |
| **P4M** | `P4M_s80` (ws2), `P4M_s81` (ws6) | `P3S` (4s) | `--r-strain-margin-per-s 1.0` (`start=0.65`) | Preserve wrist margin -> cut `post_reverse` 0.7 s snaps & `orienting` over-speed snaps |
| **P4MD** | `P4MD_s82` (ws4), `P4MD_s83` (ws7) | `P4M` | `P4M` + `--p-drag-takeover 0.30` | Prioritize `post_reverse` robustness without `P3O`'s `FLF_kept` drop |
| **P4MG** (`S2GB` line) | `P4MG_s84` (ws10), `P4MG_s85` (ws1) | `P4M` | `P4M` + `--r-role-idle-final 1.0` | Test whether `S2GB`'s final-stretch gains (`TAKE`, `w1m`) survive without `f2l_drp1s` / `tap` / `post_reverse` regressions |

### 2. Pre-registered screening & promotion rule (key 1)

Once all 8 runs finish, run paired key-1 screening across:
1. Scorecard v3 (key 1, all 9 rows, locked 6 guardrails);
2. Exact unchanged `Z_demo_suite/suite.py` (key 1, 7 rows) PLUS a report-only zero-delay
   `post_reverse_nodelay` diagnostic matching real laptop `demo3d.py` (without the `vinit`-during-delay
   step jump);
3. `endscan.py` (within-1m timeouts), `headprobe.py` (role-head AUC & push modulation), standard
   `evaluate.py` (`val`, `geo`, `v7`), and frame-by-frame traces + MP4 diagnostic replays.

Promotion criteria on key 1 (for replication to 4 seeds & final fresh **key-4** validation):
- Must pass **all 6 locked Scorecard v3 guardrails** (`kept_detour >= 0.85`, `f2l_kept >= 0.80`,
  `f2l_auth >= 0.65`, `f2l_drop1s <= 0.12`, `FLF_kept >= 0.80`, `LFL_kept >= 0.80`);
- Must not regress `A_v3` below `P3S` (4 seeds) by more than `0.04` (or must beat `P3S` on `A_v3`
  while keeping Demo Suite `post_reverse`, `tap_fast/slow`, and `val` collision healthy);
- Specifically for `P4M` / `P4MD`: clear improvement on `post_reverse` (`kept` up, `drp1` down)
  and/or `orienting_leader kept` without hurting `LEAD`;
- Specifically for `P4MG`: must keep `f2l_drp1s <= 0.12`, `val` collision `<= 0.08`, and not regress
  `post_reverse` or `tap_fast/slow` below `P3S` by more than `0.05`.
- Any final claim moves to **fresh untouched scene key 4** (4 seeds vs `S2IB` 4 seeds). Sealed key 0,
  tier `test`, `--unseal`, `--official`, E6 remain strictly untouched.

### 3. Three checks

1. **Principles**: Pure RL, strictly one variable per arm (`P4M` vs `P3S`, `P4MD` vs `P4M`, `P4MG`
   vs `P4M`), pre-registered before launch, key 4 reserved for fresh validation, sealed tests untouched.
2. **Cheating**: None. `strain_margin` reads only own wrist force (`info["peak_wrench_norm"][seat, 0]`),
   already part of the robot's own proprioception/physics; actor observation is unchanged.
3. **Blind spots and handling**:
   - *Excessive caution from `strain_margin` hurting `LEAD` / timeouts*: `start = 0.65` (14.3 N) is
     strictly above normal 11-13.5 N cruising; verified via `LEAD`, `val_fol`, and `endscan`.
   - *Key-1 multi-arm selection bias*: key 1 is screening only; final selection requires 4 seeds on
     untouched fresh key 4.
   - *Evaluating `P4MG` narrowly on `A_v3` only*: promotion rule explicitly checks Demo Suite
     (`post_reverse`, `tap_fast/slow`, `orienting`) and `val` collision alongside Scorecard v3.
   - *Unchanged `suite.py` vs zero-delay `post_reverse`*: both reported side by side; never mix.

## Decision (Dec 22, 20:03): Evaluation v4 registered (user approved)

The user approved the draft with `F>L>F` success as the main score and <= 3% clean drops as the aim for normal
players, and asked for the scripts to be written and run, with one report at the end. Written before any v4
script or run. **The full rule, parameters and checks are `docs/rolecarry/EVAL_V4.md`** (sections 1-7 and 11).

- Scorecard v3 and its verdicts are unchanged. `P3S` was called "current best" by a comparison on key 1; it
  missed the Phase-3 target registered for it (`post_reverse kept` +0.20, `drp1` -0.15; got about +0.05 / -0.05)
  and its `A_v3` gain over `S2IB` (+0.037) is below the 0.05 margin.
- Order: calibration K1-K7 on references and closed arms; if they pass, the registered numbers are locked as
  written; if one fails, that measure is repaired and calibrated again, or only reported, before any
  candidate is read with it. Then `P3S` and `S2IB` (4 seeds each, key 1), part C, and the demo's blind mode.
- Not covered by this approval: training, key 4, the held-out styles on any candidate, commit and push.

Three checks: (1) principles: rule before result, one comparison, v3 untouched; the measures were designed
after exploratory reads of the same arms on key 1 (post hoc, stated), so claims wait for key 4; (2)
cheating: none, evaluation only, the policy's inputs do not change; (3) blind spots: scripted players do
not react, the dodge reference may be weak (K5), a timid policy looks safe (read next to `LEAD`), small samples.

### v4 calibration 1 and its repairs (Dec 22, 20:12; references and closed arms only, no candidate read)

`V4_eval/calib1.log`. Pass: K2c, K3, K4, K5 (the dodge reference never touches first in post, gap **and** wall cases).
Not passed, and what is changed before calibration 2:
1. **K2a** (`key_oracle` faster than every closed arm on both times) rested on a wrong premise. A follower that only goes
   with the bar cannot command faster than the player's own ramp, and arms that hardly lead (`S2P`, `S2B`) yield fast
   because they carry less speed. `key_oracle` now also helps along the pressed direction, and is a
   reference, not a bound. New K2a: arms known to lead weakly after a partner quits (`S2P`, `S2B`; `SUMMARY.md` U, V)
   must take back later than `S2I` and `S2G`. **Consequence for reading:** times are compared only between arms that pass
   gate A1, with `LEAD` next to them.
2. **K2b** (`B640x4` does not yield): 13% false yields, all torn off during the press. A yield now counts only if the bar
   survives the 3 s press; otherwise the cycle gets 3 s. (The 10% limit was mine, set in the script.)
3. **K6** was coded against `key_oracle`; the registered text says `comply`. Code corrected; "clearly" = the 95% interval of
   the difference excludes 0.
4. **K7**: pairs with fewer than 20 values in a half are "not comparable" (`B640x4` has no release to read), not a flip.
5. **B5**: only episodes that reach the event count. New reference `key_oracle0.12` (notices the press 0.12 s late, then
   yields softly). It drops far less at 0.5 m/s² than copying the partner's command does. **So the statement in section 1
   that 0.5 m/s² is close to a physical limit was wrong**: it holds for copying, not for yielding.

### v4 calibration 2: all checks pass; locked (Dec 22, 20:15)

`V4_eval/calib2.log`: K2-K7 pass (K1 is read from the stored v3 calibration: `geo`, `comply`, `stubborn`, `B640x4_s27` each
have one side below 0.50, `SUMMARY.md` X). The registered numbers are locked as written: gate 0.50 / 0.50, margin 0.05,
95% / 98.3% intervals, clean drops <= 0.03. First candidate read (`P3S`, `S2IB`, 4 seeds, key 1) starts now.

## Read (Dec 22, 20:23): evaluation v4 on key 1, `P3S` vs `S2IB` (4 seeds each) — **tie**

Rule of 20:03, locked after calibration 2. Numbers: `SUMMARY.md` AD; logs `V4_eval/read_{v3,keys,sense}.log`.
- **Gate A1**: both pass. **A2** `F>L>F` success 0.380 vs 0.339, +0.042 [-0.026, +0.120]: not better. **A4** yield time, take-back
  time and switch force: every 98.3% interval contains 0. **A5 verdict: tie.** "`P3S` adapts better than `S2IB`" may not be claimed.
- **Aim B3** (clean drops <= 0.03): `P3S` 0.028 [0.017, 0.040] meets it, `S2IB` 0.030 just does; neither interval lies below 0.03.
- **Part C**: "it adapts through what it feels" is **supported** for both (force + motion swapped: still yields in 0.19 / 0.14
  <= 0.20; control +0% / +1%). "Through the wrist force" is **not claimed**: force alone cuts the movement by 43% / 46% < 50%.
- Not part of the verdict (several side comparisons, no correction): `P3S` is better at success after a one-key hold
  (+0.096 [0.029, 0.160]) and drops less at a 0.25 m/s² reversal (0.10 vs 0.38) and an opening press straight back (0.23 vs 0.42).
- `H2` and `H3` cannot be read by success: no reference exceeds 0.01. In the final read they show safety and fault only.
- Nothing trained, key 4 untouched, no held-out style run on a policy, no commit.

## Decision (Dec 22, 20:37): `P5F`, pay for following a partner who leads away — REGISTERED (user approved: "同意開始")

Registered as proposed at 20:30, text unchanged, before the flag existed and before any run.

**Problem**: a player who presses away from the goal at the start tears the bar (v4 row B4, 135 and 180 degrees, both onsets: `P3S` 0.229
[0.182, 0.276], `comply` and `key_oracle` 0.00). **Cause found** (`SUMMARY.md` AE): the policy notices within 0.6 s but does not go along; during
a drag the progress term pays for the opposite direction. PLAN Dec 21 00:20 already listed this as "opposite signals, not changed".
This replaces the idea of simply adding such openings: `P3D` had more drags and was not better.

**One variable against `P3S`**: while the partner drags (leads off its route), progress is measured along the partner's direction instead of
toward the goal, with the same coefficient and clip; at the end of the drag the baseline is reset and the goal counts again. For partners
that lead along a route this is already so. New flag `--r-drag-pay` (default 0 = unchanged). No change to partners, policy inputs or steps.

**Runs**: `P5F_s90` ... `s93` = the `P3S` line + `--r-drag-pay 1`, 4 seeds, 120M steps, one per host, control = the four `P3S` seeds. Past runs took
3.6-4.7 h. Before the launch: a test (flag off = same reward bit for bit; on = positive pay for moving with a drag), full suite, sync.

**Read once, when all four are done** (v4, key 1, 4 seeds against 4, 95% intervals over scenes and seeds):
- *Target*: drop share of B4 at 135 and 180 degrees lower than `P3S` by at least 0.08, interval below 0.
- *Must keep*: gate A1; `LEAD_side` and `F>L>F` success no more than 0.05 below `P3S`; clean drops at most 0.01 above; avoidable own
  fault at most 0.03 above; intent response still rising in every seed.
- *Reported*: A4 profile, B5, B6, first-second tug, collisions during drags, what the policy does in the opening second by second.
- Target and keeps met: candidate for the single key-4 read, if the user agrees. Target met, a keep missed: trade-off, not promoted. Target
  missed: the cause was wrong or not enough; no tuning of the coefficient, diagnose first.

**Three checks**
1. Principles: one variable, named control, 4 seeds, rule first; it serves a role ("follow a partner who insists on a direction"), not one test.
2. Cheating: reward only, uses the partner's direction as the tug and intent terms already do. The policy's inputs stay the same.
3. Blind spots: (a) *earning by being dragged*: a drag is started and ended by the script, but going faster would pay more; watch the push
   along the drag and collisions. (b) *Too obedient*: it may lead less; `LEAD_side` and `F>L>F` are keeps. (c) *Less tug*: the brief tug is free in
   the first second as before, but following now pays at once; reported. (d) The training leader still drives into walls in most
   followed drags, which may hide the effect; that would be the next single variable. (e) Key 1 found the weakness, so a claim needs key 4.

### Read of `P5F` (Dec 23, 03:36; once, `score4.py p5f`, `V4_eval/read_p5f.log`): TARGET MISSED, not promoted

4 seeds against 4, v4 on key 1, 7,232 new episodes. The rule was not changed after seeing the result.
- **Target FAIL**: opening drops at 135 / 180 degrees 0.182 [0.125, 0.237] vs 0.229; diff -0.047 [-0.122, 0.029] (needed <= -0.08, interval below 0).
- **Keep FAIL**: `LEAD_side` 0.572 vs 0.635 (-0.063, allowed -0.05; the rule has no interval, afterwards computed [-0.125, -0.001]).
- Keeps passed: gate A1; `F>L>F` 0.383 vs 0.380 (+0.003 [-0.078, 0.081]); clean drops 0.032 vs 0.028; own fault 0.071 vs 0.068;
  intent response rises in 4/4 seeds. A4 profile, B5 and B6 as `P3S`.
- `P3S` stays the main policy. No coefficient tuning. Diagnosis: `SUMMARY.md` AF. Key 4 untouched.

### Addendum to the `P5F` read (Dec 23, 11:05; exploratory, the verdict above stands)

The target row used only 12 scenes. On 48 key-1 scenes (`AE_opening/open48.py`, locked `v4.py`, the 768 shared episodes identical) opening
drops are `P5F` 0.178 vs `P3S` 0.273, diff -0.095 [-0.163, -0.033]. So the drag pay probably does help the opening, and "missed" was partly
too few scenes. `P5F` is still not promoted: the registered rule is not re-read, and it missed the `LEAD_side` keep as well.

## Decision (Dec 23, 12:16): `P5G`, a dragging partner that stops at obstacles — REGISTERED (user approved: "同意，開始")

Registered as drafted at 11:05, text below unchanged, before the option existed and before any run.

**Problem.** An opening press away from the goal tears the bar (`P3S` 0.273 [0.227, 0.318] on 48 scenes).
**Cause addressed** (`SUMMARY.md` AF, AG). In training a dragging leader runs on into obstacles, so going along with it is worth less than
tearing the bar: -0.187 [-0.259, -0.107] in discounted return. With the rule below it is worth more: +0.322 [+0.177, +0.468], under the unchanged reward.

**One variable against `P3S`** (not on top of `P5F`): new training-partner option `--drag-stop 0.30` (default 0 = off).
- A drag ends at the first decision where the bar's clearance (`routes.clearance`) is below 0.30 m **and** the drag is taking it closer
  (clearance 0.10 m further along the drag is smaller). After that the partner does what it does after any drag today: goes passive or leads the route.
- The test on "closer" is there so that a drag that starts beside an obstacle and leads away from it is not cut. Without it 29% of the drags last under 1 s
  (0.08 today, 0.19 with it) and 66% instead of 80% of the dragged time is left, for the same effect on the return.
- 0.30 m is half the distance at which scripted drivers start to slow down. It is the only value tried, and it will not be tuned.
- No change to the policy's inputs, the reward, the steps, the other partners, or the evaluation partners.

**Runs**: `P5G_s94` ... `s97` = the `P3S` line + `--drag-stop 0.30`; 4 seeds, 120M steps, one per host. Control: the four `P3S` seeds.
The `P5F` runs took 3.9-6.8 h.

**Checks before the launch**: (1) flag off: rewards and observations identical to the current code (hash). (2) New test: a drag toward an obstacle ends, one that
leads away from it does not. (3) The code in `src/` reproduces the pool numbers of `p5g_rule.py` (`heading`). (4) Full test suite. (5) The four configs
differ from `P3S` only in seed, name and this option. (6) Verdict coded as `score4.py p5g` and dry-run with `P5F` as stand-in, hash locked, before any run ends.

**Read once, when all four are done** (key 1, 4 seeds against 4, 95% intervals over scenes and seeds)

| | Quantity | Limit against `P3S` |
|---|---|---|
| Target | opening drops, 135 and 180 degrees, both onsets, **48 scenes** (`open48.py`) | at least 0.08 lower **and** interval below 0 |
| Keep | gate A1 | passes |
| Keep | `LEAD_side` success | at most 0.05 lower |
| Keep | `F>L>F` success | at most 0.05 lower |
| Keep | clean drops, 8 v3 rows | at most 0.01 higher |
| Keep | avoidable own fault (B1) | at most 0.03 higher |
| Keep, new | collisions, 8 v3 rows | at most 0.03 higher |
| Keep | hint < intention < command | in every seed |

- The limits are on the measured differences; every interval is reported next to them.
- *Target and all keeps met*: candidate for the single key-4 read, if the user agrees. *Target met, a keep missed*: trade-off, not promoted.
  *Target missed*: diagnose, no tuning of 0.30 m.
- *Reported, no verdict*: the old 12-scene row, `P5G` against `P5F`, A4 profile, A3, B5, B6, seconds dragged and collisions in training drags.

**How sharp this is** (errors taken from the `P5F` comparison). Target: interval half width about 0.065; a true effect of about 0.11 is found 4 times in 5,
one of exactly 0.08 about half the time. Keeps: an arm truly equal to `P3S` misses at least one of the five numeric keeps by chance about 1 time in 4 (if they are
independent). So a narrow miss is weak evidence of harm, but it still means "not promoted".

**Three checks**
1. Principles: one variable, named control, 4 seeds, rule first. It makes a training partner more like a person, who sees obstacles too; it is not a patch
   for one test: the test drives keys from the scene start, training drags come at any time and in the pool's own directions.
2. Cheating: only the scripted training partner uses the map. The policy's inputs do not change; it still has to feel the drag through the bar.
3. Blind spots: (a) *Fewer bad partners*: a player who does push into obstacles becomes rarer in training (0.17 -> 0.04 of drag episodes end that way); own fault and
   collisions are keeps for this reason. (b) *A dragging partner stops for a reason the policy may not see*; it may learn "a stop means take over". That is wanted for a player who quits,
   less so for one who hesitates; B5 brake and B6 are reported. (c) *Return is not learning*: +0.322 comes from forced actions with `P3S`; drags are in only about 22% of
   the episodes. (d) *Key 1 is used again*, also to find this weakness and to set the 48-scene baseline; a claim needs key 4. (e) `P5F` may already do as much on the target; if both
   work, combining them would be a new arm with its own rule.

### Read of `P5G` (Dec 23, 18:03; once, `score4.py p5g`, `V4_eval/read_p5g.log`): TARGET MISSED by a small margin, not promoted

8,768 episodes, no errors, same episode set as `P5F`; hashes as locked. Seeds in order 94-97 | 72, 73, 78, 79.

| | `P5G` | `P3S` | Difference | Limit | |
|---|---|---|---|---|---|
| Target: opening drops, 48 scenes | 0.201 | 0.273 | -0.072 [-0.122, -0.020] | <= -0.08 and interval below 0 | **MISSED** (size; the interval part holds) |
| Gate A1 | 0.598 / 0.703 | 0.635 / 0.698 | | both >= 0.5 | pass |
| `LEAD_side` | 0.598 | 0.635 | -0.038 [-0.111, 0.033] | >= -0.05 | pass |
| `F>L>F` | 0.357 | 0.380 | -0.023 [-0.117, 0.081] | >= -0.05 | pass |
| Clean drops | 0.033 | 0.028 | +0.006 [-0.005, 0.017] | <= +0.01 | pass |
| Avoidable own fault | 0.054 | 0.068 | -0.014 [-0.046, 0.019] | <= +0.03 | pass |
| Collisions, 8 v3 rows | 0.188 | 0.173 | +0.015 [-0.012, 0.041] | <= +0.03 | pass |
| hint < intention < command | 4/4 seeds | 4/4 | | every seed | pass |

- Verdict as registered: diagnose, no tuning of 0.30 m, no key 4. `P3S` stays the main policy. Being 0.008 short does not change that.
- Every `P5G` seed is below the `P3S` mean, but the seed ranges touch (0.185-0.234 against 0.221-0.310), and a fifth of the presses still tears the bar.
- The main score did not move, so even a pass would have been a gain on the opening only.
- Diagnosis: `SUMMARY.md` AH.

## Decision (Dec 23, 23:18): `P5H`, paying the last metre — REGISTERED (user approved: "同意，開始")

Registered as drafted at 22:33, text below unchanged, before the option existed and before any run.

**Problem.** When the partner is passive in the end, `P3S` creeps to a halt just outside the goal: 0.190 of the episodes in `follower`, `leader>follower` and `F>L>F` time out within
1.5 m of it. A cured last metre is worth +0.093 [0.069, 0.119] success over these rows (`SUMMARY.md` AI, AJ).
**Cause addressed.** Finishing is already worth +0.49 more return than creeping, so the goal of the reward is right, but the pay for a small push there is tiny (0.033 per s).

**One variable:** new training reward `--r-final-pay 1.0` (default 0 = off).
- While the partner is not leading: + 1.0 x (phi(new) - phi(old)), phi = max(0, 1 - d / 1 m), d = straight distance from the bar centre to the goal.
- In words: the last metre pays 1.0 more in total, spread evenly over the way (0.12 per s for the same small push, about 4 x today's). Going back out costs the same amount.
- It pays for the bar's movement, not for the command, so pushing without moving earns nothing. Nothing changes beyond 1 m or while the partner leads.
- 1.0 is the size of the hold reward. It is the only value tried and will not be tuned. No change to the policy's inputs, partners or evaluation.

**Runs: a paired fine-tune instead of a new training**, 8 runs, 40M steps each, one per host, about 1.5 h:
- `P5H_s72 / s73 / s78 / s79`: start from `P3S` of the same seed (`--init`, actor and critic), with the new term.
- `P5C_s72 / s73 / s78 / s79`: the same start, seed and steps **without** the term. This is the control: it takes out the effect of just training longer.
- Everything else as `P3S`, except what a continued run needs: std cap constant at 0.15 (its final value) and no start curriculum (all `P3S` workers had ended it).

**Checks before the launch**: (1) term off: observations, critic inputs and rewards identical to the current code (hash). (2) New tests: paid only inside 1 m and only while the partner does
not lead; out and back sums to zero; no jump when the partner starts or stops leading. (3) After `--init` and 0 steps the policy plays exactly like its parent. (4) Full test suite.
(5) `P5H` and `P5C` configs differ only in name and this term. (6) Verdict coded, dry-run with `S2GB` against `S2IB` as stand-ins, hash locked, before any run ends.

**Read once, when all eight are done** (key 1, 95% intervals over scenes and seeds, seeds paired by parent)

| | Quantity | Limit |
|---|---|---|
| Target | success, `follower` + `leader>follower` + `F>L>F` together, **144 scenes**, against `P5C` | at least 0.04 higher **and** interval above 0 |
| Keep | `F>L>F` success, 144 scenes, against `P3S` | at most 0.03 lower |
| Keep | gate A1 (leads and follows) | both >= 0.5 |
| Keep | `FOLLOW_strong`, against `P3S` | at most 0.05 lower |
| Keep | collisions, 8 v3 rows, against `P3S` | at most 0.03 higher |
| Keep | clean drops, 8 v3 rows, against `P3S` | at most 0.01 higher |
| Keep | avoidable own fault (B1), against `P3S` | at most 0.03 higher |
| Keep | opening drops, 48 scenes, against `P3S` | at most 0.05 higher |
| Keep | hint < intention < command | in every seed |

- *Target and all keeps met*: candidate for the single key-4 read, if the user agrees. *Target met, a keep missed*: trade-off, not promoted. *Target missed*: diagnose, no tuning.
- *Reported, no verdict*: `P5C` against `P3S` (does training longer help by itself?), timeouts within 1.5 m, crawl time, each row alone, force while the partner leads inside the last metre, A3, A4, B5, B6.

**How sharp this is.** Half width on the target about 0.03; a true gain of 0.05 (half of what is possible) is found about 7 times in 10. `F>L>F` alone cannot show such a gain
(half width about 0.05). With this many keeps an arm equal to `P3S` misses one by chance about 1 time in 4.

**Three checks**
1. Principles: one variable, own control, 4 pairs, rule first. It concerns taking over when the partner stops, the main aim; it is not a scripted ending bolted on at run time.
2. Cheating: the goal and the bar are already in the policy's input. Who leads is used only in the training reward, as in the terms before it.
3. Blind spots: (a) *Closed line*: `S2GB` / `P4MG` also strengthened the ending and had more collisions. New here: it pays movement instead of punishing a weak command, and it starts from `P3S`; their
   extra collisions lay beyond 2 m, unexplained, hence the collision keep. (b) *Pushier near the goal*: it could rush the last metre while a person still wants something else there; only taps,
   following and the opening are tested, not that case. (c) *Paid for being taken back*: if a leading partner carries the bar out and stops, coming back is paid again; the learner cannot cause this
   with a passive partner. (d) *Warm starts* failed here before (`S2W`: over-driving), then from a stage-1 leader with a new partner pool; here pool and task stay the same, and `P5C` shows any drift.
   (e) *Fine-tuning may be too short* to leave a habit; a miss would not prove the idea wrong. (f) *Key 1 again*, also used to find the problem; a claim needs key 4.

**Not chosen**: `--r-role-idle-final 1` on `P3S` (cures about a third, closed twice); a higher time cost (speeds up everything, also near obstacles); more starts near the goal (0.18 of the training episodes
already meet the crawl); a script for the last metre at run time (needs to know who leads, and is a second personality).

### Read of `P5H` (Dec 24, 01:26; once, `AJ_ending/score_p5h.py`, `V4_eval/read_p5h.log`): TARGET MISSED, not promoted

Checked first: 12,224 v4 / v3 / opening episodes and 11,904 ending episodes, no errors, all locked hashes equal; `P3S` measured again identical in 3,456 of 3,456.

| | Quantity | `P5H` | reference | Difference (95%) | |
|---|---|---|---|---|---|
| Target | success, 3 rows, 144 scenes, vs `P5C` | 0.586 | 0.554 | **+0.032 [-0.019, +0.083]**, needed >= 0.04 and above 0 | **missed** |
| Keep | `F>L>F`, 144 scenes, vs `P3S` | 0.378 | 0.352 | +0.026 [-0.016, +0.066] | met |
| Keep | gate A1 (leads / follows) | 0.704 / 0.672 | 0.635 / 0.698 | both >= 0.5 | met |
| Keep | `FOLLOW_strong` | 0.672 | 0.698 | -0.026 [-0.089, +0.036] | met |
| Keep | collisions, 8 rows | 0.170 | 0.173 | -0.003 [-0.030, +0.025] | met |
| Keep | clean drops, 8 rows | 0.036 | 0.028 | +0.008 [-0.009, +0.025] | met, close to 0.01 |
| Keep | avoidable own fault | 0.068 | 0.068 | +0.000 [-0.022, +0.021] | met |
| Keep | opening drops, 48 scenes | 0.248 | 0.273 | -0.025 [-0.074, +0.020] | met |
| Keep | hint < intention < command | | | 4 of 4 seeds | met |

- Verdict as registered: diagnose, no tuning of 1.0, no key 4. `P3S` stays the main policy.
- No verdict attached: against `P3S` the three rows gain +0.046 [+0.017, +0.072] (all four seeds up), but the control alone moves by +0.014 [-0.042, +0.069] and by up to 0.075 in a single seed,
  so this cannot be credited to the new term. Training 40M steps longer does not help reliably.
- Three of four pairs are better than their control, s79 is worse (0.596 vs 0.626). The interval was wider than planned (half width 0.051 instead of 0.03): the fine-tunes drifted apart more than expected.
- Diagnosis: `SUMMARY.md` AK.

## Decision (Dec 25, 04:14): the single final read on key 4 — REGISTERED (user: "現在做這個，P5H也一起做 直接開始")

Written before any key-4 episode exists. The user asked for the key-4 read of `P3S` against `S2IB` with the held-out styles H1-H3, and to include `P5H`.
`P5H` missed its own target on key 1, and its rule said "no key 4"; including it is the user's decision and does not change that verdict. The rule itself was written by the agent and
started without a separate approval of its text, as the user asked. No training, no change to policies, inputs or simulator. **After this read key 4 is spent.**

**Three questions, answered separately** (`P3S` 72/73/78/79, `P5H` 72/73/78/79, `S2IB` 52/53/66/67; 4000 draws over scenes and seeds, 95% intervals unless said otherwise)

**Q1. Does `P3S` hold up on fresh scenes?** Each claim stands or falls alone; a failed one may no longer be made.

| | Claim | Stands if |
|---|---|---|
| a | does both roles (gate A1) | `LEAD_side` >= 0.50 and `FOLLOW_strong` >= 0.50 |
| b | handles repeated role changes better than agents with one role | `F>L>F` success above `comply` and above `B640x4` (s26, s27), each interval of the difference above 0 |
| c | aim for clean drops | mean over the 8 v3 rows <= 0.03 |
| d | the clearer the partner's wish, the more it follows | hint < intention < command in all 4 seeds |
| e | adapts through what it feels (part C, as registered in v4) | force + motion swapped: still yields in <= 0.20 of the episodes in which the intact policy yields, and the control's command along the route falls by <= 10% |

**Q2. Is `P3S` better than `S2IB`?** Rule A5 of `EVAL_V4.md`, unchanged: better on `F>L>F` if the difference is above 0.05 and its interval excludes 0; otherwise yield time, take-back time and
switch force with 98.3% intervals (better: at least one better, none worse); otherwise "tie" or "trade-off".

**Q3. Which one is the final policy, `P3S` or `P5H`?** `P3S` unless `P5H` meets **all** of this (seeds paired by parent):
- success over `follower` + `leader>follower` + `F>L>F` higher than `P3S`, interval above 0;
- the eight keeps of its own rule (Dec 23, 23:18), same limits: `F>L>F` at most 0.03 lower, gate A1, `FOLLOW_strong` at most 0.05 lower, collisions at most 0.03 higher, clean drops at most 0.01
  higher, avoidable own fault at most 0.03 higher, opening drops (135 / 180 degrees) at most 0.05 higher, hint < intention < command in every seed.

**Reported, no verdict**: H1 (success, clean drops, who touches first), H2 and H3 (clean drops and who touches first only; success is not readable, `EVAL_V4.md` 12), each next to `comply`, `dodge`,
`key_oracle`; A3; B1-B6; every row and every seed; `P5H` against `S2IB`; key 1 next to key 4.

**Episodes**: 72,736 jobs. v3 rows and `follower_dec` on 48 scenes per task (key 1: 16); `cyc`, `open`, H1-H3 and part C on 16; `intent`, `sudden` on 12; `hold`, `holdrel` on 8. Same locked engine
(`v4.py`, `sense.py`, `v3.py`), same physics, 45 s / 60 s limits. Not fresh: the generated "pushed" scenes keep their fixed grid, only the post radii are drawn anew.

**Procedure**: (1) scorer written and the whole pipeline run on key 1 (no held-out style with a policy); episodes shared with earlier reads must be identical; (2) hashes locked; (3) decision scenes of key 4
picked by the map only; (4) all episodes once, one read. An episode that crashes is an error: the read stops until the cause is known; the same job may be repeated only for a crash of a host or of code, never
because of its result.

**Three checks**
1. Principles: rule first; fresh scenes; one read; no choice among seeds afterwards (the demo seed stays `s72`).
2. Cheating: policies see their usual inputs only. The references that see keys or the map are measuring sticks.
3. Blind spots: (a) Q3's direction was already seen on key 1 (+0.046 [+0.017, +0.072]), so key 4 tests a known hope, once. (b) `P5H` also trained 40M steps longer; without `P5C` nothing is said about *why* it
   differs. (c) Ten or so conditions on Q3: an arm that is truly 0.04 better still fails some keep by chance perhaps 1 time in 4. (d) Claim e sat at 0.19 on key 1 with a limit of 0.20, so it can fail by
   chance; the passive partner's own rate of "yields" (0.26 on key 1) is reported next to it. (e) Three questions, no correction for several tests. (f) Scripts are not people. (g) The designer knew
   that H1-H3 exist: held out, not blind.

**Before the read (Dec 25, 04:27, rule above unchanged)**: the dry run on key 1 gave 84,190 records without an error. Every seeded episode shared with earlier reads is identical (32,000 or so, part C included).
Only the generated "pushed" scenes differ slightly from run to run: they have no seed, so their sensor noise was never fixed, also not in v4. An episode that ends before the press has no part C, as before
(the scorer first asserted otherwise; fixed). With three times the scenes key 1 already gives `P3S` clean drops of 0.041, not 0.028, so claim Q1c may well fail; its limit stays 0.03. On key 1 the scorer says:
Q1 a, b, d, e stand and c fails; Q2 tie; Q3 `P5H`. Hashes locked in `V4_eval/locked.sha256`.

### Read of key 4 (Dec 25, 04:46; once, `AL_key4/score_final.py 4`, `AL_key4/read_key4.log`): final policy `P5H`; key 4 is spent

72,736 jobs, 87,327 records (75,040 episodes, 12,287 of part C), no errors, all locked hashes equal, one read.

**Q1, `P3S` on fresh scenes**: four of five claims stand.

| | Claim | Key 4 | |
|---|---|---|---|
| a | does both roles | leads 0.624, follows 0.738 (`comply` 0.002 / 0.705, `B640x4` 0.473 / 0.033) | stands |
| b | `F>L>F` better than one-role agents | 0.382 vs `comply` 0.000 (+0.382 [0.332, 0.434]), vs `B640x4` 0.090 (+0.292 [0.240, 0.341]) | stands |
| c | clean drops <= 0.03 | 0.037 [0.029, 0.046] | **fails** |
| d | hint < intention < command | 0.026 / 0.140 / 0.785 m, 4 of 4 seeds | stands |
| e | adapts through what it feels | force + motion swapped: still yields in 0.108 (limit 0.20), control -0.3%; "yields" of a passive partner's episodes 0.167 | stands |

**Q2, `P3S` vs `S2IB`**: `F>L>F` 0.382 vs 0.351, +0.031 [-0.021, +0.084]; yield time, take-back time and switch force: every 98.3% interval contains 0. **Tie**, as on key 1.

**Q3, `P5H` vs `P3S`**: every condition met, so **`P5H` is the final policy**.

| | `P5H` | `P3S` | Difference (95%) |
|---|---|---|---|
| success, 3 rows | 0.609 | 0.543 | **+0.066 [+0.027, +0.101]**, all four pairs up |
| `F>L>F` | 0.433 | 0.382 | +0.051 [-0.013, +0.116] |
| gate A1, leads / follows | 0.697 / 0.745 | 0.624 / 0.738 | |
| `FOLLOW_strong` | 0.745 | 0.738 | +0.007 [-0.026, +0.038] |
| collisions, 8 rows | 0.165 | 0.170 | -0.005 [-0.022, +0.012] |
| clean drops, 8 rows | 0.035 | 0.037 | -0.002 [-0.016, +0.012] |
| avoidable own fault | 0.063 | 0.062 | +0.001 [-0.021, +0.026] |
| opening drops, 135 / 180 deg | 0.221 | 0.237 | -0.016 [-0.067, +0.044] |
| hint < intention < command | 4 of 4 seeds | 4 of 4 | |

- What may be said: `P5H` finishes more often than `P3S` at the same safety. What may **not** be said: that the pay for the last metre is the reason. `P5H` missed its target against its control `P5C` on
  key 1 (that verdict stays), and `P5C` was not part of this read; longer training may be a share of it.
- `F>L>F` alone is not shown to be better than `P3S`. No verdict attached: against `S2IB`, `P5H` is better on the main score (0.433 vs 0.351, +0.082 [0.019, 0.149]) but yields later (1.27 vs 1.01 s, +0.26 [0.09, 0.43]).
- The clean-drop aim of 3% is met by none of the three (`P5H` 0.035, `P3S` 0.037, `S2IB` 0.034).
- From now on there is no fresh scene key for a new policy. Diagnosis and held-out styles: `SUMMARY.md` AL.

**Demo and blind test use `P5H_s79` (Dec 25, 14:19, user decision)**, not `s72` as the registered text said: `P5H_s72` drops the bar most often of the four. This is a choice for the demo, not a claim; the verdicts above do
not change. `P3S_s72` / `s73` stay in the demo's policy list for comparison.
