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
