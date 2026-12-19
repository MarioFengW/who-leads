# rolecarry — progress log

Newest first. Plan and decision rules: `PLAN.md`.

## 2026-12-19 (night, meow2)

- 00:30 The user approved batch 1 and the night budget:
  - at most 16 GPU-h tonight (the user keeps the rest of the day's 24 for the morning);
  - CPU unlimited;
  - long jobs under cron;
  - check `nvidia-smi` first and prefer an idle GPU.
- 00:40 Committed the migration locally: `4e4623b` on `uuuu9923/zsc-carry`, not pushed.
- 00:45 Partner pools (`--pool axis | binary | quad`):
  - "axis": one authority axis, leaders of varied strength (strong / weak steady / taps);
  - "binary": full-strength leaders only (the control);
  - "quad": the 2D v7 five families, unchanged.
  - The role head predicts partner authority only by default (`--role-targets a`).
  - New one-axis evaluation scenarios (`--roles axis`): `leader_strong`, `leader_weak`, `leader_tap`,
    `follower`, `hesit`; switches `leader>follower`, `follower>leader`, `leader>mind`.
  - 14 rolecarry tests pass.
- 00:50 The first bank build died with a session restart (it was a child of the session). Relaunched
  detached (`setsid`); all long jobs now go through `scripts/rolecarry/watchdog.sh` under cron.
- 00:55 Scene banks done (512 scenes each, about 50 MB each):
  - T1: 104 scenes without a decision, 408 with one;
  - T4: 162 / 269 / 75 / 6 with 0 / 1 / 2 / 3 decisions;
  - T8: 280 / 152 / 64 / 14 / 2 with 0–4 decisions;
  - route lengths 6.6–17.6 m.
- 01:00 Benchmarks (`scripts/rolecarry/benchmark.py`): a PPO update of 32k samples takes 2.8 s on CPU
  when the machine is quiet (13 s under load) and 1.0 s on a GPU, so all runs share **one** GPU
  (`runs/rolecarry/gpu_index`; the quota charges per card). Rollout: about 290 decisions/s per worker
  under random actions.
- 01:02–01:52 Every launch of the batch died within seconds, together with the Claude session and the
  cron-launched jobs. The user's systemd manager restarted at each one (journal: 00:48, 01:02, 01:05,
  01:15, 01:20, 01:30, 01:35, 01:52). **Root cause: meow2 caps each user at 2048 threads**
  (`ulimit -u`, `/etc/security/limits.d/wslab.conf`). Each numpy / torch process opens about 48
  threads per pool by default; 20 processes hit the cap, after which nothing of the user (ssh, cron,
  the runs) can start a thread. Fixes:
  - `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` for everything the watchdog launches
    (a run now uses about 12 threads);
  - `scripts/rolecarry/keeper.sh`, a never-exiting cron job (flock) that runs the watchdog every 2 min
    and keeps a session open;
  - tool calls from Claude kept under a minute.
- Also found: **the user's cgroup allows 16 CPUs** (`cpu.max`) and about 31 GB of memory, not the
  machine's 48 cores. So batch 1 is cut to **2 arms × 2 seeds** (4 runs × 3 workers × 32 envs, segment
  128 = 12,288 samples per iteration), not 2 × 3 as planned. Seed 3 goes later.
- 01:55 Batch 1 running:
  - `B1_axis_s1`, `B1_binary_s1`, `B1_axis_s2`, `B1_binary_s2` on GPU 2 (shared), about 1,000
    decisions/s each;
  - `--stop-at 2026-12-19T07:00`: expect about 18M decisions per run;
  - evaluation is queued for 07:00 (cron sets `eval_max` to 1): validation scenes key 1, val tier,
    T1 / T4 / T8 × 32 scenes, both seats, one-axis roles, paired follow (base / weak / tap_slow), plus
    the geo and comply baselines;
  - GPU guard: GPU use stops when the quota left drops below 10 h (the night uses at most 14 of the
    16 GPU-h allowed).

## 2026-12-19 morning: batch 1 results

- 07:00 All four runs stopped on `--stop-at` and wrote `final.pt` (15.6–17.0M decisions; no restarts
  after 01:55). Evaluations ran 07:00–08:14 (`results/rolecarry/batch1/`). GPU quota left at 11:03:
  17.5 h.
- **Neither arm learned the task.** Spec self-play success 0 on all runs; best partner cell
  (leader_strong) 0.04–0.09; with a passive follower 0. Collisions dominate (0.34–0.72). Geo baseline:
  0.93 self-play, 0.75 with a passive follower. Training success plateaus at 0.03–0.08 from about 6M
  decisions while the policy std falls to 0.15.
- PLAN.md rules 3 and 4 apply: fix learning first. Full table: `results/rolecarry/batch1/SUMMARY.md`.
- Seed 3 and the quad arm are not run; they wait for the learning fix.

## 2026-12-19 late morning: diagnosis

- New tool `scripts/rolecarry/diagnose.py`: runs a learner (scripted or checkpoint) on the *training*
  distribution and breaks outcomes down by partner family and by who failed. It has diagnostic
  overrides: partner style, `ALIGN_GAIN`, `ROUTE_P`, key quantisation, `RolePartner` kwargs, and a
  `lazyC` subject. New diagnostic pools `--pool passive` (always passive, no takeover) and
  `--pool leaders` (always a leader), in `partners.py` and `train.py`; test `test_diagnostic_pools`.
- 11:05–11:45 CPU diagnosis (`results/rolecarry/diag/SUMMARY.md`, raw `A_*.json` / `.log`):
  1. Leading a passive partner is feasible and correctly rewarded: geo gets 0.79 on the passive pool
     (return 3.0). Batch 1 policies get 0.00–0.01 (return 0.2): they creep and time out, or hit with
     their own robot. **Optimisation / exploration failure** (std collapsed to 0.15, entropy coef 0).
  2. **The pool's leaders cannot be followed.** A compliant follower succeeds 0.08, and the leader's
     own robot hits obstacles. Even the simplest leader (efficient route, no switches, no change of
     mind) gets only 0.34 with comply. With the pool's own passive behaviour as follower (`lazy0.9`):
     0.22 for strong leaders, while geo leads the same follower to 0.79. Noise, delay, quantisation,
     drags and bar alignment are not the cause. **The scripted leader's controller is the cause**;
     differences from geo are still to be checked (see SUMMARY.md, reading 3).
  3. Weak (steer) leaders never finish alone (too slow for 45 s); the follower has to add effort.
     There is no scripted ceiling for that yet.
- 11:19 Four diagnostic training runs on GPU 3 (GPU 2 is busy with other users), 3 workers each, 8M
  decisions or 15:45, under the keeper:
  - `D_pass_base` (passive pool);
  - `D_pass_ent` (+ `--ent-coef 0.005`);
  - `D_pass_soft` (+ ent + `--soft-contacts`);
  - `D_axis_ent` (axis pool + ent).
  Evaluations are queued (`evalq.txt`, val, n = 16 per task, base variant). Queue copies are in
  `runs/rolecarry/queue.diag` and `evalq.diag`; batch 1's are in `queue.batch1` and `evalq.batch1`.
  `gpu_index` = 3, `gpu_guard` = 41000 s (GPU use stops when 11.4 h are left), `eval_max` = 1.
- Crontab: the one-shot `eval_max` line is removed. The keeper line (every 5 min, flock) and the old
  idle zsc-carry G5b watchdog line remain.
- Committed locally (not pushed), at the user's request:
  - the code above, the docs, and `HANDOVER.md`;
  - `results/rolecarry/batch1/` and `results/rolecarry/diag/A_*`.

## 2026-12-19 midday: `D_*` check (new session)

- 12:00 status: all four `D_*` runs alive on GPU 3, about 2.4M of 8M decisions, about 1,000–1,250
  decisions/s each, no restarts; evaluations waiting. Expected end about 13:30–13:45. GPU quota left:
  16.7 h. Threads: about 155.
- Training so far (episode-weighted, iterations 161–200, about 2.4M decisions):

  | run | success | collision | detach | timeout | return | std |
  |---|---|---|---|---|---|---|
  | `D_pass_base` | 0.003 | 0.40 | 0.07 | 0.52 | +0.34 | 0.49 (falling) |
  | `D_pass_ent` | 0.000 | 0.36 | 0.11 | 0.53 | +0.28 | 0.65 (held) |
  | `D_pass_soft` | 0.000 | 0 (non-fatal) | 0.52 | 0.48 | +0.04 | 0.59 |
  | `D_axis_ent` | 0.004 | 0.43 | 0.37 | 0.20 | −0.55 | 0.59 |
  | `B1_axis_s1` (same point) | 0.014 | 0.51 | 0.22 | 0.25 | −0.38 | 0.44 |

  Reference: geo on the passive pool, success 0.79, return 3.0. The passive-pool return rises slowly
  (−0.6 → +0.3 over 2.4M) but no run leads to the goal yet. Entropy 0.005 holds the std at 0.65; soft
  contacts turn collisions into detaches (the policy pushes through and loses the grip).
- Code reading of the LEAD branch (`partners.py`, `RolePartner.intent`): on the final stretch
  (`tracker.current < 0`: after the last real decision, and for the whole route in scenes without a
  decision, e.g. 104 of 512 T1 scenes) a scripted leader drives **straight at the goal**, without the
  route field and without `slow_near_obstacles`. Geo goes straight only within `GOAL_SLOW` (1 m). This
  is a candidate cause of the leader's own collisions; a scratch check (not in the repo) is running.
- 12:05–12:40 leader bisection (scratch monkeypatch of `RolePartner.intent` / `follow_share` over
  `diagnose.run_chunk`; not in the repo). Subject `lazy0.9`, pool `leaders`, n = 96, seed 7, chunk 12
  (paired with `A_lazy_follower`). "geo ctl" = the LEAD wish replaced by geo's controller: field 0,
  continuous, lengthwise turn 0.5, own following share 0, speed 1, slow near obstacles, straight only
  within 1 m of the goal. Strong-leader (`leader` family, n ≈ 50, s.e. ≈ 0.07) success:

  | leader | strong | weak (steer) | all | collision (all) |
  |---|---|---|---|---|
  | pool as is (`A_lazy_follower`) | 0.22 | 0.00 | 0.12 | 0.51 |
  | pool + geo's final stretch only | 0.20 | 0.00 | 0.10 | 0.39 |
  | geo ctl | 0.39 | 0.17 | 0.28 | 0.32 |
  | geo ctl + decision-side fields | 0.32 | 0.15 | 0.24 | 0.33 |
  | geo ctl + 8-key wish | 0.40 | 0.23 | 0.31 | 0.29 |
  | geo ctl − lengthwise turn | **0.62** | 0.30 | 0.47 | 0.24 |
  | geo ctl + family following share c | 0.35 | 0.17 | 0.26 | 0.23 |
  | geo ctl + family speed (0.6–1 strong) | 0.26 | 0.00 | 0.14 | 0.28 (timeout 0.54) |
  | all five back (= pool + geo's final stretch) | 0.22 | 0.00 | 0.12 | 0.37 |
  | geo ctl, no wrong keys | 0.38 | 0.13 | 0.26 | 0.31 |
  | geo ctl, no reaction delay | 0.50 | 0.19 | 0.34 | 0.26 |
  | geo ctl, no drag routes | 0.50 | 0.24 | 0.38 | 0.25 |
  | geo ctl, simplest plan (no switches / changes of mind) | 0.46 | 0.23 | 0.33 | 0.26 |
  | geo ctl, all four behaviours off | 0.66 | 0.35 | 0.49 | 0.20 |
  | geo ctl − turn (base B) | 0.62 | 0.30 | 0.47 | 0.24 |
  | B + family speed | 0.42 | 0.00 | 0.21 | 0.22 (timeout 0.56) |
  | B + family following share c | 0.56 | 0.27 | 0.43 | 0.23 |
  | B + decision-side fields | 0.56 | 0.20 | 0.40 | 0.33 |
  | B + 8-key wish | 0.40 | 0.06 | 0.23 | 0.44 |
  | **B, all four behaviours off ("ideal leader")** | **0.82** | — | 0.60 | 0.17 |

  Reading (scripts and raw JSON: `results/rolecarry/diag/B_leader_bisect/`):
  - The ideal leader (geo's controller without the turn, no testing behaviours) leads `lazy0.9` to
    0.82, the same as geo in the learner seat (0.79). The bisection is consistent.
  - From base B, the biggest controller costs are the **8-key wish** (−0.22, collisions: a key can be
    22.5° off the route near an obstacle) and the **family speed** (−0.20, timeouts: a 0.6–1 leader
    with a lazy partner is too slow for 45 s). Decision-side fields and c cost about 0.06 each. The
    final straight stretch and the lengthwise turn (0.5) also hurt. Together 0.62 → 0.22.
  - The "testing player" behaviours (delay, drags, switches) each cost about 0.1 with a lazy
    follower. That is expected: a lazy follower does not take over when the leader drags, goes silent
    or switches, so it is the wrong ceiling for them.
  - `EvalRolePartner` inherits `intent`, so the evaluation leaders (`leader_*`, switch and follow
    sets) have the same controller.
- 12:55 `D_*` at 4.5M decisions (iterations 281–370): success 0.000–0.013, return +0.35–0.45 on the
  passive pool (geo 3.0); `D_pass_base` std 0.39 and falling, `_ent` / `_soft` held at 0.60.
- 13:26–14:00 `D_*` finished (8M decisions each, 13:26–13:35) and were evaluated (val, key 1,
  n = 96 per task, base variant; `results/rolecarry/diag/D_*.json`). **None learned.**

  | run | train success (last 100 it) | train return | std end | spec | follower | leader_strong | leader_tap | follower>leader |
  |---|---|---|---|---|---|---|---|---|
  | `D_pass_base` | 0.015 | +0.53 | 0.29 | 0.00 (detach 0.98) | 0.04 | 0.01 | 0.10 | 0.06 |
  | `D_pass_ent` | 0.001 | +0.50 | 0.68 | 0.00 | 0.03 | 0.00 | 0.01 | 0.02 |
  | `D_pass_soft` | 0.002 | +0.32 | 0.60 | 0.00 | 0.01 | 0.02 | 0.02 | 0.01 |
  | `D_axis_ent` | 0.007 | −0.44 | 0.65 | 0.00 (collision 0.81) | 0.00 | 0.09 | 0.00 | 0.00 |
  | geo (batch 1 val) | 0.79 (passive pool) | 3.0 | — | 0.93 | 0.75 | 0.00 | 0.09 | 0.32 |

  Reading:
  - Removing the hard partners (passive pool) does not let PPO learn to lead in 8M decisions:
    follower success 0.01–0.04 vs geo 0.75; the return rises slowly (−0.6 → +0.5 of geo's 3.0).
  - Entropy 0.005 keeps the std up (0.68 vs 0.29) but does not help; soft contacts trade
    collisions for detaches and do not help either.
  - Spec self-play is 0 everywhere, mostly by detach (two copies of a passive-trained policy wait
    for each other, or pull apart).
  - So plain PPO from scratch, with these knobs, is not the route. The next learning step needs a
    stronger signal (decision pending with the user: privileged-teacher DAgger warm start vs a
    curriculum).
- 14:00–14:20 Pure RL speed-ups (decision in `PLAN.md`):
  - Profile of one rollout worker (8 envs, random actions): MuJoCo `mj_step` is about 21 % of a
    decision; the rest is Python (env wrapper, observation built twice, partner about 13 %,
    features, reward). GPU simulation would need an MJX / Warp rewrite of the env and partners: not
    done.
  - New `src/who_leads/rolecarry/curriculum.py` (reverse start curriculum, per-worker schedule),
    `WorkerConfig.action_repeat` / `start_curriculum` in `vec.py`, `--action-repeat` and
    `--start-curriculum` in `train.py` (log columns `success_full`, `n_full`, `start_skip`,
    `cur_level`), action holding in `RoleCarryAgent` (checkpoint key `action_repeat`).
  - Tests: `test_advanced_start`, `test_start_curriculum_schedule`, `test_agent_action_repeat`,
    `test_trainer_action_repeat_and_curriculum`; 20 rolecarry tests pass.
  - Checks: the advanced start is found in every scene sampled (T1/T4/T8, skip 0.2–0.8, no
    fallback); geo with a passive partner succeeds 19/24 from 80 % starts and 18/24 from the real
    starts.
- 14:18 `E_rep3` and `E_rep3_rev` started (queue in `runs/rolecarry/queue.txt`; the `D_*` queues are
  archived in `queue.diag` / `evalq.diag`). GPU 3 is now used by someone else (22 GB, 100 %), so
  `gpu_index` = 0 (all four meow2 GPUs busy: charged 1.2×). About 2,300 decisions/s per run (7
  workers); 8M decisions expected about 15:20, val evaluations after.
- 15:16–15:31 `E_rep3` / `E_rep3_rev` done (8.1M decisions each, about 1 h; evaluations at 15:23 and
  15:31). Detail in `results/rolecarry/diag/SUMMARY.md` section E.
  - `E_rep3` (repeat 3 only): no success at all in training (0/~10k episodes). Return rises
    (-0.83 to +0.51) but episodes end in timeout (0.6) or collision (0.33).
  - `E_rep3_rev` (repeat 3 + reverse start): success on the advanced starts (80 % of the route
    done) rises from 0 to about 0.25 in the last 15 iterations and is still rising. Success from the
    real start (`success_full`) stays at 0.00–0.05 (mean 0.02 over the last 30 iterations). The
    curriculum level never left 0.8: no worker reached 0.5 success over 20 curriculum episodes.
  - Gate `success_full >= 0.3`: failed for both.
  - Val (axis roles, T1/T4/T8, n 96): `E_rep3_rev` follower 0.09, leader_tap 0.10,
    follower>leader 0.09, spec 0 (detach 0.85), strong / weak leaders 0 (detach 0.9), follow test
    all stuck. `E_rep3` is 0 everywhere except follower 0.01.
  - Quota after both runs: 13h39m.
- 15:35–16:45 Replay diagnosis of `E_rep3` / `E_rep3_rev` (`results/rolecarry/diag/SUMMARY.md`
  section F, videos in `results/rolecarry/diag/F_trace/videos/`). New tool
  `scripts/rolecarry/trace.py` (per-decision traces + MP4 rendering). Findings:
  - The finish is the wall. Success needs 2 s still inside 0.25 m. The sampled policy reaches the
    radius but holds at most about 0.6 s. The critic's V is about 0 everywhere, even on geo's
    states just before success (true return about +2), so nothing pulls the policy into the disk.
  - Near the goal the policy dithers: a force cancelling reflex (a0 vs the along-bar force two
    decisions earlier, r = -0.87) oscillates at about 0.3 s with the 3-decision action hold.
  - Travel is a straight beeline, end first, at 0.42 m/s. There is no route following (cosine 0.51
    with the route, 0.89 with the straight line). From the real start this means collisions
    (0.40) and early detaches from turning while towing (0.33).
  - The curriculum never moved (it needs 0.5 per worker; the finish caps success at about 0.25).
  - Nothing changed in the trainer; next steps are awaiting the user.
- 16:00–16:07 Finish-learnability ablation (decision in `PLAN.md`):
  - `runner.py`: `RewardConfig.hold_potential` (potential-based shaping on the env's
    `time_in_goal`, phi' = 0 on terminal decisions); `CarryEpisode(critic_goal=True)` adds 4 critic
    inputs (`GOAL_PRIV_DIM`), `g_dim(obs_dim, critic_goal)`. `vec.py` / `train.py`: `--critic-goal`,
    `--r-hold-potential`.
  - Tests: `test_critic_goal_terms`, `test_hold_potential_telescopes` (shaping sums to 0 over a held
    episode), trainer smoke test with both flags; 22 rolecarry tests pass; ruff clean.
  - 16:07 `F_cur`, `F_cur_cg`, `F_cur_cg_hold` started on GPU 0 (5 workers each, about 1,500
    decisions/s, 12M decisions, about 18:20). Val evaluations queued in `evalq.txt`; the E queues are
    archived in `queue.E` / `evalq.E`.
- 18:01 The keeper's GPU quota guard (remaining below 41,000 s) stopped `F_cur*` and resumed them
  on CPU. The resume reset every worker's curriculum level to 0.8 (not checkpointed), for the last
  1-13 iterations. All three finished 12M decisions by about 18:10; val evaluations by 18:26.
- 18:26–18:50 Ablation results (`results/rolecarry/diag/SUMMARY.md` section G):
  - Lowest curriculum level: `F_cur` 0.38, `F_cur_cg` 0.09, `F_cur_cg_hold` 0.0 (every worker
    on real starts at it 180, success there 0.10-0.17). `success_full` at the end: 0.03 / 0.10 /
    0.10-0.16. Gate `success_full >= 0.3`: failed by all three.
  - Critic probe: with A2 the critic's V on geo's held states rises to +1.7 (was about 0). From
    80 % starts, deterministic success 0.19 (B) / 0.48 (+A2) / 0.71 (+A1); geo 0.92,
    `E_rep3_rev` 0.25. So A2 and A1 each help the finish; B alone does not.
  - From real starts the deterministic action of the A2 runs detaches (0.71 for
    `F_cur_cg_hold`); sampled, the same policy detaches 0.15 and succeeds 0.23.
  - Val (deterministic, n 96), follower: 0.08 / 0.15 / 0.13; follower>leader 0.07 / 0.08 / 0.14;
    leader_tap 0.13 / 0.10 / 0.08; spec and strong / weak leaders about 0 (detach 0.8-0.97);
    follow test all stuck.
  - `evaluate.py --stochastic` (sampled actions, torch seeded per job); stochastic val queued for
    the three runs.
  - Fix: checkpoints carry each worker's curriculum state (`StartCurriculum.state()`,
    `VecCarry.curriculum_state()`), restored by `--resume`. Tests extended (curriculum state round
    trip; trainer resume restores the level); 22 rolecarry tests pass; ruff clean (also formatted
    `trace.py`, `curriculum.py`).
- 18:58 Stochastic val (sampled actions): follower `F_cur` 0.02, `F_cur_cg` 0.14,
  `F_cur_cg_hold` 0.23 (detach 0.11; geo 0.75, `E_rep3_rev` 0.09). Active-leader roles still
  about 0 (detach 0.95). The mean action of the A2 runs over-pulls (force climbs to 22 N in about
  7 s); the noise is what keeps it in check. Videos 10-12 in `F_trace/videos/`. Next steps await
  the user.
- 19:00–22:30 Over-pulling mean action (user's choice of next fix; decision in `PLAN.md`):
  - Noise probe (`F_trace/commands_noise.sh`, `F_cur_cg_hold`, 48 real starts): detach 0.71 (clip
    mu), 0.42 / 0.15 / 0.06 with the sampled noise scaled 0.25 / 0.5 / 0.75, 0.15 at full noise.
    Acting E[clip(a)] deterministically: detach 0.21, success 0.29.
  - `Actor.expected_action`; `RoleCarryAgent` acts it in deterministic mode (`raw_mean` keeps the
    old clip(mu)); `--raw-mean` in `evaluate.py` / `trace.py`; `trace.py --std-scale`.
  - `train.py --init` (new run from a checkpoint's actor + critic) and `--std-anneal FROM,TO`.
  - Tests: `test_expected_action` (matches Monte Carlo; equals clip(mu) as std -> 0), checkpoint
    round trip for both modes, trainer `--init` + `--std-anneal`; 23 rolecarry tests pass, ruff
    clean.
  - 22:30 `G_cont` / `G_anneal` started on CPU (GPU quota 11h21m, below the guard), about 1,300
    decisions/s each, 8M decisions (about 00:15). Val queued: `F_cur_cg_hold_exp` (expected action),
    `G_cont`, `G_anneal`, `G_anneal_stoch`. F queues archived as `queue.F` / `evalq.F`.
- 00:02 (Dec 20) `G_cont` / `G_anneal` done (8M decisions each, CPU) and evaluated
  (`results/rolecarry/diag/SUMMARY.md` section H):
  - Training success from real starts: `G_cont` 0.47, `G_anneal` 0.55-0.57 (std 0.16). Gate
    `success_full >= 0.3` passed for the first time, by both.
  - Val follower (deterministic E[clip(a)]): `F_cur_cg_hold` 0.32, `G_cont` 0.49, `G_anneal` 0.57
    (sampled 0.54; geo 0.75). follower>leader 0.35 and leader_tap 0.26 for `G_anneal` (geo 0.32 /
    0.09). Active leaders and spec: about 0 (detach 0.9; never trained with them). Follow test
    stuck.
  - Real-start traces: `G_anneal` success 0.52, collision 0.44 (about 6.5 s in), detach 0.
  - Quota reset at midnight (24h). Next steps await the user.
- 00:40–01:30 Start-collision diagnosis (user's hypothesis: the policy should push toward the
  partner to reposition instead of always pulling). `SUMMARY.md` section I. Push vs pull does not
  separate geo from `G_anneal`. The path does: geo's travel direction turns 53-62 degrees along the
  route, `G_anneal`'s 15-19 degrees; it lines the bar up with the goal and goes straight. The critic
  already separates crash scenes at the start (V +0.16 vs +0.97). New probes `push.py`,
  `overlay.py`, `critic_start.py`; `trace.py --std-scale`. Fix direction awaits the user.
- 01:20 (Dec 20) Night plan approved (route starts, `PLAN.md`). Committing the work since
  6993f19 before starting (traces and videos under `results/rolecarry/diag/F_trace/` stay
  uncommitted on /tmp2: about 400 MB).
