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
- 01:00–01:08 Committed 209b485 (not pushed). Route starts: `StartCurriculum(uniform=(lo, hi))`
  (fixed distribution, no level change), `collision_full` / `detach_full` / `timeout_full` in the
  training log; tests `test_start_curriculum_uniform` and the trainer smoke test with the uniform
  mode; 24 rolecarry tests pass. `advanced_start` on 180 random draws: no fallbacks, 3.5 ms each.
  Keeper `gpu_guard` 30,600 s (8.5 GPU-h kept for the day), `train_max` 3; G queues archived as
  `queue.G` / `evalq.G`. 01:07 `H_ctrl`, `H_route`, `H_route_s2` started on GPU 0, about 1,500
  decisions/s each (12M, about 03:20). The std cap 0.41 clamps `G_cont`'s widest dimension, so
  they start at mean std 0.37. Val queued for the three.
- 01:11 Baseline for the route-start runs: `G_anneal` placed 40 % down the route on the route's
  own heading (trace n 48, `F_trace/G_skip04`): success 0.46, collision 0.44 at about 3.6 s (geo
  0.83 / 0.15). Where route and straight line differ by more than 30 degrees its command has
  cosine 0.43 with the route and 0.92 with the straight line (geo 0.98 / 0.64). So it leaves the
  route even when put on it: the beeline is a policy-wide habit, not only a start problem.
- 03:20–03:35 Route-start runs done (12M each, `results/rolecarry/diag/H/agg.py`). Last 2M,
  real starts: `H_ctrl` success 0.57 / collision 0.31, `H_route` 0.61 / 0.29, `H_route_s2`
  0.57 / 0.31. Val follower 0.52 / 0.61 / 0.50 (noise about 0.1). Traces (n 48, skip 0):
  0.44 / 0.62 / 0.56 success, 0.42 / 0.33 / 0.35 collision. Pre-registered reading: route starts
  do not help beyond the noise (seed 2 equals the control in training). Beeline unchanged: where
  route and straight line differ by more than 30 degrees, cosine with the route 0.61 / 0.49 /
  0.54 (geo 0.98). Collision stays at about 0.30, as since G.
- 03:35–04:00 Why it hits (`SUMMARY.md` section J; new probes in `results/rolecarry/diag/H/`).
  `who_hit.py`: the learner's own base hits in 90-100 % of collisions, mostly the front base
  (the learner pulls, walking backwards). `approach.py`: it drives into the obstacle at full
  command (a0 about -0.93, 0.45 m/s) from 1.2 m away without slowing; successful episodes keep
  about 0.7 m. `obstacle_probe.py`: blanking the 8 obstacle slots changes the action by about
  0.3 at every clearance (no rise when an obstacle is close; blanking the goal changes it by
  0.7-1.4). `readout.py`: the clearance around the own base is not decodable from the actor's
  last hidden layer (held-out R2 below 0, goal distance 0.97). So the policy has no near-field
  avoidance: it cannot compute a clearance from obstacle centres and half sizes sorted by
  distance. Route coverage cannot fix that; perception and the reward signal near an obstacle
  might.
- 03:34 Phase 2, a 2x2 on top of `H_route` (12M each, route starts, std cap 0.2 -> 0.1, seed 15,
  4 runs on GPU 0, `train_max` 4): `I_ctrl` (no change), `I_ray` (`--feat-rays 16`: a 16-ray
  range sensor from the base footprint, recoded from the same 8 obstacle slots, so no new
  information and no route), `I_prox` (`--r-proximity-per-s 1 --r-proximity-margin 0.2`: a
  training-side cost growing as either base or the bar comes within 0.2 m of a wall or obstacle),
  `I_ray_prox` (both). `--init` widens the first layers with zero columns for the new inputs, so
  every arm starts as `H_route`. Tests `test_slot_rays_match_ray_marching` (1 mm vs ray marching
  in the true scene), `test_proximity_cost`, trainer smoke with rays + proximity.
- 04:37 Phase 2 at about 4.5M: the four arms are the same (real-start collision 0.28-0.31,
  success 0.59-0.63). The ray inputs are barely wired in: first-layer column norm 0.058 for the
  rays vs 1.55 for the obstacle slots and 5.0 for the goal (`I_ray`, `I_ray_prox` ckpt 50). A
  converged actor at std 0.14 fine-tunes too slowly to pick up a new input that matters in a few
  % of the states, so the warm-start 2x2 cannot answer "is perception the bottleneck".
- 04:38 Changed the plan: `I_prox` and `I_ray_prox` stopped (latest.pt kept; nothing different
  at 4M). Their slots go to a from-scratch pair with the `F_cur_cg_hold` recipe (reverse start
  curriculum, critic goal, hold 1, ent 0.005, seed 16, until 08:00): `S_base` and `S_ray` (the
  same + `--feat-rays 16`). Rays present from the first update get wired in like any other input.
  `I_ctrl` and `I_ray` continue to 12M (does the warm-started net wire the rays in eventually?).
  Queues archived as `queue.I` / `evalq.I`.
- 06:23–06:45 `I_ctrl` / `I_ray` done (12M). Training, real starts, last 4M: collision 0.28 / 0.25,
  success 0.60-0.61 / 0.62-0.63 (rays column norm 0.06 -> 0.15: still being wired in). Val
  follower (n 96): `I_ctrl` 0.54 (collision 0.32), `I_ray` 0.68 (collision 0.21); leader_tap
  0.19 / 0.34. Traces n 48 from real starts, seed 5: 0.54 / 0.67 success, 0.35 / 0.29 collision;
  fresh scenes seed 6: 0.56 / 0.62, 0.31 / 0.25 (geo 0.75 / 0.17). Paired over the 96 trace
  scenes: success ray-only 12 vs control-only 3 (sign test p about 0.035), collision avoided
  ray-only 13 vs 7 (p about 0.26). One training seed. Mechanism is not a braking reflex yet
  (collisions still close at about 0.27 m/s; the action's dependence on the obstacles still does
  not rise near them); `I_ray` passes closer in its successes (closest 0.59 m vs 0.69 m) and
  beelines even more (route cosine 0.40 vs 0.53 where route and straight line differ).
- From scratch at about 8M (06:23): `S_ray` collides far less than `S_base` (all episodes 0.07-0.14
  vs 0.19-0.41; real starts 0.20-0.24 vs 0.35-0.50) but times out more (0.62-0.87 vs 0.38-0.75);
  success similar (0.18 vs 0.14 at 7.7-8.8M). Its ray columns are wired in (norm 1.47, as the
  obstacle slots).
- 06:35 `J_ray` / `J_ctrl`: `I_ray` / `I_ctrl` continued until 08:00 (seed 17, std cap 0.1), to
  see whether the gap grows as the rays are wired in. Val queued for J and S.
- 08:00–08:40 `S_*` and `J_*` done, val (n 96, key 1, tier val, base variant). Follower success /
  collision: `J_ctrl` 0.48 / 0.34, `J_ray` 0.70 / 0.20; `S_base` 0.33 / 0.30, `S_ray` 0.46 /
  0.06 (timeout 0.33). leader_tap 0.21 / 0.38 (J), 0.07 / 0.22 (S). Spec and active leaders about
  0 for all; follow test stuck. Obstacle probe: `S_ray` is the first actor whose action depends
  more on the obstacles near them (0.51 at < 0.3 m vs 0.32 at > 1.2 m); the others are flat.
  Ray column norm: `J_ray` 0.82 vs 12.8 for the slot block, `S_ray` 5.96 vs 11.6. SUMMARY J4
  written; PLAN decision 08:40 (keep rays, options for the user). GPU remaining 58,351 s at
  08:24; nothing queued.
- 09:42 `K_ray_prox` started (from scratch, rays + proximity cost 1/s within 0.2 m + std cap
  0.6 -> 0.15 over 30M; PLAN decision 09:40). 2,480 decisions/s alone (about 3.4 h). Collision
  analysis behind it: 22 of 32 `I_ctrl` collisions earn route progress until the touch, 9 of 26
  for `I_ray`. Old queues archived as `queue.J` / `evalq.J`; `train_max` 1.
- 10:46 `K_ray_prox02` started beside `K_ray_prox` (prox 0.2 per s instead of 1; PLAN update
  10:45). `K_ray_prox` at 8M trails `S_ray` (success 0.05 vs 0.18, timeout 0.90 vs 0.61).
  Throughput together: 1,964 / 1,722 decisions/s. `train_max` 2.
- 13:49 `K_ray_prox` done (30M) and evaluated. Training, last 2M: success 0.36, collision 0.07,
  timeout 0.51 (`S_ray` reached the same at 15M). Val follower 0.45 / collision 0.07 / timeout
  0.46 (`S_ray` 0.46 / 0.06 / 0.33); leader_tap 0.33 / 0.23; follower>leader 0.15 (detach 0.72).
  Prox 1 per s costs half the run in timid starts (curriculum stuck at skip 0.6 until 12M) and
  gains nothing over `S_ray`. `K_ray_prox02` at 20.5M: success 0.59-0.66, collision 0.05-0.08,
  timeout 0.21-0.26 (real starts), still rising.
- 14:00–14:30 Workstations: passwordless ssh works on ws1-ws10. Each: 144 logical CPUs (Xeon
  8352V), 755 GB, no GPU, no CPU / memory cgroup limit, `ulimit -u` 2048 per user (as meow2), home
  on the same NFS, own /tmp2, crontab available, background jobs survive logout. New
  `scripts/rolecarry/ws_sync.sh` (code, cache, venv, python, uv to the same paths; 77 s to ws7),
  `ws_bench.sh` (throughput at 160 envs), `ws_dispatch.sh` (called by `watchdog.sh`: pushes
  `NAME|wsN|args` lines and routed evals to wsN, installs the keeper in its crontab, pulls run
  folders and eval outputs back). `watchdog.sh` skips ws lines and routed evals. PLAN decision
  14:30 (stages R / L / B / P, selection rule, gate 0.75).
- 14:20–14:50 Workstation throughput (`ws_bench.sh`, the base recipe at 160 envs, learner
  `--threads 4`, 1 thread per worker; median decisions/s of 12 iterations), all ten hosts:
  10 workers 3,100-4,900; 32 workers 6,000-9,100; 40 workers 6,700-8,000; 80 workers 7,400-8,400.
  Three 40-worker runs at once: 6,000-6,800 each. Peak threads about 155 per host (cap 2048).
  So one run per 40 workers, up to 3 per host (meow2 GPU: 2,480 alone). End-to-end smoke run on ws7
  (dispatch, cron keeper start, training, routed eval, pull-back) worked; fixed an empty-array
  `set -u` error in `ws_dispatch.sh`; smoke files removed. Code synced to all ten hosts.
- 14:46–14:50 Stages R, L, B queued on the workstations, one run per host (PLAN decision 14:30):
  `R_s19` ws7, `R_s20` ws9, `R_s21` ws10 (base, 30M); `L60_s22` ws4, `L60_s23` ws3 (60M, cap
  annealed over 60M); `B640_s24` ws6, `B640_s25` ws2 (640 envs = 32 workers x 20, 30M). All keep
  20 envs per worker: the start curriculum is per worker (window 20 episodes), so 40 x 4 would
  move it 5x slower per decision, a recipe change. 160-env runs use 8 x 20 like `K_ray_prox02`
  (about 3,000-4,000 decisions/s each on a workstation). Learner `--threads 4`. Val queued for
  each, routed to its host.
- 15:00–15:05 Docs for a new session: `HANDOVER.md` rewritten (state, rules, machines incl. ws,
  infrastructure, running runs, 13 blind spots to discuss first, next steps); `RECIPE.md` "Working
  recipe"; `EVAL.md` "Current use" (row `follower` = passive partner, the learner leads; command;
  val reuse); `README.md` status, code table, fairness; SUMMARY section K (K1 collision kinds vs
  the 2D line, K2 proximity runs, K4 per-worker curriculum). Cheating check of every queued run and
  the user's direction on restarts / many-worker layouts recorded in PLAN.
- 15:15 `K_ray_prox02` done and evaluated (SUMMARY K3). Training, real starts, last 2M: 0.71-0.74 /
  collision 0.08-0.10 / timeout 0.08-0.15. Val follower 0.68 / 0.14 / detach 0.06 / timeout 0.12
  (`S_ray` 0.46 / 0.06 / 0.15 / 0.33; `K_ray_prox` 0.45 / 0.07 / 0.02 / 0.46; `J_ray` 0.70 / 0.20 /
  0.04 / 0.06). leader_tap 0.26, follower>leader 0.54 (best so far). One seed; stage R running.
- 15:40–16:10 New session: review of the set-up before new work (no runs changed). Progress at
  15:46: `R_s19/20/21` 8.7-9.6M (real-start success 0.06-0.18, on `K_ray_prox02`'s curve; end
  about 18:00), `L60_s22/23` 8.5-9.4M (end about 21:15), `B640_s24/25` 26.8-27.0M (real-start
  success 0.27-0.29, skip only now reaching 0; end about 16:00). Findings for the user:
  - B640 at 30M is not a batch-size test: minibatches are fixed at 8, so it makes 4x fewer
    gradient steps per decision, and its per-worker curriculum moves 4x slower per decision (same
    pace per iteration). Per iteration it is ahead of the base (skip 0.05-0.12 at iteration
    105-110 vs 0.42-0.54 at 100-132).
  - First-layer column norms: under `--pool passive` the force-history, wrist and bar-velocity
    columns stay at their initial size (about 1.5-1.9 per column in `K_ray_prox02`, `S_ray`);
    in `B1_axis_s1` (role pool) bar velocity 4.75 and wrist 2.90. Weak evidence that stage 1 does
    not exercise the inputs stage 2 needs (and warm starts wire inputs in slowly, SUMMARY J4).
  - Scene key 2 is not used by the rolecarry code or docs (a fresh validation draw needs no code).
  Plan changes proposed to the user; nothing applied yet.
- 16:05 PLAN decision 16:05 written (user approved all five review items) before any B640 / R / L
  val file was opened. `B640_s24/25` val then read (key 1, n 96): lead-passive success (row
  `follower`) 0.25 / 0.29, collision 0.10 / 0.10, timeout 0.58 / 0.51; leader_tap 0.35 / 0.35.
  As expected for 4x fewer updates at the same decisions; read against the R seeds at 18:00 as
  "same decision budget" only.
- 16:02 `B640x4_s26` (ws6) and `B640x4_s27` (ws2) started: 640 envs, 120M decisions, std cap over
  120M; val queued (routed to the same host). ws2 about 8,200 decisions/s (end about 20:10), ws6
  about 4,600 (shared host; end about 23:20). They run the code synced before the change below
  (which leaves `--pool passive` untouched).
- 16:10–16:30 Scripted-leader fix behind an option (PLAN 16:05 item 3): `RolePartner(leader_ctl=
  "v7" | "geo")`, default `"v7"` (every result so far). `"geo"`: a leading partner's wish follows
  its intent field's direction continuously (no 8-key quantisation) and goes straight at the goal
  only within `GOAL_SLOW` (1 m), as `RouteAgent`. Role variables unchanged (side / route type,
  intent speed and taps, following share c, patience, switch timing). Plumbed through
  `EvalRolePartner`, `run_episode`, `evaluate.py --leader-ctl`, `train.py --leader-ctl` (partner
  config; old configs default to v7). Test `test_leader_ctl` (v7 wishes are key directions, geo
  wishes are the route direction); 28 rolecarry tests pass; ruff clean. Not synced to the ws hosts
  yet (not needed by any queued run).
- 16:30 Verification started on meow2 CPU (`results/rolecarry/diag/L_leader/commands.sh`):
  `diagnose.py` lazy0.9 / comply on pool leaders, n 192, seed 7, v7 vs geo (paired); then
  `evaluate.py` comply on key 1 tier val, fixed + switch rows, v7 vs geo.
- 16:16–16:25 Leader-fix verification done (SUMMARY section L; added a tier-train run to
  `L_leader/commands.sh` to separate the val tier's offset from the controller). Ideal follower
  `comply` with the evaluation's strong leader, key 1: tier train v7 0.57 / geo **0.72**
  (collision 0.40 -> 0.21); tier val 0.16 / 0.11 (collision 0.66): the val tier's +-35 degree
  wish offset drives the leader's own robot into obstacles, so every `leader_*` val row has a
  ceiling of about 0.15. Weak / tap leaders 0 with `comply` on every tier (no effort added; open
  decision 2). Training pool `leaders` with lazy0.9: strong 0.15 -> 0.19 (family speed and the
  testing behaviours dominate, as on Dec 19). Decisions for the user: adopt `geo` as the stage-2
  leader controller; what to do with the val tier's offset; scripted assisting follower.
- 16:35–16:45 PLAN decision 16:35 (user approved: stage 2 uses `--leader-ctl geo`; tier `val2`;
  scripted assisting follower). Implemented, nothing measured yet: tier `val2` in
  `EvalRolePartner` (the val offset times (s - 0.4) / 0.6, s = `slow_near_obstacles`; `VAL_TIERS`
  for the shared val behaviour; `evaluate.py --tier val2`); `AssistAgent` (`agents.py`, subject
  `assist[c]` in `evaluate.py` / `diagnose.py`). Tests `test_val2_offset_fades_near_obstacles`,
  `test_assist_agent_adds_effort`; 30 rolecarry tests pass; ruff clean. A side-chat review
  (user, 16:45) raised points on these three items; measurement waits for that discussion.
- 16:45–16:55 User approved the revised version after the side-chat review and restated the goal
  of the line (PLAN "The goal, as restated by the user"; user memory updated). PLAN amendment
  16:50: v7 held-out leader rows, the scope of `val2`, measure once, tier labels, `assist` limits.
  `AssistAgent` now reads no route map: it slows with the drivers' mapping on its own base's
  clearance from the learner's 16 rays. 30 rolecarry tests pass; ruff clean. One-shot ceiling
  measurement started (`results/rolecarry/diag/M_ceiling/commands.sh`: comply and assist, key 1,
  n 96, geo+val2 / v7+val2 / geo+train).
- 16:55–17:15 One-shot ceiling measurement done (SUMMARY section M). `val2` fails its acceptance
  (`comply` + geo leaders, `leader_strong` 0.20 < 0.6, collision 0.64): not retuned, not used.
  `assist` detaches in 0.5-0.7 of leading-row episodes on every tier: not a usable ceiling. Weak /
  tap leader rows still have no ceiling. Next steps go to the user.
- 18:05 PLAN decision 18:05 (user approved): stage-2 leader rows on tier train with geo and v7
  leaders next to `comply`; `val2` not used; oracle feasibility check of the weak / tap rows with
  its reading written first. Oracle script `results/rolecarry/diag/N_oracle/oracle.py` started
  (meow2 CPU, 12 workers; 4 rows x geo / v7 x c 0 / 0.5, n 96 each).
- 18:10 Stage R done and evaluated (SUMMARY section O): lead-passive success 0.76 / 0.75 / 0.75
  (mean 0.753), collision 0.07 / 0.07 / 0.14 (mean 0.094); the base reproduces and meets the gate
  numbers on key 1 (screening only; gate read on key 2 later). B640 at 30M: 0.25 / 0.29 (same
  decision budget, 4x fewer updates). Running: `L60_s22/23` (34.7M / 30.5M at 18:05),
  `B640x4_s26/27` (52M / 57M).
- 18:05–18:15 Oracle run 1 (`N_oracle/oracle_noturn.*`): implemented without geo's lengthwise
  turn (turn 0), which is not the controller PLAN 18:05 specified; it does worse than `comply`
  on `leader_strong` (0.27 vs 0.72, collision 0.67). Kept as is and reported. Fixed to the
  specified controller (geo's turn, `ROUTE_ALIGN_GAIN` 0.5) and run once more (18:15).
- 18:20 Oracle run 2 done (SUMMARY section N). Best variant with geo leaders: `leader_tap` 0.51
  (winnable), `leader_weak` 0.36 (hard but possible), `leader>mind` 0.31, `leader_strong` 0.27
  (far below `comply` 0.72). No weak-leader redefinition is triggered. A self-driven follower
  fights the leader through the wrists (detach when it turns, collision when it does not); the
  learner must combine following with adding effort.
- 18:30–18:55 Replays for the user (SUMMARY section N). New `results/rolecarry/diag/N_oracle/
  replay.py` (scan / record evaluation-scenario episodes in trace.py's format; tier train, geo
  leaders, key 1); scans of `leader_strong` / `leader_tap` reproduce the section-N rates. Videos
  in `N_oracle/videos/` (`trace.py render`): `leader_strong` T4 scene 2 seat 0 (comply success;
  oracle detach at 6.4 s: its own turn of about -0.2 holds the wrist at 18-19 N for 2 s, then a
  0.1 speed / direction lag pushes it past 22 N; oracle without turn: the leader's own robot hits
  the large cylinder at 15 s because the bar cannot swing; `R_s19` detach at 5.5 s, commanding its
  own direction (+0.98, -0.48) against the leader's (+0.88, -0.25)); `leader_tap` T4 scene 4 seat 0
  (comply timeout: between taps nobody drives, bar speed at most 0.27 m/s, ends 2.4 m short;
  oracle success at 27 s; `R_s19` success at 26 s).
- 19:05 Stage P queued on the base (user): `P01_s28` ws9, `P01_s29` ws1 (proximity 0.1 per s),
  `P04_s30` ws10, `P04_s31` ws8 (0.4 per s), 30M each, val routed to the same hosts. Not finished
  yet at 19:00: `L60_s22/23` 44M / 42M, `B640x4_s26/27` 74M / 77M.
- 18:55–19:05 Replay questions from the user (SUMMARY N2): `replay.py` recordings of `R_s19` with
  a passive partner (T4 2, T4 4) and `comply` with strong leaders (T1 2, T8 3); "who is ahead" and
  crab-angle measures. Scripted leaders never turn the bar, so the leader is in front only when
  the follower lets the bar swing (`comply`); followers that drive their own command keep the bar
  sideways with the leader behind. Tap leaders steer weakly (short taps, ramp-limited wish), so
  `comply` coasts past the goal; `leader_tap` success is not evidence of following. Missing leader
  style noted for the demo-player suite: a leader that turns its end to the front first.
- 19:10–19:25 Docs brought up to date for a commit (user): README status and code table, EVAL
  "Current use" (key 2 for final reads; leader rows from stage 2 on), RECIPE note (R reproduced;
  `--leader-ctl geo` for stage 2), PLAN "What the replays found" (five items with proposed changes,
  none applied). Large replay files (`N_oracle/videos/*.npz`, `*.replay.json`, `*.mp4`) and
  `F_trace/` stay uncommitted on /tmp2.
- 19:30 Committed `f24fb64` and pushed `uuuu9923/zsc-carry` to origin (user's request): code
  (`leader_ctl`, `val2`, `AssistAgent`), tests, docs, SUMMARY L-O / N2, results JSON / logs of R,
  B640, L_leader, M_ceiling, N_oracle (scripts, JSON, logs, PNG sheets). Not committed: replay
  npz / json / mp4, `F_trace/`, `*.running` markers, this line.
- 19:25 PLAN: the 14:30 rule's second tie-break (higher leader_tap success) dropped (user), before
  any L60 / B640x4 / P result existed. Ties now go to lower follower collision + timeout only.
- 19:35–19:52 Stage-2 pilot (PLAN decision 19:35, pre-registered): local smoke run (axis pool +
  `--leader-ctl geo`, config records pool axis / leader_ctl geo / p_dead_end 0.15); code synced to
  ws5 and ws7 only (`CODE_ONLY=1 ws_sync.sh`); `S2P_s32` (ws5, started 19:50) and `S2P_s33` (ws7,
  19:47), 30M each, about 1,700-2,000 decisions/s at start (shared hosts; end about 23:30-00:30).
  Three evaluations each queued (stage-1 command; tier train with geo leaders; with v7 leaders).
- 19:55 Committed `caf116a` (PLAN tie-break change, pilot pre-registration, PROGRESS) and pushed
  `uuuu9923/zsc-carry` to origin (user's request).
- 20:30–21:30 Stages L, B and P landed (all `final.pt` val files back; SUMMARY P). Rule of PLAN
  14:30 against the R seeds (0.753): `L60` 0.766 (+0.01, no), **`B640x4` 0.859 (+0.106 > 0.053,
  beats the base; collision 0.036)**, `P01` 0.714 (no), `P04` 0.656 (no, worse). The win also
  holds with eval noise counted (pooled z about 2.8). Reading: at 160 envs the limit is gradient
  noise per update, not the number of updates (`L60` doubles both and plateaus at about 0.80).
  Proximity stays 0.2. By PLAN 19:05, P has to be rerun on the `B640x4` setting (4 runs at 640
  envs, 120M); not queued yet, waiting for the user (CPU cost: 4 whole hosts for about 5 h).
  Stage-2 pilot at 12-16M of 30M: real-start training success 0.05-0.06, curriculum skip still
  0.17-0.19, detach 0.23 (interim only; the pre-registered reading is at 30M).
- 21:45–21:55 Stage P rerun on the `B640x4` setting (user approved; PLAN note 21:45, written before
  the runs): `P01x4_s34` ws9, `P01x4_s35` ws3, `P04x4_s36` ws10, `P04x4_s37` ws8 (14:50 code on
  all four, as `B640x4`), 120M each, about 5 h; evaluations queued (stage-1 command).
- 21:55 User question: is success rate the right measure of adaptiveness? Checked against the
  existing process metrics (key 1, tier train, geo leaders): `partner_auth` separates following
  from not following (`comply` 0.96 with strong leaders; `B640x4_s27` 0.38, and 0.09 on
  `leader_tap`, where it still has 0.38 success by leading itself); `effort_share` does not
  (`comply` 0.48 vs `B640x4_s27` 0.54), because a pure follower's command lines up with the bar's
  motion and is counted as work; `resist_by_lead_time` of `B640x4_s27` with strong leaders rises
  over the lead (0.0005 -> 0.028) instead of falling, then the wrist detaches (0.97); follow test
  all stuck. Proposal to the user (not decided): success stays the stage-1 measure (lead-passive /
  take-over skill), stage 2 gets a role scorecard, defined and calibrated on scripts with known
  answers before any stage-2 result is read.
- 22:00–22:15 Role scorecard (user: write the proposal and calibrate it). PLAN proposal 22:00 with
  pass criteria V1-V5 written before any run; `Q_scorecard/calib.py` on ws1 (code synced to ws1;
  `R_s19`, `B640x4_s27` checkpoints copied). Calibration 1 failed V4 / V5 (informativeness
  depended on the subject; few scenes with a route choice; success-gated); the follow test is
  broken even for `comply`. v2 written into PLAN before running (detour leader, "followed" =
  passed every decision on the leader's side): V1, V2, V4, V5 pass, V3 fails for the tap row
  only. `A`: `role_oracle` 0.56, `oracle` 0.32, `comply` 0.05, `geo` 0.02, `R_s19` 0.02,
  `B640x4_s27` 0.00 (SUMMARY Q).
- 22:20–22:30 User question: do training partners switch roles, and should switching wait until
  the policy knows leading and following? Checked in code: stage 1 never switches; the pilot
  switches from the start (only 20 % single-role episodes). PLAN pre-registration 22:30 (written,
  not launched): arm F (no scheduled switches) vs arm S (pilot pool), read on scorecard `A` after
  the pilot is read; rules for curriculum / keep / other levers fixed before any run.
- 23:26 Committed `5fe3b1b` (stages L / B640x4 / P reading, P rerun note, role scorecard and calibration, switching pre-registration) and pushed `uuuu9923/zsc-carry` to origin (user's request). Raw scorecard episodes (`eps*.jsonl`) and the first pilot evaluations (`S2P_s32*`) are not in it.
- 23:35–00:05 Stage-2 pilot landed (both seeds, 3 evaluations each) and was read per PLAN 19:35
  (SUMMARY R), plus the scorecard v2 as a descriptive reading (`calib.py --no-refs` on ws1,
  checkpoints copied). Learnability fails (0.07 / 0.11 < 0.2); lead-passive 0.01 / 0.00
  (interference total); following learned for the first time (`leader_strong` 0.62 / 0.55,
  follow test 0.50, `FOLLOW_strong` 0.71 / 0.64, bar kept 0.92-0.93, resists 1 s then yields).
  `A` 0.04 / 0.08. The pilot is a follower, stage 1 a leader. Hypothesis: the pool and reward
  make waiting cheap (time cost only, half the passive partners take over) and wrong leading
  expensive (tug, detach). `calib.py` gained `--no-refs`.
- 00:10–00:25 User: `A` approved as the stage-2 measure (margin max(0.05, 2 x SE)); asked whether
  to raise success first, use the scorecard directly or both; approved three incentive arms at
  once, more diagnosis with replays, wave 2 decided by me with the three checks (principles,
  cheating, blind spots); detailed morning report. PLAN decision Dec 21 00:20 written (selection
  rule with SE from max(seed spread, binomial), secondary "progress" rule, guardrails; wave 1
  W1-idle / W1-notake / W1-warm; pre-launch code + D1-D3 diagnosis; stage-1 close-out; wave 2
  checks; morning report). EVAL (scorecard section), RECIPE (B640x4, stage-2 flags to come),
  README status updated. Waiting for the user's OK before launching.
- 00:25–00:45 Overnight plan started (user OK 00:25; added: failed arms are diagnosed with replays
  before being adjusted or dropped). Code: `RewardConfig.role_idle_*` (runner.py, off by default),
  `--p-takeover` (partners.py / train.py, default 0.5), log column `role_idle`; tests
  `test_role_idle_reward`, `test_p_takeover`; full suite 32 passed; ruff clean; smoke runs of the
  three arm configs. Diagnosis D1-D3 (SUMMARY S): the pilot perceives roles (head AUC 0.80) but
  under-acts when nobody leads (push 0.26 vs 0.63); replays show half-speed leading and a stall
  after a leader quits. W1-idle target changed before launch to 0.75 x obstacle slow-down (PLAN
  3b); W1-warm note corrected (starts at the checkpoint's std 0.15, not 0.6). Code synced to ws1,
  2, 4, 5, 6, 7; `B640x4_s27` copied to ws6 / ws7. Wave 1 started 00:45: `S2I_s40/41` (ws1 / ws2),
  `S2N_s42/43` (ws4 / ws5), `S2W_s44/45` (ws6 / ws7); three evaluations each queued.
- 01:41 Wave-1 curves at 8-12M (training, real starts; no change made): `S2I` timeouts fall
  (0.17-0.22 vs the pilot's 0.49-0.52 at the same point) but detach (0.38-0.43) and collision
  (0.30-0.36) rise; success unchanged (0.05-0.06). `S2N` tracks the pilot. `S2W` starts at success
  0.2 with real starts at once (skip 0), detach 0.60-0.70 (fights leaders), success creeping
  0.21 -> 0.27, std 0.15 -> 0.166. P-x4 at 96-120M of 120M.
- 02:41–02:50 P-x4 landed (SUMMARY T): 0.1 and 0.4 both 0.901 vs `B640x4` 0.859, +0.042 below the
  thresholds (0.090 / 0.053): no winner, so the stage-1 recipe is `B640x4` with proximity 0.2
  (PLAN 21:45). Stage 5 started: the single key-2 read (`K2_stage1`: `B640x4_s26/27` and
  `R_s19/20/21`, rows follower and leader_tap, n 64 per task, tier val; ws9, 14:50 code as these
  runs) and the last-third checkpoints of `B640x4_s26/27` on key 1 (`S5_ckpt`, ckpts 350 / 400 /
  450, row follower; ws10), diagnosis only.
- 02:44–02:47 Stage 5 done (SUMMARY T2): key 2, `B640x4` 0.839 / 0.857 vs R 0.708 / 0.745 / 0.732
  (+0.119); gate passed (0.848, min 0.839, collision 0.065). Last-third checkpoints flat
  (0.84-0.86). Stage 1 closed with `B640x4` (PLAN note 02:50, RECIPE updated).
- 02:47–02:50 PLAN decision 02:47: batch lever on the pilot's pool started early on idle hosts
  (`S2B_s46` ws3, `S2B_s47` ws8; 640 envs, 120M; code synced; three evaluations each queued).
- 03:05–04:08 Wave 1 landed (`final.pt` of all six runs); the 18 queued evaluations ran on their
  hosts automatically.
- 04:10–04:25 Scorecards (`calib.py run/run2 --no-refs`) on each run's own host. First launch on
  ws2 / ws4-ws7 failed (`N_oracle/oracle.py` had never been copied there: `calib.py` imports it);
  the module was copied and the five were restarted (ws1 had it). An ssh launch without `-n`
  hung the shell twice; later launches use `ssh -f` with redirected streams.
- 04:15–04:35 Wave-1 read and diagnosis (SUMMARY U; PLAN "Wave-1 read" 04:35): W1-idle wins
  (`A` 0.26 vs 0.06, +0.20 > 0.055, guardrails pass); W1-warm best `A` (0.38) but fails both
  guardrails (bar kept 0.66, resist 0.029); W1-notake no effect (+0.04). New diagnosis scripts:
  `U_wave1/replay2.py` (replays of the scorecard's own episodes incl. detour rows; outcomes match),
  `U_wave1/endscan.py` (how lead rows end). Findings: every arm perceives roles (AUC 0.80-0.85);
  W1-idle stops 0.25-0.5 m short of the goal in 0.41-0.52 of lead-passive episodes (where its idle
  term is off); W1-warm over-drives leaders (|a| 0.93-0.97 vs 0.37-0.42) and detaches within 2 s,
  std stuck at 0.15.
- 04:25–04:45 Wave 2 (PLAN decision 04:40): new reward flag `--r-role-idle-final` (the scripted
  leader's final stretch for the idle term) and trainer flag `--init-std`; tests
  `test_role_idle_final` (+1, 33 passed), ruff clean, local smokes (std restarts at the cap; idle
  term logged). Code synced to ws1/2/4/5/6/7/9/10. Started: `S2G_s50/51` (W2-final, ws1/ws2),
  `S2IB_s52/53` (W1-idle at 640 envs, 120M, ws9/ws10), `S2X_s54/55` (W2-explore, ws6/ws7),
  `S2I_s56/57` (W1-idle seeds 3-4, ws4/ws5); three evaluations each queued. 30M runs land about
  08:20-08:45, the 640-env runs about 10:30-11:30; `S2B` about 07:15 / 09:00.
- 06:32–06:50 First wave-2 seed and S2B_s46 landed early (runs are about 2 h, not 4). Scorecard
  `S2X_s55` (W2-explore): LEAD 0.62, TAKE 0.41, FOLLOW_strong 0.667, A 0.516, kept 0.90, resistance
  1-3 s 0.041 (over the 0.02 guardrail; seed mean with `S2X_s54` decides). New read script
  `U_wave2/rule2.py` (all wave-2 arms vs their controls, W1-idle as 4 seeds). Blind spot found
  and replayed: detach within 1 s of a takeover (PLAN 06:50), report-only measure `drop<1s`.
- 07:05–07:26 Wave-2 scorecards (S2G_s50/51, S2X_s54, S2I_s56, S2B_s46) pulled; read with
  `U_wave2/rule2.py` (PLAN "Wave-2 read" 07:18): W2-final beats W1-idle (+0.105 > 0.062,
  guardrails pass) = new best (provisional); W2-explore +0.238 on `A` but resistance 0.030 > 0.02
  = not chosen. Diagnosis: `resgoal.py` (73-96% of the guardrail's resistance is within 0.3 m of
  the goal), end scan and head probe on ws7 (`U_wave2/end.log`, `head.run.log`), replays of
  S2X's top-resistance episodes. Wave 3 (PLAN decision 07:18): `S2GB_s60/61` (W2-final x4,
  ws3/ws2) and `S2XG_s62/63` (W2-explore + final-stretch term, ws4/ws6); 3 evaluations each
  queued; auto-scorecard watcher started. Fixes at launch: ws3 had the 14:50 code (synced),
  ws4 lacked `B640x4_s27/final.pt` (copied); both restarted from scratch by the watchdog.
- 07:49 `S2I_s57` scorecard: `A` 0.333; W1-idle at 4 seeds 0.292. W2-final +0.091 > 0.060 with
  guardrails passing: final, `S2G` is the stage-2 best (PLAN 07:49). W2-explore unchanged (not
  chosen). Waiting: `S2B_s47` (~09:00), `S2XG` (~09:30), `S2IB` (~10:30), `S2GB` (~11:30).
- 10:14–10:26 `S2B_s47`, `S2XG_s62/63`, `S2IB_s52/53` scorecards pulled (`S2IB` landed 08:43 /
  09:19). Read (PLAN 10:26): x4 on the pilot beats the pilot (+0.148, guardrails pass); x4 on
  W1-idle `A` 0.64 / 0.64 but resistance 0.026 > 0.02 (not chosen by the registered rule);
  W3-explore-final dropped (no gain on `A`, kept 0.72, resistance 0.076; replays: over-driving
  strong leaders as W1-warm). `resgoal.py` on the new arms; end scan and head probe started on
  ws7 (`U_wave2/end3.log`, `head3.run.log`). `S2GB` at 80M of 120M (~11:30).
- 11:47–11:53 `S2GB_s60/61` scorecards pulled. Read (PLAN 11:53): `A` 0.67 / 0.63 (mean 0.648,
  +0.266 over S2G > 0.077) but resistance 0.040 > 0.02: not chosen; S2G stays the registered
  best. Diagnosis: `resgoal.py` (92-95% of the resistance within 0.3 m of the goal; en route
  0.011 / 0.012), end scan and head probe on ws7 (`U_wave2/end4.log`, `head4.run.log`: push
  0.09 / 0.23 when the partner leads vs 0.64 / 0.65 when not; within-1m timeouts 0.09 / 0.04),
  replays `U_wave2/videos_gb/` (top-resistance success = braking into the goal at the success
  speed; a `drop<1s` detach = late then over-braking reversal). Decision (PLAN 11:53): replicate
  S2GB and S2IB to 4 seeds (`S2GB_s64/65` ws4/ws6, `S2IB_s66/67` ws2/ws3, ~4 h), read
  pre-registered; 3 evaluations each queued. 11:58 all 4 running (verified on each host); auto-scorecard watcher and pull-back waiter started (~16:00).
- 13:17–13:31 User questions on the switch row, the guardrail, `drop<1s` and S2IB. Counterfactual
  runs (`W_takeover/switch.py`, 9,120 episodes on ws7 / ws9 / ws10): the scripted takeover is a
  dead stop; a smooth one removes nearly all drops within 1 s (SUMMARY W). Two statements of
  06:50 / 11:53 corrected and scorecard v3 proposed (PLAN 13:31), waiting for the user. Four
  replay clips. The 4 replication runs are at 39-42M of 120M (~15:50-16:10).
- 13:52–14:01 Hand-over to a new agent (user's request; it knows nothing about the project). `HANDOVER.md`
  rewritten, `OPERATIONS.md` new, README / EVAL / RECIPE updated, rules in Chinese in `../AGENTS.md`
  (outside the repo). The scorecard step, until now a session script, is `scripts/rolecarry/scorecard.sh`
  (checked: `S2GB_s60` rerun on ws7 is byte-identical to ws3; pull tested); its `auto` waiter runs for the
  four replication runs. Tests: 33 passed on ws9. The connection, status, scorecard,
  rule and replay commands were run from a clean shell; stop, pause and new-host sync were not re-tested.
- 14:02 Committed and pushed `uuuu9923/zsc-carry` (user's request): stage-2 code, documents, evaluation results
  and logs, the hand-over. Left out: raw scorecard episodes (`*.jsonl`), checkpoints, traces, videos.
- 14:08–15:31 New session hand-over completed and discussed D1-D7 with the user. User approved D5
  keyboard physics, D1/D3/D4 Scorecard v3 with full calibration and multi-switch rows (`F>L>F`,
  `L>F>L`), and authorized starting v3 calibration while the four replication runs finish.
- 15:31–16:09 Scorecard v3 pre-registered in `PLAN.md` and implemented in
  `results/rolecarry/diag/V3_scorecard/v3.py` (forbids key 0 / key 2; zero edits to `src/`).
  Calibration 1 on `ws9`/`ws10` (key 1, 23 references + closed arms, 19,872 episodes, zero
  candidates): V1-V5 pass (`A_v3(role_oracle)` 0.578 vs 0.042; `S2B` fake `TAKE` drops 0.31 -> 0.03),
  but V6 fails (1-3 s `resist_enroute` is dead in 3D stiff 22 N wrists: stubborn agents detach in
  < 1 s instead of resisting at 1-3 s) and V7 fails (`0.50 m/s^2` ramp is 2x `Driver.ACCEL`, raising
  collisions and drops even for compliant agents). Diagnostic `cal1_accel_check.py` confirmed
  `0.25 m/s^2` fixes this. Calibration 2 pre-registered in `PLAN.md` (`0.25 m/s^2`, bumpless
  `RoleOracle`, yield guardrails = `f2l_kept`, `f2l_auth`, `f2l_drop1s` + multi-switch `kept`) and
  run on `ws9`/`ws10` (19,872 episodes, zero candidates): **V1-V7' ALL PASS** (`SUMMARY.md` X).
- 15:50–16:22 All four 4-seed replication runs (`S2GB_s64/s65`, `S2IB_s66/s67`) finished and all
  scorecards pulled by 16:18. Section-7 read completed (`U_wave2/rule2.log`, `end5.log`,
  `head5.run.log`; `PLAN.md` 16:22, `SUMMARY.md` V6): under the registered v2 rule, `S2IB` (4 seeds,
  `A` 0.655, kept 0.91, resist 0.0298) and `S2GB` (4 seeds, `A` 0.650, kept 0.93, resist 0.0377)
  both beat their controls on `A` but fail the distorted v2 resistance guardrail; `S2G` remains
  registered best. Candidate v3 read on key 3 awaits user approval of the locked Calibration-2
  thresholds.
- 16:32–16:52 User approved Option A (`f2l_drop1s <= 0.12`), D5 continuous ramp `0.25 m/s^2`, and
  committing key checkpoints to `origin/uuuu9923/zsc-carry`. Locked rule written into `PLAN.md`
  (16:32). Single fresh key-3 Scorecard v3 read run on `ws9`/`ws10` (16,416 episodes, 5 references +
  controls + 4-seed `S2IB`/`S2GB`; `V3_scorecard/key3_rule3.log`, `SUMMARY.md` Y):
  **`S2IB` (`x4 W1-idle`, 4 seeds) wins** (`A_v3` 0.605, +0.346 > 0.050 vs `W1-idle`, ALL 6 locked
  guardrails pass: `kept_d` 0.940, `f2l_kept` 0.880, `f2l_auth` 0.702, `f2l_drp1s` 0.093, `FLF_kept`
  0.849, `LFL_kept` 0.932; `detour_weak` 0.729, `L>F>L` succ 0.591 / `drp2` 0.015). `S2GB` (4 seeds)
  reaches `A_v3` 0.654 (+0.048 vs `S2IB`, within margin 0.052) but fails `f2l_drp1s` (0.143 > 0.12).
  Six diagnostic MP4 replays recorded and rendered on `ws9` (`V3_scorecard/videos/`); trace readout
  confirms `S2GB_s61` holds push 2-3 steps longer on detour takeovers while `S2IB_s52` yields cleanly
  (peak 19.0 N) and completes both `F>L>F` and `L>F>L` multi-switch cycles. Staged 12 milestone
  checkpoints (`B640x4`, `S2G`, 4-seed `S2IB`, 4-seed `S2GB`, 32 MB) in
  `results/rolecarry/checkpoints/` for commit and push.
- 16:53 Committed `bc4db87` and pushed to `origin/uuuu9923/zsc-carry` (user approved): docs, 4-seed
  logs, Scorecard v3 scripts/logs, and 12 milestone checkpoints (32 MB).
- 17:10–17:20 Phase 2 (both tracks in parallel, user approved; pre-registered in `PLAN.md` 17:10):
  - Track A (`Z_demo_suite/suite.py`, key 1, 6,048 episodes on `ws9`/`ws10`, `SUMMARY.md` Z): `S2IB`
    (4 seeds) generalizes zero-shot to 8-key `v7_long_press` (`fol` 0.665 vs `comply` 0.67, `kept`
    0.935), `tap_fast` / `tap_slow` (`fol` 0.45 / 0.55, `succ` 0.505 / 0.56 vs `role_oracle` 0.24 /
    0.27), cuts `random_walk` collisions vs `comply` (0.335 vs 0.56), and holds `kept` 0.86 on
    `obstacle_seeker`. Two remaining gaps exposed (both linear >22 N detaches, 4 MP4 replays in
    `Z_demo_suite/videos/`): `post_reverse` first-second drops (`drp1` 0.42, `kept` 0.53; after 1 s
    it yields cleanly with `res16` 0.025, `auth16` 0.815) and `orienting_leader` detaches (`kept`
    0.768 vs `comply` 0.99; `S2GB` 0.625).
  - Track B (`src/who_leads/rolecarry/demo3d.py`, `scripts/rolecarry/demo3d_app.py`, ruff clean):
    built 3D interactive keyboard demo prototype with D5 physics (`c=0.90` released, `0.25 m/s^2`
    ramp pressed, Space brake, J/L turn, obstacle editor, 3D MuJoCo camera + 2D minimap, role-head
    gauge, wrist-force bar). Headless `--selftest` passed at 3.23 ms/step median (12x real time);
    `S2IB_s52` led, yielded to human push, and took back over to finish at 26.3 s (`d_end 0.09 m`).
- 17:28 Committed `c1e1391` (Phase-2 `demo3d.py`, `demo3d_app.py`, `Z_demo_suite/`, `PLAN.md`,
  `SUMMARY.md`, `PROGRESS.md`) and pushed `uuuu9923/zsc-carry` to origin (user's request).
- 17:31–17:37 Phase-3 Option A launched (user approved all 4 arms including `P3F`; PLAN 17:31):
  - Code: `RolePartner` gained `--p-orient` (open-space orienting leaders, gain `U(0.3, 0.7)`, 70%
    own-end-leads / 30% nearest-lengthwise), `--smooth-switch` (bumpless D5 `vinit + delayc`,
    lazy-passive `c = 0.90` when `self.silent` after drag, 10% realistic Space-bar brake on
    passive takeover), `--p-drag-takeover` (mid-episode non-leading -> leading continuous
    off-forward drag `|theta| in [45, 180]` deg, `4-12 s`, obstacle-scaled); `runner.py` scales
    the `d_goal < GOAL_SLOW` branch of `role_idle` by `cfg.role_idle_final` (0.0 and 1.0 unchanged).
  - Verification: `ruff check` clean on all rolecarry files; `test_phase3_partner_flags_and_final_scale`
    added; full `tests/test_rolecarry.py` suite **34 passed** on `ws3`; pre-launch `comply` sanity
    check verified no collision/detach blow-up on all new partner modes.
  - Code synced to all 8 hosts (`CODE_ONLY=1 ws_sync.sh`). Queued 8 x 120M runs (640 envs, ~4 h
    each, ETA ~21:40 CST) + 24 `evaluate.py` jobs:
    - `P3O_s70` (ws3), `P3O_s71` (ws9): `S2IB` + `--p-orient 0.5`
    - `P3S_s72` (ws7), `P3S_s73` (ws4): `S2IB` + `--smooth-switch`
    - `P3D_s74` (ws6), `P3D_s75` (ws10): `S2IB` + `--smooth-switch --p-drag-takeover 0.4`
    - `P3F_s76` (ws8), `P3F_s77` (ws2): `S2IB` + `--r-role-idle-final 0.35`
- 22:10–22:26 All 8 Phase-3 runs finished (640 envs, 120M each) and completed full key-1 screening
  (`P3_screen/`: Scorecard v3, Demo Suite, `endscan`, `headprobe`, `evaluate.py`, 24,384 episodes;
  `SUMMARY.md` section AA):
  - **`P3S` (`--smooth-switch`) is a major uniform win over `S2IB`**: `A_v3 0.661` (+0.063; both
    seeds `0.656 / 0.667` beat all 4 `S2IB` seeds), `LEAD 0.797` (+0.096), `FOLL 0.724`, all 6
    guardrails pass with lowest `f2l_drp1s = 0.073`, held-out `val` follower `0.771` (+0.112, col
    `0.052`), `T8` follower `0.46 -> 0.61`, within-1m timeout `0.140 -> 0.095` without reward
    changes, plus best `orienting followed` (`0.766`), `tap_fast` (`0.48/0.54`), `tap_slow`
    (`0.58/0.57`), `detour_weak` (`0.641`).
  - **`P3D` (`P3S` + `--p-drag-takeover 0.4`)** improved `post_reverse` (`kept 0.615`, `drp1 0.320`,
    `succ 0.380` vs `S2IB 0.529 / 0.418 / 0.276`) and kept best `FLF_kept` (`0.870`), but traded off
    `LEAD` vs `P3S` (`0.703` vs `0.797`) and stayed below the strict `+0.20 / -0.15` bar.
  - **`P3O`** raised `orienting parAhd` (`0.685 -> 0.793`) but `oriK` only `+0.013` (`0.781`) and
    failed `FLFk` (`0.792 < 0.80`). **`P3F` (`final=0.35`)** did not reduce `w1m` (`0.155`).
  - **Key mechanistic finding from step-by-step traces**: both `orienting_leader` detaches
    (co-pushing `|ws|=1.0` while turning leader slows to `0.65` under `to_action` lever scaling) and
    `post_reverse` 0.7 s detaches (cruising at `13 N` tension, reacting 0.08 s too late) share a
    common root cause: weak linear `strain_per_s = 0.05` leaves almost no wrist-force margin (plus a
    `vinit`-during-delay step drop in `suite.py`/`partners.py`). Next-step options prepared for user.
- 22:50 Committed `731de3d` (Phase-3 flags, screening logs, `P3S_s72/73` checkpoints added to
  `results/rolecarry/checkpoints/` and `demo3d.py` default menu) and pushed `uuuu9923/zsc-carry`
  to origin (user's request).
- 23:05–23:08 Phase-4 overnight run launched (user approved 4-arm plan + overnight automated
  evaluation & replay diagnosis; PLAN Dec 21 23:05):
  - Code: `RewardConfig.strain_margin_per_s` (default 0.0) and `strain_margin_start` (default 0.65
    = 14.3 N of 22 N 3D peak wrist force, quadratic excess penalty); `test_strain_margin_reward`
    added; `ruff` clean; full suite **35 passed** on `ws9`; code synced to all 8 hosts.
  - Queued 8 x 120M runs (640 envs, ~4 h each, ETA ~03:00 CST) + 24 `evaluate.py` jobs:
    - `P3S_s78` (ws9), `P3S_s79` (ws3): `--smooth-switch` (seeds 3-4 completing 4-seed `P3S`)
    - `P4M_s80` (ws2), `P4M_s81` (ws6): `P3S` + `--r-strain-margin-per-s 1.0`
    - `P4MD_s82` (ws4), `P4MD_s83` (ws7): `P4M` + `--p-drag-takeover 0.3`
    - `P4MG_s84` (ws10), `P4MG_s85` (ws1): `P4M` + `--r-role-idle-final 1.0` (upgraded `S2GB` line)
  - Automated post-run key-1 screening (`results/rolecarry/diag/P4_screen/auto_eval_p4.sh`:
    Scorecard v3, unchanged Demo Suite, zero-delay `nodelay_rev.py`, `endscan`, `headprobe`)
    armed to run automatically upon completion of all 8 runs.
- 04:30–04:53 (Dec 22) All 8 Phase-4 runs finished (640 envs, 120M) and completed full automated
  key-1 screening (Scorecard v3, unchanged Demo Suite, zero-delay `nodelay_rev.py`, `endscan`,
  `headprobe`, `evaluate.py`), frame-by-frame traces (`P4_screen/traces_p4.log`), and 6 paired
  MP4 replays (`P4_screen/videos/`; `SUMMARY.md` section AB):
  - **Major discovery**: zero-delay laptop-physics `post_reverse` cuts `drp1` from `0.36-0.42` down
    to `0.044` (`P3S` 4s), `0.023` (`P4M`), `0.017` (`P4MD`) — 85% of the apparent drops in
    `suite.py` came from the `vinit`-during-delay step artifact.
  - **`P3S` (4 full seeds)** reproduces as the best balanced policy (`A_v3 0.635`, all 6 guardrails
    pass on every seed with `f2l_drp1s = 0.070`, `val_fol 0.753` `+0.094 > 2 SE` vs `S2IB`, `val`
    col `0.047`, `spec` self-play `0.740`, `val_hesit 0.271`, `T8 fol 0.55`, zero-delay
    `post_reverse succ 0.477`).
  - **`P4M` / `P4MD`** (`strain_margin = 1.0 @ 0.65 = 14.3 N`) achieved best bar-keeping (`keptD
    0.964`, `f2lK 0.948`, `f2l_drp1s 0.045`, `ndK 0.906`, `ndD1 0.017`, `val` col `0.031`, `tap`
    `0.52/0.57`) but `14.3 N` clipped `14%` of normal cruising (vs `2%` above `16.5 N`), raising
    jitter (`0.128 -> 0.15`) and lowering `A_v3` (`0.57`), `val_hesit` (`0.08-0.14`), and recovery
    speed.
  - **`P4MG` (`S2GB` line upgraded)** fixed `f2l_drp1s` (`0.071`) but still doubled `val`
    collisions (`0.099`), degraded `FOLLOW_strong` (`0.651`), `spec` (`0.583`), and collapsed
    `post_reverse` recovery (`ndS 0.271`) — `role_idle_final = 1.0` line conclusively closed.
  - Waiting for user review before choosing between (a) one light-rail `P5M` (`start=0.75`,
    `per_s=0.4`) polish vs (b) moving `P3S (4s)` straight to fresh key-4 validation.
- 18:30 (Dec 22) Hand-over preparation & checkpoint backup (user's request, handing over to a fresh
  Claude session): rewrote `HANDOVER.md` (Dec 22, 18:30) and synced `README.md`, `RECIPE.md`, and
  `EVAL.md` with zero contradictions across Phases 1–4 and open decisions D1–D3; copied remaining
  `P3S_s78` / `P3S_s79` checkpoints into `results/rolecarry/checkpoints/` (all 4 seeds of `P3S`,
  `S2IB`, `S2GB`, plus `S2G` and `B640x4` now backed up in git); committing and pushing all Phase-4
  code, tests, screening logs, checkpoints, and updated docs to `origin/uuuu9923/zsc-carry`.
- 18:37–19:55 (Dec 22) New Claude session took over: verified repo, checkpoints and hosts; reviewed all
  metrics against the user's goal and ran exploratory probes on key 1 with existing checkpoints
  (`SUMMARY.md` AC, `results/rolecarry/diag/AC_explore/`). No training, no code change, no sealed or reserved key.
  Wrote `EVAL_V4_DRAFT.md` at the user's request: **not registered**, waits for the user.
- Dec 22, evening: at the user's request added the one-key player to `EVAL_V4_DRAFT.md` (B6, two tests) after an
  exploratory probe (`AC_explore/hold.py`, key 1, 180 episodes). The draft is still **not registered**.
- 20:03–20:23 (Dec 22) Registered evaluation v4 (user approved), wrote `V4_eval/` (`v4.py`, `score4.py`, `sense.py`), calibrated twice on
  references and closed arms, then read `P3S` and `S2IB` on key 1 (14,464 episodes on ws9 / ws10) and ran the sensing test (2,112).
  Verdict tie; `SUMMARY.md` AD. Added the blind pilot: `src/who_leads/rolecarry/blind.py`, `demo3d_app.py --blind N`,
  `tests/test_rolecarry_blind.py`; 37 tests pass on ws10; window played through under Xvfb, not yet on a laptop.
  No training, key 4 untouched, nothing committed.
- 20:30–20:30 (Dec 22) Committed and pushed `15988a1` (user approved): v4, blind pilot, 10 more checkpoints. Diagnosed the opening conflict
  (`SUMMARY.md` AE) and wrote the training proposal `P5F` in `PLAN.md`: **not registered, no code changed, nothing started**.
- 20:37–20:42 (Dec 22) `P5F` registered and started (user approved): `--r-drag-pay` (default 0: rewards and observations identical to
  `15988a1` on 4,313 decisions), `test_drag_pay_reward`, 38 tests pass on ws9. Runs `P5F_s90` (ws9), `s91` (ws8), `s92` (ws10), `s93` (ws5);
  their configs differ from `P3S_s72` only in seed, name and `r_drag_pay` (plus two strain-margin defaults that did not exist then).
  Verdict coded before any result (`score4.py p5f`); `V4_eval/p5f_read.sh` waits on meow2 and runs the v4 episodes once.
- 00:33–03:38 (Dec 23) The four `P5F` runs finished (00:33 s92, 01:14 s90, 01:36 s91, 03:26 s93); v4 episodes ran once (7,232); registered read: **target
  missed**, `LEAD_side` keep missed too, `P3S` stays. Diagnosis `SUMMARY.md` AF, proposal `P5G` in `PLAN.md` (**not registered**). Nothing else
  trained, key 4 untouched, nothing committed.
- 10:58–11:05 (Dec 23) At the user's request drafted the full `P5G` rule in `PLAN.md` (**not registered**). Groundwork with existing checkpoints only: stop-rule
  comparison and a 48-scene opening baseline (`SUMMARY.md` AG), which also corrects the reading of `P5F`. No change in `src/`, nothing trained, key 4 untouched.
- 12:16–12:28 (Dec 23) `P5G` registered and started (user approved): partner option `--drag-stop 0.30`. Checks: option off = committed code on 11,633 decisions
  (935 in a drag; observations, critic inputs, rewards by hash); option on = the prototype on 1,344 of 1,344 episodes; 39 tests pass on ws10; verdict coded and
  dry-run (`score4.py p5g dry`: `P5F` as stand-in gives "trade-off"), hash in `locked.sha256`. Runs `P5G_s94` (ws9), `s95` (ws8), `s96` (ws10), `s97` (ws1).
  `V4_eval/p5g_read.sh` waits on meow2 and runs the registered episodes once. Nothing committed.
- 17:40 (Dec 23) At the user's request committed and pushed the `P5F` / `P5G` code, tests, scripts, logs and docs, before any `P5G` result was read. Not included: raw episodes and
  the `P5F` / `P5G` checkpoints. State: `s95`, `s96`, `s97` finished, `s94` at iteration 463 of 489.
- 17:57-18:05 (Dec 23) `P5G` finished (4 seeds, 120M steps) and was read once: **target missed by a small margin** (opening drops -0.072, limit -0.08), all keeps met, `P3S` stays.
  Diagnosis `SUMMARY.md` AH. Raw episodes packed (`V4_eval/episodes_p5.tar.gz`, `AE_opening/raw.tar.gz`), `P5F` / `P5G` checkpoints copied to `results/rolecarry/checkpoints/`,
  committed and pushed at the user's request. Key 4 untouched, nothing else trained.
- 21:49-22:00 (Dec 23) At the user's request diagnosed `F>L>F` with existing checkpoints (`SUMMARY.md` AI): all timeouts come after the last hand-over; the policy takes over at once but crawls
  in the last metre and arrives late after the partner's detour. A better ending is worth about +0.08 within 45 s; with 90 s (the demo's limit) success is 0.586. `S2GB` / `P4MG` stay closed.
  Nothing trained, key 4 untouched, not committed.
- 22:14-22:33 (Dec 23) At the user's request drafted the ending rule `P5H` in `PLAN.md` (**not registered**). Groundwork with existing checkpoints (`SUMMARY.md` AJ): a cured last metre is worth
  +0.093 over three rows; the reward already prefers finishing. No change in `src/`, nothing trained, key 4 untouched, not committed.
- 23:18-23:27 (Dec 23) `P5H` registered and started (user approved): reward option `--r-final-pay 1.0`, paired fine-tunes from `P3S`. Checks: term off = committed code on 13,900 decisions
  (2,889 inside the last metre without a leading partner; observations, critic inputs, rewards by hash); new test `test_final_pay_reward`; 40 tests pass on ws10; actor and critic after `--init`
  equal to the parent for all four seeds (learning rate 0, one iteration); each `P5H` / `P5C` pair differs only in name and this term. Runs: `P5H` s72 ws9, s73 ws10, s78 ws3, s79 ws2;
  `P5C` s72 ws8, s73 ws1, s78 ws6, s79 ws7; 163 iterations, about 1.7 h on the slowest host. `AJ_ending/p5h_read.sh` waits on meow2 and runs the registered episodes once. Not committed.
- 23:40 (Dec 23) Verdict code `AJ_ending/score_p5h.py` dry-run with `S2GB` / `S2IB` as stand-ins: "trade-off, not promoted" (target met; collisions and opening drops fail), as known. One bug fixed in
  a report-only line (scenes without a last metre); the registered part gives the same output. Hash locked again before any run ended.
- 01:12-01:40 (Dec 24) All eight `P5H` / `P5C` runs finished; registered episodes ran once, read once at 01:26: **target missed** (+0.032 [-0.019, +0.083] against the control, needed 0.04 and
  above 0), all eight keeps met, `P3S` stays. Diagnosis `SUMMARY.md` AK: the policy finishes when the goal lies behind it but hardly acts when the rest of the way is sideways.
  Nothing else trained, key 4 untouched, not committed.
- 03:43 (Dec 25) The user decided on no further training for now, so the idea of giving the actor the vector from the bar to the goal stays an unregistered idea. At the user's request committed and
  pushed the `P5H` work: code, test, docs, scripts, `AI_flf` / `AJ_ending` raw data, episodes, `P5H` / `P5C` checkpoints. Left out: `AJ_ending/stuck_*.npz` (60 MB, `stuck_trace.py` makes them again).
- 04:12-04:55 (Dec 25) At the user's request the single final read on **key 4** (`P3S`, `S2IB`, `P5H`, held-out styles H1-H3): rule registered at 04:14 in `PLAN.md`, dry run on key 1 (identical to earlier reads
  except the unseeded "pushed" scenes), hashes locked, episodes once on six hosts, one read at 04:46. Result: `P3S` four of five claims stand (clean drops 0.037 > 0.03 fails), `P3S` ties with `S2IB`,
  **`P5H` replaces `P3S` as the final policy** (+0.066 [+0.027, +0.101], all keeps met). **Key 4 is spent.** Diagnosis `SUMMARY.md` AL. Nothing trained; demo app and blind test still use `P3S_s72`; not committed.
- 14:17-14:19 (Dec 25) User chose `P5H_s79` for the demo app (new default, first in the list) and the blind test. 40 tests pass, demo selftest passes, one whole blind run with the real policies works. Scripted
  try-out on the nine preset maps (both seats, 90 s, no keys / lead 4 s then let go): `P5H_s79` 29 of 36, `P3S_s72` 23 of 36; its failures are all on T4 1002, T8 1002 and T8 1003. Both blind-test maps
  (T4 1001, T4 1003) succeed in all eight. Not committed.
- 14:20 (Dec 25) At the user's request committed and pushed the key-4 read (`AL_key4/`, raw episodes in `raw.tar.gz`) and the switch of the demo and blind test to `P5H_s79`.
- 16:32-16:41 (Dec 26) Demo app **v2** in new files (user approved; v1 `demo3d_app.py`, `demo3d.py`, `blind.py` unchanged, equal to `8b72cda`): TidyBots with Gen3 arms by IK in the 3D view (spec v3
  section 8), drawing only. The arm stands 0.20 m behind the base centre and grips a drawn handle from above, because the physics has the grasp point above the base centre (arm at the centre: it cuts
  into the bar by 7 cm; level gripper: no mount position tried was free of overlap). Same trajectory with and without drawing. In v1 the game ran slower than the wall clock (0.41-0.71x on meow2) and a
  held key repeated (1.5 s of `4` in the blind pilot = 22 answers); v2 runs at 0.99-1.00x and counts one press; keys are released when the window loses the focus. On-screen "AI" is now "policy".
  15 tests of v2 / blind and 38 of `test_rolecarry.py` pass, both selftests pass, windows played under Xvfb (software OpenGL). **Not yet tried on the laptop.** The blind pilot's choice of app is open
  and needs an addendum in `EVAL_V4.md` before the first player. Committed and pushed at the user's request.
- 21:11 (Dec 26) At the user's request wrote the poster and demo context, `docs/poster_context/` (shared README with the team's convention, `rolecarry/CONTEXT.md`, `numbers.json`, figures, five replays). Numbers
  checked against the key-4 episodes and the calibration log; the demo script was run headless on T4 1001. Nothing trained, no new evaluation read. Committed and pushed at the user's request.
- 23:37 (Dec 26) At the user's request completed `docs/poster_context/rolecarry/` from a teammate's list for the final poster and the cross-play arena: `CONTEXT.md` rewritten in the list's order, new `ARENA.md`,
  `models/` (actor-only copies of `P5H` and `B640x4`, same actions as the checkpoints), `smoke_test.py`, `exam.py` (48 of 48 carries equal to our record), `assets/final_by_seed.csv`. Measured the final policy on key 1
  under `origin/main`'s newer contact rule (2,304 carries): leads and follows unchanged, collisions 16 -> 22%, leader changes twice 42 -> 38% (`assets/main_env_check.csv`). Nothing trained, `src/` unchanged,
  no sealed or spent key run. Committed and pushed at the user's request.
