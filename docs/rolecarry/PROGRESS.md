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
