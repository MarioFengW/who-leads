# Reactive partner demos on RoboFactory (Vast.ai RTX 4090)

Question: per-arm Diffusion Policies trained on RoboFactory's lockstep demos run on the demo script's clock
(Lift Barrier: a partner 1.2 s late drops success 76% -> 16%, see CROSS_PAIRING.md). Do demos where one arm is
randomly off script and the other arm reacts correctly fix this, across the two-arm tasks?

## Setup (same for every row unless noted)

- Code: branch `claude/reactive-partner-demos`, `robofactory_xpair/` (`robofactory.patch` + `robofactory_rx.patch`
  on RoboFactory 218216f). Box scripts in `vast/`.
- Demos: 150 successful episodes per set, generated on the box with RoboFactory's own motion planner
  (`gen_all.sh`). Lockstep = original script. Reactive (`RF_REACTIVE=1`, `planner/reactive.py`): each episode one
  random arm is the off-script partner: late start 0.5-2.5 s (30%), all motions at 0.5-0.8x speed (30%), 0.5-2 s
  pauses (30%), or on script (10%). The other arm runs its own path, then holds at the end of each segment until
  the partner arrives, so it waits at pre-grasp/grasp and both grippers close together; in shared-object
  segments (Lift Barrier lift) both arms slow/pause together.
- Policy: RoboFactory DP (`robot_dp.yaml`), one per arm, own head camera. Training seed 100.
  **Fixed 35k gradient steps per policy** (batch 64), epochs computed from data size, because Pass Shoe /
  Place Food / Stack Cube demos are ~3-4x longer than Lift Barrier (35k steps = Lift Barrier at 150 epochs,
  83% matched-pair success in CROSS_PAIRING.md). Two trainings at once on one 4090 (~2.6-3.0 it/s each).
- Partner-prediction head (version 3): extra MLP on the observation features predicting the partner's joint
  target 10 control steps (~0.5 s) ahead, loss weight 0.5, training only.
- Eval: `eval_jobs.sh`, scene seeds 1000-1049 (stage 1) and the same seeds for every compared row,
  `--fast`, episode cap scaled with demo length (Lift Barrier 100, Pass Shoe 198, Place Food 145,
  Stack Cube 142 policy steps). Partner perturbations at test time: `--late-agent/--late-sub` (hold for N
  sub-actions; 6 sub-actions = 1 policy step, ~1.2 s), `--slow-agent/--slow-factor` (partner covers only that
  fraction of its predicted chunk per policy step).

## Stage 1: lockstep baselines (gate: drop a task under ~30% normal success)

| Task | Demos | Epochs (35k steps) | Normal success (both arms trained together) |
|---|---|---|---|
| Lift Barrier | official 150 (PC run) | 150 | 75/100 and 91/100 (two seeds, CROSS_PAIRING.md) |
| Pass Shoe | generated 150 | 39 | 0/49 (fails gate) |
| Place Food | generated 150 | 58 | 17/50 = 34% (passes, barely) |
| Two-Robot Stack Cube | generated 150 | 60 | 7/46 = 15% (fails gate; 4 episodes lost to GPU out-of-memory) |

## Stage 2: Lift Barrier, lockstep vs reactive demos (same eval code and scenes)

LS = lockstep policies (official 150 demos, 150 epochs, PC-trained seed 100, weights copied to the box).
RX = reactive-demo policies (150 generated reactive demos, 121 epochs = 35k steps, seed 100).
Normal on scenes 1000-1049, perturbations on 1000-1029. Late/slow apply to the named arm only.
Late is measured in sub-actions (6 = one policy step, ~1.2 s).

| Condition | LS (lockstep) | RX (reactive) |
|---|---|---|
| Normal partner | 40/50 (80%) | 32/50 (64%) |
| Arm 1 late ~0.5 s (3 sub-actions) | 7/30 | 16/30 |
| Arm 1 late ~1.2 s (6) | 2/30 (7%) | **23/30 (77%)** |
| Arm 1 late ~2 s (10) | 0/30 | 23/30 |
| Arm 0 late ~1.2 s (6) | 23/30 | 20/30 |
| Arm 1 at half speed | 0/30 | 6/30 (20%) |
| Stranger: LS arm 0 + RX arm 1 | 22/30 | |
| Stranger: RX arm 0 + LS arm 1 | 23/30 | |

The gain depends on which arm starts late. With arm 1 delayed by 6 sub-actions, reactive training gained
21 successes in 30 scenes. With arm 0 delayed by the same amount, lockstep already succeeded in 23/30
and reactive scored 20/30. Mixed pairs succeeded under normal timing. Their delayed performance is untested.
Normal success fell by 8/50 on this seed. Training duration and demo source also differ between methods.

## Compatibility-guided DP (Codex proposal, branch codex/compatibility-dp)

Frozen reactive Lift Barrier policies (RX above); a small guide for arm 0 (fit 30 epochs on the 150 reactive
demos, ~2 min) ranks K=4 diffusion samples each decision. Scenes 1000-1009, episode cap 100. Partner = RX arm 1.

| Condition | First sample | Rank vs mean partner | Rank vs forecast partner |
|---|---|---|---|
| Normal | 10/10 | 9/10 | 10/10 |
| Arm 1 late (6 sub-actions) | 7/10 | 7/10 | 7/10 |
| Arm 1 half speed | 2/10 | 1/10 | 3/10 |

Guide validation (held-out demo episodes, batch 128): partner chunk retrieves its true ego chunk 62% (true
partner), 55% (forecast partner), 0.3% (shuffled), so the score is learned. But the K=4 samples are nearly
identical (mean standardized spread ~0.005), so re-ranking changes the pick 73% of the time while barely changing
the action: guided vs first differs in 1-2 of 10 scenes per condition, which is noise. Not worth scaling as is;
it would need more diverse candidates (larger K, higher sampling noise) before ranking can matter.

## Run log

- Dec 17: Japan box dropped (~1 MB/s downloads). US box set up; smoke test passed.
- Dec 17 18:48 UTC: disk (80 GB) filled, Pass Shoe baseline lost at checkpoint save, box idle ~9 h. Fixed
  (no duplicate 75-demo data, optimizer stripped from checkpoints, lockstep training data deleted after
  training). Restarted Dec 18 04:05 UTC.
- Dec 18 16:00-18:10 UTC: stage-1 evals, 3 tasks x 6 parallel episodes; some ran out of GPU memory alongside
  demo generation (results missing, not counted as failures). Reactive Place Food demos generated; Stack Cube
  reactive generation stopped (task fails the gate). 18:13 UTC: Lift Barrier reactive training (121 epochs = 35k steps).
- Dec 18 22:06 UTC: LB reactive trained; PC lockstep LB weights uploaded; lb_compare.sh + compatibility test.
- Dec 19 02:34 UTC, Vast instance 66449528 completed all 14 comparisons at a cap of 100 decisions.

## Seed 200 replication protocol

Launched on the PC on Dec 19 at 10:37 Taipei with `bash seed200.sh 611574`. The argument was the
PID of the active PC adapter queue. Omit it on an idle machine. Progress goes to
`~/rf_logs/rx/seed200.log` and per-stage logs to `~/rf_logs/rx/seed200/`.

The run reuses both existing seed-200 official lockstep checkpoints and regenerates 150 successful
reactive demos using two CPU rendering processes. The planner assigns seeds by worker, so the demo
set can differ from Vast's. Treat this as a replication of the training procedure. Exact training
data identity across runs is unverified. Both reactive arms train sequentially for about 35k updates each.

| Condition | Scenes | Decision cap |
|---|---|---|
| Normal | 1000–1049 | 100 |
| Arm 1 late by 6 sub-actions | 1000–1029 | 100 |
| Arm 1 at half speed | 1000–1029 | 200 |

For the slow condition, count successes by decision 100 and by decision 200 from the same traces.
Use the former for comparisons with seed 100. Report any recoveries after 100 separately.
Run `python3 seed200_report.py` to check matched completion and calculate both counts.

## Place Food paired experiment protocol

Started Dec 19 at 02:49 UTC on Vast 66717002 with `bash vast/place_food.sh` after setup.
The previous 17/50 baseline was a screening result. This experiment regenerates 150 successful
demos for each method and trains two policies per method with training seed 100 and about
35k updates per policy. The queue runs reactive first, then lockstep, then evaluates both.
It uses the same cap of 200 decisions for both methods on every condition.

| Condition | Scenes | Changed arm |
|---|---|---|
| Normal | 1000–1049 | Neither |
| Six sub-actions late | 1000–1029 | Arm 1, pot |
| Six sub-actions late | 1000–1029 | Arm 0, food |

Keep the two delay directions separate. The main queue writes to `~/place_food.log`.
Training and per-scene results are under `~/rf_logs/place_food/`.
The four checkpoint files are under `~/RoboFactory/robofactory/checkpoints/PlaceFood*_seed100_ep*/*.ckpt`.
The queue ends after evaluation and leaves the instance running.
