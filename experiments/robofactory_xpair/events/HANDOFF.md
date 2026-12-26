# Event adapter retrain

[Final closed-loop scores](CLOSED_LOOP.md) supersede the preliminary results below.

Branch `claude/event-adapter-retrain`, based on `codex/fix-event-predictor` (ad94f0d). The original job list below is historical. See the Dec 19 update for current progress.

## What was done

1. **Adapter-only retraining** (`retrain_adapter.py`, launcher `train_retrain.sh`). Loads `~/rf_logs/event-predictor-fix-01/best.pt`, freezes the predictor and the base DP (epoch-150 lockstep LiftBarrier seed100), zeroes the adapter and retrains only it with `train.fit_adapter`. Training uses the refit's 120 fit episodes, checkpoint selection its 15 tuning episodes (soft denoising loss), and the original 15 validation episodes stay unseen. Runs 20 epochs, lr 1e-4, batch 64. SHA-256 checks confirm that the predictor (file and live) and the base DP are unchanged (`checks.json` in each run folder).
2. **Teacher ratios** 0, 0.5 and 1.0 (`--teacher`, same definition as train.py: probability of using the recorded event). Each comes in two variants:
   - `plain_t*` uses the original adapter, `context + W p`.
   - `center_t*` (new `--center` flag, stored in the checkpoint) uses `context + W (p - prior)`. It cannot learn a constant shift, so prior mode equals the base DP exactly.
   Outputs are in `~/rf_logs/event-adapter-retrain/{plain,center}_t{0,0.5,1}/` (best.pt, run.json, checks.json, plus training curves in the matching `.jsonl` file).
3. **Offline diagnostics** (`offline_retrain.sh` and `offline_table.py`) run paired wait/close and forced events on 5 validation pairs × 5 diffusion seeds. CSVs are in `~/rf_logs/event-adapter-retrain/offline/`.
4. **Closed loop** (`closed_retrain.sh`) uses scenes 1000–1009, NPAR 4 and the same evaluator as before. **Cap 40 decisions** for every condition. Reason: across all earlier cap-100 runs, every success finished within 12–16 decisions, and every failure stayed stuck until decision 100. The cap therefore changes no outcome and saves about 2.5× the time. Determinism check: base normal at cap 40 reproduced the old cap-100 run exactly (137 actions in total, 10/10).
5. `evaluate.py` now also logs each decision's 6 gripper commands (`grip`) and arm 0's current gripper (`pos_grip`) in the EVENT trace.

## Results so far

Training (tuning split denoising MSE, epoch 20): base 0.0327. Plain adapters: prior 0.0187, soft 0.0152–0.0153, oracle 0.0148–0.0150, nearly the same at every teacher ratio. Centered adapters: soft about 0.0296 at t0. **About 80% of the plain adapter's gain comes from a constant shift (the prior row), not from the event.** It mostly adapts the lockstep DP to the jittered demos, and this is the likely cause of the hesitation on normal partners.

Offline (both = held at the early window and closed at the ready window; total 25):

| adapter | base | prior | soft | map | multi | oracle | force_none | force_close | forced close−none drop (median) | soft MSE | oracle MSE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| center_t0 | 23/25 | 23/25 | 22/25 | 19/25 | 23/25 | 25/25 | 23/25 | 0/25 | 0.342 | 0.0037 | 0.0024 |
| center_t0.5 | 23/25 | 23/25 | 22/25 | 19/25 | 23/25 | 25/25 | 23/25 | 0/25 | 0.318 | 0.0034 | 0.0024 |
| center_t1 | 23/25 | 23/25 | 25/25 | 20/25 | 23/25 | 25/25 | 23/25 | 0/25 | 0.314 | 0.0030 | 0.0022 |
| fix01 | 23/25 | 14/25 | 25/25 | 22/25 | 22/25 | 25/25 | 13/25 | 0/25 | 0.430 | 0.0021 | 0.0015 |
| old | 23/25 | 14/25 | 22/25 | 19/25 | 22/25 | 25/25 | 13/25 | 0/25 | 0.430 | 0.0034 | 0.0015 |
| plain_t0 | 23/25 | 11/25 | 22/25 | 20/25 | 19/25 | 25/25 | 11/25 | 0/25 | 0.454 | 0.0034 | 0.0019 |
| plain_t0.5 | 23/25 | 11/25 | 22/25 | 20/25 | 20/25 | 25/25 | 11/25 | 0/25 | 0.440 | 0.0032 | 0.0019 |
| plain_t1 | 23/25 | 11/25 | 22/25 | 20/25 | 20/25 | 25/25 | 11/25 | 0/25 | 0.431 | 0.0031 | 0.0018 |

Retraining did not beat the predictor-only swap (`fix01`, 25/25 soft). Plain retrained adapters hold more under prior/none (11/25), which is more hesitation. center_t1 soft reaches 25/25 with prior identical to base. The pair test is weak, because base already scores 23/25.

Closed loop, cap 40, scenes 1000–1009 (PC, `~/rf_logs/event-adapter-retrain/closed/fix01/`):

| condition | vanilla DP | predictor-only swap (old adapter + fixed predictor), soft |
|---|---:|---:|
| normal | 10/10 | 6/10 (0 wins, 4 losses) |
| short delay, 3 sub-actions | **1/10** | 1/10 |
| late, 6 sub-actions | 1/10 | 1/10 |
| slow, half speed | 0/10 | 1/10 (1 win, 0 losses) |

The old adapter's soft results at cap 100 were normal 7–8/10, late 0/10 and slow 0/10 (`~/rf_logs/event-command-01/`). meow2 arrival adapter at cap 100: late base 1, soft 3, map 4, multi 4 of 10; slow 0/0/1/0/1. That is still the only condition where an event method beat vanilla.

## Failure analysis

- **A 3-sub-action delay already breaks vanilla DP (1/10).** The lockstep-trained policies have almost no timing tolerance. That is the real problem to solve.
- In late rollouts arm 0 starts closing at decision 5–7 even though the forecast puts p(close) at about 0. It reaches −1 by decision 10 and stays closed until the cap, and nothing gets lifted. The frozen DP's own visual and pose habit overrides the 5-d event bias. A linear shift of the global condition cannot make a lockstep DP wait in states it never saw.
- In normal soft failures the forecaster fires once around decision 4 and then predicts "none" forever. "none" mixes up "partner not ready yet" with "partner already closed", so after a missed close the condition keeps pushing toward holding (deadlock).
