# Compatibility-guided DP: Lift Barrier pilot on the PC (Dec 18, 2026)

## Setup

| item | value |
|---|---|
| code | branch `codex/compatibility-dp` @ 2df71d4, plus `diag.py` and `pilot_pc.sh` (this branch) |
| guide training data | original synchronized LiftBarrier-rf demos, 150 episodes, 15,077 frames (the reactive LiftBarrierRx stores exist only on the Vast box; that run is queued there) |
| guide | arm 0 (`--ego 0`), 30 epochs, batch 128, seed 100, 1.5 min on the 4070 Ti. Best validation epoch kept. 15 validation episodes |
| frozen policies | `LiftBarrier-rf_Agent{0,1}_150_seed100_ep150` (the "A" pair, 75/100 on scenes 1000-1099 in the cross-pairing test) |
| evaluator | `~/RoboFactory_rx` (reactive patch, has `--late-*` and `--slow-*`), checkpoints symlinked from `~/RoboFactory` |
| test | K=4, guide on arm 0 only, perturbation on arm 1 only, matched scenes 1000-1009 |
| conditions | normal; late = arm 1 holds its first 6 sub-actions (one policy step, ~1.2 s nominal); slow = arm 1 at 0.5x speed |
| episode cap | 250 policy steps for normal, 100 for late and slow (normal successes all finished in 13-14 steps) |
| logs | `~/rf_logs/compat-lift-orig-01/` |

Modes: **first** takes candidate 0 (same sampling cost, no ranking), **mean** ranks against the constant
training-mean partner chunk, **guided** ranks against the learned partner forecast.

## Offline checks (before any rollout)

Guide training log, validation split, batch 128 (chance retrieval 0.8%):

| metric | best epoch (29) |
|---|---|
| true-partner retrieval | 0.82 |
| predicted-partner retrieval | 0.72 |
| shuffled-forecast retrieval | 0.002 |
| partner forecast MSE (standardized) | 0.008 |

`diag.py`, 200 random windows from the 15 validation episodes, K=4 samples from the frozen arm-0 DP on
the recorded observations:

| check | result |
|---|---|
| partner forecast R² vs constant mean | 0.991 (MSE 0.0083 vs 0.93) |
| local hard negatives: true partner prefers the true ego chunk over the same chunk shifted ±1-3 steps | 39.5% (chance 14.3%) |
| candidate spread (mean per-coordinate std across the K samples, standardized) | 0.0037 |
| chosen sample's distance to the demonstrated ego chunk, first / mean / guided / oracle | 0.0002 / 0.0002 / 0.0002 / 0.0001 |
| guided picks the demo-closest sample | 20.5% (chance 25%) |

## Closed-loop results (scenes 1000-1009)

Success out of 10 matched scenes. "Changed" = share of arm-0 decisions where the ranker did not take
sample 0. "Spread" = mean per-coordinate std of the 4 standardized samples. Summaries: `pilot_pc_logs/`.

| condition | first | mean | guided | guided vs mean (win/loss/tie) | guided vs first | changed (mean / guided) | spread |
|---|---|---|---|---|---|---|---|
| normal | 9/10 | 10/10 | 10/10 | 0/0/10 | 1/0/9 | 79% / 73% | 0.005 |
| late (arm 1 holds 6 sub-actions) | 1/10 | 0/10 | 0/10 | 0/0/10 | 0/1/9 | 79% / 74% | 0.005 |
| slow (arm 1 at 0.5x) | 0/10 | 0/10 | 0/10 | 0/0/10 | 0/0/10 | 78% / 74% | 0.005 |

At the first decision of each episode (identical history in all modes) guided and mean picked the same
sample in 8 of 10 scenes in every condition. All successes finished in 13-14 policy steps.

## Reading

1. **The guide learns something, but it is mostly phase matching.** Batch retrieval is high (0.82 true,
   0.72 predicted, 0.002 shuffled), but within one episode the true partner only picks the right ego
   chunk over ±1-3-step shifts 40% of the time. Most of the retrieval signal is "which moment of the
   task is this", which every candidate from the same state already shares.
2. **Partner prediction is near perfect, and that is a warning, not a win.** R² 0.99 on synchronized
   demos means arm 1's next chunk is almost a function of arm 0's own view and history. The forecast
   describes the demonstrated partner, not the perturbed one, so under late/slow it predicts a partner
   that isn't there.
3. **The real blocker is candidate diversity.** The frozen DP's 4 samples differ by ~0.005 standardized
   units (0.5% of one demo standard deviation per coordinate), both offline and in closed loop, and the late/slow partner
   does not widen them. Ranking changes the chosen index ~75% of the time but the chunks are effectively
   the same action, so every mode behaves identically. guided vs mean: 0 wins, 0 losses, 30 ties.
4. **Late and slow break this pair completely** (1/30 across all modes vs 29/30 normal). No sample from
   this DP contains "wait for the partner", so no ranking over K=4 samples can recover it.

Verdict for this pilot: no success improvement, and the experiment cannot show one until the candidate
set is diverse. Do not scale to more tasks or K on this design yet. Cheaper next steps, in order:
(a) the same test on the reactive-trained Lift Barrier policies (queued on the Vast box), whose samples
may include waiting; (b) diverse candidates at no training cost, e.g. pool samples from the seed-100 and
seed-200 policies or the epoch-50 and epoch-150 checkpoints, then re-run `diag.py` spread before any
rollout; (c) a hard test that holds the scene fixed and varies only partner timing, to check whether the
score responds to timing at all.

Caveats: 10 scenes per cell, one guide seed, one policy seed; normal used a 250-step cap and late/slow
100 (no success needed more than 14 steps). A first late/slow attempt with 3 parallel episodes plus
`diag.py` overfilled the 12 GB GPU next to Part 3's evals and stalled; it was discarded and re-run from
scratch with 2 parallel, then 6 after Part 3 finished.
