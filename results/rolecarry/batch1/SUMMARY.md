# Batch 1 summary (2026-12-19)

Runs: `B1_{axis,binary}_s{1,2}`, own PPO, `--p-dead-end 0.15`, 15.6–17.0M decisions each
(01:55–07:00, GPU 2 shared). Evaluation: validation scenes (key 1), val tier, T1/T4/T8 × 32 scenes,
both seats, variants base / weak / tap_slow (n = 192 per cell).

## Success rate

| subject | spec self-play | leader_strong | leader_weak | leader_tap | follower | hesit | leader>follower | follower>leader | leader>mind |
|---|---|---|---|---|---|---|---|---|---|
| B1_axis_s1 | 0.00 | 0.09 | 0.00 | 0.03 | 0.00 | 0.00 | 0.08 | 0.00 | 0.10 |
| B1_axis_s2 | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.05 |
| B1_binary_s1 | 0.00 | 0.04 | 0.00 | 0.01 | 0.00 | 0.00 | 0.02 | 0.01 | 0.02 |
| B1_binary_s2 | 0.00 | 0.07 | 0.00 | 0.00 | 0.00 | 0.00 | 0.04 | 0.00 | 0.07 |
| comply (scripted) | 0.00 | 0.14 | 0.00 | 0.00 | 0.00 | 0.00 | 0.06 | 0.00 | 0.08 |
| geo (scripted) | 0.93 | 0.00 | 0.05 | 0.09 | 0.75 | 0.07 | 0.00 | 0.32 | 0.00 |

Failure modes of the learned policies: collision 0.34–0.72 in every partner cell; with a passive
follower, timeout 0.47–0.60 and collision 0.34–0.47; in self-play, detach 0.52–0.85.

Paired follow test (follow rate base / weak / tap_slow): axis 0.16 / 0.13–0.23 / 0.11, binary
0.07–0.26 / 0.08–0.15 / 0.08; comply 0.41 / 0.36 / 0.28; geo 0.

## Training curves

Training success rises to 0.03–0.08 by about 6M decisions and stays flat to the end. Policy std falls
from 0.61 to 0.15–0.17 (entropy coefficient 0), so exploration has largely stopped. Binary is a little
higher in training (0.05–0.08 vs 0.03–0.04), not in evaluation.

## Decision rules (PLAN.md)

- Rule 3 applies: spec self-play success on T1 is 0, far below 0.3. **Neither arm learns the task**,
  so the axis-vs-binary question cannot be answered from this batch.
- Rule 4 applies too: leading a passive partner gives 0 success (threshold 0.8; geo gets 0.75).
- Next: fix learning before any role question.

## Notes for the fix

- Even the scripted comply agent with a strong leader succeeds only 0.14 (collision 0.65, path ratio
  1.40): the eval leaders' routes plus a purely compliant trailing end hit obstacles. A follower has
  to steer its own end clear, not only yield.
- Candidate fixes (not yet tried): entropy bonus / std floor; curriculum (passive partner and open
  scenes first, or warm start from geo); reward scale for collision vs progress; `--soft-contacts` in
  training; more decisions per run.
