# Batch 1 findings (Dec 18, 04:55): fixes on, 12 runs

12 runs, 10M robot steps each, rev `ea80390`. Base recipe: T1 70% + short empty trips 30%, swivel
wrist, bump cost 0.2, goal bonus only when stopped. Every checkpoint (1M..10M) scored on 32 held-out
trips per trip type; the best one replayed on 64 trips per type and every trip classified
(`scripts/tidycarry/sweep_checkpoints.sh`, `summarize_batch.py`). Runs other than the baseline have
one seed: early signals, not proof.

## One line

**Without the post the robots carry well (long 55/64, short 62/64). With the post nobody learns:
T1 is 1/768 across all runs, and the post drags short trips down too.**

![test success per checkpoint](curves.png)

## Results (best checkpoint, 64 test trips per trip type)

| Run | Change | Best at | T1 | Short trips | Long trips |
|---|---|---|---|---|---|
| `TC_self_s1..s6` | baseline, 6 seeds | 7-10M | 0-1/64 | 0-25/64 | – |
| `TC_nopost_s1` | long empty trips instead of T1 | 10M (still rising) | – | **62/64** | **55/64** |
| `TC_slowwrist_s1` | slow-turn wrist | 8M | 0/64 | **44/64** | – |
| `TC_ramp_s1` | short trips first, T1 ramped in over 5M | 1M (before T1) | 0/64 | 24/64 | – |
| `TC_gamma998_s1` | lookahead 20 s instead of 8 s | 9M | 0/64 | 24/64 | – |
| `TC_bump05_s1` | bump cost 0.5 | none | 0/64 | 0/64 | – |
| `TC_strain_s1` | pull-strain cost on | none | 0/64 | 2/64 | – |

## What happens, scenario by scenario

1. **The circling fix works.** Without the post, long trips went from 3/64 (Stage 0) to 55/64, and
   grip loss is rare (5/64). Training was still climbing at 10M.
   ![no post, long](TC_nopost_s1_empty-long.png)
2. **T1: a robot body drives into the post and the grip lets go.** 34-59 of 64 trips per run end in
   grip loss; most of them (22-44 per run) right after a robot body hits the post. Median about 4-10
   s in, 20-30% of the way. Most trips never reach the post's position along the route (post side
   "not reached" 38-51 of 51 blocked trips), so no side habit can be read yet. The pull at the end
   is about 22 N (the force limit), not twist.
   ![baseline T1](TC_self_s1_T1.png)
3. **Even T1 trips with the post out of the way fail (0/13 in every run).** They wander, stall, or
   brush the post anyway. So the robots did not learn "carry, and steer around if needed"; the post
   breaks the whole carry.
4. **The post also ruins short trips.** Short trips alone: 62/64 (Stage 0). Mixed with T1: 0-25/64,
   slow (0.1-0.2 m/s) and wiggly, often stopping just short (`stalled_partway`). Two seeds
   (s4, s5) never learned anything (0 at every checkpoint).
   ![baseline short trips](TC_self_s3_empty-short.png)
5. **Gradual difficulty shows the same thing over time**: best at 1M while trips were still mostly
   short, then it decayed as T1 grew.
6. **A higher bump cost or the strain cost made it worse** (0 at every checkpoint): more punishment
   near the post seems to teach "do nothing" rather than "go around".
7. **The slow-turn wrist** kept short trips (44/64) and its T1 curve is the highest (about 0.2), but
   T1 is still 0/64 at test.

## What this means for the plan

- The stranger test with the 6 baseline robots is not worth running: they cannot do T1 even with a
  copy of themselves.
- What works is carrying on an open floor. `TC_nopost_s1` is the first good base.

## Proposed next batch (one change each, from the best we have)

| Idea | Why |
|---|---|
| Start T1 training from `TC_nopost_s1` (warm start) | It already carries; only steering around the post must be learned |
| No-post base, 6 seeds, 15M | A carrying base and stranger pool now; rung 1 can start on an open floor |
| T1 with a smaller post / post further from the start | Easier first contact with the post |
| Warm start + slow-turn wrist | The only wrist that kept short trips alive with T1 |
