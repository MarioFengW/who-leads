## RoboFactory cross-pairing test: do jointly trained arms rely on shared habits? (Dec 16-17, 2026)

Setup: RoboFactory LiftBarrier (two Frankas lift a barrier together), official 150-demo dataset,
one Diffusion Policy per arm with its own head camera (RoboFactory's own training code and config).
Each arm trained twice, seed A=100 and seed B=200. Pairs: A0+A1 and B0+B1 (trained "together",
same seed) vs crossed A0+B1 and B0+A1. Eval follows `eval_multi.sh` (seeds 1000-1099).
Scripts and patch: `robofactory_xpair/`. Rendering runs on CPU (WSL has no NVIDIA Vulkan).

### Pilot: 50 epochs (RoboFactory default is 300)

| pair | successes / episodes |
|---|---|
| A0+A1 | 0 / 15 |
| B0+B1 | 1 / 3 |
| A0+B1 | 0 / 3 |
| B0+A1 | 0 / 2 |

At 50 epochs the policies almost never lift the barrier, even in matched pairs, so this tells us
nothing about cross-pairing. A failed episode also runs the full 250 policy steps, which on this PC is
~20 min of GPU time, so the pilot was stopped.

### Main run: 150 epochs (RoboFactory saves a checkpoint here too)

Training: 4 policies x 150 epochs (~35k gradient steps each). Eval: seeds 1000-1099 for every pair,
episode cap 100 policy steps instead of 250 (every success finished in 12-17 steps, so the cap only
cuts failures short).

| pair | arms trained together? | success |
|---|---|---|
| A0+A1 | yes | 75/100 |
| B0+B1 | yes | 91/100 |
| A0+B1 | no (crossed) | 82/100 |
| B0+A1 | no (crossed) | 78/100 |
| **matched total** | | **166/200 (83%)** |
| **crossed total** | | **160/200 (80%)** |

The 3-point gap is noise (Fisher exact p = 0.52). The crossed pairs land between the two matched
pairs, which is what you expect if each arm brings its own skill level and nothing partner-specific.
The seed B arms are simply better (B0+B1 91% vs A0+A1 75%), and a pair that contains one of them
does correspondingly better. For reference, RoboFactory reports 58% for this task at 150 demos.

### What this shows

On Lift Barrier, arms trained on the same joint demos with different random seeds do **not** pick
up seed-specific "private habits": any arm works with any other arm. The likely reason is that the
demos come from one scripted planner moving both arms in lockstep, so both seeds learn the same
behavior, and the coupling goes through the barrier itself (physics), which both cameras see.
So a different seed is a weak change of partner. The next tests use stronger ones:
arms trained on different demos (split-demo test), a partner that starts late (delay test), and
a task that depends on timing (Pass Shoe handover).

### Delayed partner: one arm starts late (Dec 17)

Same A0+A1 pair (150 epochs), seeds 1000-1049. The late arm holds still for k policy steps at the
start while the other arm runs normally. One policy step is ~25 env steps at 20 Hz, about 1.2 s; a
full successful episode is ~12 policy steps (~15 s). Eval-only (`--delay-agent/--delay-steps`).

| condition | success |
|---|---|
| both arms on time | 38/50 |
| both arms 1 step late (control: the hold itself is harmless) | 39/50 |
| arm 0 one step late (~1.2 s) | 27/50 |
| **arm 1 one step late (~1.2 s)** | **8/50** |
| **arm 1 two steps late (~2.5 s)** | **0/50** |

### What this shows

Swapping *who* the partner is costs nothing, but a partner who is about 1 s *out of sync* costs most
of the success, and 2.5 s costs all of it. Each arm has learned to act on the demos' shared clock: it
does not wait for or adapt to its partner, even though the partner is in its camera view. The
effect is asymmetric (arm 1 late hurts much more than arm 0 late), so the two arms play different
roles. The demos come from one script that moves both arms in lockstep, so the policies never see an
out-of-sync partner. This is the gap a coordination fix should target: a partner-progress signal
in the observation, or demos with random timing offsets between the arms.

### Split demos: arms that never saw the same demonstrations (Dec 17)

The 150 demos were split into two halves (episodes 0-74 = h1, 75-149 = h2). Each arm was trained
on one half only (seed 100, 150 epochs), so a "different halves" pair has never seen a shared
demonstration. Same eval as above (MAXSTEPS 100), seeds 1000-1049. The run was stopped at 50
episodes per pairing, because the gap was already near zero.

| Pair (arm 0 + arm 1) | Success |
|---|---|
| h1 + h1 (same half) | 24/50 |
| h2 + h2 (same half) | 21/50 |
| h1 + h2 (different halves) | 23/50 |
| h2 + h1 (different halves) | 29/50 |
| **Same half, total** | **45/100 (45%)** |
| **Different halves, total** | **52/100 (52%)** |

Fisher exact test, same vs different: p = 0.40.

### What this shows

Halving the data costs a lot (83% with all 150 demos drops to about 48%), but whether the two arms
learned from the *same* demos does not matter. This is a stronger version of the partner-swap
result: the arms don't share episode-specific habits, because each one copies the scripted
demonstrator's timing, and that timing is the same in every demo. The coordination lives in the
demo generator's shared clock, not in anything the two policies learn about each other.

### Part 3: train on desynchronized demos (Dec 17-18)

Fix tried: regenerate the 150 LiftBarrier demos with a random start lag. In each demo one random arm
starts its approach 0-50 env steps (0-2.5 s) late (`RF_JITTER_MAX=50` in `lift_barrier.py`; 147 unique
scene seeds, mean length 126 vs 100 env steps). Both arms trained on these (seed 100, **120 epochs**,
since the jittered set has ~25% more frames, so gradient steps roughly match the 150-epoch runs).
Same delay test as above. Demos were rendered with lavapipe, the original ones were downloaded; no
regenerated non-jittered control was trained.

| Condition | Original demos (A0+A1, 150 ep) | Jittered demos (120 ep) | Fisher p |
|---|---|---|---|
| On time, seeds 1000-1049 | 38/50 | 31/50 | 0.20 |
| On time, seeds 1000-1099 | 75/100 | 65/100 | |
| Arm 1 one step (~1.2 s) late | 8/50 | **27/50** | 0.0001 |
| Arm 1 two steps (~2.5 s) late | 0/50 | 3/50 | 0.24 |
| Arm 0 one step late | 27/50 | 23/50 | 0.55 |

### What this shows

Desynchronized demos are a pure data fix that works where the failure was worst: with arm 1 about
1 s late, success goes from 16% to 54%, almost back to the on-time rate (62%). Lags the demos never
contained (2.5 s is at the very edge of the 0-2.5 s range) still fail, and the arm-0-late case did not
change. On-time success dropped a little (not significant at n=50). So the policies don't learn a
general "wait for your partner" skill; they learn to tolerate the range of offsets they were shown.
Robustness to partner timing has to be put into the data.
