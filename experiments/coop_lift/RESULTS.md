# coop-lift results

## Experiment map (read this first)

Goal: one robot arm that carries a pot together with a partner it cannot see or talk to, and still works when the partner behaves in ways it never trained with.

Every policy is the same kind of network (one per arm, behavior cloning). The experiments change only one of four things, each for a reason:

| Category | What we vary | Why we test it | Policies |
|---|---|---|---|
| Sensing | What the arm observes: blind (own body + pot pose), + wrist force, + partner's hand (upper bound) | Does feeling the partner through the pot replace seeing it? Real robots can measure force but usually not each other's state. | BC-1..5, then blind vs force in every later pair |
| Memory | Current observation only vs the last 0.4 s | A partner's speed or pause shows up as a change over time, which one snapshot cannot capture. | BC-7, 9, 10, 11 |
| Partner variety | Demos with one matched partner style vs a pool of random partner styles | Robustness to new partners should need varied partners in training (the "partner variety vs demo volume" question). | BC-1..5 (matched) vs BC-6..11 (pool) |
| Teacher observability | Demos from a teacher that peeks at the partner's state vs one that reacts only to what the arm itself can sense | Human teleoperators always see more than the robot. If the teacher reacts to things the robot cannot sense, its demos may be impossible to learn. | BC-6..9 (peeking) vs BC-10, 11 (feel) |
| Practice (no new demos) | Retrain on the robot's own successful runs with varied partners | Perfect demos are the expensive part. Can cheap, peeking demos plus practice match the perfect teacher? | BC-12, 13 (self-imitation from BC-9); RL-1 (residual RL from BC-13) |

How to read the tables: "each other" = both arms are learned policies; other columns = our learned arm with a scripted partner of that style; * = partner style never seen in training. Phase 2 used a test partner that did not wait for our grasp; from phase 3 on, test partners wait for the grasp (fairer), so compare numbers only within a phase.


Each row is a pair of per-arm policies (arm 0 and arm 1, trained separately). Numbers are success rates over the episodes shown; half the episodes use the left route and half the right.
Partners: *each other* = the two trained policies together. The scripted partners replace arm 1 with a scripted arm whose style never appeared in the demos (demos used speeds 0.6x to 1.4x and no delay).

## Training setup (all rows)

- Data: 240 scripted joint demos, route and speed (0.6x to 1.4x) randomized, action noise 0.08, labels are the clean expert actions.
- Model: MLP 3x512, predicts 10-step action chunks, executes 5 then replans. Behavior cloning (MSE), 60 epochs, AdamW 1e-3, CPU.
- Success: pot in goal area, lifted, tilt < 30 deg, both arms holding.

## Phase 2: behavior cloning baselines (Dec 13, 2026)

| ID | Policy | Sees | Route agreed? | each other | vs slow (0.5x) | vs fast (1.7x) | vs late start (+30) | Pillar hit (each other) |
|---|---|---|---|---|---|---|---|---|
| BC-1 | Blind | own joints, hand, gripper + pot pose | no | 80% | 0% | 0% | 80% | 0% |
| BC-2 | Blind + agreed route | same as Blind + route flag | yes | 60% | 0% | 0% | 80% | 40% |
| BC-3 | Force | Blind + own wrist force/torque | no | 80% | 0% | 0% | 80% | 0% |
| BC-4 | Force + agreed route | Blind + own wrist force/torque + route flag | yes | 50% | 0% | 10% | 60% | 0% |
| BC-5 | Partner-aware + agreed route (upper bound) | Blind + other arm's hand position + route flag | yes | 80% | 0% | 0% | 90% | 0% |

n = 10 episodes per cell. Raw numbers: policies/eval_results.json.
### What this shows

- Paired with each other, every version succeeds 50 to 80% of the time, so plain behavior cloning learns the joint carry.
- Against partners outside the training speeds (0.5x and 1.7x), every version fails (0 to 10%), including the partner-aware upper bound. Seeing the partner does not help when the demos never contained a partner like that. This is the gap the partner-pool training is meant to close.
- A partner that starts 1.5 s late is handled well (60 to 90%): the policies wait for the pot to move before carrying it.
- Without an agreed route, blind arms still agree 80% of the time; the pot's motion after lifting appears to be enough to pick a side. With n = 10, differences of 10 to 20 points between rows are within noise.

### Next

1. Train with a wide partner pool (speeds 0.3x to 2.0x, delays, pauses) and hold some styles out for testing.
2. Add a short history of observations so a blind arm can tell its partner's speed from the pot's motion.
3. Raise n to 30+ episodes per cell for the final table.

## Phase 3: partner pool and short memory (Dec 13, 2026)

New benchmark: the learned arm (arm 0) is paired with a scripted partner that waits until the learned arm has grasped, then moves in its own style. Columns with * are partner styles never seen in training. No agreed route.

| ID | Policy | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Pauses 2 s* | Late 3.5 s* | Slow 0.5x* |
|---|---|---|---|---|---|---|---|---|---|
| BC-1 | Baseline, blind (phase 2 demos) | 70% | 100% | 100% | 70% | 100% | 100% | 0% | 0% |
| BC-3 | Baseline, force (phase 2 demos) | 80% | 100% | 100% | 90% | 100% | 100% | 0% | 0% |
| BC-6 | Partner pool, blind | 80% | 70% | 100% | 10% | 100% | 100% | 0% | 0% |
| BC-7 | Partner pool, blind + 0.4 s memory | 70% | 90% | 100% | 30% | 100% | 90% | 0% | 0% |
| BC-8 | Partner pool, force | 90% | 100% | 100% | 40% | 100% | 100% | 0% | 0% |
| BC-9 | Partner pool, force + 0.4 s memory | 70% | 100% | 100% | 50% | 100% | 100% | 0% | 0% |

n = 10 episodes per cell (half left, half right route). Raw numbers: eval2_results.json.

Training data for BC-6..9: 320 demos where one arm is a scripted partner with a random style (speed 0.6x to 1.8x, start delay 0 to 2 s, 30% chance of a short pause) and the other arm is an adaptive expert that copies the partner's pace and waits when it stops. Each arm is trained only on runs where it was the adaptive one.

### What this shows

- Correction to phase 2: the 0% against fast partners there came mostly from the scripted partner lifting the pot before our arm had grasped it. Once the partner waits for the grasp, even the baselines handle a 2.0x partner and a 2 s pause (100%).
- The hard case is a partner that arrives late. Our arm grabs its handle and starts lifting alone, and the pot tips. Every policy fails at a 3.5 s delay, and the partner-pool policies do worse than the baselines at 1.5 s (10 to 50% vs 70 to 90%).
- Likely reason: in the pool demos the adaptive expert waits because it can see (privileged) that the partner is idle. A blind arm cannot see that, so it copies waiting it cannot explain. Memory and force help a little (BC-9: 50% vs BC-6: 10%) but do not fix it.
- Slow 0.5x fails for every policy, but the scripted slow partner also fails with the expert (the simulator's arm controller stalls under the pot's weight at very small motions), so this column is not a fair test yet.

### Next

1. Teach waiting that a blind arm can perceive: the expert should lift a little, and if the pot tips or the wrist force spikes (partner not holding yet), lower and wait. Then the demos contain a signal the policy can see.
2. DAgger-style corrections: run the learned arm with late partners, label what the expert would do, retrain (the sim version of SAI's stage 3).
3. More episodes per cell (30+) once the method is settled.

## Glossary (how each term is implemented)

- Policy (all rows): one network per arm, a 3-layer MLP (512 units) that takes that arm's observation vector and outputs the next 10 actions (7 numbers each: hand move x/y/z, hand rotation x/y/z, gripper open/close). It runs 5 of them, then predicts again. Trained by behavior cloning (mean squared error to the expert's actions).
- Blind (44 numbers, from the simulator, no camera): own 7 joint angles as sine and cosine (14), own 7 joint speeds (7), own hand position (3) and orientation (4), own gripper finger positions (6), pot position (3) and orientation (4), position of the handle this arm holds (3). Nothing about the other arm.
- Force (50 numbers): Blind + the 3D force and 3D torque measured by this arm's own wrist sensor (robosuite force_ee / torque_ee, scaled by 1/50 and 1/5). Only its own wrist.
- Partner-aware (47 numbers): Blind + the other arm's hand position (3). Used only as an upper bound.
- Agreed route: one extra number, +1 or -1, telling the arm which side of the pillar to use (the same value is given to both arms).
- Memory (0.4 s): the input is the current observation plus copies of the observation from 2, 4, 6 and 8 steps earlier (20 steps = 1 s), joined into one long vector (5x the size). Same MLP, no recurrent network.
- Partner pool: training demos where the partner arm is scripted with a random style each run: speed 0.6x to 1.8x, start delay 0 to 2 s, 30% chance of pausing up to 1 s while carrying. The arm being trained is an expert that adapts (copies the partner's pace, waits when the partner stops). Each arm is trained only on runs where it was the adapting one.
- Held-out partner: a scripted partner style outside those ranges, used only for testing.

## Phase 4: an expert that waits by feel (Dec 13, 2026)

Self-play diagnosis first (16 runs per policy, BC-1 to BC-9): every self-play failure was a dropped pot (lost grasp). None came from the arms choosing opposite routes or both stalling. Raw: selfplay_diagnosis.json.

New expert for the training data: it never looks at the partner. After grasping it starts to lift; if its own handle rises more than 3 cm above the other handle (computed from the pot pose it already observes), the partner is not lifting, so it lowers its side and waits. While carrying, if its wrist feels a sideways force over 4 N, it gives way in that direction. 240 pool demos (same partner styles as phase 3), trained exactly like BC-7 and BC-9.

| ID | Policy | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Pauses 2 s* | Late 3.5 s* | Slow 0.5x* |
|---|---|---|---|---|---|---|---|---|---|
| BC-3 | Baseline, force | 80% | 100% | 100% | 90% | 100% | 100% | 0% | 0% |
| BC-9 | Pool (peeking expert), force + memory | 70% | 100% | 100% | 50% | 100% | 100% | 0% | 0% |
| **BC-10** | Pool (feel expert), force + memory | 100% | 100% | 100% | 100% | 30% | 100% | 100% | 40% |
| **BC-11** | Pool (feel expert), blind + memory | 50% | 60% | 80% | 100% | 60% | 80% | 90% | 30% |

BC-3 and BC-9 repeated from phase 3 for comparison. n = 10 per cell. Raw: eval3_results.json.

### What this shows

- BC-10 is the first policy that handles late partners: 100% at 1.5 s and 3.5 s late (all earlier policies: 0% at 3.5 s), 100% with pauses, and 100% when paired with itself (no drops in 10 runs).
- The cost: against a 2x-speed partner it drops from 100% to 30%. It now lowers and waits when its side is higher, which slows it down when the partner is racing ahead.
- Force sensing matters here: the blind version (BC-11) is worse on almost every column. Its 'wait' signal comes only from the pot pose, while BC-10 also feels the pull through its wrist.
- Slow 0.5x improved from 0% to 40%, but that scripted partner is still unreliable in the simulator.

### Next

1. Fix the fast-partner trade-off: when the other side is higher (partner ahead), the expert should speed up rather than only comply with force. Regenerate and retrain.
2. SAI-style correction rounds (DAgger) on fast and pausing partners.
3. Cross-play with learned partners; 30+ runs per cell for the final table.

## Phase 5: cheap demos + practice, no new demos (Dec 13, 2026)

Why: perfect demos (the feel teacher behind BC-10) are the expensive part; real teleoperated demos behave like the peeking teacher. Can a robot trained on the cheap, peeking demos (BC-9) catch up by practicing?

How (self-imitation): run the current policy for 240 runs, 75% with a random partner from the training pool (same styles as the demos) and 25% with itself. Keep only successful runs, add the learned arm's own observations and actions to the training data, retrain from scratch. Round 1 starts from BC-9 (kept 206 arm-runs) and gives BC-12; round 2 starts from BC-12 (kept 210) and gives BC-13 (trained on demos + both rounds). No expert and no new demos are used.

| ID | Policy | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Pauses 2 s* | Late 3.5 s* | Slow 0.5x* |
|---|---|---|---|---|---|---|---|---|---|
| BC-9 | Start: peeking demos, force + memory | 70% | 100% | 100% | 50% | 100% | 100% | 0% | 0% |
| BC-12 | + 1 practice round | 90% | 100% | 100% | 50% | 100% | 90% | 0% | 0% |
| BC-13 | + 2 practice rounds | 100% | 100% | 100% | 50% | 100% | 90% | 0% | 0% |
| BC-10 | Upper bound: feel-teacher demos | 100% | 100% | 100% | 100% | 30% | 100% | 100% | 40% |

n = 10 per cell. Raw: eval5_results.json.

### What this shows

- Practice fixes what the robot already sometimes does right: working with itself goes from 70% to 100% (fewer dropped pots), and the fast-partner result stays at 100% (BC-10 lost that).
- Practice does not teach a behavior the robot almost never shows: waiting for a late partner stays at 50% (1.5 s) and 0% (3.5 s). Keeping only successes cannot create waiting if the robot rarely waits on its own.
- So with cheap demos, plain practice is not enough for the hardest partner behavior; it needs exploration plus a signal for "almost worked", which is what RL provides (a reward that penalizes tilting).

### Next

1. RL fine-tuning (residual PPO) starting from BC-13, reward = carry success minus pot tilt, against pool partners. Best run on the 4070 Ti.
2. If RL learns waiting, the story becomes: cheap demos + RL practice ≈ perfect demos.

## Phase 6: RL practice on top of cheap demos (Dec 13, 2026)

Why: phase 5 showed that keeping only successful runs cannot teach waiting, because the robot almost never waits by itself. RL explores small changes and gets a graded signal (progress minus tilt), so it can discover waiting.

How (residual PPO, rl_env.py / rl_train.py): arm 0 runs frozen BC-13; a small network adds a correction (up to 0.5 of the max hand speed, x/y/z only, the gripper stays with BC) to each 5-step action chunk. It sees the same input as BC-13 plus BC-13's planned chunk. Reward: +50 per metre of pot progress toward the goal, -0.02 per degree of tilt above 5 deg, +10 on success, -5 if the pot tips over 60 deg. Partners: random styles from the training pool only (speed 0.6-1.8x, delay up to 2 s, 30% short pauses), waiting for our grasp. 1M steps, 26 parallel sims on S3an's PC, 88 min. Training success rose from about 65% to about 92% and levelled off after 700k steps. Arm 1 is unchanged (BC-13 arm 1).

n = 30 per cell (BC-13 and BC-10 re-run at n = 30 for a fair comparison). * = partner style never seen in training.

| ID | Policy | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Pauses 2 s* | Late 3.5 s* | Slow 0.5x* | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| BC-13 | Start: cheap demos + 2 practice rounds | 80% | 90% | 100% | 57% | 97% | 97% | 3% | 0% | 66% |
| RL-1 | BC-13 + residual RL (arm 0 only) | 67%† | 100% | 100% | 100% | 100% | 100% | 97% | 50% | 89% |
| BC-10 | Upper bound: feel-teacher demos | 90% | 100% | 100% | 90% | 60% | 100% | 97% | 50% | 86% |

† RL-1 has no RL arm 1 yet, so this cell is RL-1 arm 0 paired with the plain BC-13 arm 1 (a mixed pair), not two RL arms.

Mean max tilt (deg), lower is gentler: BC-13 late 3.5 s 136, RL-1 9, BC-10 5. Pillar hits vs slow 0.5x: RL-1 70%, BC-10 60%. Raw: eval6_rl_pc.json, eval6_bc.json.

### What this shows

- RL practice learned waiting, with no new demos: late 3.5 s went from 3% to 97%, late 1.5 s from 57% to 100%, slow from 0% to 50%. That matches the expensive feel-teacher demos (BC-10) on every late/slow partner, and beats it on the fast partner (100% vs 60%).
- It never trained against a 3.5 s delay or a 0.5x partner (pool delays stop at 2 s, speeds at 0.6x), so this is generalization to new partner behavior, not memorization.
- So far the answer to the project's question is: cheap demos + RL practice ≈ perfect demos, on our benchmark.
- Cost: "each other" got worse (80% to 67%, more tilt). The RL arm learned to work with scripted partners, but its partner here is the unchanged BC arm 1, whose habits it never practiced with. This is the "who adapts to whom" problem of multi-robot systems.
- The slow partner is still hard for every policy (50%, mostly pillar hits), so part of that limit may come from the scripted slow partner itself (it stalls in the simulator at low speed).

### Next

1. Fix "each other": train arm 1's residual too (alternating or together) and mix learned partners into RL training.
2. Route disagreement: give the partner a hidden random route; can a blind arm feel which way the partner wants to go?
3. Other candidates: partner-pool size scaling (data question), value of a 1-bit "ready" signal vs force only.

### Re-check with the corrected success test (Dec 13)

Until now `rest_z` was read before the simulator updated positions, so it was 0 and the "pot is lifted" part of the success check always passed. Fixed in coop_env.py. Phase 6 re-run with the fixed check (n = 30):

| ID | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Pauses 2 s* | Late 3.5 s* | Slow 0.5x* | Mean |
|---|---|---|---|---|---|---|---|---|---|
| BC-13 | 77% | 83% | 97% | 53% | 100% | 93% | 0% | 0% | 63% |
| RL-1 | 67%† | 100% | 100% | 97% | 100% | 100% | 100% | 40% | 88% |
| BC-10 | 97% | 100% | 93% | 100% | 47% | 100% | 97% | 47% | 85% |

The conclusion holds: RL practice on cheap demos (88%) matches the expensive feel-teacher demos (85%). Tilt values are not comparable with earlier phases. Earlier phases used the old check and may read a few points high. Raw: eval7_fix_rl1.json, eval7_fix_bc.json (on S3an's PC).

## Phase 7: adapting to a new partner within a few tries (Dec 13-14, 2026)

Why: no single policy can be right for every partner on the first try. Some partner differences (here: the partner's preferred carry height and detour width around the pillar) are hidden, and a blind arm can only learn them by carrying with that partner. People manage this within two or three tries. Can our arm?

How:
- Partners with hidden preferences: pool timing styles plus carry height (lift 0.04-0.16 m above the grasp) and detour width (0.08-0.20 m). BC-13 handles a high-lifting partner only 50% and a narrow-detour partner only 33% on the first try (probe7.py, n = 6).
- Series of tries: the same partner is met 5 times in a row (rl_env.py, TRIES=5).
- Context: the arm gets a summary of its earlier tries with this partner, built only from what it sensed: mean pot height while lifted, pot's farthest sideways position, mean sideways and vertical wrist force, max tilt, success, episode length (7 numbers, averaged over earlier tries) plus a "have tries" flag.
- Training: residual PPO on BC-13, 600k steps each, with and without context (FAMILY=pref, 13 envs each, 104 min).
- Benchmark (eval_series.py): 40 new partners, 5 tries each. 20 inside the training range of preferences, 20 outside it (lift 0.165-0.19 m or detour 0.065-0.08 m).

Success by try number (1 to 5):

| Policy | In-range partners | Held-out partners | All |
|---|---|---|---|
| BC-13 (no RL) | 55 40 55 55 50 | 30 30 25 35 30 | 42 35 40 45 40 |
| RL-1 (phase 6, timing pool only) | 85 75 80 80 85 | 40 55 40 45 35 | 62 65 60 62 60 |
| RL, preference partners, no context | 0 0 0 0 0 | 0 0 0 0 0 | 0 0 0 0 0 |
| RL, preference partners + context | 95 100 85 90 85 | 45 55 55 65 70 | 70 78 70 78 78 |

### What this shows

- With the summary of earlier tries, the arm improves with the same new partner: held-out success rises from 45% on try 1 to 70% on try 5. Policies without context stay flat across tries. It is also the best policy overall.
- Caution: 20 partners per group, so differences under about 10 points are noise. The upward trend needs more partners and a second seed before we claim it.
- The no-context run is not a valid baseline yet: its training success reached 60-70% and then collapsed to 0 after about 450k steps (a PPO failure). It needs a re-run (other seed or lower learning rate) for a fair with/without comparison.

### Replicate with seed 1 (Dec 14-15): the headline does not hold

Both runs retrained with seed 1 (same settings, 600k steps). This time the no-context run did not collapse (final training success 0.89; context 0.67). Same 40 partners x 5 tries:

| Policy | In-range partners | Held-out partners | All |
|---|---|---|---|
| RL, preference partners, no context (seed 1) | 90 95 80 90 90 | 50 55 50 40 55 | 70 75 65 65 72 |
| RL, preference partners + context (seed 1) | 75 80 70 75 75 | 35 40 40 45 45 | 55 60 55 60 60 |

- With a working baseline, the arm without memory of earlier tries is as good or better, and the context arm rises only 5-10 points across tries (noise at 20 partners).
- So "the arm improves with the same partner" is not supported. Seed 0's rise was likely luck, or context training is fragile.
- Likely reason: these partners differ in carry height and detour width, which the arm can already feel within one try (0.4 s force memory), so a summary of earlier tries adds little. Stage B uses leader/follower partners instead, where the right response is opposite.

### Next

1. Re-run the no-context baseline; add seeds and more test partners.
2. Port the few-try idea to the team's shared MuJoCo setup (Lucas's bar carry), where side preference around the pillar is the hidden partner trait.

## Seed replicates of the headline comparison (Dec 14, 2026)

Why: the phase 6 result (cheap demos + RL practice matches expensive demos) came from one training run per policy. Requested by Mario for the joint write-up.

How (run_seed.sh): for seeds 1 and 2 the whole chain is retrained with a new seed: BC-9 from the same peeking demos, two self-imitation rounds (kept 193/213 and 180/218 of 240 runs; seed 0 kept 206/210), BC-13, residual RL 1M steps (final training success 0.98 and 0.99). BC-10 is retrained from the feel-teacher demos with the same seed. Every policy is tested on the 8 partners, n = 30 per partner, with the corrected success check. Seed 0 is the phase 6 re-check above. About 3.9 h per seed on S3an's PC, both seeds in parallel.

Mean success over the 8 partners:

| Policy | Seed 0 | Seed 1 | Seed 2 | Mean ± sd |
|---|---|---|---|---|
| BC-13 (cheap demos + self-imitation) | 63% | 65% | 65% | 64 ± 1% |
| RL (BC-13 + residual RL) | 88% | 88% | 91% | 89 ± 2% |
| BC-10 (expensive feel-teacher demos) | 85% | 82% | 82% | 83 ± 2% |

Per partner, averaged over the 3 seeds (* = never seen in training):

| Policy | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Late 3.5 s* | Pauses 2 s* | Slow 0.5x* |
|---|---|---|---|---|---|---|---|---|
| BC-13 | 83% | 92% | 99% | 46% | 99% | 1% | 96% | 0% |
| RL | 73%† | 99% | 100% | 99% | 100% | 99% | 99% | 44% |
| BC-10 | 96% | 97% | 90% | 96% | 48% | 96% | 98% | 44% |

† RL arm 0 paired with the plain BC-13 arm 1 (mixed pair).

### What this shows

- The headline holds across seeds: RL practice on cheap demos (89 ± 2%) matches or beats the expensive demos (83 ± 2%) in every seed, and lifts the cheap-demo policy by about 25 points.
- The fix for late partners is fully reproducible: 3.5 s late goes from 0-3% to 97-100% in every seed.
- RL keeps the fast partner (100%) where the expensive demos fail (48%); the expensive demos are better only when two learned arms work together (96% vs 73%), the mixed-pair problem.
- The slow partner stays at 44% for both, so it is a limit of this task or partner, not of the method.

Raw files (on S3an's PC, ~/coop-lift): eval_seed{1,2}_bc.json, eval_seed{1,2}_rl.json, rl_models/rl1_s{1,2}.zip, policies_seed{1,2}/, logs/.

## Phase 8: the camera robot (Dec 14, 2026)

Why: every arm so far is *told* the pot's exact position and tilt by the simulator. A real robot has no such sensor. This phase removes it and gives each arm only what a real robot has: its own camera, its own joints/hand, and its own wrist force. Question: which sense does the job, sight or touch?

How:
- Scene unchanged. Each arm gets one fixed camera beside and above its own base (cam_env.py, at (-0.55, ±0.65, 1.45) m, 84x84 px). It sees the pot, the pillar and the partner's arm. A camera straight behind the base was tried first; the arm's own body blocks it.
- Teacher: RL-1 (seed 0, rl_models/rl1_pc.zip), which still gets the exact pot pose. Students copy it with DAgger (cam_student.py): round 0 the teacher drives (300 runs with pool partners, 96% success); rounds 1-2 the student drives and the teacher says what it would have done at every decision (150 runs each). Students decide every 5 steps (0.25 s), like the teacher.
- Students (all get the same 0.4 s memory of their non-image inputs; the camera ones see the frame now and 0.5 s ago):
  - ST-1 touch: own joints/hand/gripper + own wrist force/torque. No camera, no pot pose.
  - ST-2 sight: camera + own joints/hand/gripper. No force.
  - ST-3 both: camera + own joints/hand/gripper + own wrist force/torque.
- Network: small CNN (3 conv layers) + MLP, random ±4 px image shifts during training. One seed, n = 30 per partner (each cell is about ±10 points).
- Speed on S3an's PC: WSL GPU (EGL) renders about 30 images/s in total, so images are drawn only at decisions. Whole run (3 students) took about 2 h.

| ID | Inputs | Each other | 1.0x | 1.5x | Late 1.5 s | Fast 2.0x* | Pauses 2 s* | Late 3.5 s* | Slow 0.5x* | Mean |
|---|---|---|---|---|---|---|---|---|---|---|
| RL-1 (teacher) | own body + force + exact pot pose | 67%† | 100% | 100% | 97% | 100% | 100% | 100% | 40% | 88% |
| ST-1 | touch: own body + force | 47%† | 87% | 83% | 90% | 83% | 83% | 53% | 0% | 66% |
| ST-2 | sight: camera + own body | 67%† | 97% | 100% | 100% | 97% | 97% | 90% | 50% | 87% |
| ST-3 | both: camera + own body + force | 67%† | 97% | 100% | 97% | 97% | 97% | 80% | 37% | 84% |
| ST-4 | pot-only camera: sight, partner's arm invisible in the image | 77%† | 97% | 100% | 100% | 100% | 97% | 100% | 77% | 93% |

† student arm 0 paired with the BC-13 arm 1, as for RL-1.

DAgger runs where the student drives (round 1 / round 2): touch 80% / 80%, sight 80% / 93%, both 79% / 90%, pot-only 78% / 95%. ST-4 has its own round 0 (teacher drives, images drawn with the partner hidden; 98% success). Only the partner's moving links and gripper are hidden; its fixed base block stays visible.

### What this shows

- A camera can stand in for the exact pot sensor: the sight student (87%) matches its teacher (88%) on every partner, including two it never saw in training.
- Touch alone loses 22 points. It does well with partners that behave like the training pool (83-90%), but it fails when the partner is very late (53%) or slow (0%): it cannot tell "the partner hasn't started" from "the partner is lifting slowly".
- Adding force to the camera does not help (84% vs 87%, within noise). Once the arm can see, feeling adds nothing on this task.
- Caution: the camera also shows the pot, which the touch student never gets. So "sight beats touch" could just mean "knowing where the pot is matters". The control ST-4 tests this by hiding the partner's arm from the image.
- Seed 0 alone suggested that hiding the partner helps (93% vs 87%). With 3 seeds (below) that was luck: the two versions tie.

### Seeds: does seeing the partner matter? (Dec 14)

Seeds 1 and 2 retrain ST-2 and ST-4 from the same round-0 teacher data (new DAgger rounds, new training randomness). n = 30 per partner per seed.

| ID | Seed 0 | Seed 1 | Seed 2 | Mean ± sd |
|---|---|---|---|---|
| ST-2 sight (sees partner) | 87% | 93% | 91% | 91 ± 3% |
| ST-4 pot-only camera (partner hidden) | 93% | 88% | 93% | 91 ± 3% |

Per partner, mean over seeds (sight vs pot-only): each other 77% vs 77%, slow 0.5x 57% vs 60%, very late 3.5 s 94% vs 97%, the other five 97-100% for both.

What this shows:
- A camera arm copied from the privileged teacher matches it (91% vs 88%), with no pot sensor.
- It does not need to see the partner: hiding the partner's arm changes nothing. The arm coordinates through the pot, which it sees, not by watching the partner. (So no "causal confusion" here; the seed-0 gap was noise. Lesson: always check single-seed surprises.)
- Touch alone (66%, one seed) is clearly worse, failing on the very late and slow partners.
- The failures left are the same for every version: the slow partner and "each other". These are partner-adaptation failures, not sensing failures, which motivates Stage B (fast partner adaptation).

### Q3: how many teacher demos does the camera arm need? (Dec 15)

Behavior cloning only (no DAgger) on the first N teacher demos from round 0, then the same 8-partner test (one seed, n = 30 per partner):

| Demos | 25 | 50 | 100 | 200 | 300 | 300 + 2 DAgger rounds (3 seeds) |
|---|---|---|---|---|---|---|
| Mean | 35% | 39% | 50% | 58% | 77% | 91% |
| Very late 3.5 s | 17% | 20% | 20% | 13% | 67% | 94% |
| Slow 0.5x | 0% | 0% | 0% | 0% | 30% | 57% |
| Each other | 27% | 27% | 47% | 43% | 73% | 77% |

- Success keeps rising with demos and has not levelled off at 300 (about +10 points per doubling, then a bigger step from 200 to 300, partly noise).
- Demos alone teach the common partners first; the unusual ones (very late, slow) need the most data.
- With the same 300 teacher demos, letting the student drive and get corrected (DAgger) adds 14 points, mostly on the unusual partners: it shows the student its own mistakes, which perfect demos never contain. DAgger also adds 300 more runs of data, so the fair check is behavior cloning on 600 teacher demos (run_q3.sh with WITH600=1; 300 extra teacher demos with another seed):

| Same data? | BC, 300 demos | BC, 600 demos | 300 demos + 300 DAgger runs |
|---|---|---|---|
| Mean | 77% | 83% | 91% (3 seeds) |
| Each other | 73% | 60% | 77% |
| Slow 0.5x | 30% | 37% | 57% |
| Very late 3.5 s | 67% | 83% | 94% |

With equal data DAgger still wins by 8 points: about half of its gain is just more data, half is that the student sees and is corrected on its own mistakes (biggest on the slow partner and the learned partner).

### Camera robustness and what the camera arm looks at (Dec 15)

The camera arm (sight, seeds 0 and 1) tested with the camera or scene changed at test time only (run_robust.sh, n = 10 per partner, mean over 8 partners):

| Test-time change | Seed 0 | Seed 1 |
|---|---|---|
| None | 88% | 94% |
| Pot hidden | 0% | 0% |
| Partner's arm hidden | 81% | 84% |
| Camera moved 5 cm (x) | 89% | 90% |
| Camera moved 5 cm (y) | 81% | 90% |
| Camera moved 10 cm up | 69% | 89% |
| Camera turned 5° | 81% | 94% |
| Camera turned 10° | 25% | 1% |
| Camera tilted 5° | 93% | 89% |
| Pixel noise (std 10) | 84% | 91% |
| Pixel noise (std 25) | 90% | 90% |
| Image 30% darker | 46% | 33% |
| Image 30% brighter | 88% | 91% |

- The arm depends entirely on seeing the pot (0% without it). Hiding the partner costs about 8 points, nearly all on "each other" (50%) and the slow partner.
- It shrugs off pixel noise, brighter images, 5 cm shifts and 5° turns, but breaks on a 10° turn and on darker images. Training used only small image shifts, no camera-pose or colour changes; training with those is the obvious fix to test.

Raw (on S3an's PC, ~/coop-lift): data/p8_{touch,sight,both}/eval_*.json, student_*_r{0,1,2}.pt, logs/phase8.log.

## Stage B: partners who need opposite responses (Dec 15, 2026)

Why: so far every partner in the pool *leads* (it has its own plan and route side), so a good follower is enough. A real partner might instead wait for you to lead. If the right response is opposite for two partner types, no fixed habit works for both, and the arm has to tell which partner it has.

Partners (partners_v2.py, probe_roles.py):
- Leader L / Leader R: a scripted arm that insists on its own side of the pillar. You must follow.
- Follower: grasps and lifts, then only moves where it is pushed (admittance control, tuned so it completes the carry when led). You must lead.

### Q4: how do existing arms do? (n = 20 per cell)

| Arm | Leader L | Leader R | Follower |
|---|---|---|---|
| RL-1 | 100% | 100% | 55% |
| BC-13 | 95% | 95% | 75% |
| BC-10 (feel teacher) | 100% | 100% | 45% |
| Scripted arm insisting on left | 100% | 0% | 85% |
| Scripted arm insisting on right | 0% | 100% | 100% |

All learned arms are trained followers: they follow any leader perfectly but often stall with a follower. RL practice with leading partners made RL-1 a better follower and a worse leader. A scripted arm that insists on a side leads well but clashes with a leader going the other way every time.

### Q5: train on leaders and followers (residual PPO from BC-13, 600k steps, FAMILY=role)

Three versions: no memory of earlier tries; a summary of earlier tries with the same partner (as in phase 7); and an upper bound that is *told* the partner's role and side. Test: 40 new partners (20 leaders, 20 followers; half with timing outside training: slow, fast or very late), 5 tries each (eval_series.py, FAMILY=role).

| Arm | Try 1 → 5 (all partners) | With leaders | With followers |
|---|---|---|---|
| BC-13 | 50 50 47 50 42 | 49% | 47% |
| RL-1 (trained with leaders only) | 50 57 45 53 47 | 74% | 27% |
| Role-trained, no memory | 62 68 62 68 55 | 67% | 59% |
| Role-trained + summary of earlier tries | 80 70 70 65 72 | 73% | 70% |
| Role-trained + told the role (upper bound) | 62 70 70 65 70 | 64% | 71% |

What this shows (one seed, 20 partners per role: differences under ~10 points are noise):
- Training against both partner types gives one arm that can lead *and* follow (followers 27% → 59-70%, leaders kept at 64-73%).
- Being told the partner's role does not help, and no version improves from try 1 to try 5.
- A scripted arm that is told the role and acts on it (follow the leader's side, lead a follower) would score about 95% (Q4 rows: 100% with the matching leader, 85-100% with a follower). The learned "told the role" arm gets 67%. So the gap is a learning problem, not missing information.

### Q6: how soon can the partner's role be told apart? (probe_identify.py, 120 runs, chance = 50%)

What arm 0 senses is recorded every 0.25 s after its grasp, and a simple classifier (logistic regression, 5-fold) tries to tell leader from follower using the first t seconds of each signal:

| Arm driving | Signal | 0.25 s | 0.5 s | 1 s | 1.5 s | 2 s | 3 s | 4 s | 6 s |
|---|---|---|---|---|---|---|---|---|---|
| Role-trained, no memory | wrist force | 55 | 44 | 47 | 44 | 52 | 62 | 58 | 65 |
| | pot motion | 43 | 39 | 45 | 46 | 56 | 60 | 58 | 61 |
| | all | 51 | 47 | 49 | 54 | 53 | 59 | 66 | 68 |
| RL-1 | wrist force | 56 | 52 | 49 | 57 | 57 | 65 | 65 | 66 |
| | pot motion | 45 | 44 | 49 | 55 | 62 | 70 | 73 | 77 |
| | all | 55 | 42 | 46 | 54 | 62 | 68 | 77 | 80 |

(each number ±9 points)

- Nothing tells the partner's role in the first 2 s after the grasp: every signal is at chance. It becomes partly readable only at 3-6 s, when the carry is already under way.
- So the role *is* hidden early, and an arm that remembered earlier tries, or was told the role, should have an advantage. It doesn't (Q5). Our arms fail to use the information, not to get it.
- Suspected cause: the RL correction is small (at most half an action unit on the hand's x/y/z, on top of BC-13), which may be too weak to switch BC-13 from following to leading. Test: the same runs with a larger correction allowed (RES_SCALE).
- Open question for later: would a deliberate probe (a small push right after lifting) reveal the role in under a second?

## Stage C, Q7: how many different partners does training need? (Dec 15)

Residual PPO from BC-13 on leader/follower partners, but training sees only K fixed partner styles (K = 2 is one leader and one follower; run_stageC.sh). Test: the 40 role partners of Stage B, 2 tries each.

| Training partners | Try 1 / 2, all | In-range | Held-out | Leaders | Followers | Final training success |
|---|---|---|---|---|---|---|
| 2 | 70 / 62 | 80 / 75 | 60 / 50 | 65 / 55 | 75 / 70 | 0.90 |
| 4 | 57 / 55 | 70 / 65 | 45 / 45 | 45 / 45 | 70 / 65 | 0.93 |
| 8 | 53 / 65 | 75 / 85 | 30 / 45 | 50 / 60 | 55 / 70 | 0.86 |
| 16 | 50 / 62 | 65 / 65 | 35 / 60 | 55 / 80 | 45 / 45 | 0.67 |
| unlimited (Stage B, no memory) | 62 / 68 | | | | | |

- No benefit from more partner variety: two archetypes (one leader, one follower) do as well as 16 or unlimited styles (all 50-70%, within noise at 40 partners).
- With 16 styles training had not converged by 600k steps (0.67), so more variety is also harder to learn in the same budget.
