# Spec v3 findings (Dec 18 13:00 - Dec 19 15:00): T1 solved in self-play, strangers still fail

All runs use the spec v3 robot (65 N push, swivel wrist, 22 N / 3.8 N·m detach, R = 4 m view).
Every launch, stop and result is in the ledger (`docs/carry3d/runs/ledger.jsonl`, ids `V3_*`,
`EV_v3_*`). Scores are the 64 held-out T1 test trips (51 blocked, 13 clear) of the best
checkpoint, picked on separate scenes (`sweep_checkpoints.sh`), unless marked otherwise. One seed
per variant unless noted: early signals; 64 trips move by about ±3 from luck alone.

## In one screen

1. **T1 is solved in self-play.** Wave 2 (below) scores 56-64/64 (wave 1: 20-59). Grip loss went
   from 2-39 per 64 to 0-3, and the "circle at the goal" timeouts went from up to 13 to 0-6.
2. **Learning order matters for fresh robots.** Fresh runs that first learn to carry on an empty
   floor and only then meet posts and punishments (`V3_SS_*`, the night-1 "stack" order in one
   chain) reach **62 and 59/64**, as good as robots warm-started from older ones. Fresh runs that
   met every rule from step 0 (`V3_S2_*`) reach only 29-54/64, crashing into posts.
3. **The strain cost does nothing useful.** Trained robots rarely reach the strain zone (0-2 of 64
   trips above 17.6 N); the run without it (W2_nostrain) scored 63-64. Contact-ends, exam-like
   scenes and more training are what removed grip loss.
4. **Strangers fail almost completely** (first stranger test, 8 robots, 128 scenes per ordered
   pair): self 87%, robots that share recent ancestors 68%, **different families 5.5%, a fresh
   robot with anyone else 0%**. Strangers fail clear trips too (9%), so it is not only the side
   of the post: every family has its own private way to start, pass and stop.
5. **New tools for the stranger study are built and tested** (Dec 19): an exact left-right mirror,
   scripted partners with personalities, and a held-out stranger rule enforced at launch.

## Wave 1 (launched Dec 18 ~13:00, 40M steps each, warm start)

Warm-started from night-1 robots, one change each. Best checkpoint, 64 T1:

| Run | T1 | Run | T1 |
|---|---|---|---|
| C_clear_r (clearance shaping) | 59 | B_strain | 51 |
| A_stackC_s1 | 58 | stack4_r2 | 51 |
| I_idle003 (tiny cost for standing still) | 57 | stackC_s2 / I_idle01 / contactends_r / combostack2_r | 48 |
| C_bump02_r | 56 | B_T1only / comboT1only | 45 |
| B_T1T4ce (T4 20/64) | 55 | A_stack2 | 44 |
| X_combo_s1 | 54 | N_noramp | 41 |
| G_T8 (T4 22, T8 2) | 54 | I_idle03 | 40 |
| idle01stack4_r | 53 | P_legacypool | 38 |
| G_T4 (T4 18) | 52 | line5_r2 / A_stack1 / X_combo_s2 / E_ent01 | 35 / 31 / 27 / 23 |

Fresh (no warm start) at 80M: scratch_s2 46, scratchidle 38, scratch_s1 20. ws3 and ws6 lost
their jobs to whole-account kills at 16:23 and 20:49 (usage was under the cap; cause unknown);
those runs were resumed from checkpoints as `_r` / `_r2`.

**What failed (trajectory analysis):**
- **Grip loss, by force, early.** Mostly in the first 3-6 s at 0.4-0.47 m/s, far from the post,
  with equal axial force on both wrists: the two robots squeeze or pull against each other.
  Raising the limit does not help: on the same checkpoints peak force follows whatever the limit
  is (stackC: 46/64 at 22 N, 12 at 30 N, 1 at 40 N), so the robots push until something gives.
- **Circling at the goal.** The pair parks 0.26-0.34 m from the goal and turns 800-1000° until
  time runs out (success needs 0.25 m and a stopped bar). Not caused by walls.

## Wave 2 (launched Dec 18 ~19:00, recipe R)

Recipe R = contact ends the trip (spec rule) + strain cost 0.5 near the limit + idle cost 0.003 +
spin cost 0.05 within 1 m of the goal + exam-like scenes (T1 0.4, T1e 0.4, empty-short 0.2), with
entropy 0.003 and bump cost 0.05.

| Run | Start | Best | T1 | grip / crash / timeout |
|---|---|---|---|---|
| W2_nospin | stackC32 | 25M | **64** | 0 / 0 / 0 |
| W2_ent006 | stackC32 | 24M | 63 | 0 / 1 / 0 |
| W2_nostrain | stackC32 | 35M | 63 | 0 / 1 / 0 |
| W2_spin02 | stackC32 | 36M | 62 | 0 / 2 / 0 |
| W2_stackC | stackC32 | 24M | 60 | 0 / 4 / 0 |
| W2_stack2 | stack2b37 | 31M | 60 | 1 / 3 / 0 |
| W2_ent | entr | 2M | 60 | 0 / 3 / 1 |
| W2_line6 | line6r | 22M | 56 | 0 / 2 / 6 |
| W2_T4 | stackC32 | stopped 29M | T1 62 at 22M, T4 21 | (T4 not in focus) |

The goal circling is gone in every W2 run, with or without the spin cost (W2_nospin: 0 timeouts),
so it is not clearly the spin cost that fixed it. Turning per successful trip is mixed: 129° with
spin 0.2, 134-280° with 0.05, 273° without. Several runs peak early (W2_ent at 2M): the warm start
already had most of the skill.

**Fresh robots, two orders:**

| Runs | Order | Steps | T1 (best) |
|---|---|---|---|
| `V3_SS_stack_s21`, `s22` | empty floor only for 15M, then posts ramped in over 5M and recipe R punishments ramped in over 5M | 15M + 85M | **62, 59** |
| `V3_S2_scratch_s11-s14`, `scratchent_s15` | open floor + "post never in the way" blended to recipe R scenes over 30M, recipe R from step 0 | 120M | 49, 38, 39, 29, 54 |
| `V3_S_*_c` | wave-1 fresh robots continued 50M with recipe R | 80M + 50M | s1 45, s2 55, idle 57 |

The S2 runs crashed into posts (7-29 per 64) and at 28M scored only 5-23/64: with "a crash ends
the trip" on from the start, they had to dodge before they could carry.

**Reader (1 s windowed touch memory) vs none**, warm start stackC32, practising with a pool of
5 frozen robots on 6 of 16 lanes: self-play T1 59-60 for all four. With frozen partners in
training the learner succeeded only 10-20% of pool trips even at 24M: frozen partners never give
way, and the learner has not learned to follow. (The Reader is a fixed window, not a recurrent
layer: see RUN-PLAN.) Their pool contained line6r, so they may not be tested against root s6.

**Force check (mid-training W2 checkpoints):** median peak wrist force 9.7-13.3 N; 0-2 of 64 trips
above 17.6 N (where the strain cost starts), none of the W2_nostrain trips.

## First stranger test (`EV_v3_strangers1`, Dec 19 01:00)

8 robots (latest checkpoints at the time: W2 stackC 26M, nostrain 28M, stack2 26M, ent 26M,
line6 25M; scratch_s2 best 75M; RD noreader_s1 21M, reader_s1 20M), every ordered pair incl.
self, 128 T1 exam scenes each.

| Pairing | Success | Main failures |
|---|---|---|
| self | 87% | |
| stackC family among themselves (stackC, nostrain, RD x2) | 68% | stuck at the goal, crashes |
| different families (stackC family vs stack2, ent, line6) | 5.5% | crash 52%, wander 18%, stuck at the goal 18% |
| scratch_s2 with anyone else | 0% | evenly crash / wander / stuck at goal / grip loss |

- **Side habits:** the stackC family goes round the post on the left 93-99% of blocked trips;
  stack2 and ent on the right 97-98%; line6 both ways (56 right / 37 left), and line6 is the only
  cross-family partner that sometimes works with stackC (45/128).
- **But side is not the whole story:** scratch_s2 also goes left, and scores 0/1024 with the
  left-going stackC family. Different families also fail clear trips (9%).
- **Three failure phases:** a tug of war at the start (grip lost at ~3 s, 10% of the way, peak
  22 N; 7-15%); crashing into the post at ~9.5 s, before passing it, while still undecided about
  the side (~45%); reaching 95-99% of the way but never stopping together (~40%; a fresh robot
  with others never stands still at all).
- Note: under the root rule below, stackC, stack2 and ent all have root s1 (they share a night-1
  open-floor ancestor), yet stackC-stack2 scored 0/256. Shared distant ancestry does not make
  robots compatible; recent practice together does.

## Tools built on Dec 19 for the stranger study

- **Exact mirror** (`src/who_leads/envs/tidycarry/mirror.py`, `tests/test_tidycarry_mirror.py`):
  the arena reflected across its midline with mirrored actions gives mirrored observations at
  every decision of whole trips, including post and wall contact and tugs of war (wrist noise off:
  it is drawn in the world frame). A model run through the mirror keeps its skill (mirrored
  stackC with itself: 3/3 on a smoke test) and flips every side habit. Usable as
  `cross_eval.py NAME=mirror:MODEL` and in training as `--pool-mirror P`.
- **Scripted partners** (`src/who_leads/envs/tidycarry/partners.py`): easy (follows), firm (true
  goal, own side, stiff), wrong (a wrong spot), mild (gives up when resisted), changer (switches
  side once). Compliance, speed and side drawn per trip. Sanity on 32 exam scenes: firm + easy
  23-25 successes, two firm on the same side 24, on opposite sides 4 (they fight), two easy 0
  (nobody leads), mild vs firm 22 (the mild one gives way), wrong + easy 0. They are mirror
  symmetric (tested). Usable as `cross_eval.py NAME=script:STYLE` and in training as
  `--scripted STYLE[:W],... --scripted-lanes K`.
- **Held-out stranger rule** (`scripts/tidycarry/lineage.py`, `docs/unified-env/strangers.json`,
  `docs/unified-env/lineage_index.json`): a robot's root = the seed of the first run in its
  warm-start chain. Test roots s2, s6, s14, s15, s21, s22 may never be met in training (as warm
  start or practice partner, directly or through an ancestor); `train_ppo` refuses such a launch
  and writes `lineage.json` into every new run. `cross_eval` labels each pair "same root", "met",
  "strangers" or "scripted"; only "strangers" pairs measure never-met partners.

## Mirror and scripted-partner tests (Dec 19 15:20, train-root robots only)

Test-root robots were kept out of these diagnostics so they stay unseen until the final judging.

**Mirror test (`EV_v3_mirror1`, ws4)**: W2 stackC (goes left), stack2 and ent (go right), each also
through the mirror; every ordered pair, 128 T1.

| Pairing | Success | Main failures |
|---|---|---|
| self (incl. a mirrored robot with itself) | 92.7% | |
| different family, **same side** (e.g. mirrored stackC + stack2) | **0.2%** (2/1024) | stuck at the goal 54%, crash 19%, grip 17% |
| different family, opposite side | 0.0% | crash 57%, grip 20% |
| same robot, opposite side (X + mirrored X) | 5.3% (clear trips 20%) | crash 58% |
| stack2 + ent (both right, same root s1) | 0% | wander 39%, stuck at the goal 34% |

The mirror flips the side cleanly (stackCm goes right 100/102) and keeps the skill (117/128 with
itself). Matching the side does not make strangers work: it trades crashes at the post for failing
to stop together at the goal. So the families differ in at least two private conventions: the
side, and how to settle at the goal.

**Scripted-partner tests (`EV_v3_scripted1` ws7: W2 nospin, nostrain, spin02, ent006;
`EV_v3_scripted2` ws10: RD reader_s1/s2, noreader_s1/s2)**, both seats, 128 T1 each (256 trips per
robot and style):

| Partner | Success (8 robots) | What happens |
|---|---|---|
| easy (pure follower) | 0-10 / 256 | they cannot lead a follower: stuck at the goal, crash, wander. (Scripted firm + easy: 72-78%, so the follower can be led) |
| firm | 43-109 / 256 | success when the firm side matches the robot's habit (26-70 / 106) and almost never otherwise (1-15 / 98); on disagreement they crash or lose grip before the post: no yielding, no winning |
| mild (gives up when resisted) | 16-93 / 256 | same pattern; when the mild one gives up it becomes a follower, which they cannot lead |
| changer | 45-94 / 256 | |
| wrong | 0-7 / 256 | |

Reader and no-Reader robots behave the same (firm: 77-80 vs 74-82). Today's robots are co-leaders
that need a partner driving the same way with the same conventions: they can neither lead a
follower nor follow a leader. That is what practice with scripted partners and a pool has to teach.

## What is next (agreed Dec 19)

Focus: the stranger study (no T4/T8 for now).
1. Mirror test on the trained robots: mirrored stackC with stack2 and ent (all right-going), and
   mirrored stackC with stackC (opposite habits). Tells side habit from other conventions.
2. Scripted-partner test of the current robots: do they follow an easy-going partner's lead, give
   way to a firm one, insist against a wrong one?
3. Training (after 1-2): from stackC, practise with self + train-root robots (half mirrored) +
   scripted partners, with and without the Reader, 2 seeds each; judge only against test roots,
   the quiet hand and the pushing hand (after `EV_probecal`).
