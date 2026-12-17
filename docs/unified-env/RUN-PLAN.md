# Run plan on the shared simulator (proposal, Dec 18)

## The goal we are serving

Two robots carry a bar without talking. With a partner they never practised with, they fail
because nobody knows **who decides**. Two ways it breaks:

1. **Nobody gives way** (both insist). Guess: practising with one fixed partner makes a robot
   stubborn; practising with partners who sometimes lead and sometimes follow keeps it flexible.
2. **Both pick differently** (a tie: left or right of a post). Guess: giving way does not fix a
   tie; breaking the symmetry does (mirrored practice, or assigned leader/follower roles).

Everything below is chosen to answer one of these, in the shared simulator, with numbers we can
compare across the team. Maze is set aside for now (tasks: empty floor, T1, T4, T8).

## What past runs taught us (and how it shapes this plan)

- **Strangers often cannot carry at all**, before any side choice (One-Post: 49% with own
  partner, 17% with strangers; 84-89% of stranger trips never reached the post). So the first
  question in the new simulator is not "who leads" but "can strangers carry together at all".
- **The side habit is real and causal on the Pillar task** (95% with own partner, 11% across
  teams; every team had one habitual side; mirroring one partner fixed opposite-habit pairs).
  This is our strongest evidence for problem 2, and we want to see it again here.
- **Robots trained from the same random start share habits** (same start number: 61% together,
  different: about 20%). So "strangers" must come from starting numbers the learner never saw.
- **Practising with a pool of partners roughly doubled stranger success** (40-49% vs 20-25%)
  but missed the 50% bar. It is the best candidate recipe we have, not a proven one.
- **The secret-waypoint idea failed**: the reward came 300-400 decisions after the side choice,
  too late for the robot to connect them. Any "private information" test must first show, cheaply,
  that the information changes what the holder does.
- **How we run experiments**: write the guess and the stop rule before a run; one training seed
  only for debugging; claims need 2+ seeds and 128 test trips on the same scenes, both seat
  orders; look at replays of failed runs before changing anything; loose stop rules for training,
  comparative rules for comparisons.

## Stage 0: can the real-size robot body learn at all? (running now)

| Run | What | Why |
|---|---|---|
| `TC_c_short_s0` | swivel wrist, empty floor, 1-3 m | does the chosen wrist (c) learn the basic carry? |
| `TC_b_short_s0` | slow-turn wrist (b), same | control in the same trainer |
| `TC_c_long_s0` | swivel wrist, empty floor, 3-7 m | the earlier pilot failed long trips (~10%) |
| `TC_c_T1_s0` | swivel wrist, real task T1 | first look at the real task |

Decision after Stage 0: if c learns short trips, keep c. If long trips or T1 stall, look at the
replays first (stuck at walls? never stops at the goal? grips let go when turning?), then fix the
recipe (for example a short-to-long trip ramp) before Stage 1.

## Stage 1: can strangers carry together? (the first gate; needed for the poster)

- **Train**: the best Stage 0 recipe on T1 (plus a share of empty trips if needed), **6 seeds**
  (`TC_base_s1..s6`), 10M each. Two hosts' worth, about 1 hour per run.
- **Test**: every pair of the 6 robots (each with itself and with each other), both seat orders,
  the fixed 128-scene T1 test set (102 blocked, 26 clear).
- **Report**: own-partner vs stranger success and clean success, split into blocked and clear
  trips; where failures happen (before the post, at the post, at the goal); detach and bumps.
- **Guess**: own-partner high, stranger clearly lower, and the drop mostly on blocked trips (side
  choice). **If** strangers fail on clear trips too, the problem is basic carrying with a stranger
  (as on One-Post), and Stage 2 comes before any side-choice study.

## Stage 2: does practising with varied partners help? (problem 1)

- **Train** from one Stage 1 robot, three arms with the same budget, 2 seeds each:
  1. `TC_fix`: keep practising with itself (fixed partner);
  2. `TC_pool`: practise with a pool of frozen Stage 1 robots plus scripted partners that are
     sometimes firm, sometimes yielding (firmness lives only in the partners, never in the input);
  3. `TC_shove`: like 1, plus random shoves to the bar (control: is it just "seeing more
     situations"?).
- **Test**: (a) the "who leads" check with the scripted pushing hand at several points during
  practice: does the robot keep its way with a quiet partner and give way to a pushy one?
  (b) stranger success against held-out Stage 1 robots.
- **Guess**: arm 1 gets more stubborn over time; arm 2 stays flexible and does best with
  strangers; arm 3 in between. If arm 3 matches arm 2, the gain is coverage, not partner variety.
- **Needed first**: recalibrate the pushing hand for the swivel wrist (`EV_probecal`). With the
  swivel wrist the bar pivots at the robot's wrist, so even a stubborn robot keeps only about half
  its direction under a 1 N push (it was 0.80 with the slow-turn wrist). Make the hand hold its end
  more like a real wrist, then confirm the stubborn and the follower test robots separate clearly.

## Stage 3: can we break the left/right tie? (problem 2)

- **Scenes**: T1 with the post exactly on the line (true tie) vs no post. Add a tie-scene test set.
- **Train**, 2 seeds each, 10M:
  1. `TC_tie_plain`: plain (Stage 1 recipe);
  2. `TC_tie_mirror`: mirrored practice (each trip also seen left-right reflected; the earlier
     mirror trick did not fix direction-specific failures, so check the reflection of
     observation, action and physics together first);
  3. `TC_tie_role`: assigned roles (one seat is told "you lead"; test both seat orders).
- **Test**: strangers from different arms and seeds on tie scenes: do they pick the same side,
  how fast, and how often do they get stuck or crash.
- **Guess** (from the Pillar results): plain robots have side habits and strangers mismatch;
  mirrored and role-based robots agree more often. **And**: a robot that gives way well (Stage 2)
  does not by itself solve the tie. If it does, the two problems share one fix.

## Later, if time allows

- **Reading the partner through the bar** (the "Read-and-Insist" brain): add memory of recent
  bar motion and wrist force; train in the Stage 2 pool. Test whether it reads a firm partner
  faster.
- **Private information** (rethought waypoint): first a cheap test that one robot's private goal
  changes its own action within a few seconds; only then pair it with a partner.
- **T4 / T8** with the best recipe, and a keyboard-driven human partner for the Dec 28 demo.

## Order and time

| When | What |
|---|---|
| Dec 18 (now) | Stage 0 results, replays; pick recipe |
| Dec 18-19 | Stage 1 training (6 seeds) and the stranger matrix; `EV_probecal` |
| Dec 19-21 | Stage 3 (strongest prior evidence, clearest poster story); Stage 2 if hosts allow |
| Dec 21 | poster (soft deadline): Stage 1 stranger gap + whatever of Stage 2/3 is done |
| Dec 22-27 | finish Stage 2/3 with 2+ seeds; demo build (replays, 3D view, keyboard partner) |
| Dec 28 | demo |

Compute: about 10 cores per run, at most 2 new runs per host, 6 hosts, so up to about 12 runs at
once; a 10M run takes about 1 hour.
