# FINDINGS: the arena trips of key 2026, from the recorded bar-centre paths

Worker report for the orchestrator. Folder: `~/agent-workbench/scratch/who-leads/orch/arena_deep/`
(`scripts/`, `tables/`, `figs/`, `CHECKS.md`, `figs/CAPTIONS.md`). All paths below are relative to it.

## How to read this file

- **Data.** 861 cells, 107,520 trips, key 2026. 14 robots under test (A = Ryan final `P5H_s72/73/78/79`,
  B = Lucas final `keep_s1..4`, C = Ryan control `B640x4_s26/27`, D = Lucas control `PLB_s1..4`) with
  each other and with 14 partners (Ryan's six scripts, Lucas's two scripts, two practice robots, four
  validation robots), 1 / 4 / 8 obstacles, 64 scenes, both seat orders. Three numbers separated by
  slashes are always 1 / 4 / 8 obstacles.
- **Status of the arena.** It is an extra comparison outside Lucas's registered plan. B and D come from
  the same root, so B with B, B with D and D with D are not zero-shot. The four `GB_s5x` robots are
  validation robots, and they are not the same in every task (4 / 2 / 3 of them, see `CHECKS.md` A).
- **What a trip file holds.** Outcome, time, touches, the last event (who touched what) and the bar
  centre every 0.2 s. No robot positions, no bar angle after the start, no actions, no forces.
- **"Front end".** The end of the bar that starts nearer the goal, when the bar starts roughly along
  the trip (cosine between the bar and the start-to-goal line above 0.3 in size: 53 / 49 / 48 of the 64
  scenes). Otherwise the bar starts "across" (11 / 15 / 16 scenes). This is the start pose only. Every
  scene is played in both seat orders, so each such scene is played once with either robot in front.
- **Each finding** has: the claim; (a) what the data show, with n and spread; (b) interpretation, marked
  as such; (c) what the bar-centre paths cannot tell and the traces can; the figure; the script and the
  output file; what would make the claim wrong.
- **Numbers.** None is typed from memory. Each is read from a table written by a script here; the two
  digests `tables/key_numbers.txt` (`14_key_numbers.py`) and `tables/findings_numbers.txt`
  (`17_findings_numbers.py`) list the quoted rows in one place. Intervals in square brackets are 95 %
  bootstrap intervals over scenes.
- **Wording.** For B and D this file describes the motion or says "went the partner's side". The names
  `R_leads`, `R_follows`, `R_insists` are the names of Ryan's scripted partners.

## Where the eight areas of the task are

| Area | Findings |
|---|---|
| 1 Integrity | `CHECKS.md` (all pass; one small oddity), finding 13 |
| 2 Per-trip measures | `tables/trips.csv` (one row per trip), findings 3 and 9 |
| 3 By pairing | findings 1, 9, 10, 12 |
| 4 Failures in depth | findings 2, 3, 5, 6 |
| 5 Sides and decisions | finding 7 |
| 6 Scenes | finding 8 |
| 7 Run-level oddities | findings 4 and 11 |
| 8 Path pictures | `figs/P1` to `P6`, finding 14 |

---

## 1. Which robot starts at the front end of the bar decides most of the outcome

**Claim.** In the same scene with the same two robots, swapping the seats changes the success rate by
18 to 37 points for A with B. A at the front end with B or D behind does as well as A with A; B or D at
the front end does much worse, whoever is behind.

**(a) Data.**

Success (%) by the design at the front end (rows) and at the rear end (columns), scenes with the bar
along the trip; `tables/front_rear_matrix.csv`:

| Front \ rear | A | B | C | D |
|---|---|---|---|---|
| **A** | 87 / 80 / 64 | 92 / 80 / 66 | 29 / 23 / 11 | 93 / 82 / 61 |
| **B** | 74 / 52 / 29 | 85 / 61 / 31 | 30 / 25 / 12 | 55 / 40 / 19 |
| **C** | 87 / 80 / 66 | 79 / 71 / 55 | 0 / 0 / 0 | 84 / 70 / 58 |
| **D** | 76 / 53 / 26 | 64 / 47 / 21 | 29 / 24 / 15 | 80 / 54 / 27 |

Same scenes, same robots, seats swapped (`tables/front_rear_paired.csv`; trips per seat order 848 / 784 /
768 for pairs among A, B, D and 424 / 392 / 384 for pairs with C; scenes 53 / 49 / 48):

| Pair | First design in front | Second design in front | Difference in points [95 %] | Scenes where the first / the second is better |
|---|---|---|---|---|
| A, B | 92.3 / 80.1 / 66.0 | 74.3 / 51.9 / 28.9 | +18.0 [12.5, 24.7] / +28.2 [19.0, 37.8] / +37.1 [28.0, 46.1] | 42 / 5, 35 / 11, 40 / 6 |
| A, D | 92.9 / 81.6 / 60.8 | 76.1 / 53.2 / 25.7 | +16.9 [11.2, 23.2] / +28.4 [19.4, 37.4] / +35.2 [25.5, 44.8] | 39 / 5, 34 / 9, 37 / 4 |
| B, D | 54.6 / 40.2 / 19.4 | 64.2 / 46.7 / 21.1 | -9.6 [-15.7, -3.5] / -6.5 [-12.6, -0.6] / -1.7 [-6.5, 3.4] | 14 / 30, 12 / 22, 13 / 19 |
| A, C | 29.3 / 23.0 / 11.2 | 87.3 / 79.9 / 65.9 | -58.0 [-66.5, -49.1] / -56.9 [-67.1, -46.2] / -54.7 [-64.3, -44.5] | 1 / 50, 2 / 47, 2 / 42 |
| B, C | 30.0 / 25.0 / 11.7 | 79.3 / 71.2 / 55.0 | -49.3 / -46.2 / -43.2 | 0 / 53, 1 / 45, 2 / 42 |
| C, D | 84.4 / 70.4 / 57.8 | 29.0 / 24.5 / 14.8 | +55.4 / +45.9 / +43.0 | 52 / 1, 43 / 2, 42 / 3 |

- A with B when the bar starts across: 83.2 / 64.0 / 35.4 % (n = 352 / 480 / 512).
- How the failures split for A with B (`tables/front_rear_classes.csv`): with A in front, collisions are
  1.7 / 9.6 / 20.4 % of the trips; with B in front 14.5 / 38.7 / 62.8 %. Time-outs and torn-loose bars
  differ little (time-outs 5.1 / 8.8 / 10.3 % against 7.4 / 7.4 / 4.7 %).
- Over all 28 partners (`tables/seat_effect.csv`; n = 5,088 / 4,312 / 4,416 trips per position for A, B
  and D): B succeeds in 47.6 / 34.5 / 17.9 % of its trips from the front end and 61.7 / 48.8 / 30.5 %
  from the rear end; D 38.2 / 29.4 / 14.0 % against 48.9 / 39.0 / 25.5 %; A 71.7 / 60.5 / 44.8 % against
  72.7 / 53.7 / 34.1 %; C 59.5 / 54.8 / 42.4 % against 28.1 / 24.2 / 14.0 %.
- End 0 against end 1 as such has no effect: the differences are between -3.0 and +4.4 points for
  every design and task, and every interval includes 0 (`tables/seat_effect.csv`).
- In a logit model of success on the scene, adding the design at the front end raises McFadden's R2
  from .050 / .108 / .137 to .072 / .153 / .232; scene + front x rear reaches .265 / .265 / .316
  (`tables/logit_blocks.csv`; 10,388 / 9,604 / 9,408 trips among the 14 robots, bar along the trip).

**(b) Interpretation.** The pooled A with B success (83 / 66 / 44 %) is the mean of two different
situations. With 8 obstacles the row of the matrix is nearly all that matters among A, B and D: 61 to 66 %
with A in front, 19 to 31 % with B in front, 21 to 27 % with D in front. That B or D behind A does at
least as well as A behind A (92 / 80 / 66 against 87 / 80 / 64) says the weak point of B and D is what
they do at the front end, not carrying with a stranger as such. Finding 2 shows what happens there.

**(c) Needs the traces.** Whether the robot that starts in front stays in front (bar yaw over time);
whether the front robot steers into the obstacle or is pushed (actions and wrist forces of both seats).

**Figures.** `figs/F01_front_rear_matrix.png`, `figs/F02_outcome_by_front.png`,
`figs/P1_T1_front_contrast_scene28.png`, `figs/P1_T4_front_contrast_scene38.png`,
`figs/P1_T8_front_contrast_scene5.png` (the three P1 scenes are the ones with the largest contrast, not
typical ones).

**Script and output.** `scripts/06_front_rear.py` -> `tables/front_rear_matrix.csv`,
`front_rear_classes.csv`, `front_rear_paired.csv`, `seat_effect.csv`; `scripts/08_scenes.py` ->
`tables/logit_blocks.csv`. Second count: `scripts/15_second_counts.py` (48 of 48 matrix cells equal; the
A with B split identical; the front rule agrees with "which end is nearer the goal" in 150 of 150 scenes).

**What would make it wrong.** If the pair often turned the bar round soon after the start, "front at
the start" would not be "front during the trip" (the traces settle this). If the seat order changed
something else than who is in front, the claim would be about that; the end 0 against end 1 check
argues against it.

---

## 2. Collisions are the front robot of B or D driving into an obstacle at full speed

**Claim.** A B or D robot that starts at the front end hits an obstacle in 9 / 29 / 50 % of its trips,
five to seven times as often as an A robot in the same position and about six times as often as the same
robot at the rear end, and this hardly depends on the partner's design. The bar is moving at cruising
speed when it happens.

**(a) Data.** Share of a robot's trips in which that robot itself hit an obstacle or wall, partners A,
B, C and D pooled (`tables/front_hit_rates.csv`; n = 2,968 / 2,744 / 2,688 robot-trips per cell):

| Robot | From the front end | From the rear end |
|---|---|---|
| B | 9.1 / 28.6 / 50.4 % (271, 786, 1,356 hits) | 1.4 / 4.8 / 7.9 % (43, 133, 213) |
| D | 8.5 / 28.0 / 50.2 % (253, 768, 1,349) | 1.9 / 5.1 / 6.1 % (56, 140, 165) |
| A | 1.8 / 4.2 / 9.6 % (53, 115, 257) | 0.07 / 2.0 / 3.8 % (2, 54, 101) |

- B from the front end by the partner's design: with A 13.8 / 32.5 / 55.2 %, with B 7.8 / 32.1 / 57.4 %,
  with D 8.8 / 32.6 / 60.6 % (n = 848 / 784 / 768 each).
- All 33,467 collisions (`tables/key_numbers.txt`): a robot hit an obstacle in 30,965, a robot hit an
  outer wall in 879, the bar hit an obstacle in 1,622, unknown 1.
- Where the obstacle was relative to the motion of the bar centre over the last second (collisions in
  which the bar moved more than 5 cm in that second, n = 31,946): ahead (within 60 degrees) 24,096,
  beside 6,569, behind 1,281.
- Mean bar speed over the last second before a collision: median 0.403 m/s (cap 0.5); above 0.35 m/s in
  69.2 % of the collisions.
- No slowing before the impact: mean bar speed of A with B collisions 0.387 m/s at 5.9 s before the end
  and 0.407 m/s at 0.1 s before (n = 998 to 1,519, all tasks pooled); B with B 0.370 and 0.405
  (`tables/event_aligned_speed.csv`).
- When and where (`tables/collision_where.csv`): A with B collisions happen at a median of 7.1 / 7.2 /
  8.0 s, after a median of 21 / 20 / 18 % of the route; B with B 5.2 / 7.0 / 7.8 s.

**A with B, who hit** (the count the orchestrator asked for; `tables/collision_who.csv`,
`tables/compare_arena_why.csv`):

| Obstacles | Collisions | A robot | B robot | The bar | Bar share | B's share of robot hits |
|---|---|---|---|---|---|---|
| 1 | 155 | 15 | 134 (121 obstacle, 13 wall) | 6 | 3.9 % | 90 % |
| 4 | 473 | 65 | 353 (351 obstacle, 2 wall) | 55 | 11.6 % | 84 % |
| 8 | 891 | 148 | 677 (673 obstacle, 4 wall) | 66 | 7.4 % | 82 % |

My count and `~/agent-workbench/scratch/who-leads/arena_why.py` **agree for all three tasks** (B robot
hitting an obstacle 121 / 351 / 673, A robot 15 / 65 / 148; details in `CHECKS.md` D). Of B's hits in A
with B, 117 / 255 / 424 came with B at the front end and 3 / 44 / 71 with B at the rear end (the rest
with the bar across).

**(b) Interpretation.** The collision failure of B and D is tied to the robot and to its position on
the bar, not to the stranger. It is the same rate with its own kind behind it. The pair does not stop
in front of the obstacle and fail to agree; the bar is travelling at about 0.4 m/s when the front robot
meets the obstacle.

**(c) Needs the traces.** Whether the front robot's own action steers at the obstacle or away from it
in the last seconds; whether the rear robot's force on the bar pushes the front robot on (wrist force
along the bar); how far the front robot's base is from the obstacle when the bar centre is still clear;
which of the two starts the turn.

**Figures.** `figs/F03_hit_rate_by_position.png`, `figs/F05_collision_when_where_speed.png`,
`figs/F06_speed_before_failure.png`, `figs/P4_typical_failures.png`.

**Script and output.** `scripts/05_failures.py` -> `tables/failures.csv`, `collision_who.csv`,
`collision_where.csv`; `scripts/06_front_rear.py` -> `tables/front_hit_rates.csv`;
`scripts/12_figs_motion.py` -> `tables/event_aligned_speed.csv`. A with B who-hit counted twice more
(`15_second_counts.py`, `arena_why.py`); the other hit rates were computed once.

**What would make it wrong.** `end_event` names the two bodies in contact; if the base named were not
the one at that end of the bar the attribution would flip (the arena README and `arena_why.py` use the
same mapping). "At full speed" is the bar centre's speed; the hitting base could move differently
(traces). The rule that ends a trip (closing speed of 0.15 m/s or more, or contact for more than 1 s)
means slow touches do not count as collisions at all.

---

## 3. A time-out is nearly always "got to the goal and did not settle"

**Claim.** 94 % of all time-outs end within 1 m of the goal. The pair is not stuck on the way; it
arrives and then creeps, circles or stands just outside the 0.25 m circle until the 45 s are over.

**(a) Data.** All 12,870 time-outs (`tables/timeout_totals.csv`):

| What the bar was doing when the time ran out | Trips | Share |
|---|---|---|
| Within 1 m of the goal, creeping or circling | 8,048 | 62.5 % |
| Within 1 m, standing still outside the 0.25 m circle | 2,698 | 21.0 % |
| Inside the circle at some time in the last 5 s but not at rest for 2 s | 1,372 | 10.7 % |
| Still gaining ground on the way | 387 | 3.0 % |
| Moving without gaining ground | 290 | 2.3 % |
| Standing still somewhere else | 68 | 0.5 % |
| Never left the start | 7 | 0.05 % |

- 12,118 of 12,870 end within 1 m of the goal (second count identical). 12,361 had the bar centre
  within 1 m at some time, 7,240 inside the 0.25 m circle at some time (`tables/key_numbers.txt`).
- "Got there" against "settled", 1 obstacle (`tables/reach_vs_settle.csv`):

| Pairing (n) | Came within 1 m | Was inside the circle | Success | Success among those within 1 m |
|---|---|---|---|---|
| A with A (768) | 91.3 % | 91.1 % | 85.0 % | 93.2 % |
| A with B (2,048) | 89.4 % | 86.6 % | 83.3 % | 93.2 % |
| B with B (768) | 90.4 % | 88.0 % | 86.1 % | 95.2 % |
| B with D (2,048) | 90.0 % | 84.2 % | 61.4 % | 68.3 % |
| A with `L_easy` (512) | 89.5 % | 30.3 % | 6.4 % | 7.2 % |
| B with `L_easy` (512) | 72.9 % | 65.2 % | 20.1 % | 27.6 % |
| D with `L_easy` (512) | 67.6 % | 54.3 % | 2.3 % | 3.5 % |
| A with `R_follows` (512) | 96.9 % | 87.5 % | 69.9 % | 72.2 % |
| B with `R_follows` (512) | 70.7 % | 62.1 % | 22.5 % | 31.8 % |
| D with validation robots (2,048) | 61.9 % | 47.7 % | 25.4 % | 41.0 % |

- A with A at 8 obstacles: 12.4 % of the trips time out (95 of 768; 55 of them standing still outside the
  circle), and 83.0 % of the arrivals settle (`tables/timeout_classes.csv`, `reach_vs_settle.csv`).

**(b) Interpretation.** The reading "time out = nobody takes the lead, or they circle" (in
`poster/ARENA_METRICS.md`, lines 65-66) needs a qualifier: the pair does get the bar to the goal; what
fails is coming to rest inside a 0.25 m circle for 2 s. The low scores with the purely following script
`L_easy` are a stopping problem, not a getting-there problem: A brings the bar within 1 m in 89.5 % of
those trips and succeeds in 6.4 %.

**(c) Needs the traces.** What each seat does at the goal: opposite pulls, one robot stopping while the
other keeps moving, or both stopping in places from which the bar centre cannot be inside the circle;
whether the bar keeps turning (yaw rate) while its centre stands still.

**Figures.** `figs/F04_timeouts_at_goal.png`, `figs/P3_T1_BD_goal_zoom.png`,
`figs/P4_typical_failures.png`.

**Script and output.** `scripts/05_failures.py` -> `tables/timeout_classes.csv`;
`scripts/14_key_numbers.py` -> `tables/timeout_totals.csv`, `reach_vs_settle.csv`. The 12,118 was counted
twice; the three sub-classes within 1 m were computed once and depend on my thresholds (last 5 s, 0.10 m
of path).

**What would make it wrong.** The 1 m radius is my choice. A pair that circles the goal at 0.9 m is
counted as "arrived", and one may call that failing to agree; but 7,240 of the time-outs had the bar
centre inside the 0.25 m circle itself at some time.

---

## 4. B with D: the gap between the keep runs is a settling problem at the goal

**Claim.** B with D reaches the goal as often as B with B (90 % of the trips at 1 obstacle) but ends in
a success much less often, and how much less depends on the keep run: keep_s1 settles in 97 % of its
arrivals, keep_s4 in 44 %.

**(a) Data.** 1 obstacle, B with D, 512 trips per keep run (`tables/bd_by_run.csv`,
`tables/bd_goal_phase.csv`):

| keep run | Success | Time-outs | Came within 1 m | Success among those |
|---|---|---|---|---|
| keep_s1 | 86.1 % (441) | 13 | 456 | 96.7 % |
| keep_s2 | 49.8 % (255) | 201 | 461 | 55.3 % |
| keep_s3 | 69.7 % (357) | 101 | 459 | 77.8 % |
| keep_s4 | 40.0 % (205) | 257 | 467 | 43.9 % |

- Collisions are the same for all four keep runs (47, 49, 48, 49); the whole gap is time-outs.
- The same keep runs with A settle in 98.2 / 95.8 / 91.0 / 88.2 % of their arrivals (1 obstacle).
- Of the 572 time-outs of B with D at 1 obstacle, 450 are creeping or circling within 1 m and 116 are
  standing still outside the circle (`tables/timeout_classes.csv`). In the time-outs the bar centre came
  as close as 0.10 to 0.31 m (medians per pair of runs) and ended 0.33 to 0.72 m away
  (`tables/bd_goal_phase.csv`): it gets to the circle and drifts off again.
- By D run the spread is smaller: 58.8 / 65.2 / 54.5 / 67.2 % success for PLB_s1..4.
- 4 and 8 obstacles: success 54.3 / 32.8 / 46.7 / 36.9 % and 20.5 / 10.7 / 22.1 / 18.6 % for keep_s1..4;
  time-outs 36 / 143 / 66 / 143 and 35 / 94 / 38 / 58 of 512.
- Seat order matters a little here too (finding 1): B in front 54.6 / 40.2 / 19.4 %, D in front
  64.2 / 46.7 / 21.1 %.

**(b) Interpretation.** B and D share a root, yet three of the four keep runs often cannot come to rest
together with D at the goal. This is a property of the keep run (with A too keep_s1 settles most often and
keep_s4 least often, far more weakly), and it is not about the route.

**(c) Needs the traces.** Each base's position and action in the goal phase of keep_s4 with D against
keep_s1 with D: who keeps moving, and whether the two stop at places that put the bar centre outside the
circle. The keep seat's guess head (what it expects the partner to do over the next second) in those
seconds.

**Figures.** `figs/F12_bd_settle_by_keep_run.png`, `figs/P3_T1_BD_goal_zoom.png`.

**Script and output.** `scripts/09_runs.py` -> `tables/bd_by_run.csv`, `bd_goal_phase.csv`. The four
settle shares were counted twice (`15_second_counts.py`).

**What would make it wrong.** Four runs is a small sample of training seeds; the ordering of the keep
runs could be chance in training. The description (arrive, do not settle) does not depend on that.

---

## 5. C at the rear end tears the bar loose; C with C never succeeds

**Claim.** With C at the rear end the bar is torn loose in 58 to 68 % of the trips whichever design
is in front; with C at the front end the same pairs succeed in 55 to 87 %. Two C robots tear it loose
within about 1.4 s.

**(a) Data.** (`tables/front_rear_classes.csv`, `tables/detach_summary.csv`)

- Share of trips ending with the bar torn loose, C at the rear end: behind A 66.5 / 59.2 / 63.0 %, behind
  B 64.2 / 61.0 / 67.7 %, behind D 65.6 / 58.4 / 63.0 %. C at the front end: 10.9 / 14.0 / 15.1 % (A
  behind), 17.7 / 21.4 / 25.0 % (B behind), 13.0 / 21.7 / 24.2 % (D behind). n = 424 / 392 / 384 each.
- C with C: 128 / 128 / 120 of 128 trips torn loose (the other 8 at 8 obstacles are collisions); median
  time 1.35 / 1.22 / 1.44 s; 93.8 / 93.0 / 86.7 % before 3 s.
- In A with B a torn-loose bar is rare (64 / 55 / 70 of 2,048 trips) and late (median 15.4 / 13.3 / 8.9 s).
  In A with A it is 47 / 31 / 57 of 768, early (median 3.8 / 3.3 / 5.0 s), and more common when the bar
  starts across (12.1 / 10.6 / 19.3 % against 4.9 / 2.0 / 3.5 % along).
- B with Ryan's leading scripts: the bar is torn loose in 56.6 / 55.9 / 60.4 % of the trips with `R_leads`
  and 33.0 / 32.4 / 38.1 % with `R_insists` (n = 512 each; A: 20.5 / 23.0 / 25.8 % and 0.6 / 2.9 / 6.3 %)
  (`tables/pairing_outcomes.csv`).
- Nothing sudden shows in the bar-centre path before the bar is torn loose: the direction of travel
  changes by a median of 2 to 11 degrees between the last two seconds and the speed changes by -0.03 to
  +0.05 m/s (medians per pairing).
- `detach:robot1` is named in 9,110 trips and `robot0` in 8,329. When both wrists pass the limit in the
  same substep the environment keeps the last one, so the name is biased to robot1 and is not evidence
  of which wrist failed.

**(b) Interpretation.** C is a robot that only works from the front end. The seat-order effect for
pairs with C is the largest in the arena (finding 1) and has a different cause from the one for B and
D: torn-loose bars, not collisions.

**(c) Needs the traces.** Which wrist really passes 22 N or 3.8 N·m first, and in which direction the
force is (along the bar = one pulls ahead or holds back; across = they turn against each other).

**Figures.** `figs/P2_T1_C_front_or_rear_scene0.png`, `figs/F02_outcome_by_front.png`,
`figs/F06_speed_before_failure.png`, `figs/P4_typical_failures.png`.

**Script and output.** `scripts/05_failures.py` -> `tables/detach_summary.csv`;
`scripts/06_front_rear.py` -> `tables/front_rear_classes.csv`; `scripts/04_pairings.py` ->
`tables/pairing_outcomes.csv`. Outcome counts were checked against `arena.csv`; the detach timing was
computed once.

**What would make it wrong.** Nothing in the counts. The "nothing sudden" statement is at a 0.2 s
sampling of the bar centre only; a jerk shorter than that, or a turn about the bar centre, is invisible.

---

## 6. Early collisions: the front robot of B or D, in a few scenes, into the first obstacle

**Claim.** 5 to 6 / 13 / 21 to 23 % of the trips of B and D pairs end in a collision before 6 s, against 0.5 /
3.3 / 4.3 % for A with A. With 1 obstacle these sit in a few scenes and the hitter is the B or D robot
at the front end in nearly every case.

**(a) Data.** Share of trips with a collision before 6 s (`tables/early_collisions.csv`):

| Pairing (trips per task) | Share of trips | Share of that pairing's collisions |
|---|---|---|
| A with A (768) | 0.5 / 3.3 / 4.3 % | 20 / 30 / 22 % |
| B with B (768) | 5.2 / 13.3 / 21.4 % | 59 / 37 / 31 % |
| D with D (768) | 6.4 / 13.4 / 22.8 % | 63 / 36 / 34 % |
| A with B (2,048) | 3.1 / 8.6 / 13.8 % | 41 / 37 / 32 % |
| A with D (2,048) | 3.9 / 8.3 / 12.7 % | 57 / 43 / 30 % |
| B with D (2,048) | 5.0 / 13.1 / 22.6 % | 53 / 36 / 33 % |

- 1 obstacle, all trips among A, B and D: 366 early collisions in 13 of the 64 scenes; scenes 0, 28, 34
  and 44 hold 271 of them (96, 75, 72, 28). The hitter was a D robot at the front end in 186, a B robot
  at the front end in 157, an A robot at the front end in 13, and a robot of a bar that started across
  in 10 (`tables/key_numbers.txt`).
- 4 and 8 obstacles: 914 early collisions in 31 scenes and 1,505 in 36 scenes; the eight worst scenes
  hold 650 and 787.
- Among early collisions of A, B, D pairs the hitter started at the front end in 100 % (1 obstacle), 84
  to 90 % (4) and 75 to 94 % (8).

**(b) Interpretation.** These are the same event as finding 2, in scenes where the first obstacle lies
close to the straight line: the pair sets off at speed and the front robot meets the obstacle within the
first two to three metres. Scene 28 (figure P1) is such a scene: A with A 12 of 12 succeed, B with B 1 of
12.

**(c) Needs the traces.** In scenes 0, 28, 34 and 44 at 1 obstacle: the front robot's action in the
first seconds (does it steer at all), and the rear robot's push.

**Figures.** `figs/P5_T1_early_collisions.png`, `figs/P1_T1_front_contrast_scene28.png`,
`figs/F05_collision_when_where_speed.png`.

**Script and output.** `scripts/05_failures.py` -> `tables/early_collisions.csv`;
`scripts/14_key_numbers.py` -> `tables/key_numbers.txt`. Computed once.

**What would make it wrong.** The 6 s limit is taken from the known summary's "first 2 to 6 s"; the
shares move with it, the concentration in few scenes does not.

---

## 7. Sides: the mixed pair passes on the side B's own pairs take, and almost always so when B is in front

**Claim.** In scenes where A's own pairs and B's own pairs pass an obstacle on different sides, the
mixed pair passes on A's own side in only 17 to 26 % of the trips. With B at the front end it passes on
B's own side in 96 / 97 / 70 %; with A at the front end it passes on A's own side in 30 / 26 / 24 %.

**(a) Data.** "Own side" of a run = the side its own-copy pair passed that decision in that scene.
(`tables/sides_conflict.csv`, `sides_shorter_own.csv`, `sides_classes.csv`)

| Pair | Trips where the two own sides differ | Of those, passed the decision | Passed on the first design's own side | First design in front: on its own side | Second design in front: on its own side |
|---|---|---|---|---|---|
| A, B | 654 / 246 / 132 | 590 / 198 / 106 | 19.5 / 16.7 / 26.4 % | 29.7 / 26.0 / 24.1 % (n 276 / 96 / 54) | 96.1 / 97.3 / 69.7 % (n 229 / 73 / 33) |
| A, D | 596 / 238 / 116 | 572 / 213 / 97 | 18.7 / 18.3 / 22.7 % | 33.2 / 30.3 / 30.2 % (n 256 / 99 / 43) | 97.7 / 95.5 / 82.9 % (n 259 / 88 / 35) |

- How often own sides differ at all, 1 obstacle: A run against B run 654 of 1,422 trips with an own side
  for both; A against A 178 of 532; B against B 54 of 560; B against D 108 of 1,464. B and D runs nearly
  always choose the same side as each other; A runs differ from each other in a third of the cases.
- When the mixed A, B pair did pass on A's own side it succeeded in 97.4 / 93.9 / 57.1 % of those trips.
- Outcome when own sides differ against when they agree, A with B: success 83.8 / 68.7 / 48.5 % against
  89.2 / 78.5 / 56.7 %; collisions 8.6 / 26.4 / 35.6 % against 2.7 / 9.8 / 28.5 %.
- Shorter side: own-copy pairs of A runs pass on the shorter side in 56 to 64 / 60 to 68 / 58 to 68 % of
  their decisions; B runs in 48 to 52 / 48 to 59 / 41 to 56 %; D runs in 49 to 57 / 46 to 53 / 44 to 53 %
  (per run 44 to 50 / 27 to 35 / 15 to 32 decisions).
- The side taken hardly goes with success: A with B succeeds in 93.0 / 83.6 / 64.1 % of the trips that
  passed on the shorter side and 90.9 / 82.5 / 60.4 % on the longer side.
- A pair rarely changes side on the approach: 0 to 6 % of the passed decisions for every pair of
  designs.
- With `R_insists` (which insists on the longer side) no trip passed on the other side. A failed to pass
  the decision in 17.8 / 21.1 / 23.9 % of the trips, B in 46.9 / 46.1 / 66.1 %; of those that passed, A
  succeeded in 97.9 / 89.3 / 67.1 % and B in 88.4 / 80.6 / 54.7 % (n = 416 / 304 / 280 trips with a
  choice).

**(b) Interpretation.** In a mixed pair the side is set by the B or D robot when it is in front, and
mostly also when it is behind: the pair went the side B's own pairs take in about four of five such
trips. Put the other way, A went the partner's side. B and D show no preference for the shorter side
(about half), A a mild one.

**(c) Needs the traces.** Who turns first before a decision (each seat's action and the bar's yaw
rate), and whether A's role estimate drops before the pair goes B's side.

**Figures.** `figs/F09_sides_whose_side.png`, `figs/P6_T1_whose_side_scene23.png`.

**Script and output.** `scripts/03_sides.py` -> `tables/decisions.csv`;
`scripts/07_sides_analysis.py` -> `tables/sides_conflict.csv`, `sides_classes.csv`,
`sides_shorter_own.csv`. The side rule reproduces `arena_sides.csv` (252 of 252 lines); the conflict
analysis itself was computed once.

**What would make it wrong.** "Own side" rests on one own-copy pair per run and scene (2 trips, the two
seat orders); where those two trips disagree the run has no own side for that decision and the trip is
left out (242 / 334 / 644 A with B trips). The outcome difference between "differ" and "agree" scenes is
between different scenes, so the scene may explain it.

---

## 8. Scenes: the scene explains little by itself; scene by pair and the seat order explain most

**Claim.** Of the variance of success among the 14 robots, the scene alone carries 6 / 15 / 16 %, the
pair of designs 9 / 5 / 6 %, and the seat order inside the same scene and the same two robots 45 / 42 /
42 %. No scene is impossible.

**(a) Data.** (`tables/variance_split.csv`, 11,648 trips per task, pairs of two different runs)

| Part | 1 | 4 | 8 obstacles |
|---|---|---|---|
| Scene | 6.0 % | 15.5 % | 16.2 % |
| Pair of runs (of which pair of designs) | 14.2 % (9.4) | 6.8 % (5.4) | 7.2 % (6.4) |
| Scene x pair of runs | 35.2 % | 35.6 % | 34.2 % |
| Seat order within the same scene and robots | 44.6 % | 42.1 % | 42.4 % |

- The last row is not noise alone: each cell has two trips (the two seat orders) and no repeat, so seat
  order and chance cannot be told apart there; but the design at the front end by itself adds 14.0 /
  13.0 / 14.4 % within the scene x design-pair cells (same table), and finding 1 shows its direction.
- Same scene, same two robots, seats swapped: the two outcomes differ in 30.1 / 42.6 / 48.4 % of the 1,024
  scene-pairs for A with B, 22.1 / 31.5 / 35.2 % for A with A (384), 18.0 / 17.2 / 19.3 % for B with B
  (384), 53.9 / 60.5 / 57.0 % for A with C (512) (`tables/seat_swap.csv`).
- Scene success among the 14 robots (`tables/scene_special.csv`): lowest 34.7 / 9.2 / 2.0 %, median 75.0 /
  65.1 / 32.7 %, highest 88.3 / 85.2 / 73.5 %. Scenes under 20 %: 0 / 4 / 16; over 80 %: 17 / 3 / 0.
- No scene has zero successes. Scenes where every own-copy pair of A, B and D succeeds: 23 / 8 / 1.
  Scenes where only A's own-copy pairs succeed: 2 (scenes 0 and 28) / 11 / 22. Scenes where no own-copy
  pair of A, B or D succeeds: 0 / 0 / 5 (8 obstacles: scenes 4, 22, 25, 29, 49). Scenes where only D's
  own-copy pairs succeed: 3, at 8 obstacles (23, 46, 59).
- What in a scene goes with success (`tables/scene_feature_corr.csv`, correlation over the 64 scenes):
  at 1 obstacle, how much the bar starts along the trip goes with lower success overall (-0.60), with
  higher success for A with A (+0.45) and lower for B with B (-0.34) and D with D (-0.53). At 4 obstacles
  the smallest clearance on the route goes with success for B with B (+0.31) and D with D (+0.30). At 8
  obstacles the number of obstacles near the straight line goes with failure (-0.29 overall).

**(b) Interpretation.** A scene is not hard or easy as such; it is hard for a given pair in a given
seat order. The scene-level picture fits findings 1 and 2: scenes that start with the bar pointing at
the goal are the ones where a B or D robot is put in front.

**(c) Needs the traces.** Nothing more for the split itself. Repeats of the same cell with a different
seed would be needed to separate seat order from chance exactly; the arena has none.

**Figures.** `figs/F10_scene_heatmap.png`, `figs/F11_variance_split.png`.

**Script and output.** `scripts/08_scenes.py` -> `tables/variance_split.csv`, `scene_success.csv`,
`scene_special.csv`, `scene_feature_corr.csv`, `logit_blocks.csv`; `scripts/14_key_numbers.py` ->
`tables/seat_swap.csv`. Computed once.

**What would make it wrong.** The split is a sum-of-squares split of a 0/1 outcome; the shares are
descriptive, not tests. With 64 scenes a correlation of about 0.25 in size is within what chance gives.

---

## 9. When they succeed, all pairs move alike; A pairs take a longer way round and arrive later

**Claim.** Successful trips of all pairings cruise at 0.39 to 0.41 m/s. Differences are small: A with A
travels 0.3 to 0.4 m further and arrives 1 to 3 s later than B with B; A with B lies between; B pairs
brush obstacles more often.

**(a) Data.** Same-scene comparisons of successful trips, mean difference over scenes with a success in
both pairings [95 %] (`tables/paired_moves.csv`):

| Measure | A with B minus A with A | A with B minus B with B | A with A minus B with B |
|---|---|---|---|
| Time to come within 1 m (s) | -0.5 [-0.9, -0.1] / -0.9 [-1.5, -0.3] / -1.3 [-2.2, -0.6] | +0.6 [0.2, 1.0] / +0.8 [0.4, 1.3] / +0.9 [0.1, 1.7] | +1.1 [0.6, 1.6] / +1.7 [1.0, 2.5] / +2.7 [1.6, 3.8] |
| Path length (m) | -0.25 [-0.30, -0.19] / -0.27 [-0.34, -0.19] / -0.32 [-0.41, -0.23] | +0.10 [0.05, 0.16] / +0.08 [0.02, 0.14] / +0.04 [-0.05, 0.13] | +0.35 [0.28, 0.42] / +0.32 [0.24, 0.41] / +0.43 [0.29, 0.57] |
| Total change of direction (degrees) | +50 [39, 60] / +27 [15, 40] / +8 [-9, 25] | +17 [11, 22] / +25 [18, 33] / +43 [31, 54] | -33 [-44, -23] / -2 [-16, 12] / +53 [29, 80] |
| Touches per trip | +0.15 [0.05, 0.27] / +0.09 [-0.12, 0.29] / +1.01 [0.30, 2.12] | -0.40 [-0.95, -0.05] / -0.95 [-1.82, -0.26] / -0.72 [-1.47, -0.11] | -0.55 [-1.19, -0.14] / -1.07 [-2.07, -0.30] / -1.06 [-1.93, -0.37] |

  Successful trips compared: A with B 1,706 / 1,342 / 910; A with A 653 / 579 / 467; B with B 661 / 476 /
  208 (fewer where a scene has no success in one pairing; scenes used 63 to 64 / 51 to 63 / 35 to 60).
- Median speed while moving: 0.409 (A with A), 0.411 (A with B), 0.409 (B with B) m/s at 1 obstacle, and
  between 0.389 and 0.408 for every pairing at 4 and 8 obstacles (`tables/pairing_measures.csv`).
- Median time of a success: 29.0 s (A with A), 27.1 s (A with B), 26.9 s (B with B) at 1 obstacle; of
  which coming within 1 m takes 23.6, 23.2 and 23.2 s.
- A pairs pick up speed sooner: mean bar speed 0.9 s after the start 0.366 m/s (A with A), 0.256 (B with
  B), 0.255 (D with D), 0.281 (A with B) (`tables/key_numbers.txt`).
- Touches in successful trips, mean per trip: B with B 0.39 / 0.86 / 0.65, A with B 0.15 / 0.21 / 0.46, A
  with A 0.02 / 0.20 / 0.02.

**(b) Interpretation.** There is no sign in the successful trips that strangers move more slowly or
more hesitantly than pairs of the same design. A with A's later arrival goes with its wider berth round
obstacles (longer path, fewer touches).

**(c) Needs the traces.** Clearance of each base to the obstacles (only the bar centre is known here);
whether the wider path of A is the front robot's choice.

**Figures.** `figs/F07_speed_over_progress.png`, `figs/F08_success_measures.png`.

**Script and output.** `scripts/04_pairings.py` -> `tables/pairing_measures.csv`, `paired_moves.csv`;
`scripts/12_figs_motion.py` -> `tables/speed_profiles.csv`. Computed once.

**What would make it wrong.** These compare only the trips that succeeded, so each pairing is seen on
its own survivors; the same-scene pairing removes the scene mix but not the selection inside a scene.

---

## 10. "Skill or teamwork", split by who starts in front

**Claim.** On scenes that both own-copy pairs can do, a mixed A, B pair fails in 7.7 / 13.1 / 17.0 % of
the trips with A at the front end and 19.2 / 24.9 / 29.7 % with B at the front end. The pooled figure
(13.5 / 19.6 / 24.4 %) hides the split.

**(a) Data.** (`tables/teamwork_by_front.csv`; a scene counts when the own-copy pairs of both runs
succeed in it)

| Pair | First design in front | Second design in front | Bar across | All |
|---|---|---|---|---|
| A, B | 7.7 / 13.1 / 17.0 % (n 646 / 429 / 165) | 19.2 / 24.9 / 29.7 % | 13.7 / 22.1 / 30.4 % (n 248 / 222 / 56) | 13.5 / 19.6 / 24.4 % (n 1,540 / 1,080 / 386) |
| A, D | 6.1 / 9.9 / 21.3 % (n 625 / 392 / 174) | 14.4 / 25.8 / 36.8 % | 24.4 / 20.0 / 63.6 % (n 238 / 180 / 44) | 12.5 / 18.3 / 32.9 % (n 1,488 / 964 / 392) |
| B, D | 39.2 / 39.4 / 45.5 % (n 687 / 381 / 154) | 30.0 / 26.2 / 44.2 % | 29.6 / 36.1 / 64.3 % | 33.6 / 33.6 / 47.1 % (n 1,702 / 992 / 350) |

- For comparison, two different runs of the same design on such scenes: A with A 12.3 / 15.4 / 16.3 %
  (n 546 / 488 / 306), B with B 6.8 / 7.1 / 13.4 % (n 666 / 434 / 142).

**(b) Interpretation.** With A in front, the mixed pair fails on these scenes no more often than two A
runs with each other (7.7 against 12.3 % at 1 obstacle). The "teamwork" share of the mixed pair's
failures is mostly the trips with B in front, and those are collisions (finding 2).

**(c) Needs the traces.** As in findings 1 and 2.

**Figure.** `figs/F02_outcome_by_front.png` (all scenes, not only the both-can scenes).

**Script and output.** `scripts/14_key_numbers.py` -> `tables/teamwork_by_front.csv`. The "all" column
equals the poster's `arena_stats.json` in 15 of 15 cells (`16_check_stats.py`); the split by front was
computed once.

**What would make it wrong.** "Both can" rests on 2 own-copy trips per run and scene; a run that
succeeds in a scene by luck puts a hard scene into the set.

---

## 11. Run-level oddities other than B with D

**Claim.** A few single runs differ from their siblings with one kind of partner by 20 points or more;
the largest are P5H_s79 with following partners and keep_s1 with D.

**(a) Data.** Success of each run, 1 obstacle unless said (`tables/run_outliers.csv`; 128 trips per run
and partner; the table lists every design x partner with the odd run and its distance from the mean of
its siblings):

- A with `R_follows`: P5H_s72 0.90, s73 0.71, s78 0.76, **s79 0.43** (-36 points); 4 obstacles 0.74 / 0.58 /
  0.58 / **0.35**. P5H_s79 is also the lowest with `GB_s50` (0.38 against 0.59 to 0.61) and with `GB_g31` at
  4 obstacles (0.34 against 0.46 to 0.59).
- B with D: **keep_s1 0.86** against 0.50 / 0.70 / 0.40 (finding 4).
- B with `GB_s55`: **keep_s1 0.41** against 0.23 / 0.19 / 0.09.
- B with `R_insists`: **keep_s1 0.34** against 0.54 / 0.55 / 0.54 (the one case where keep_s1 is the low
  one).
- B with `R_follows`: **keep_s2 0.07** against 0.35 / 0.26 / 0.22; B with `L_easy`: **keep_s2 0.05** against
  0.33 / 0.26 / 0.16.
- D with `GB_s53`: **PLB_s1 0.29** against 0.50 / 0.47 / 0.55.
- C: B640x4_s26 is 14 to 16 points below s27 with both practice robots.

**(b) Interpretation.** With 128 trips per cell a difference of 20 points between runs is far outside
what chance between equal runs gives (one standard error is about 4 points), so these are differences
between the trained runs. keep_s2's weakness with purely following partners and keep_s4's with D are
both settling failures (finding 3 and 4).

**(c) Needs the traces.** For P5H_s79 with `R_follows`: its role estimate against that of P5H_s72 with
the same partner in the same scenes.

**Figure.** `figs/F12_bd_settle_by_keep_run.png` (for B with D only).

**Script and output.** `scripts/09_runs.py` -> `tables/run_profiles.csv`, `run_outliers.csv`. Computed
once; the underlying counts equal `arena.csv`.

**What would make it wrong.** The list is the top of 252 design x partner x task rows, so some large
gaps are expected by selection; the ones above recur across tasks or partners, the others in the table
may not.

---

## 12. Scripted partners: where the front end matters, and what goes wrong

**Claim.** With a scripted partner that pushes on (`R_leads`, `L_firm`, `R_insists`), B does far better
when the script is at the front end; with the passive script the reverse holds. Even A does badly at the
front end when `R_leads` is behind it.

**(a) Data.** Success with the robot under test in front against the partner in front, same scenes
(`tables/front_rear_paired.csv`; 212 / 196 / 192 trips per seat order for one script, 848 / 392 / 576
for the validation robots):

| Pairing | Robot under test in front | Partner in front | Difference in points [95 %] |
|---|---|---|---|
| A with `R_leads` | 22.6 / 18.9 / 18.2 % | 66.5 / 58.2 / 58.9 % | -43.9 [-56.1, -31.1] / -39.3 [-52.6, -26.0] / -40.6 [-51.6, -29.2] |
| B with `R_leads` | 15.6 / 11.2 / 5.7 % | 34.9 / 34.2 / 27.6 % | -19.3 [-29.3, -9.9] / -23.0 [-32.7, -14.3] / -21.9 [-30.2, -14.1] |
| B with `L_firm` | 58.0 / 32.7 / 9.9 % | 90.6 / 59.7 / 24.5 % | -32.6 [-42.0, -23.6] / -27.0 [-36.2, -18.4] / -14.6 [-21.9, -7.8] |
| A with `L_firm` | 90.1 / 58.2 / 21.9 % | 84.0 / 49.0 / 20.3 % | +6.1 [0.0, 12.3] / +9.2 [-1.0, 19.9] / +1.6 [-2.6, 6.3] |
| B with `R_insists` | 37.3 / 28.1 / 16.7 % | 63.2 / 63.3 / 42.7 % | -25.9 [-34.9, -17.0] / -35.2 [-44.4, -26.0] / -26.0 [-33.9, -18.2] |
| A with `R_insists` | 89.6 / 79.1 / 64.1 % | 80.2 / 74.0 / 61.5 % | +9.4 [-0.9, 19.8] / +5.1 [-7.7, 17.9] / +2.6 [-8.3, 13.0] |
| B with `R_passive` | 58.5 / 41.8 / 19.8 % | 24.5 / 15.8 / 6.8 % | +34.0 [25.9, 42.0] / +26.0 [17.4, 34.7] / +13.0 [4.7, 21.9] |
| B with validation robots | 40.6 / 34.2 / 17.2 % | 58.8 / 41.3 / 19.3 % | -18.3 [-23.7, -12.5] / -7.1 [-14.5, -0.5] / -2.1 [-8.0, 3.7] |
| A with validation robots | 65.0 / 47.7 / 31.1 % | 68.3 / 35.7 / 19.6 % | -3.3 [-9.0, 2.4] / +12.0 [2.0, 21.4] / +11.5 [3.5, 18.8] |

- How the pairings end overall is in `tables/pairing_outcomes.csv` (finding 3 for the following scripts,
  finding 5 for torn-loose bars with the leading scripts).

**(b) Interpretation.** `R_leads` is a script that works from the front end; put behind any robot it
mostly fails. B at the front end is worse than the partner at the front end with every partner that
moves on by itself, including the validation robots at 1 obstacle, and better only with the partner that
does not move by itself.

**(c) Needs the traces.** A's role estimate when `R_leads` is in front against behind; what B does with
`R_passive` behind it (it then has no push from behind: does it still hit?).

**Figure.** None of its own; `figs/F03_hit_rate_by_position.png` covers the design partners only.

**Script and output.** `scripts/06_front_rear.py` -> `tables/front_rear_paired.csv`. Computed once.

**What would make it wrong.** Per script there are 4 runs x 53 scenes per seat order; the intervals are
over scenes and treat the four runs as one design.

---

## 13. Integrity (area 1)

**Claim.** The 861 trip files are complete, unchanged and consistent with the published summary files.

**(a) Data.** All in `CHECKS.md`: 861 files, every sha256 equals `SHA256SUMS.txt`; 107,520 trips; one
header; outcomes recount equal to `arena.csv` in 2,226 of 2,226 lines; sides recount equal to
`arena_sides.csv` in 252 of 252 lines; path lengths, start points, seeds, time-out durations and success
end points all consistent; highest recorded speed 0.5056 m/s. One oddity: 5 trips whose last event is a
`touch:` although the outcome is a detach (4) or a collision (1), so for that 1 collision the hitter is
unknown.

**Script and output.** `scripts/02_trips.py` -> `tables/checks_02.json`; `scripts/03_sides.py` ->
`tables/checks_03.json`; `scripts/15_second_counts.py` -> `tables/checks_15.json`;
`scripts/16_check_stats.py` -> `tables/checks_16.json`.

---

## 14. Path pictures (area 8)

| Picture | What it shows | Why this scene |
|---|---|---|
| `figs/P1_T1_front_contrast_scene28.png`, `P1_T4_…scene38.png`, `P1_T8_…scene5.png` | A with A, A with B (A in front), A with B (B in front), B with B, same scene. Scene 28: 15 of 16 succeed with A in front, 0 of 16 with B in front | largest difference between the two seat orders (0.94 in each task) |
| `figs/P2_T1_C_front_or_rear_scene0.png` | A with C: 8 of 8 succeed with C in front, 0 of 8 with A in front (all torn loose); C with C 0 of 4 | largest such difference |
| `figs/P3_T1_BD_goal_zoom.png` | B with D, the last metre: keep_s4 (top) against keep_s1 (bottom) with the same D runs | the four scenes with the most keep_s4 time-outs |
| `figs/P4_typical_failures.png` | one panel per pairing: the scene with the most failures of that pairing's commonest kind | by count |
| `figs/P5_T1_early_collisions.png` | scenes 0, 28, 34, 44: collisions before 6 s and who hit | the four scenes with the most |
| `figs/P6_T1_whose_side_scene23.png` | A's own pairs pass on one side, B's on the other; the mixed pair by who is in front | one decision, clean split of own sides |

The scene choices are recorded in `tables/path_fig_choices.csv`. They are chosen as the clearest cases,
so they illustrate a finding and do not measure it.

**Script.** `scripts/13_figs_paths.py`.

---

## Against the known summary (`poster/ARENA_METRICS.md`, `poster/share/arena_conclusions_group8_1227.pdf`)

Nothing in the published counts is contradicted: `arena.csv`, `arena_sides.csv` and the poster's
`arena_stats.json` are reproduced exactly. Three readings need a qualifier:

1. **"Time out (nobody takes the lead or they circle)"** (`ARENA_METRICS.md`, lines 65-66). 94 % of the
   time-outs end within 1 m of the goal and 7,240 of 12,870 were inside the goal circle at some time.
   They are failures to come to rest at the goal, not failures to get going (finding 3).
2. **A with B as one number.** 83 / 66 / 44 % is the mean of 92 / 80 / 66 % (A in front) and 74 / 52 / 29 %
   (B in front) plus the across scenes. The same holds for the "skill or teamwork" share (finding 10).
3. **The purely following script `L_easy` as a shared weak spot.** True for the score, but with A the
   pair brings the bar within 1 m in 89.5 % of the trips at 1 obstacle and then does not settle; for B it
   is 72.9 % (finding 3). It is a stopping weakness.

The other session's who-hit count is confirmed (finding 2, `CHECKS.md` D).

## What the bar-centre paths cannot tell, and what I will look at in the traces

The traces (one `.npz` per cell: bar pose and rates, both bases' poses and rates, each seat's action,
each wrist's force vector and the peak force and moment, the heads; reader `role_trace.load`) allow the
following, in this order of importance. Each item names the finding it would confirm or overturn.

1. **Does the robot that starts in front stay in front?** Bar yaw against the direction of travel over
   time, per pairing and seat order: share of trips and of time with the start-front robot ahead.
   (Findings 1, 2, 6; if pairs turn round early, "front" must be redefined from the trace.)
2. **The last 3 s before a collision, B or D in front.** For both seats: the action (forward, sideways,
   turn), the base's speed towards the obstacle, the wrist force along the bar. Question: does the front
   robot steer at or past the obstacle, and is it pushed by the rear robot (force along the bar pointing
   forward at the front wrist)? Compare A in front in the same scenes. (Finding 2.)
3. **The same for the early collisions** in scenes 0, 28, 34, 44 at 1 obstacle, from t = 0. (Finding 6.)
4. **The goal phase of time-outs.** From first coming within 1 m to the end: each base's distance to its
   own resting place, both actions, wrist forces along the bar (opposite signs = pulling against each
   other), bar yaw rate. Classes to tell apart: opposite pulls; one stops and one keeps moving; both stop
   with the centre outside the circle. Cases: B with D by keep run (keep_s4 against keep_s1), A and B
   with `L_easy` and `R_follows`, A with A at 8 obstacles, D with the validation robots. (Findings 3, 4.)
5. **Why C at the rear end tears the bar loose.** Peak |F| and |M| of each wrist over the last second,
   and the direction of the force vector relative to the bar; which wrist passes the limit first. The
   same for B with `R_leads` and for A with A started across. (Finding 5.) Note the traces hold the force
   vector but only the size of the moment.
6. **Who turns first before a decision.** Time of the first sideways or turning action of each seat
   before a passed decision, in the scenes where own sides differ; against which side was taken.
   (Finding 7.)
7. **A's role estimate** (an estimate of the authority label of its training partner, nothing more):
   level and course over the trip when B is in front against behind, by outcome; next to partners whose
   label is known (`R_leads`, `R_follows`, `R_passive`, `R_insists`) and to the other A; and whether it
   agrees with what the forces and actions show (who pushes first, who changes direction first, who is
   dragged). P5H_s79 against P5H_s72 with `R_follows`. C's role head is all zero and is left out.
   (Findings 1, 7, 11, 12.)
8. **The keep seat's guess head** (what it expects the partner to do over the next second; it never acts
   on it): its error against what the partner then did, in front against behind and in the goal phase
   with D. (Findings 2, 4.)
9. **Replay pictures** of the P1, P2 and P3 scenes with both bases and the bar drawn at a few instants,
   using the scenes stored in the `.npz`.

## What I could not do

- Anything that needs robot positions, the bar's angle after the start, actions or forces (the list
  above). In particular "front" is the start pose only, and "the robot that hit" comes from the
  `end_event` name, not from a position.
- Tell seat order from chance exactly: each cell has one trip per scene and seat order, no repeat with
  another seed (finding 8).
- Say which wrist failed when the bar was torn loose (finding 5).
- No trip was replayed and nothing was simulated, as required.

## Counted twice, and computed once

Counted twice with separate code or against an outside file: the file integrity and all outcome counts
(`arena.csv`); the sides (`arena_sides.csv`); the front x rear matrix and the A with B split by front;
the front rule itself; A with B who-hit (three counts); time-outs ending within 1 m; B with D settling
by keep run; design-pair outcomes and the "skill or teamwork" totals (`arena_stats.json`).

Computed once: the movement measures and their same-scene comparisons; the time-out sub-classes; the
position of the obstacle relative to the motion and the speeds before a failure; the detach timing; hit
rates for pairs other than A with B; early collisions; the side-conflict analysis; the variance split,
the logit models and the scene correlations; the run oddities other than B with D; the comparisons with
scripted partners; the split of "skill or teamwork" by front.

---

## Part 2: the trace items (added after the three trace stages arrived)

No number is written here. Each item's numbers are computed by its script from the trace stage folders
(`~/agent-workbench/scratch/who-leads/orch/role_trace_2026/stage1..3`, read only) and are read from the output tables by
`report/make_report.py`; the text with the numbers is in the report's second part (sections T1 to T9). All nine items are exploratory
(looked at after the results were opened). Every script's first line is its run command; `scripts/tracelib.py` holds the shared reader
and definitions. A script given no folder reads stage 1 (21, 22, 24, 27) or every `stage*` folder (23, 25, 26, 28).

| Item | Question | Script | Output tables (`tables/`) | Stages | Counted |
|---|---|---|---|---|---|
| T1 | Does the robot that starts at the front end stay in front? | `21_trace_front.py` | `tr_front.csv`, `tr_front_trips.csv`, `tr_front_check.json` | 1 | twice (orchestrator: `verify_deep/stays_front.py`, another measure) |
| T2 | What do both seats do in the 3 s before a collision; the same pair with the seats swapped | `22_trace_precollision.py` | `tr_precol.csv`, `tr_precol_swap.csv`, `tr_precol_course.csv`, `tr_pass_clearance.csv`, `tr_precol_trips.csv` | 1 | once |
| T3 | A's role estimate by partner, seat and outcome; the scale from the scripted partners | `23_trace_role.py` | `tr_role.csv`, `tr_role_course.csv`, `tr_role_seats.csv`, `tr_role_by_partner.csv`, `tr_role_rows.csv` | 1 to 3 (the report uses the rows of stages 1 and 2) | twice (orchestrator: `verify_deep/role_scale.py`) |
| T4 | Early collisions from second 0, against the other trips on the same scenes | `24_trace_early.py` | `tr_early.csv`, `tr_early_compare.csv`, `tr_early_scenes.csv`, `tr_early_trips.csv` | 1 | once |
| T5 | The goal phase: who still asks to move, where the bar first stands still (B against D with the validation robots; A with L_easy; time-outs) | `25_trace_goal.py` | `tr_goal.csv`, `tr_goal_rings.csv`, `tr_goal_seats.csv`, `tr_goal_course.csv` | 1 to 3 | once |
| T6 | Trips torn loose, above all with C at the rear: which grip, which limit | `26_trace_detach.py` | `tr_detach.csv`, `tr_detach_course.csv`, `tr_detach_trips.csv` | 1 to 3 | once |
| T7 | Who changes direction first (lead and lag of the sideways asks; the side taken at the first obstacle) | `27_trace_turn.py` | `tr_turn_xcorr.csv`, `tr_turn_side.csv`, `tr_turn_follow.csv`, `tr_turn_trips.csv` | 1 | once |
| T8 | How good is B's guess head | `28_trace_guess.py` | `tr_guess.csv`, `tr_guess_by_position.csv` | 1 to 3 | once |
| T9 | Replay pictures with both bases and the bar | `report/make_figs_trace2.py` (reads stage 1 and `path_fig_choices.csv`) | figure `report/figs/T9_replay_pictures.png` | 1 | pictures of single trips, not a count |

Things to know when reading these tables:

- The robots of Lucas (B, D, the practice and validation robots) give actions that jump between the two ends of the range from one
  decision to the next. A single row's "asked speed" therefore says little; `25_trace_goal.py` also gives means over 2 s blocks
  (`steady_*`) and means over many rows by distance ring.
- The trace does not store why a grip let go. `26_trace_detach.py` reads it from the last row (peak wrist force above the limit, else the
  base turned more than 115 degrees against the bar: the env's third rule, the arm's reach of 120 degrees).
- In `25_trace_goal.py` "arrived" means: the trip ends in success or time-out and spends at least 2 s within 1 m of the goal. This is
  narrower than "came within 1 m" used in Part 1 and on the poster (trips that collide or are torn loose after arriving are left out).
- `tr_turn_follow.csv` (the bar's sideways motion regressed on the two asks) cannot be read as "whose ask the bar follows" when one
  of the two is a robot of Lucas: the jumping part of its action does not move the bar, and its steady part goes to the other robot's
  weight when the two agree.
- The role read-out (T3) stays off the poster by the orchestrator's decision.
