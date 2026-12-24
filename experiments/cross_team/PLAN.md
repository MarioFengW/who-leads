# Cross-team follow-up: touch, reach and rigid partners

Written 2026-12-24, before any of these runs. No training. Lucas: `LG_W4c_s1`, `LG_G2_s1`,
`plain_stackC_24M`. Ryan: `P3S` (s72, s73, s78, s79), `S2IB` (s52, s53, s66, s67),
`B640x4` (s26, s27, "rigid").

Scenes: spec "eval" layout, **key 42** (never used by either line). Keys 0 and 4 (reserved by
Ryan) and 7 (the first cross-team read) are not touched. Both seat orders always.
Intervals: 95% bootstrap, 10,000 draws, resampling scenes and Ryan seeds together; differences
are paired by scene, seat order and seed. Lucas's policies have one seed each, so the intervals
do not cover his training variance.

## E1. Is the felt force needed? (T1, 32 scenes, W4c and G2 x P3S s72/s73 and S2IB s52/s53)

The wrist wrench each policy senses is replaced, in its own bar frame. Physics is unchanged.

| Condition | What the robot feels |
|---|---|
| `intact` | its real wrench |
| `mean_both` | a constant: the mean wrench of that seat over the intact trips |
| `swap_both` | the wrench recorded in the intact trip on the next scene (same statistics, wrong content) |
| `swap_lucas`, `swap_ryan` | the same swap for one robot only |

- Primary: success, `swap_both` minus `intact`.
- Needed: drop of at least 20 points and interval below 0. Not needed: whole interval within
  +-10 points. Otherwise inconclusive.
- Limit: a drop can mean lost coordination or lost protection of the 22 N grip. Outcomes and side
  choices are reported to tell them apart. The bar's motion stays visible in every condition.

## E2. Does 92-96% hold on new scenes, more seeds and other tasks? (T1, T4, T8, 32 scenes)

W4c and G2 x all eight adaptive seeds and both rigid seeds; plain x P3S s72/s73, S2IB s52/s53 and
both rigid seeds.

- Primary: pooled success of adaptive x adaptive, per task.
- The claim holds on a task if the lower end of the interval is at least 80%.
- Lucas's robots were trained on one-obstacle scenes, so T4 and T8 are outside their training.

## E3. Why does G2 do better than W4c with a rigid partner? (T1, 96 scenes, B640x4 s26/s27)

Natural side of a robot: the side of the post it takes in the same seat and scene with Lucas's
scripted `easy` follower. Conflict: the two natural sides differ. Trips without a side for either
robot are left out and counted.

- Primary: G2 minus W4c success, separately in conflict and in no-conflict scenes.
- Yielding explanation supported: the gap is larger in conflict scenes, with the interval of the
  difference of gaps above 0.
- Reported: share of conflict trips that go to the rigid robot's side, share of the first 4 s in
  which the two commanded velocities point more than 90 degrees apart, outcomes, time of failure.
