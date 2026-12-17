# Stage 0 findings (Dec 18, 03:30): can the robot body carry?

Four runs, one seed each (debug evidence, not claims). Every test trip replayed and classified with
`scripts/tidycarry/analyze_run.py` (64 held-out trips per run).

| Run | Test result | Scenarios |
|---|---|---|
| `TC_c_short_s0` swivel wrist, 1-3 m | 62/64 | 62 success, 2 stopped just outside the goal circle (0.30, 0.38 m) |
| `TC_b_short_s0` slow-turn wrist, 1-3 m | 60/64 | 60 success, 4 stopped just outside (0.27-0.38 m) |
| `TC_c_long_s0` swivel wrist, 3-7 m | 3/64 | **54 reached the goal but circled it**, 4 grip lost, 3 wandering |
| `TC_c_T1_s0` swivel wrist, T1 | 0/64 | **45 grip lost after a robot hit the post**, 9 circled the goal, 10 wandering |

![training curves](curves.png)

## What happens, scenario by scenario

1. **Short trips work, but slowly.** Speed decays as the bar nears the goal (median 20 s for 1-3 m;
   0.13 m/s while moving). Failures park 0.3-0.4 m from the goal and jitter there.
   ![short](short_paths.png)
2. **Long trips: arrive fast, then circle.** Drive at about 0.45 m/s, reach the goal in 12-15 s,
   then orbit it while spinning the bar (about 900 degrees per trip; distance swings 0.1-0.6 m), never
   stopping for 2 s. In training, success **peaked at 53% around 3M and fell to 5% by 8M** (learned,
   then lost). Likely cause: the "near the goal" reward (+0.02 per step inside the circle) pays for
   circling, at any speed; success needs a stop it no longer finds.
   ![long](long_paths.png)
3. **T1: drive into the post, grip lets go.** 45/64 trips: a robot body hits the post at about
   0.38 m/s (41 of 45 bumped first), the other keeps pushing, the pull passes 22 N (all 45 are
   force, none twist). Median 5 s, 23% of the way. Early heading is off by 59 degrees (11-19 on an
   empty floor). The pair often carries the bar broadside (sideways), which makes it 2 m wide.
   Blocked trips that got past the post all went **right** (17 right, 0 left): a side habit already.
   The bump cost was only 0.05 per step in this run.
   ![T1](t1_paths.png)

## What to change next (one change per run)

- Pay "near the goal" only when the bar is stopped (or drop it), on long trips.
- Short-to-long trip ramp, so the stopping skill carries over.
- T1 with the new bump cost (0.2) plus the fix that wins above.
