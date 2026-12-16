# Post Floor + Waypoint: build plan (approved by the user, Dec 17 2026 ~03:00 Taipei)

Names are temporary (user: "normal names for now, subject to change"). Task = **Post Floor** (`--task postfloor`);
private-waypoint feature = **Waypoint** (`--waypoint`). Direction and design decisions: `../../DIRECTION.md`.
Prior-work check: `../../findings/paint-overlap.md` (PAINT already shows "intent read through the object"; our claim
is "who leads when nobody is assigned: whoever knows more").

Scene numbers were picked with the user using a clickable prototype (scene designer, chat scratch file
`new-task-scenes-b72c.html`); its checks on 4,000 random trips: exactly 80% post-in-the-way, carry time at
0.3 m/s median 16 s / longest 24 s, at 0.2 m/s median 25 s / longest 37 s.

## Numbers (user, Dec 17)
| | One-Post (old) | Post Floor (new) |
|---|---|---|
| Floor (inner wall faces) | 8 x 8 m | 10 x 10 m |
| Start/goal from walls | >= 1.0 m | >= 1.0 m |
| Trip (straight start-goal) | 1–5 m | 3–7 m |
| Post radius | 0.25–0.45 m | 0.4–0.8 m |
| Post in the way (BLOCKED) | 50% (75% at end of ramp in recent recipes) | 80% from the start |
| Post from start / goal (centre) | >= r + 0.75 m | >= max(1.5 m, r + 0.75 m) |
| Post edge to wall | >= 1.4 m | >= 1.4 m |
| Top speed | 0.45 m/s | 0.45 m/s (unchanged) |
| Time limit | 32 s (800 decisions) | 40 s (1000 decisions) |
| Decision rate | 25 Hz | 25 Hz (unchanged) |
At least one obstacle always (user: "at least 1 obstacle to make it meaningful"). CLEAR trips (20%) are trained on
and tested; the main score uses BLOCKED trips.

## Stages
1. **Post Floor task.** Numbers above. Walls can move per trip (code support now; varied floors turned on later).
   Input layout reserves room for up to 5 obstacles. One-Post stays bit-identical (bitwise harness must print
   BITWISE OK). Tests: scene numbers, bitwise.
2. **Symmetric brain + goal-line view.** Lift the `--symmetric` x `--post-goal-frame` refusal; exact mirror test
   (mirrored scene + mirrored actions -> mirrored inputs; policy equivariance on real inputs incl. the goal-line slot).
3. **Waypoint.** Obstacle slot 6 (inputs 102–110): [1, 0, ahead, sideways, 0, ...] in the holder's goal-line frame
   (origin Bar centre, x toward goal; sideways flips under the mirror). Pinned normalisation (no waypoint = exactly 0).
   Spot beside the post: sideways r + 0.5..0.9 m from the post centre on a random side, +-0.3 m along. Per trip:
   us / partner / both (opposite sides) / nobody, 25% each. Holder bonus B once, first time the Bar centre is within
   0.4 m of its spot, trip still clean; on top of the shared reward (success +15). Learner B = 5.
4. **Grow partners.** Plain Post Floor robots from separate seeds (some practice, some test-only strangers; seed
   families never shared between learner and test). Then firm partners (waypoint bonus 1 / 5 / 12).
5. **Main robot, two versions:** memory 0.16 s (4 frames, today) vs ~1 s (longer frame window), 2 seeds each.
6. **Stranger test,** split by who held a waypoint: success, waypoint hit, whose spot wins, time to give way.
Later: varied floors (random length and width per trip, e.g. 8–12 m each; test on unseen sizes), more obstacles
(1–2 extra, waypoint beside any of them), better memory unit.

## Rules
- Each training run: 5-line check-in with the user first. First run: 5–10 min, robot alone learns to pass its own
  waypoint and still reach the goal.
- Bars loose but meaningful, written before data. Draft: with strangers reach the goal >= 50%; waypoint hit clearly
  higher when only it knows than when nobody knows; when only the partner knows, it fights the partner less than a
  non-following baseline.
