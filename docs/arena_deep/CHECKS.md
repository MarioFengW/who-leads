# CHECKS: integrity of the arena trips (key 2026) and of my own counts

Input, read only: `~/agent-workbench/scratch/who-leads/orch/arena_out_2026/` (`trips/*.jsonl`,
`arena.csv`, `arena_sides.csv`, `SHA256SUMS.txt`). Nothing there or in any repo was changed; no trip
was played or simulated; scenes were only built (`01_scenes.py`).

Every result below is in a JSON file written by the script named beside it. Paths are relative to
`~/agent-workbench/scratch/who-leads/orch/arena_deep/`.

## A. The trip files (`scripts/02_trips.py` -> `tables/checks_02.json`)

| # | Check | Result |
|---|---|---|
| A1 | Number of trip files | 861 |
| A2 | sha256 of every trip file against `SHA256SUMS.txt` | 0 mismatched or missing (the list has 865 entries; 861 are trip files) |
| A3 | Number of trips | 107,520. 42 files hold 64 trips (a robot with its own copy), 819 hold 128 |
| A4 | Header line of every file | one distinct header: key 2026, commit `31ec1c7e…`, 64 scenes, config sha `505c87cc…`, manifest sha `cccce540…` |
| A5 | Outcomes | success 43,740; collision 33,467; detach 17,443; timeout 12,870; drop 0 |
| A6 | `end_event` forms | `success` 43,740; `collision:obstacle_#/robot#` 30,965; `detach:robot#` 17,439; `timeout` 12,870; `collision:bar/obstacle_#` 1,622; `collision:arena_#/robot#` 879; `touch:obstacle_#/robot#` 5 |
| A7 | `end_event` agrees with `outcome` | 5 trips do not: their last event is a `touch:` (4 are detaches, 1 is a collision). The outcome field is used; for that 1 collision the hitter is unknown |
| A8 | Points of `bar_xy` = 1 + decisions // 5 + (1 if decisions % 5 else 0) | no violation |
| A9 | First point of `bar_xy` = start of the rebuilt scene; `seed` = the scene's seed | no violation |
| A10 | Every time-out lasts 45 s (1,125 decisions); every success ends within 0.25 m of the goal; `time` = decisions x 0.04 s | no violation |
| A11 | Largest speed between two recorded points | 0.5056 m/s (speed cap 0.5 m/s; the excess is the 1 mm rounding) |
| A12 | Recount of every line of `arena.csv` from the trip files | 2,226 of 2,226 lines equal; the poster's copy of `arena.csv` is byte-identical |

Problems found in A: only A7. No trip is missing, duplicated or truncated.

A fact that matters when reading tables (from `arena.csv`, printed by `17_findings_numbers.py` at the
end of `tables/findings_numbers.txt`): the validation robots are not the same in every task. With 1
obstacle all four are present (`GB_s50, s53, s55, s57`), with 4 obstacles two (`s50, s57`), with 8
obstacles three (`s50, s53, s57`). A "+LH" number therefore pools 4 / 2 / 3 robots.

## B. Sides (`scripts/03_sides.py` -> `tables/checks_03.json`)

My own numpy version of the side rule (first recorded point level with or beyond the cluster centre
along the trip; sign of the sideways offset; zero counts as right), run on the route map of the rebuilt
scenes.

| # | Check | Result |
|---|---|---|
| B1 | Lines of `arena_sides.csv` reproduced (all six numbers of each line) | 252 of 252 equal |
| B2 | Scenes with at least one choice of side | 52 / 38 / 35 (1 / 4 / 8 obstacles) |
| B3 | Scenes with 0, 1, 2 decisions | 1 obstacle: 12, 52, 0; 4 obstacles: 26, 28, 10; 8 obstacles: 29, 23, 12 |

## C. Second counts with separate code (`scripts/15_second_counts.py` -> `tables/checks_15.json`)

This script reads the raw `.jsonl` files and the scene file only; it shares no helper, table or array
with scripts 02 to 14.

| # | Quantity | First count | Second count |
|---|---|---|---|
| C1 | "Which end starts in front" (cosine rule) against the plain rule "which end is nearer the goal" | | 150 of 150 scenes with the bar along the trip agree; bar across in 11 / 15 / 16 scenes |
| C2 | Front x rear success matrix (4 x 4 designs x 3 tasks) | `tables/front_rear_matrix.csv` | 48 of 48 cells equal |
| C3 | A with B by who starts in front: successes / trips | `tables/front_rear_classes.csv` | identical: A front 783/848, 628/784, 507/768; B front 630/848, 407/784, 222/768; across 293/352, 307/480, 181/512 |
| C4 | A with B, who hit | `tables/collision_who.csv` | identical (table in D) |
| C5 | Time-outs that end within 1 m of the goal | `tables/timeout_totals.csv` | 12,118 of 12,870 in both |
| C6 | B with D, 1 obstacle: successes among trips that came within 1 m, by keep run | `tables/bd_goal_phase.csv` | identical: 441/456, 255/461, 357/459, 205/467 |

One error was caught by C5: `14_key_numbers.py` first counted 12,121 from a rounded column; it now uses
the unrounded rule of `05_failures.py` and gives 12,118.

## D. Against the other session's count (`~/agent-workbench/scratch/who-leads/arena_why.py`)

Asked by the orchestrator: in A with B trips that end in a collision, which robot hit. I counted first
(`05_failures.py`), then ran that script once (its output is saved as `tables/arena_why_output.txt`;
it writes nothing) and compared (`14_key_numbers.py` -> `tables/compare_arena_why.csv`).

| Obstacles | Collisions | B robot hit an obstacle (mine / theirs) | B robot hit a wall (mine / theirs) | A robot hit an obstacle (mine / theirs) | The bar hit | Bar share of the collisions | B's share of the robot hits |
|---|---|---|---|---|---|---|---|
| 1 | 155 | 121 / 121 | 13 / 13 | 15 / 15 | 6 | 3.9 % | 90 % |
| 4 | 473 | 351 / 351 | 2 / not among its four listed | 65 / 65 | 55 | 11.6 % | 84 % |
| 8 | 891 | 673 / 673 | 4 / not among its four listed | 148 / 148 | 66 | 7.4 % | 82 % |

**The two counts agree for all three tasks.** The bar, not a robot, is the body that hit in 3.9 %,
11.6 % and 7.4 % of the A with B collisions. One remark on that script, not on its A with B numbers:
in its rows for two robots of the same design it counts each trip once per end, so those rows are
doubled.

## E. Against the poster's own statistics (`scripts/16_check_stats.py` -> `tables/checks_16.json`)

| # | Check | Result |
|---|---|---|
| E1 | How each pair of designs ended, against `poster/data/arena/arena_stats.json` | 30 of 30 cells equal |
| E2 | "Skill or teamwork" counts (trips in scenes both own-copy pairs can do, share failed) | 15 of 15 cells equal (for A with B: 1,540 / 1,080 / 386 trips, 13.5 / 19.6 / 24.4 % failed) |

## F. What was counted twice and what once

Counted twice with separate code or against an outside file: everything in A (against `arena.csv` and
the sha list), B (against `arena_sides.csv`), C, D and E.

Computed once, by one script each, and not re-counted: the movement measures of successful trips
(`04_pairings.py`), the sub-classes of time-outs other than "ended within 1 m" (`05_failures.py`),
where the obstacle lay relative to the motion and the speeds before a failure (`05_failures.py`,
`12_figs_motion.py`), the detach timing (`05_failures.py`), hit rates for pairs other than A with B
(`06_front_rear.py`), the side conflicts (`07_sides_analysis.py`), the variance split and the logit
models (`08_scenes.py`), the run-level oddities other than B with D settling (`09_runs.py`), and the
early-collision counts (`05_failures.py`). They rest on the same checked trip table, but a mistake in
their own rule would not have been caught.

## G. Rules kept

Writes only inside `arena_deep/`. No git command that writes. One process at a time on the laptop; no
pool, no lab host, no ssh. No `uv sync`, no test suite, nothing installed. Only key 2026 was read; keys
0, 7, 8, 9 and anything named "test" were not used. No trip was played: `01_scenes.py` builds the scene
objects and the route fields and never creates or steps an environment. Nothing was sent to any outside
service. No subagents were used.
