# Arena: every policy with every partner, in one simulator

`run.py` puts two agents on the two ends of the bar and plays the same scenes for every pair, in both
seat orders. It loads Lucas's and Ryan's trained policies and both sides' scripted partners through
their own code. `aggregate.py` counts the outcomes for the poster heatmap; `sides.py` counts how often
the pair went the way Ryan's insisting partners wanted.

| File | What |
|---|---|
| `config.toml`, `config_test.toml` | the real arena (key 2026); a small laptop test (key 11) |
| `config_smoke.toml` | a test for the machine of the real run (key 12, Lucas's final models) |
| `plan.py` | reads the config, refuses forbidden keys and sealed robots, lists the pairs |
| `agents.py` | one seat interface for the five kinds of agent |
| `run.py`, `aggregate.py`, `check.py` | play; count outcomes; check |
| `sides.py` | count the trips that went the insisting partner's way (the rules below) |
| `role_trace.py` | after the run, exploratory: replay cells and keep each trip's path, speeds, actions, wrist forces and the role estimate of Ryan's models |

## Environment

Python 3.12, mujoco 4.1.0 (anything else is refused), torch 2.11.0 (CPU), stable_baselines3 2.9.2,
numpy 2.5.5, gymnasium 1.4.0, scipy 1.18.1. Make a new environment; never `uv sync` into an old one:

```bash
uv venv --python 3.12 ARENA_VENV
uv pip install --python ARENA_VENV/bin/python --torch-backend cpu mujoco==4.1.0 torch==2.11.0 \
    stable_baselines3==2.9.2 numpy==2.5.5 gymnasium==1.4.0 scipy==1.18.1
export PY=ARENA_VENV/bin/python PYTHONPATH=$PWD/src OMP_NUM_THREADS=1   # in the repo root
```

## Laptop test (about 2 minutes) and checks (about 14 minutes)

```bash
$PY experiments/arena/run.py experiments/arena/config_test.toml --out SCRATCH/test
$PY experiments/arena/aggregate.py experiments/arena/config_test.toml --out SCRATCH/test
$PY experiments/arena/sides.py experiments/arena/config_test.toml --out SCRATCH/test
$PY experiments/arena/check.py --out SCRATCH/checks --q4 SIM_COMPARE/out/q4.json
```

## The real arena

Needed on the machine: a git clone of this branch (Ryan's six models are in it), the environment above,
and one folder with Lucas's run folders. `--list-files` prints exactly what that folder must hold: for
each run `model.zip`, `vecnormalize.pkl`, `cmd.txt` and `lineage.json`. All of them must be there even
with `--only`, and with `pinned = true` each must have the sha256 listed in the config. Nothing else is read, and no
network is used. **Lab hosts with the team's access guard accept only `cross_eval.py`: do not run this
there unless the guard's owner agrees.**

```bash
$PY experiments/arena/run.py experiments/arena/config.toml --out OUT --list-files
$PY experiments/arena/run.py experiments/arena/config.toml --out OUT --dry-run    # plan, trips per group
$PY experiments/arena/run.py experiments/arena/config.toml --out OUT --models-root DIR --workers N
$PY experiments/arena/aggregate.py experiments/arena/config.toml --out OUT
$PY experiments/arena/sides.py experiments/arena/config.toml --out OUT
```

- First on a new machine: `config_smoke.toml` (key 12, 306 trips, T1, T4 and T8, a few minutes) checks that Lucas's
  final models load and play there next to Ryan's. It is a test, not a result.
- `--only "A Ryan final"` or `--only "A Ryan final::Ryan script"` (ids or groups, repeatable) plays a
  part; `aggregate.py` and `sides.py` take the same option. `priority` in the config sets the playing
  order. With `--only` they write `arena_partial.csv`, `arena_partial_meta.json` (with the coverage)
  and `arena_sides_partial.csv`; `arena.csv` and `arena_sides.csv` are only ever the complete arena.
- The first start writes `OUT/manifest.json`: commit, config hash, sha256 of every model file, package
  versions, all cells. Later starts, `aggregate.py` and `sides.py` refuse any difference, so **do not
  commit or edit the config between runs into one folder**. (The two counting scripts do not read the
  models or compare their own packages; they check that all cells were played with those of the
  manifest.)
- Interrupted? Run the same command again: finished pairs are skipped, a `.part` file is replayed.
  Use one running command per `--out` folder.
- Run `aggregate.py` and `sides.py` on the machine and in the environment that played the arena, with
  the same commit checked out and no edit in between: `sides.py` computes the partner's sides again
  (rule 2 below), and the code identity in the manifest includes the commit.
- Results: `T1__A__B.jsonl` = a header (commit, config, versions, manifest hash, key, date), then one line per
  trip. `ends` = [who held end 0, who held end 1]; `bar_xy` = bar centre every 0.2 s from the start,
  plus the last point.
- `arena.csv`: `row_seat` is the end the row's policy held. With its own copy both seat orders are the
  same trips, so they are played once: one line, `row_seat` = both, `own_copy` = 1. The last column,
  `same_root`, names the root when the row's and the column's policy both continue the same start
  model (the config's `[same_root]`, also in `arena_meta.json`); otherwise it is empty.
- `arena_sides.csv`: one line per task, row entry, insisting partner and end held by the row entry;
  its six numbers are defined in the next section.

## Rules fixed before key 2026 is played

Written on Dec 27, 2026, before any trip of key 2026 was played. They are for the three partners of
Ryan that insist on a side: `R_insists`, `R_switch_A` and `R_switch_B`. (`R_passive` insists on no
side and is not counted here.) `sides.py` applies exactly these rules.

1. **A scene has a choice** when Ryan's route map of it has at least one decision
   (`RouteCache().get(scene).n_decisions > 0`). This depends on the scene alone, so it is the same
   set of scenes for every pair.
2. **The partner's side** of a decision is the longer one: the side on which the route from the
   start is longer. The two computed lengths are compared exactly: when the left one is not longer,
   the side is the right one (+1). Routes that are equal up to rounding can therefore fall on either
   side. The seat and `sides.py` call the same function (`agents.forced_sides`), so the count uses
   the side the partner insisted on as long as `sides.py` runs on the machine and in the environment
   that played the arena.
3. **The side the pair took** is found by feeding the trip's recorded `bar_xy` points, in order, to
   Ryan's `DecisionTracker`. A decision is passed at the first recorded point that is level with or
   beyond the centre of its obstacles along the line from start to goal; the side is where that
   point lies (exactly on the line: right). 0 = never reached. The recorded points are the bar
   centre at the start, every 0.2 s and at the end, rounded to 1 mm; the partner's own tracker sees
   it every 0.04 s, unrounded (check i compares the two).
4. **A trip went the partner's way** when every decision of its scene was passed on the partner's
   side (the `followed` of his exam, `results/rolecarry/diag/V3_scorecard/v3.py` near line 516). A
   trip that ends before passing every decision did not. The outcome plays no part: a trip can go
   the partner's way and still fail. His exam computes `followed` only for `R_insists`' row; for
   the two switching partners the arena applies the same rule to every decision of the scene, also
   those passed while the partner was in its passive phase.
5. **What is reported.** `R_insists`: scenes with a choice only, that is `n_choice`,
   `success_choice` and `followed_choice` (trips, successes, trips that went the partner's way);
   `n_choice` is shown next to the T8 numbers, because few T8 scenes have a choice. `R_switch_A`
   and `R_switch_B`: the numbers on all scenes stay, and the scenes with a choice are listed
   separately.

`arena_sides.csv` holds the same six numbers for all three partners: `n_all`, `success_all` (all
scenes, equal to `arena.csv`), `n_choice`, `success_choice` (scenes with a choice),
`followed_choice` (of those, trips that went the partner's way) and `followed_success_choice`
(trips that did so and succeeded).

## After the run, exploratory: what happened along each trip

`role_trace.py` plays cells again exactly as `run.py` does (it calls `run.main`: the same seats,
loop, files and options) and writes next to every `CELL.jsonl` a `CELL.npz` with what the plain
runner does not keep. The trip lines of the `.jsonl` are `run.py`'s own, with nothing added.

Each trip has one row per point of `bar_xy`: the state after reset, then after every 5th decision
(0.2 s) and after the last one. World frame, SI units, float32, end 0 before end 1:

| field | per row | what |
|---|---|---|
| `t` | 1 | seconds since the start |
| `bar`, `bar_vel` | 3, 3 | bar centre x, y, yaw; its vx, vy, yaw rate |
| `robot_pose`, `robot_vel` | 2 x 3 each | each base's x, y, yaw; its vx, vy, yaw rate |
| `action`, `action_mean` | 2 x 3 each | what each seat gave the env at the decision that ends at this row, before the env's clip to [-1, 1]; the mean over the decisions since the row before |
| `force` | 2 x 3 | the force each wrist puts on the bar, as the env computes it (at rest about 9.4 N upwards: half the bar's weight) |
| `wrench_norm`, `wrench_peak` | 2 x 2 each | \|F\| and \|M\| of each wrist after the last substep; the largest of any substep since the row before. A grip lets go when \|F\| stays above 22 N or \|M\| above 3.8 N.m for 0.02 s (`meta["detach"]`) |
| `goal_dist` | 1 | from the bar centre to the goal |
| `contact` | 3 | touches begun, collisions, seconds of contact so far |
| `role` | 2 | a model of Ryan: the estimate of its role head, see below |
| `script` | 2 x 6 | a partner of Ryan with a role (`R_passive`, `R_insists`, the switching ones): its own authority and effort labels, the side it wants (-1 left, +1 right), whether it has an intent, its mode (0 lead, 1 follow, 2 hesitate, 3 stall), the obstacle it is deciding on (-1: none) |
| `guess` | 2 x 3 | a model of Lucas with a guess head: see below |

NaN where a seat has no such value, and in the first row for whatever needs an action; an array
that no seat of the cell fills is left out. A trip also carries its line of the `.jsonl` without
`bar_xy` and, for Ryan's partners with a role, `forced_sides` (obstacle -> side). The cell carries
its scenes (goal, start, obstacles, walls), the whole header of its `.jsonl` and what each seat is.

- `role`: one number from 0 to 1, the partner's authority (how much the partner decides the
  direction). In training it was fitted to the authority label of his scripted training partner
  (binary cross-entropy; the label is 0 for a passive partner, at most 0.3 for one that assists, 0.6
  to 1 for one that leads). The head reads the observation of the policy's last new action, and a
  policy holds an action for 3 decisions (0.12 s).
- `guess`: the head's guess of the partner's mean action (forward, left, turn) over the next
  `guess_ahead` decisions (a training option; 25 = 1 s by default), in the model's own bar frame
  (through the mirror if the seat is mirrored). A model trained with `--guess-feed` also feeds the
  guess to its own action; the others never act on it. `meta["seats"]` says for each model whether
  it has the head, and its `guess_coef` (the weight of the guess in training; 0: the head was
  never trained), `guess_ahead` and `guess_feed`.
- `R_leads`, `R_follows` and Lucas's scripts have no value of their own here; their actions and
  forces are recorded like everyone's.

```bash
$PY experiments/arena/role_trace.py experiments/arena/config.toml --out TRACES --models-root DIR \
    --workers N --only "A Ryan final"
$PY experiments/arena/role_trace.py experiments/arena/config.toml --out TRACES --verify OUT
$PY experiments/arena/role_trace.py --dump TRACES/T4__P5H_s79__keep_s1.npz 0    # one trip as text
```

In Python, `role_trace.load(path)` gives `{"meta", "scenes", "trips"}`; a trip is a dict of its
line and one array per field (first axis: the rows).

- Everything is read from what `env.reset` and `env.step` return and from what a seat holds after
  `act()`; nothing recorded is computed by a second step, and no generator is drawn from.
- The traces go into their own folder (it gets a `role_trace.json`); a folder of plain results is
  refused. Do not point `run.py` at a folder of traces.
- `--verify OUT` compares every trip line character for character with the line `run.py` wrote for
  the same cell in `OUT` and names the first trip and field that differ; the two manifests must be
  equal except for the commit (config, key, cells, package versions, model files); and every `.npz`
  must fit its `.jsonl`: the same header, the same trips, rows on the points of `bar_xy` (to 1 mm),
  the last row at the trip's end time. The policies are deterministic, so a replay of a played key
  must come out equal.
- The `.npz` of a cell is complete before its `.jsonl` gets its final name. Every start (also a
  dry run) checks each finished `.jsonl` of the folder against its `.npz` in the same way and
  refuses to go on if one is missing, unreadable or does not fit, because `run.py` would skip that
  cell. The folder checked is the one `run.py`'s own parser chose.
- About 180 bytes per row: about 2 GB for the 861 cells of key 2026.
- This is a reading of the same trips, not a second arena: no success rate is recomputed from it,
  and the arena's four result files stay as they are.
- Not checked: what `role` means for a partner the head never saw in training (every partner of
  Lucas), and whether a head trained with only-following partners says anything at all. The values
  in the `.npz` themselves are checked only where `--verify` can (the bar's path and the end time).

## What each check proves

- **a** Lucas's models (with memory, without, mirrored) and `firm` give the same outcome and time, trip
  by trip, as his `cross_eval.play`.
- **b** `P5H_s79` with Ryan's two simple scripts equals `smoke_test.play` (time to 0.1 s), and with all
  six of his partner rows equals `exam.py`.
- **c** A Ryan + Lucas pair equals the earlier simulator comparison (outcome, time, decisions, touches).
- **d** Killed in the middle and run again, the files equal an uninterrupted run (except the date);
  `aggregate.py` refuses the unfinished arena and names the cells.
- **e** Forbidden keys, a key not in the config, more scenes than a key has, sealed robots (by name, link
  or recorded root), missing files, missing, short or wrong hashes, and paths outside the models folder
  are refused.
- **f** No scene set is ever made without a key: the code's default keys are removed and it still runs.
- **g** All six of Ryan's partner rows, on scenes his exam picks from key 12: his `v3._job` and the arena
  set the partner up identically (role, switch points, forced sides) and play the same trip. For the
  switching rows every scene has a decision, and leaving the forced sides out changes some trips.
- **h** Results of another commit, config, package version or model file are refused by `run.py` and
  `aggregate.py` before anything is written; `--only` never writes `arena.csv`.
- **i** `P5H_s79` with the three insisting partners on key 12, 16 scenes per task, both ends: on every
  trip of a scene with a choice, the verdict "went the partner's way" from the recorded `bar_xy`
  equals the one from the partner's own tracker, as the partner last held it and after the last
  step (the sides themselves are compared and printed too). `sides.py`'s six numbers equal a count
  from the same files that uses neither the tracker nor `sides.py`. `sides.py` refuses an unfinished
  arena, and with `--only` writes only the partial file.

## Good to know

- `s2` in `V3_MB_keep_s2` is a training seed, but a sealed root is also called `s2`. Such an entry must
  state its true `root` and the hashes of all four files; it is refused unless the `lineage.json` that
  belongs to these weights says the same.
- Lucas's scripts have only a style; their personality is drawn per trip, the same in scene i for every
  partner. Ryan's exam plays `detour_strong` and the switching rows only on scenes with an obstacle to
  decide on. The arena plays all scenes; without such an obstacle his partner simply leads. In key 12
  that is 3, 4 and 13 of the first 16 scenes of T1, T4 and T8.
- `cross_eval.play` turns all actions into float32 before the step; Ryan's `smoke_test.py` and `exam.py`
  do not. The arena does not either, which matches both sides' references trip by trip.

**Labels for any use of the results:**

- The arena is an extra comparison outside Lucas's frozen evaluation plan.
- `GB_g31`, `GP_all_s65` and `L_easy` were met by `keep` in training: not strangers to it.
- The held-out group (`GB_s50`, `s53`, `s55`, `s57`) are validation robots, not the sealed test robots.
- `keep` (group B) and `PL_B` (group D) all continue the same start model `V3_GP_all_s30` (root s30).
  B with B, B with D, D with B and D with D are relatives (`same_root` = s30 in `arena.csv`): these
  pairs are not counted as zero-shot.
- What Ryan's policies met in training: Ryan reviewed his two lines of `met_in_training` on Dec 27,
  2026, and set the line of `C Ryan only-led` to `R_passive` and `R_follows`.
- The T8 cells here are not the frozen plan's T8 gate.

## Not checked

- Lucas's final (`keep`) models: they were not on the laptop. Stand-ins with the same input were used.
- More than one worker, other machines, long runs, and key 2026.
- Whether the partners in `met_in_training` and the roots in `same_root` are right; the runner only
  copies them.
- Rule 3 on key 2026: the partner's own tracker is not recorded in a trip, so the replay from the
  recorded points can be compared with it only in check i (key 12, `P5H_s79`).
