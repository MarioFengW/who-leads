# Orchestrator handoff (Dec 18, 14:00)

Read `START-HERE.md` (one-page map) and `night1/FINDINGS.md` (latest results) first. This page is the
operational state: what runs where, how to launch, traps.

## State in five lines

- Stage 0 / T1 base done: warm start from an open-floor robot + "stack" recipe + 20M T1 steps gives
  T1 42-50/64, short trips 58-64/64.
- Strangers: open floor 0-2/64 (cannot stop together); T1 depends on side habit (same side 18-32/51,
  opposite 0-3/51). Pool practice ~3x with never-met partners on the open floor (38% vs 13%).
- No robot follows its partner's side yet: that is the target for the intent model (Reader, private
  waypoint).
- Batch 1 (`TC_*`) and Night 1 (`N1_*`, ~80 runs) are all in the ledger and on the board.
- Branch `crasni/unified-env`, not pushed (push only with the user's OK).

## Running at handoff

| Run | Host | What | Done |
|---|---|---|---|
| `N1_W_stack3line_s2`, `N1_W_stack4line_s1`, `N1_W_stack5line_s1`, `N1_W_stack6line_s1` | ws7 (cores 0-27) | stack recipe warm-started from open-floor robots 3-6 (true-stranger T1 robots), 20M | ~14:15 |

Finished but not yet analyzed: `N1_W_stack2line_s1`, `N1_W_stack3line_s1` (T1 15 and 23/64 with
themselves), the four above, `N1_O_nopost_s4-6` (no sweep). Next for them: sweep, then a T1 stranger
matrix across lineages (open1 line: e.g. `X_stack_s1`, `XX_stack_s2`, `X_stackC_s1`, `X_ent003_s1`)
vs lines 2-6.

## Recipes (copy these)

- Stack on T1 from an open-floor robot: `--scenes T1:0.7,empty-short:0.3 --twist-mode free_yaw
  --init-from <open-floor model.zip> --ent-coef 0.003 --ramp-from T1clear:0.7,empty-short:0.3
  --ramp-steps 5000000 --penalty-ramp 5000000 --r-bump 0.05 --robot-steps 20000000`.
- Continue a run: `--init-from <run>/model.zip` with the same reward flags minus the ramps.
- Open-floor robot: `--scenes empty-long:0.7,empty-short:0.3 --robot-steps 15000000`.
- Partner pool: `--pool name=<model.zip>,... --pool-lanes 8` (of 16 lanes). Pool lanes give the
  learner one seat; the end-of-run self-play test does not measure stranger skill: use cross_eval.

## Hosts and launching

- Hosts: ws2, ws3, ws4, ws6, ws7, ws8 (ws1 fails ssh host-key check). Lab cap: 32 cores per host
  for the account (an admin script kills everything on a breach). We run up to 4 jobs x 7 cores
  (`taskset 0-6, 7-13, 14-20, 21-27`), ~16-21 cores used in practice. `nice 19` always. No 5-minute
  spacing (user decision).
- `REMOTE_ROOT` lives in the gitignored `scripts/carry3d/remote.local.sh` of the main checkout
  (`~/ntu/RPL2026/who-leads`); export `REMOTE_LOCAL` to that file for `deploy_remote.sh`.
- Two code folders per host: `who-leads-unified` (rev 7be6bd3, via `deploy_remote.sh`, which refuses
  while any job runs from it) and `who-leads-unified-b` (rev c781504, has the partner pool; copied
  by rsync). Launch from -b with `CODE=$REMOTE_ROOT/who-leads-unified-b bash
  $REMOTE_ROOT/who-leads-unified-b/scripts/tidycarry/run_remote.sh ID CORES ARGS` inside
  `tmux new-session -d -s ID`. Deploy the next commit to a free folder the same way.
- `sweep_checkpoints.sh CORES 32 RUN...` (on the host, in tmux) scores every checkpoint, writes
  `best.json`, replays best and final. It runs analyze_run from `who-leads-unified`.
- `summarize_batch.py OUT RUN...` (per host) -> summary.jsonl + path grids; `cross_eval.py OUT.json
  --kind T1 --n 64 --jobs N name=model.zip ...` -> stranger matrix. Models for cross_eval need
  `cmd.txt` next to them. Copies live in `$REMOTE_ROOT/runs/who-leads/_init/` (`nopost`, `nopost2-6`,
  `nopostC`, `slowwrist`, `T1/*`, `cross/*`; ws8 has the full `cross/` set).
- Ledger: `~/ntu/RPL2026/who-leads/docs/carry3d/runs/ledger.jsonl` (gitignored; append one JSON line
  per launch/stop; the board reads it). Board: http://127.0.0.1:4181/ (start with
  `systemd-run --user --scope --unit=wlboard-$(date +%H%M%S) scripts/carry3d/board/board.sh start`
  from the main checkout; plain background starts die with the tool call).
- Local outputs: `~/agent-workbench/scratch/who-leads/{batch1,night1}/` (summaries, stranger JSONs).

## Spec v3 (Dec 18, afternoon)

- Code at `b4841c2` implements spec v3 (`docs/unified-env-spec.md`); deployed to `who-leads-unified`
  on every host. `train_ppo.py` trains the v3 robot by default (`--wrist-noise`, `--obstacle-range`
  for ramps); held-out tests use the eval layout and spec rules.
- Every robot trained before v3 is an old-robot policy: under v3 it collapses (noise 0.3 N -> 0/64;
  R = 4 m without walls -> 0/64). Retrain from a warm start (`--init-from` repairs new channels).
  `analyze_run.py` / `cross_eval.py --rules train --scenes historical` rerun old-robot results on
  the old test scenes. The spec benchmark is `cross_eval.py` with its defaults (one call per task).
- Test scenes changed (eval layout, longer trips 6-12 m), so v3 numbers do not compare with
  Night 1 numbers.
- `EV_T1_lines` (cross-lineage T1 stranger matrix, old robot) is in
  `~/agent-workbench/scratch/who-leads/line/T1_lines.json`; physics checks in
  `~/agent-workbench/scratch/who-leads/physics/`.

## Traps hit tonight

- `ssh` inside `while read` eats stdin: use `ssh -n`.
- `pgrep -f pattern` over ssh matches its own command line: wait for an output file instead.
- `nproc` follows `OMP_NUM_THREADS`; the sweep sets `OMP_NUM_THREADS=` for it.
- Warm-start inputs that were constant in the source run (the post's slots for an open-floor
  model) are reset and their first-layer weights zeroed by `--init-from`; without that the copied
  robot breaks on the first T1 scene.
- Best-checkpoint selection uses the first 32 of the 64 test scenes: "best" numbers are slightly
  optimistic. Fix: a separate selection key.
- Every T1 robot before the `*line*` runs descends from open1: they are cousins, not strangers.

## Next (proposed, in order)

1. Analyze the `*line*` runs; T1 stranger matrix across lineages.
2. Fix the selection key in `sweep_checkpoints.sh`.
3. Reader (one small recurrent layer over own wrist force/torque, own last action, bar motion) on the
   stack recipe; practice partners with both side habits (and the scripted firm / firm-but-wrong /
   mind-changer pushers from `RUN-PLAN.md`). Test: does it pass with left- and right-handed
   strangers? Compare with the same run without memory.
4. Private waypoint on T1 (one robot privately knows the side): cheap test first
   (`EV_tc_waypoint_cheap` in `RUN-PLAN.md`).
5. Codex ideas not yet run: route-based progress, fixed post features, matched T1/no-post step-zero
   comparison (`night1/FINDINGS.md`, end).

## User preferences that matter here

Short, plain, structured answers (no jargon; the user gets overwhelmed). Remote-first (laptop only
for git, docs, quick plots). Never run the full test suite locally. Parked idea to remind the user
of: a small cost for standing still away from the goal.
