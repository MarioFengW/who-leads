# rolecarry — hand-over (2026-12-20, about 15:00)

For a new Claude session that takes over this line with the user (uuuu9923). Read this page first,
then `PLAN.md` (decisions; the last three are current), the end of `PROGRESS.md` (Dec 20),
`RECIPE.md` "Working recipe", and `results/rolecarry/diag/SUMMARY.md` sections J and K.

**What the user wants first in the new session:** before any new work, discuss with them and
diagnose the whole experimental set-up for blind spots and for drift from the original intent
(section 7 lists the ones this session already sees). Adjust the plan if needed. If nothing is
wrong, kick off what is queued next (section 8).

## 1. Who, what, where

- **Project.** NTU Robot Perception and Learning 2026 final project. Team repo `MarioFengW/who-leads`
  ("who leads"). Poster and demo on Dec 28; the user decides poster timing.
- **This line.** The user's own research line, *rolecarry*. Two TidyBots carry a 1.8 m bar and feel
  each other only through it (team spec v3, Lucas's TidyCarry MuJoCo env). The goal is one policy
  that tells whether its partner leads and complements it:
  - yield to a persistent intent;
  - lead when the partner is passive;
  - switch when the partner switches;
  - in either seat.
  It continues the user's private 2D line *zsc-carry* (VMAS), in `docs/rolecarry/legacy-2d/`.
- **Framing** (Dec 19). One authority axis (leader <-> follower) plus role switching, with leaders
  of varied intent strength (strong / weak / tapping). The 2D four-quadrant pool stays in the
  code as `--pool quad`.
- **Demo goal.** A laptop demo: a human builds a layout and picks a bar end. The policy yields to a
  persistent intent and leads when the human is passive.
- **Current priority (user, Dec 20 afternoon).** Policy performance first; time does not matter,
  and starting over is fine. The line trains the first stage only:
  - The learner leads a **passive** partner to the goal (`--pool passive`).
  - Partners that lead (yield, follow, role switches) wait until this recipe is stable. The gate is
    in `PLAN.md`, decision Dec 20 14:30.
- **Checkout.** Git worktree `/tmp2/b13902044/rpl/who-leads`.
  - Branch `uuuu9923/zsc-carry`, cut from `origin/crasni/unified-env@330f60a`.
  - Remote `origin` = `git@github-rpl:MarioFengW/who-leads.git`.
  - Commits `4e4623b`, `1979850`, `6993f19`, `209b485`, `0beae81` and the Dec 20 afternoon commit
    (ws infrastructure, docs, `K_ray_prox*` results) were pushed to `origin/uuuu9923/zsc-carry`
    on Dec 20 at the user's request. It is a branch of its own: no merge into `main` or into
    Lucas's branches without the user and the team.
  - Not committed: large traces under `results/rolecarry/diag/F_trace/`, `*.running` markers, and the
    results of runs that land after the push.

## 2. Rules that must hold

- **Language.** Talk to the user in Traditional Chinese, keeping technical terms in English.
  Everything written into the repo is in English.
- **Git.** Commit and push only when the user asks. On Dec 20 (about 15:20) they asked to commit and push
  this branch: push only `uuuu9923/zsc-carry` to `origin`, never force, never touch other people's
  branches or Lucas's files. Branch names use the GitHub username `uuuu9923`, never the user's
  first name.
- **Independence from Lucas.** The user's words: 「不能去看 lucas training 的部分，我這邊要完全跟她獨立」.
  - Never read `scripts/tidycarry/` or `docs/unified-env/*` (except `IMPLEMENTATION.md`).
  - Reading the env code `src/who_leads/envs/tidycarry/*.py` is fine; changing it is not.
  - Do not touch `/tmp2/b13902044/rpl/rpl-bimanual-chunk-commitment/` or `crasni-zsc/`.
- **No cheating.** The actor never sees the route direction, a subgoal, or anything about the
  partner. Route knowledge is training-side only (start curriculum, reward, privileged critic).
  The rays are recoded from the actor's own 8 obstacle slots.
- **No overfitting.** Never run the sealed test tier, the team test set (key 0) or E6. Use
  validation key 1, tier `val`. Selection rules are written into `PLAN.md` **before** results are
  read.
- **Change discipline.** One variable at a time, at least 2 seeds per arm. Anchor every change to
  the role framing and the demo spirit; no patch-per-case fixes. Pure RL; no behaviour cloning or
  DAgger (the user's choice, Dec 19).
- **Docs.** Update `PROGRESS.md` after every step and `PLAN.md` when a decision changes. Rewrite
  this page only when the user asks for a hand-over.
- **Reports.** Report every finished stage in detail, with how it was judged.
- **Privacy.** Never put the user's name or e-mail into external requests.

## 3. Machines (learned the hard way)

**meow2** (where Claude runs):
- **Thread cap.** 2048 threads per user. Going over makes the user's systemd manager restart, and
  every process of the user dies. Always export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`; check with `ps -u $USER -L | wc -l`.
- **CPU and memory.** A 16-CPU cgroup and about 31 GB.
- **GPU quota.** 24 GPU-h per day, charged per *card* at (N + 0.2) x N. Over it, every GPU process
  is killed until 0:00. Check `ws-status` first. The keeper's `gpu_guard` is 30600 s; the user
  keeps about 8 GPU-h for their own work.
- **Storage.** The home quota is about 1.9 GB. Everything big goes under `/tmp2/b13902044/rpl/`,
  which has no backup.
- **Python.** `uv run --extra rolecarry ...`, plus `--group dev` for pytest / ruff / matplotlib.
  No pip, no conda.
- **Daytime rule.** meow3 joins only overnight.

**ws1–ws10** (CPU workstations; set up Dec 20; facts from `ws_bench.sh` and a limits probe):
- **Hardware.** 144 logical CPUs (Xeon 8352V), 755 GB, no GPU, so no GPU quota.
- **Limits.** No CPU or memory cgroup limit; `ulimit -u` 2048 per user, as on meow2.
- **Files.** Home is on the same NFS, so the ssh key `~/.ssh/id_ws` (`Host ws*` in `~/.ssh/config`)
  works everywhere. /tmp2 is local to each host.
- **Jobs.** Crontab is available; background jobs survive logout. The machines are shared with
  other students: stay polite (today 1 run per host, about 9-33 processes).
- **Throughput** at 160 envs (decisions/s; learner `--threads 4`, 1 thread per worker):

  | Workers | Decisions/s |
  |---|---|
  | 10 | 3,100-4,900 |
  | 32 | 6,000-9,100 |
  | 40 | 6,700-8,000 |
  | 80 | 7,400-8,400 |
  | 3 runs of 40 at once | 6,000-6,800 each |
  | 8 (the layout actually used) | about 2,600-3,200 |

  Peak about 155 threads per host. meow2's GPU run for comparison: 2,480 alone.
- **Do not change the worker layout of a recipe.** The start curriculum is per worker (SUMMARY K4).
  Keep 20 envs per worker; scale out with more runs, not more workers per run.

## 4. Job infrastructure (`scripts/rolecarry/`, files in `runs/rolecarry/`)

- **Keeper and watchdog.**
  - `keeper.sh` (cron, every 5 min, flock) loops `watchdog.sh` every 120 s.
  - `queue.txt` lines `NAME|cpu-or-gpu-or-wsN|train.py args`; a run is done when `NAME/final.pt`
    exists, and dead runs resume from `latest.pt`.
  - `evalq.txt` lines `OUT|evaluate.py args`; a job waits for every `.pt` it names.
  - Controls: `train_max` (now 2, meow2 only), `eval_max`, `gpu_guard`, `gpu_index` (0),
    `GPU_ENABLE`, `STOP_ALL`, a per-run `STOP` (save and exit).
  - Archived queues: `queue.{batch1,diag,E,F,G,H,I,J}` and `evalq.*`.
- **Workstations (`ws_dispatch.sh`, called by meow2's watchdog every round).**
  - Lines `NAME|wsN|args` go to host wsN as `NAME|cpu|args`.
  - Eval lines whose `.pt` paths name a wsN run go to the same host
    (`runs/rolecarry/ws/routed_evals.txt`; meow2's watchdog skips them).
  - It installs the keeper in wsN's crontab once, pushes `STOP` files, and pulls back each run
    folder, the eval `.json` / `.log`, and the host's watchdog log (`runs/rolecarry/ws/wsN.watchdog.log`).
  - Per-host limits: `runs/rolecarry/ws/wsN.train_max` / `.eval_max` (defaults 4 / 2).
  - To cancel a ws run: touch `runs/rolecarry/NAME/STOP` *before* removing its line.
  - Keepers are installed today on ws2, ws3, ws4, ws6, ws7, ws9, ws10.
- **`ws_sync.sh HOST...`** copies the code, `cache/` (route banks), `.venv`, python and uv to the
  same absolute paths (about 77 s; `CODE_ONLY=1` after an edit). **Re-sync after every code change**
  before a ws run uses it.
- **Status.** `bash scripts/rolecarry/status.sh`, `tail runs/rolecarry/watchdog.log`,
  `runs/rolecarry/ws/*.watchdog.log`.
- **Block summaries.** `uv run --extra rolecarry python results/rolecarry/diag/H/agg.py RUN... --block 33`
  (33 iterations = about 2M decisions at 160 envs). Columns: all episodes, then real starts only,
  then per-task success, curriculum skip, std, fps.
- **Trainer and evaluation** (`train.py`, `evaluate.py`). Own PPO in plain torch. The key flags of
  the working recipe are in `RECIPE.md`. `evaluate.py` acts the expected action by default.
- **Diagnosis tools.** `trace.py`, `diagnose.py`, and `results/rolecarry/diag/H/`
  (`who_hit.py`, `approach.py`, `obstacle_probe.py`, `readout.py`, `agg.py`).

## 5. What we know (details in `diag/SUMMARY.md`)

- **Dec 19.** Batch 1 (full role pool) did not learn. The scripted leaders of the pool lead badly
  in 3D: an ideal follower reaches 0.08 with them. Plain PPO from scratch on the passive pool did
  not learn either. Fixes that worked, one at a time: action repeat 3 and the reverse start
  curriculum (E); critic goal and hold shaping (G); expected action and std annealing (H).
- **Night of Dec 19-20** (J):
  - Starts spread along the route did not help.
  - Collisions are the learner's own base driving into obstacles at full command. The actor
    ignored the obstacle slots, and its hidden layer does not encode clearance.
  - Rays (the same slots recoded as free distances) lower collisions in three comparisons. Val
    follower collision 0.32 -> 0.21, 0.34 -> 0.20, 0.30 -> 0.06; success up 0.13-0.22.
- **Dec 20 daytime** (K):
  - Comparison with the 2D line: 2D needed no anticipatory avoidance, because contacts were not
    fatal.
  - In 22 of 32 `I_ctrl` collisions the route reward stays positive until the touch (the field is
    footprint- and yaw-agnostic).
  - A proximity cost of 1 per s is too strong (`K_ray_prox`: timid; val no better than `S_ray`).
  - 0.2 per s (`K_ray_prox02`) learns faster than `S_ray`: training success from real starts 0.59
    at 20M, 0.71-0.74 at 30M. Val follower 0.68 / collision 0.14 / timeout 0.12 (SUMMARY K3), the
    best from scratch, with one seed.
- **Leading partners: not trained.** All `leader_*` val rows: spec and strong / weak leaders at
  about 0 (mostly detach); leader_tap 0.3-0.4 comes for free; follow test stuck.

## 6. Running now (started Dec 20 about 14:50; one run per host, CPU)

| Stage | Run | Host | What | Expected end |
|---|---|---|---|---|
| — | `K_ray_prox02` | meow2 GPU 0 | the base (seed 18) | done; val follower 0.68 |
| R | `R_s19`, `R_s20`, `R_s21` | ws7, ws9, ws10 | base recipe, 30M, new seeds | about 18:00 |
| L | `L60_s22`, `L60_s23` | ws4, ws3 | 60M, cap annealed over 60M | about 21:00 |
| B | `B640_s24`, `B640_s25` | ws6, ws2 | 640 envs (32 x 20), 30M | about 16:00 |

- Each run's val is queued (same command as before) and runs on its host.
- Results land in `results/rolecarry/diag/NAME.{json,log}` and `runs/rolecarry/NAME/`.
- Stage P (proximity 0.1 and 0.4, 2 seeds each) is **not queued**. The user said: length and
  batch first, then proximity. Its base depends on the L / B reading (PLAN rule).

## 7. Blind spots to discuss with the user first

These are what this session sees; the new session should check them and look for more.

1. **"follower" means the partner follows.** In the axis sets the row is named after the
   *partner's* role. Row `follower` = passive partner, the learner leads alone. The user's
   "follower recipe" and the gate "seed-mean follower success > 0.7" are about the learner
   *leading* a passive partner. Earlier reports said "leading did not improve"; that meant the
   rows where the partner leads. Agree on words before reading the next results.
2. **Drift from the original question.** For two days the line has optimised the passive-partner
   task. The question of the project, *who leads* (yield to a persistent intent, switch), is
   untouched. This is the user's deliberate staging, but:
   - nothing yet shows the stage-1 recipe transfers to the role pool;
   - rays, proximity and annealing may change how the policy reacts to a pulling partner;
   - the scripted leaders that would train "follow" are known to lead badly (Dec 19, open
     decision 1 below).
   Fixing them needs no GPU or training. It could proceed now in parallel, so that stage 2 is
   ready when stage 1 passes the gate.
3. **Validation reuse.** The same 16 scenes x 3 tasks (key 1, indices 0-15) have been read for
   every decision since Dec 19, about 20 subjects. A final pick on them is optimistic. Options:
   - fresh validation scenes, e.g. key 1 indices 16-63, which needs an offset option in
     `evaluate.py`;
   - another unused key (not 0) for the final selection only.
   Decide before stage 5.
4. **Confounds in the comparisons so far.**
   - `S_ray` (5 x 32), `K_ray_prox` (10 x 16) and `K_ray_prox02` (8 x 20) differ in worker layout,
     hence in curriculum pace per decision. The "1 vs 0.2 per s" reading is not a clean
     single-variable result.
   - Annealing also changed between `S_ray` and the K runs.
   - Stage R replicates `K_ray_prox02` exactly (layout included); only the learner device differs
     (GPU vs CPU, numerics only).
5. **Statistical power.** With 2 seeds per arm, the "2 x SE of the difference" in the selection
   rule is estimated from 2 values and is unreliable. A 0.05 difference cannot be seen. Consider 3
   seeds for an arm that looks better, or reading the training curves too.
6. **What L and B really change.**
   - L changes length *and* annealing speed together (as the user defined it). A win cannot say
     which one helped.
   - B changes samples per update *and* the number of updates per decision (4x fewer at the same
     lr).
7. **Training numbers vs val.** Training success is measured with stochastic actions, the
   curriculum's advanced starts and the training-tier partner. Val uses the expected action, real
   starts and val-tier delays. `K_ray_prox02`'s 0.72-0.77 training success is not yet a val
   number.
8. **Ceiling.** geo leads the passive partner to 0.75 on val, and geo *sees the route*. A
   route-blind actor may plateau below what the user hopes. Per-task numbers (T8 is hard) and the
   kind of the remaining failures (timeouts vs collisions) matter more than one mean.
9. **Coverage.** Training and val use T1 / T4 / T8 only; Maze is never trained or evaluated.
10. **Proximity cost scope.** It charges both bases and the bar, so the learner pays for its
    partner's clearance too. This is intended (it carries the bar) but worth stating.
11. **Infrastructure risks.**
    - If meow2's keeper dies, ws runs continue but nothing is pulled back.
    - /tmp2 on ws has no backup.
    - A code change not re-synced (`ws_sync.sh`) makes ws runs use old code.

12. **User's direction on restarts and workers** (Dec 20, 15:05; PLAN "User's standing
    direction"). Performance first; restarting from scratch is allowed when needed. A many-worker
    layout per run is welcome as its own experiment once the curriculum no longer depends on the
    layout (shared curriculum state, or `window` scaled to envs per worker). Not needed now.
13. **Cheating check.** Done at 15:05 for every queued run (PLAN, same note). Redo it for every new
    flag: anything the actor sees must come from `robot_view` of its own seat.

## 8. Next steps once the discussion is done (if nothing changes)

1. (Done 15:15) `K_ray_prox02`'s val is in SUMMARY K3.
2. When B lands (about 16:00): compare B640 with the R seeds only (separate experiment).
3. When R lands (about 18:00): reproducibility of the base. Spread of the 3 seeds; is
   `K_ray_prox02` typical?
4. When L lands (about 21:00): apply the PLAN rule to L and B. Then queue stage P (proximity 0.1 /
   0.4, 2 seeds each, on the base or on the winning setting, with its own 0.2 arm), on free hosts:
   ws1, ws5 and ws8 have no keeper yet; the dispatcher installs it.

   Line template (`BASE` = the args of an `R_*` line in `queue.txt` with the proximity changed):

   ```text
   P01_s26|ws1|--seed 26 --workers 8 --envs-per-worker 20 --total-steps 30e6 ... --r-proximity-per-s 0.1 --r-proximity-margin 0.2
   ```

   Plus the matching `evalq.txt` line.
5. Stage 5: select by the pre-registered rule.
   - Evaluate the last-third checkpoints of the selected recipe and pick the best for diagnosis
     only.
   - Run traces (`trace.py`), `obstacle_probe.py`, `approach.py`, `who_hit.py` and replays.
   - Explain how it avoids obstacles and what the remaining failures are.
6. Gate: seed-mean val follower success >= 0.75, every seed >= 0.65, collision <= 0.10. Then
   discuss going back to the role pool.

Open decisions from Dec 19, still waiting for the user:
1. Fix the scripted leader (one principled change, e.g. lead with geo's controller and keep intent
   strength and timing as the role variables). Verify with `diagnose.py --subjects lazy0.9 comply
   --pools leaders`.
2. A scripted assisting follower to measure the weak-leader ceiling.
3. When and how to return to the role pool (curriculum from the passive pool, or a warm start).
4. Later: cross-play with Lucas's agents (playing against them is allowed), the 3D demo, sealed
   tests after a checkpoint is chosen.

## 9. Doc map

| File | Role |
|---|---|
| `docs/rolecarry/PLAN.md` | decisions and their reading rules; the last three (Dec 20 09:40, 10:45 update, 14:30) are current |
| `docs/rolecarry/PROGRESS.md` | day-by-day log |
| `docs/rolecarry/HANDOVER.md` | this page |
| `docs/rolecarry/RECIPE.md` | the working recipe (top) and the v7 defaults |
| `docs/rolecarry/EVAL.md` | evaluation sets, row meanings, the command in use, baselines |
| `docs/rolecarry/README.md`, `MIGRATION.md`, `PORTING.md` | overview, port record, 2D -> 3D translation |
| `docs/rolecarry/legacy-2d/` | 2D history and findings |
| `results/rolecarry/diag/SUMMARY.md` | all diagnosis results (sections A-K) |
| `results/rolecarry/diag/H/commands.sh` | how the Dec 20 traces were made |
| user memory `~/.claude/projects/-tmp2-b13902044-rpl/memory/` | the standing rules in short form |
