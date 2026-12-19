# rolecarry — hand-over (2026-12-19, about 11:45)

For a new Claude session that takes over this line with the user (uuuu9923). Read this first, then
`PLAN.md`, `PROGRESS.md`, `results/rolecarry/batch1/SUMMARY.md` and `results/rolecarry/diag/SUMMARY.md`.

## 1. Who, what, where

- **Project.** NTU Robot Perception and Learning 2026 final project. Team repo `MarioFengW/who-leads`
  ("who leads"). Poster and demo on **Dec 28**; soft poster deadline Dec 21 (see `PLAN.md` timeline).
- **This line.** The user's own research line, *rolecarry*. Two TidyBots carry a 1.8 m bar and feel each
  other only through it (team spec v3, Lucas's TidyCarry MuJoCo env). One policy should tell whether its
  partner leads, and complement it:
  - yield to a persistent intent;
  - lead when the partner is passive;
  - switch when the partner switches;
  - in either seat.
  It continues the user's private 2D line *zsc-carry* (VMAS), whose history is in
  `docs/rolecarry/legacy-2d/`.
- **Framing** (agreed Dec 19, `PLAN.md`). One authority axis (leader ↔ follower) plus role switching,
  with leaders of varied intent strength (strong / weak / tapping). The 2D four-quadrant pool stays in
  the code as `--pool quad` for a later comparison.
- **Demo goal.** A laptop demo where a human builds a layout, picks a bar end, and the policy yields to a
  persistent intent and leads when the human is passive.
- **Checkout.** Git worktree `/tmp2/b13902044/rpl/who-leads`.
  - Branch: `uuuu9923/zsc-carry`, cut from `origin/crasni/unified-env@330f60a`.
  - Remote: `origin` = `git@github-rpl:MarioFengW/who-leads.git`.
  - Local commits, **never pushed**:
    - `4e4623b` (port);
    - `1979850` (one-axis pool, batch 1 tooling);
    - the Dec 19 diagnosis commit (on top of `1979850`), with:
      - `src/who_leads/rolecarry/partners.py`: pools `passive` and `leaders`;
      - `scripts/rolecarry/train.py`: their `--pool` choices;
      - `tests/test_rolecarry.py`: `test_diagnostic_pools`;
      - new `scripts/rolecarry/diagnose.py`;
      - `docs/rolecarry/{PLAN,PROGRESS,README,HANDOVER}.md`;
      - the result tables and raw files in `results/rolecarry/batch1/` and `results/rolecarry/diag/`
        (`A_*`).
  - Results written later (`D_*`) are not committed.

## 2. Rules that must hold

- **Language.** Talk to the user in Traditional Chinese, keeping technical terms in English. Everything
  written into the repo is in English.
- **Git.**
  - Do not commit unless the user asks. They approved local commits for batch 1; that approval does not
    carry over.
  - Never push.
  - Branch names use the GitHub username `uuuu9923`, never "ryan".
- **Independence from Lucas.** The user's words: 「不能去看 lucas training 的部分，我這邊要完全跟她獨立」.
  - Never read Lucas's `scripts/tidycarry/` or Lucas's findings docs (`docs/unified-env/*`, except
    `IMPLEMENTATION.md`, which documents the env).
  - Do not change Lucas's files or the env (`src/who_leads/envs/tidycarry`).
  - Do not touch `/tmp2/b13902044/rpl/rpl-bimanual-chunk-commitment/` or `crasni-zsc/`.
- **Sealed sets.** Do not run the sealed test tier, the official team test set (key 0) or E6 before a
  checkpoint is chosen. Development uses validation scenes key 1 and tier `val`.
- **Change discipline.** Check every change against the one-axis role framing and the demo spirit.
  No patch-per-case fixes.
- **Aim.** Aim for an adaptive agent, not for a deadline. Evaluate first, then train. The user decides
  poster timing.
- **Machines.** Daytime: only meow2 works and discusses. meow3 joins only overnight.
- **Privacy.** Never put the user's name or e-mail into external requests.

## 3. meow2 facts (learned the hard way, Dec 18–19)

- **Thread cap.** 2048 threads per user (`ulimit -u`). numpy / torch open about 48 threads per process
  by default. About 20 processes hit the cap, and then the user's systemd manager restarts and **every
  process of the user dies**: ssh, Claude, cron jobs, training. This caused all the night's
  "disconnects".
  - Always export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`
    for anything multi-process.
  - Check with `ps -u $USER -L | wc -l`. About 150 is normal for 4 runs.
- **CPU and memory.** The user's cgroup allows **16 CPUs** (not 48) and about 31 GB of memory. Four runs
  with 3 workers each, plus their main processes, fill it. Extra CPU jobs slow the runs (fps drops from
  about 1,100 to about 330).
- **GPU quota.** 24 GPU-h per day, charged per card in use at (N + 0.2) × N. Exceeding it kills all GPU
  processes until 0:00.
  - Check `ws-status` and `nvidia-smi` before any GPU use. GPUs 0–2 are often used by others; GPU 3 was
    idle on Dec 19.
  - All runs share **one** card (`runs/rolecarry/gpu_index`).
  - The user keeps part of the daily quota for their own daytime work.
- **Storage.** The home quota is about 1.9 GB. Everything big goes under `/tmp2/b13902044/rpl/`, which
  has **no backup**.
- **Python.** `uv run --extra rolecarry ...` only; no pip, no conda. Torch is pinned to `<2.12` with
  the cu128 index.
- **Long jobs.** Run them under cron (see section 4). Keep Claude tool calls under about 1 minute and
  launch long things detached (`setsid nohup ... & disown`).

## 4. Job infrastructure (`scripts/rolecarry/`, files in `runs/rolecarry/`)

- **`keeper.sh`.** A never-exiting loop. Every 120 s it runs `watchdog.sh`, which keeps one user session
  open so detached jobs survive.
  - Crontab: `*/5 * * * * /usr/bin/flock -n .../runs/rolecarry/keeper.lock /bin/bash .../scripts/rolecarry/keeper.sh >> .../runs/rolecarry/keeper.log 2>&1`.
  - Stop it with `touch runs/rolecarry/KEEPER_EXIT`.
  - The other crontab line, the old zsc-carry `g5b_watchdog.sh`, is idle and harmless.
- **`watchdog.sh`.** Two queues:
  - `queue.txt`: lines `NAME|cpu-or-gpu|train.py args`. A run is done when `NAME/final.pt` exists. Dead
    runs restart from `latest.pt`, and a run is abandoned after 6 tries.
  - `evalq.txt`: lines `OUT|evaluate.py args`. A job waits until every `.pt` it names exists.

  Control files:
  - `train_max` (now 4), `eval_max` (now 1);
  - `gpu_index` (now 3);
  - `gpu_guard`: GPU use stops when ws-status shows fewer than this many seconds left. Now 41000 s,
    i.e. it stops at 11.4 h left;
  - `GPU_ENABLE`, `STOP_ALL`;
  - a per-run `STOP` file makes a run save and exit.

  Archived queues: `queue.batch1`, `evalq.batch1`, `queue.diag`, `evalq.diag`.
- **`status.sh`.** One page: GPU quota, each run's last training row, evaluation states, and the tail of
  the watchdog log. Run it with `bash scripts/rolecarry/status.sh`.
- **`train.py`.** Own PPO in plain torch (the user asked: not SB3).
  - Forkserver CPU workers do the rollouts; the update runs on the GPU.
  - Writes `log.csv` per iteration, `latest.pt` every 5 iterations, `ckpt_XXXX.pt`, and `final.pt` at the
    end or at `--stop-at`.
  - Key flags: `--pool {axis,binary,quad,passive,leaders}`, `--ent-coef`, `--min-std`,
    `--soft-contacts`, `--p-dead-end`, `--role-targets a`, `--r-*` reward fields, `--stop-at`, `--resume`.
- **`evaluate.py`.**
  - Sets: `spec` (self-play), `fixed`, `switch`, `follow` (paired follow test).
  - `--roles axis`, `--tier val`, variants `base weak tap_slow`.
  - Baselines: `geo` (`RouteAgent`) and `comply` (`ComplianceAgent`).
- **`diagnose.py`** (new). Runs a learner on the training distribution and breaks outcomes down by
  partner family and by who failed. The module docstring and `results/rolecarry/diag/SUMMARY.md` have
  usage. Subjects: `geo`, `comply`, `zero`, `lazyC`, or a checkpoint path.

## 5. What happened and what we know

**Batch 1** (night Dec 18–19; `results/rolecarry/batch1/SUMMARY.md`):
- `B1_{axis,binary}_s{1,2}`: 15.6–17.0M decisions each.
- Neither arm learned. Spec self-play success was 0; with a passive follower it was 0; the best cell
  was 0.04–0.09. Collisions dominate.
- Training success plateaued at 0.03–0.08 from about 6M decisions, while the policy std collapsed
  0.61 → 0.15 (entropy coefficient 0).
- PLAN decision rules 3 and 4 fired: fix learning before any role question.
- Scripted baselines on val: geo 0.93 in self-play and 0.75 with a passive follower; comply 0.14 with a
  strong leader.

**Diagnosis** (Dec 19, 11:05–11:45; `results/rolecarry/diag/SUMMARY.md`):
1. **Leading is feasible and correctly rewarded.** Geo leads the training pool's passive partner to
   0.79 with return 3.0. Batch 1 policies get 0.01 with return 0.2: they creep and time out, or hit
   with their own robot. This is an exploration / optimisation failure.
2. **The pool's scripted leaders lead badly in 3D.** An ideal follower reaches only 0.08 with them,
   mostly because the leader's own robot hits obstacles.
   - Removing noise, delay, key quantisation, drags, switches and changes of mind gives at most 0.34.
   - With the pool's own passive behaviour as follower (`lazy0.9`): 0.22 for strong leaders, while geo
     leads the same follower to 0.79.
   - So the leader's *controller* is the cause. Differences from geo still to check:
     - decision-side route fields vs geo's field 0;
     - the leader's own following share c 0.05–0.3 vs 0;
     - speed 0.6–1;
     - the yield / patience machine.
   - About half of the training episodes (leaders + takeovers) are therefore near-unwinnable for the
     learner.
3. **Weak (steer) leaders never finish alone** at 45 s. The follower has to add effort along a weak
   intent. That is the intended skill, but there is no scripted ceiling for it.

## 6. Running now

Four diagnostic training runs: GPU 3, started 11:19, 3 workers × 32 envs each, seed 11. They stop at
8M decisions or 15:45 (expected around 13:30–14:00). They are under the keeper.

| run | args beyond the common ones | question |
|---|---|---|
| `D_pass_base` | `--pool passive` | does removing the hard partners alone let PPO learn to lead? |
| `D_pass_ent` | `--pool passive --ent-coef 0.005` | does exploration help? |
| `D_pass_soft` | `--pool passive --ent-coef 0.005 --soft-contacts` | do non-fatal collisions in training help? |
| `D_axis_ent` | `--pool axis --p-dead-end 0.15 --ent-coef 0.005` | does exploration alone fix the full pool? |

After each `final.pt`, the watchdog runs its val evaluation into `results/rolecarry/diag/D_*.json`
(n = 16 per task, base variant, about 5–10 min each, one at a time).

How to read the results:
- Compare training `success` (rolling mean in `log.csv`) with geo's 0.79 on the passive pool.
- In the evaluation, compare `follower` success with geo's 0.75, and `spec` with 0.93.

Expected GPU use: about 2.5 h on one card, roughly 3 GPU-h. At 11:03, 17.5 h of today's quota were
left.

Quick checks:
- `bash scripts/rolecarry/status.sh`;
- `tail runs/rolecarry/watchdog.log`;
- the per-run `log.csv`;
- `ps -u $USER -L | wc -l`.

## 7. Open decisions (discuss with the user before acting)

1. **Fix the scripted leader** (`partners.py` LEAD branch) so that a lazy follower reaches ≥ 0.7 with a
   strong leader.
   - This changes the partner pool, so it is a framing-level change. Do it as one principled change
     (for example, lead with geo's controller and keep intent strength and timing as the only role
     variables), not per-case patches.
   - Verify it with `diagnose.py --subjects lazy0.9 comply --pools leaders`.
2. **Learning recipe**, from the `D_*` results:
   - entropy coefficient or std floor;
   - soft contacts in training;
   - curriculum (passive pool first, then the full pool) or a warm start from a `D_pass_*` checkpoint.
3. **Weak-leader ceiling.** Write a scripted "assisting follower" that adds effort along the bar's
   motion, to know what success weak leaders allow, or lengthen nothing and accept a lower ceiling.
4. **Then rerun batch 1** (axis vs binary; 2 seeds each fit the 16 CPUs). Add quad and seed 3 only if
   compute is free.
5. **Later.** Cross-play adapter for Lucas's SB3 agents (allowed: playing against them is not reading
   Lucas's training), the 3D demo app, and sealed tests after a checkpoint is chosen.

## 8. Doc map

| File | Role |
|---|---|
| `docs/rolecarry/PLAN.md` | overall plan, framing decision, batch 1 design and decision rules, diagnosis, timeline (update when a decision changes) |
| `docs/rolecarry/PROGRESS.md` | day-by-day log (update after every step) |
| `docs/rolecarry/HANDOVER.md` | this page (rewrite when the user asks for a hand-over) |
| `docs/rolecarry/README.md`, `MIGRATION.md`, `RECIPE.md`, `PORTING.md`, `EVAL.md` | package overview, port record, training defaults, 2D → 3D translation, evaluation sets |
| `docs/rolecarry/legacy-2d/` | 2D history and findings, figures |
| `results/rolecarry/batch1/SUMMARY.md`, `results/rolecarry/diag/SUMMARY.md` | the Dec 19 result tables |
| user memory `~/.claude/projects/-tmp2-b13902044-rpl/memory/` | the standing rules above, in short form |
