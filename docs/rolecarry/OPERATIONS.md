# rolecarry — operations manual (Dec 21, 2026)

How to run things: machines, limits, ssh, cron, queues, evaluation, diagnosis, videos, trouble.
What the project is and where it stands: `HANDOVER.md`. Every path below exists on meow2; every
command is meant to be run on **meow2** from the repo root unless it says otherwise. `NAME`, `wsN`, `A`, `OUT`
and `PATH` are placeholders. What needs the user's OK first: `HANDOVER.md`, top table.

```bash
source ~/rpl-env.sh; cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

Start **every** shell with these lines. `~/rpl-env.sh` puts `uv` on the PATH and sends caches, temp
files and uv's python to `/tmp2`. Interactive shells on meow2 load it through `~/.bashrc`;
non-interactive ones (what an agent often gets) may not. It does not set the thread variables.

## 1. The machines

| Host | What it is | Use |
|---|---|---|
| `meow2` | shared GPU server; the agent, the repo, the queues and the cron loop live here | editing, small checks, dispatching, reading results |
| `ws1` ... `ws10` | shared CPU workstations, 144 logical CPUs and 755 GB each, no GPU | **all training and big evaluations** |
| `meow1`, `meow3` | other GPU servers | not used. ssh from meow2 to meow3 is not set up (host key check fails) |

### Limits on meow2

- **2048 threads per user** (`ulimit -u`). numpy and torch open about 48 threads per process unless told
  not to; about 20 such processes hit the cap. Then the user's systemd manager restarts and **every
  process of the user dies**: ssh, the agent, cron jobs, runs. This happened 8 times in one night.
  Hence the exports above. Check with `ps -u $USER -L --no-headers | wc -l` (about 200 is normal).
- **16 CPUs and about 31 GB** for the user (cgroup), although the machine has 48 cores. At most about
  12 worker processes; bigger jobs go to a ws host.
- **Home quota**: soft limit about 1.9 GB, about 1.75 GB used, hard limit about 2.9 GB (`quota -s`). Put
  nothing big in `~`; the Antigravity server (256 MB) and the Claude logs already live there. Everything
  big goes under `/tmp2/b13902044/rpl/`.
- **`/tmp2` has no backup**, on any host.
- **GPU quota**: 24 GPU-hours per day per user, reset at 0:00. It counts the time a process holds a
  GPU, not its load. Using N cards when fewer than N are idle costs (N + 0.2) x N per second. Over
  the quota, all the user's GPU processes are killed until midnight. Read `ws-status` (remaining
  quota, load of every host) and `gpu-policy` (the rules). The current line trains on **CPU only**;
  use a GPU only after asking the user, one card, chosen with `CUDA_VISIBLE_DEVICES`.

### Limits on ws1-ws10

- Also **2048 threads per user**; no CPU or memory cgroup.
- **Shared with other students.** Rule: one training run per host. Look at `ws-status` first and prefer
  idle hosts. Short evaluation bursts of up to 64 processes were fine on idle hosts.
- Home is the same NFS home as on meow2 (same `~/.ssh`, same quota). **`/tmp2` is local to each host**:
  a file under `/tmp2` on meow2 does not exist on ws3 until it is copied.
- On ws hosts call `.venv/bin/python` directly. `uv` is not set up in those shells.
- `ws-status` shows free memory, load and free `/tmp2` per host.

## 2. Connecting to the workstations

Already set up; it works from meow2 without a password:

```bash
ssh ws4 hostname                          # -> ws4
ssh ws4 'cd /tmp2/b13902044/rpl/who-leads && ls runs/rolecarry'
```

- `~/.ssh/config` has `Host ws*` with `IdentityFile ~/.ssh/id_ws` and the user name. GitHub uses the
  alias `github-rpl` (key `~/.ssh/id_rpl_github`); plain `git@github.com` fails. Never print, copy
  or commit private keys.
- In scripts add `-o BatchMode=yes -o ConnectTimeout=10`, so that a dead host fails instead of asking
  for a password.
- **Background job on a host.** Without the redirections and `-f`, ssh hangs:

  ```bash
  timeout 20 ssh -f ws7 "setsid nohup bash /abs/path/script.sh </dev/null >/dev/null 2>&1 &"
  ```

### Copying code and files to a host

| What | Command | Notes |
|---|---|---|
| code after an edit | `CODE_ONLY=1 scripts/rolecarry/ws_sync.sh ws4 ws6` | copies `src scripts tests cache`, `pyproject.toml`, `uv.lock` with `--delete`; prints `ok <versions>` |
| a new host, or a changed venv | `scripts/rolecarry/ws_sync.sh ws4` | also `.venv`, python, uv; about 80 s |
| diagnosis scripts under `results/` | `rsync -a --relative results/rolecarry/diag/U_wave1/endscan.py ws7:$PWD/` | `ws_sync.sh` does **not** copy `results/` or `runs/` |
| a checkpoint | `rsync -a --relative runs/rolecarry/S2GB_s60/final.pt ws7:$PWD/` | needed before `--init` or a diagnosis on another host |

All ten hosts have the venv, the banks and the scorecard scripts (checked Dec 21). **Sync before
launching** after every code change: a host with old code fails with `unrecognized arguments` or,
worse, runs the old behaviour silently. Do not sync to a host while a run that needs the old code may
restart there: the restart would use the new code.

## 3. How training runs start: cron, keeper, watchdog, dispatcher

You do not start training by hand. You add a line to a queue file; the cron loop does the rest.

```text
cron on meow2 (every 5 min, flock: only one keeper lives)
 └─ keeper.sh            endless loop; runs watchdog.sh every 120 s
     └─ watchdog.sh      reads runs/rolecarry/queue.txt and evalq.txt; starts local runs and evals
         └─ ws_dispatch.sh   for every host named in queue.txt: pushes that host's lines,
                             installs the host's own cron keeper if missing, pulls results back
cron on each wsN  ── keeper.sh ── watchdog.sh   starts, and restarts, the runs of its own queue
```

- `crontab -l` on meow2 must show the `who-leads/.../keeper.sh` line. The second line
  (`zsc-carry/scripts/g5b_watchdog.sh`) belongs to the paused 2D project: leave it alone.
- Why an endless keeper: when the user's last session on meow2 closes, systemd kills all their
  processes. A cron job that never ends keeps a session open.
- A run is **done** when `runs/rolecarry/NAME/final.pt` exists. A dead run restarts from `latest.pt`
  (from scratch if there is none), at most 6 tries.
- Do not edit `crontab`, `keeper.sh`, `watchdog.sh` or `ws_dispatch.sh` without a reason and the
  user's OK: both sides of the loop depend on them.

### Add a training run

1. Write the decision in `PLAN.md` first (rule and three checks, see `HANDOVER.md` section 2).
2. Sync the code to the host (section 2). If the run uses `--init`, copy that checkpoint too.
3. Append one line to `runs/rolecarry/queue.txt`: `NAME|wsN|train.py arguments`, without `--name` and
   `--device`, no spaces around `|`, no spaces inside the JSON. Names must be new. Copy the line of
   a similar run and change only what the experiment changes. An existing line as an example (do not add it
   again):

   ```text
   S2IB_s66|ws2|--seed 66 --workers 32 --envs-per-worker 20 --total-steps 120e6 --pool axis --p-dead-end 0.15 --leader-ctl geo --ent-coef 0.005 --std-anneal 0.6,0.15 --action-repeat 3 --seg 128 --ckpt-every 50 --threads 4 --start-curriculum {"skip0":0.8,"p_normal":0.25,"step":0.1,"up":0.3,"window":20} --critic-goal --r-hold-potential 1 --feat-rays 16 --r-proximity-per-s 0.2 --r-proximity-margin 0.2 --r-role-idle-per-s 0.2
   ```

4. Append its three evaluation lines to `runs/rolecarry/evalq.txt` (`OUT|evaluate.py arguments`; copy the
   three `S2IB_s66` lines and change the name). They wait for `final.pt` and run on the run's host.
5. After 5-10 minutes check that it really runs with the right settings:

   ```bash
   tail -5 runs/rolecarry/ws/ws2.watchdog.log
   ssh ws2 "cat $PWD/runs/rolecarry/S2IB_s66/status.json; tail -3 $PWD/runs/rolecarry/S2IB_s66/stdout.log"
   python3 -c "import json; print(json.load(open('runs/rolecarry/S2IB_s66/config.json'))['args'])"
   ```

6. Start its scorecard waiter (section 4). The keeper does not do that step.

**Keep 20 environments per worker**: the start curriculum lives in each worker, so another layout is
another experiment (SUMMARY K4).

### Watch, stop, estimate

- One page: `bash scripts/rolecarry/status.sh`. ws runs show `alive no` there because their process is
  on another host; judge them by `iter` and `status.json`.
- `runs/rolecarry/NAME/log.csv` has one row per iteration (column names in its first line).
  meow2's copy is refreshed every few minutes.
- Remaining time = (total iterations - iterations done) x (`time` / `iter`). `--total-steps 120e6` with
  640 envs is 489 iterations of 245,760 steps, about 29-31 s each: about 4 h. 30M runs with 160 envs
  take about 2-3 h.
- **Stop a ws run**: `touch runs/rolecarry/NAME/STOP` on meow2 **while its queue line is still there**,
  wait for the next round (it saves and exits), then delete the line. Deleting the line first does
  not stop it.
- **Pause everything on meow2**: `touch runs/rolecarry/STOP_ALL`. This also stops dispatching and pulling.
  Runs already on ws hosts continue. Remove the file to go on.
- Stop only processes that belong to this project and that you started or the user named.
- Other control files in `runs/rolecarry/`: `train_max` (2) and `eval_max` (1) for meow2 itself;
  `ws/wsN.train_max` and `.eval_max` for hosts (defaults 4 and 2); `gpu_guard`, `GPU_ENABLE`, `gpu_index` for
  GPU runs (not in use).

## 4. Evaluation

There are two separate evaluations per run:

| Evaluation | Started by | Output | Used for |
|---|---|---|---|
| `evaluate.py`, 3 per run (`NAME`, `NAME_geo`, `NAME_v7`) | `evalq.txt`, automatically | `results/rolecarry/diag/NAME*.json` and `.log` | extra reading, never the stage-2 selection |
| **role scorecard** (`calib.py`) | `scorecard.sh`, by you | `results/rolecarry/diag/Q_scorecard/eps_NAME.jsonl`, `eps2_NAME.jsonl`, `run_NAME.log` | **the stage-2 selection** |

```bash
# wait for final.pt, run the scorecard on the run's own host, pull the files back (safe to repeat)
setsid nohup scripts/rolecarry/scorecard.sh auto S2IB_s66:ws2 S2IB_s67:ws3 \
    >> runs/rolecarry/scorecard.log 2>&1 < /dev/null &
cat runs/rolecarry/scorecard.log

# read all arms by the registered rule (skips runs whose files are not there yet)
.venv/bin/python results/rolecarry/diag/U_wave2/rule2.py | tee results/rolecarry/diag/U_wave2/rule2.log
```

- One scorecard takes about 2-5 minutes on a host. If it ends in `FAILED`, read `run_NAME.log` on the host,
  remove that log there, and start it again with `scorecard.sh start NAME HOST`. A waiting `auto` picks it up.
- New arms must be added to `ARMS` and `CONTROL` in `rule2.py`.
- Baselines have to use the same settings. Do not compare numbers of different tiers, scene keys or
  `leader_ctl`.

## 5. Diagnosis tools

The first three take run checkpoints; more than 12 workers belongs on a ws host (copy script and
checkpoint first).

| Question | Command |
|---|---|
| How do the episodes end where the policy must lead? | `.venv/bin/python results/rolecarry/diag/U_wave1/endscan.py --ckpt A=runs/rolecarry/A/final.pt --ckpt B=... --out OUT --workers 12` |
| Does it notice the partner's role and change its push? | `.venv/bin/python results/rolecarry/diag/S_diag/headprobe.py --ckpt A=... --ckpt B=... --out OUT --workers 12` |
| Where does the 1-3 s resistance come from? | `.venv/bin/python results/rolecarry/diag/U_wave2/resgoal.py --ckpt A=... B=... --workers 12` |
| What happens at the role switch? | `results/rolecarry/diag/W_takeover/switch.py` (modes in its docstring), tables with `read.py` |
| Training curves of several runs | `.venv/bin/python results/rolecarry/diag/H/agg.py RUN... --block 33` |

**Trap:** `endscan.py` and `headprobe.py` want `--ckpt` repeated. `resgoal.py` wants **one** `--ckpt` followed by
a list; repeating it silently keeps only the last.

### Replays

```bash
export MUJOCO_GL=egl
# 1. record one scorecard episode (same scene, seat and seed; the outcome must match eps_NAME.jsonl)
.venv/bin/python results/rolecarry/diag/U_wave1/replay2.py --workers 1 --out results/rolecarry/diag/my_videos \
  --jobs '[{"row": "follower>leader", "task": "T1", "i": 0, "seat": 0, "subject": "runs/rolecarry/S2GB_s61/final.pt"}]'
# 2. render the .npz it printed as an MP4 beside it (about 30-60 s)
.venv/bin/python scripts/rolecarry/trace.py render PATH.npz --every 3
```

- Rows: `follower`, `leader_strong`, `leader_weak`, `leader_tap`, `leader>follower`, `follower>leader`,
  `leader>mind`, and `detour_strong`, `detour_weak`, `detour_tap` (these come from `eps2_`).
- To choose an episode, filter `eps_NAME.jsonl` by `row` and `outcome`; use its `task`, `i`, `seat`.
- `W_takeover/clip.sh` puts two replays into one video. No `%` in its labels (ffmpeg fails).
- In the plots the partner's wrist force is missing (`nan`): the recorder does not store it.

## 6. Python environment, tests, git

- Use `.venv/bin/python` for running. It has torch, mujoco, pytest, ruff and matplotlib. `uv run --extra
  rolecarry --group dev ...` also works on meow2. **No pip, no conda.** Do not run a bare `uv sync`: it
  removes extras such as torch from the venv that runs are using.
- Tests: `.venv/bin/python -m pytest tests/test_rolecarry.py -q`. More than 2 minutes on meow2, faster on an
  idle ws host. Lint: `.venv/bin/ruff check src scripts tests` (line length 100).
- `git push` works through the remote `origin` (`git@github-rpl:MarioFengW/who-leads.git`). `gh` is not
  installed. Commit or push only when the user asks for it.
- This checkout is a git **worktree** of `/tmp2/b13902044/rpl/ext/who-leads`. Its stash list is shared with
  that checkout, so do not use `git stash`. Do not switch branches here.
- `runs/` and `cache/` are git-ignored: checkpoints exist only on `/tmp2` (meow2 and the run's host).

## 7. When something is wrong

| Symptom | Likely cause and what to do |
|---|---|
| a new run does not appear after 10 min | `tail runs/rolecarry/watchdog.log` (`unreachable`?), then `runs/rolecarry/ws/wsN.watchdog.log`, then `stdout.log` in the run folder on the host |
| `unrecognized arguments` in `stdout.log` | old code on the host: `CODE_ONLY=1 scripts/rolecarry/ws_sync.sh wsN` |
| `No such file ... final.pt` with `--init` | copy the checkpoint to the host |
| `abandoned after 6 tries` | fix the cause, then remove `runs/rolecarry/NAME/tries` **on the host** |
| nothing is pulled back | is the keeper alive? `pgrep -u $USER -fa keeper.sh`. Cron restarts it within 5 min; is there a `STOP_ALL`? |
| all of the user's processes vanished | the thread cap. Cron restarts the loop and runs resume; find what ran without the 1-thread exports |
| GPU processes killed | GPU quota; wait for 0:00 |
| `Disk quota exceeded` | home is full: look for caches in `~` (section 1) and ask the user before deleting |
| a host lost power | its runs resume from its own `latest.pt` when cron is back; meow2 has a copy of the run folder |
