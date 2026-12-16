# carry3d compute: hosts, launching, where models live

Sources: co-carry-lab `AGENTS.md` and the run ledger @ c68431a, lesson 0061 (`dev/onepost` @ 53ba837), the
Dec 16 takeover notes and launcher in the user's private workbench. **No account IDs or personal paths here.**
The real values of `$REMOTE_ROOT`, the account name and `$WORKBENCH` live in the user's private agent memory.

- `$REMOTE_ROOT` = the project root on the lab hosts (under the account's `/tmp2` scratch area, never NFS
  `$HOME`).
- `$WORKBENCH` = the user's private scratch folder on the laptop (`agent-workbench/scratch/co-carry-lab/`), which
  holds the ssh wrapper, launcher, local model copies and analysis outputs.

## Hosts (status as of Dec 17 ~00:45)
| Host | Use | Notes |
|---|---|---|
| ws2, ws6, ws7, ws8 | training and evals ("hosts in use" in co-carry-lab AGENTS.md) | ws6 was paused for locked test 2 until it was scored Dec 16 21:04 |
| ws3 | In use since Dec 16 ~20:45 (user approved): One-Post trainings, evals (cores 24–27 under gate.lock), zoo shards (cores 28–29). The old "leave alone" rule is superseded. | in use |
| ws4 | In use since Dec 16 evening (user approved): ran OPpgf_s1, OPpgf_c and zoo shards. It was killed twice earlier on Dec 16, so be extra careful with load. The old "keep empty" rule is superseded. | in use, carefully |
| meow2, meow3 | CPU-only hosts used on Dec 15 (Open Floor runs) | cap 1600% / 30 GB; install CPU-only torch [0051] |

## Hard rules (lab cap; details and reasons in `LESSONS.md` [0061])
- 3200% CPU and 100 GB per person per ws host; 1600% / 30 GB per meow host. Shared by every agent and helper on
  the one account.
- An admin monitor checks every 5 minutes (minutes ending in 2 or 7) and kills **every** process of the account
  on a host in breach.
- Every job starts with `nice -n 19` and `taskset -c <range>` in its launch line. One core per lane at peak;
  64-lane runs do not fit. At most 2 new training jobs per host; one launch per host per 5-minute mark; none while
  `/proc/loadavg` is high. Never relaunch on a host after a kill — tell the user.
- Pause/kill/renice/taskset only one named run's printed, non-empty process list.
- Install CPU-only PyTorch wheels on the hosts [0051]; run `loginctl enable-linger` once per host [0059].

## How a run is launched (co-carry-lab pattern)
1. Write the ledger line first (id, host, one change, guess "expect X; if Y it means Z", keep/kill bar):
   `uv run --no-sync python scripts/board/log.py --by <you> run|verdict|stop ...` in co-carry-lab.
2. Locally: `bash $WORKBENCH/bin/launch_v10.sh HOST RUN "5000000 8000000 10000000" "<sb3_pair args>"`. Over one
   reused ssh connection (`$WORKBENCH/bin/rssh`) it prints the load, then starts two **systemd user units** in
   the code folder `$REMOTE_ROOT/co-carry-lab-onepost-v10`:
   - `op-<RUN>`: `run_op.sh` → `nice -n 19 taskset -c 0-23 python scripts/doorway/sb3_pair.py --output-dir <run> ...`
   - `gate-<RUN>`: for each step in the list, `gate.sh RUN STEPS` waits for the checkpoint within 1% below STEPS,
     takes the per-host lock `gate.lock` (flock, under the account's `/tmp2` area), **freezes its own training
     while it evaluates**, runs `onepost_eval.py <run>:<steps> eval.json --modes both --n 64 --workers 4`
     (nice 19, cores 24–27), writes `gate_<steps>/DONE`, and thaws the training.
   Eval-only jobs (side-told tests, push tests) also run as units (`st10-<RUN>`, `nudge-<RUN>`) under `gate.lock`
   on cores 24–27; zoo shards use cores 28–30.
3. Pause: `systemctl --user freeze op-<RUN>.service`; resume: `thaw`; stop: `systemctl --user stop op-<RUN>
   gate-<RUN>`. A frozen unit refuses `stop`: kill it through its own cgroup only after checking the path ends in
   `/app.slice/op-<RUN>.service`.
- Base One-Post recipe (plain75): `--task onepost --both-informed-frac 1.0 --gamma 0.998 --trip-progress
  --eval-modes both --route-progress --route-margin 0.70 --robot-steps 10000000 --lanes 16 --n-steps 4096
  --batch-size 16384 --post-radius-max 0.70 --blocked-share 0.125 --blocked-share-ramp 8000000
  --blocked-share-final 0.75 --seed 0`; add `--symmetric`, `--mirror-aug`, `--post-goal-frame`,
  `--side-told 0.5` per recipe. Corridor: `--task corridor`, warm start `--init-from <model>`.
- A 16-lane run costs about 10 cores; 10M steps took about 2–3 hours on Dec 16 (e.g. CR_warm_s1 21:03 → 23:01, OPstsym_s1 21:43 → 00:37).

## Remote layout (under `$REMOTE_ROOT`)
- `co-carry-lab/` base copy (never edit); code folders `co-carry-lab-onepost-v6` … `-v10` (v10 = 53ba837,
  v9 = 4111e2e, op5e = 5ede500 corridor).
- `runs/co-carry-lab/lab/<RUN>/`: `cmd.log` (launch line; last line `done (exit N)`), `run.out`, `progress.csv`,
  `outcomes.jsonl`, `checkpoints/model_<steps>_steps.zip` + `model_vecnormalize_<steps>_steps.pkl` every 1M,
  `gate_<steps>/{eval.out, eval.json, paths_blocked.png, DONE}`.
- `scratch-models/<RUN>_10M`: copied final models used for warm starts.
- `co-carry-lab-lt2/models/`: verified read-only copies of the 40 locked-test-2 robots (on ws3 and ws6).
- Open Floor runs (Dec 15–16) used tmux sessions and `co-carry-lab-op*/gates/<run>.log` instead of units.

## Where key checkpoints live (host = where it trained; the zoo also copied all 10M panel models to
`$WORKBENCH/zoo/models/`)
| Run | Host | Run | Host |
|---|---|---|---|
| OPu_big75r | ws7 | OPstsym | ws3 |
| OFbig75r_s1 | ws2 | OPstsym_s1 | ws3 |
| OPu_big75r_s2 | ws8 | OPq8_n4096_pgf | ws8 |
| OPu_big85 | ws7 | OPpgf_s1 | ws4 |
| OPu_big85_s1 | ws8 | OPpgf75, OPpgf75_s1 | ws2 |
| OPsym75 | ws7 | OPpgf_c | ws4 |
| OPsym75_s1 | ws8 | OPc85_s0 | ws7 |
| OPmaug75 | ws3 | OPc85_s1 | ws2 |
| CR_warm | ws3 | CR_warm_s1, CR_s0 | ws2 |
| OPq8_n4096_look | ws8 | Open Floor A0/A1/sym/MPool robots | ws3, ws6, ws8, meow3 (see ledger `host`) |

Local copies: `$WORKBENCH/zoo/models/` (17 One-Post models), `$WORKBENCH/models-dec16/`, `$WORKBENCH/models/`
(Open Floor). 39 frozen Pillar robots: co-carry-lab `checkpoints/` (`checkpoints/MANIFEST.md`).

## Why the scripts live outside the repo
`rssh`, `launch_v10.sh`, the zoo loop and the takeover notes embed the account name, host paths and ssh
settings. They stay in the user's private workbench so no IDs enter a shared repo; agents get their location
from the user's private memory. Lessons on ssh: [0054, 0056, 0057] in `LESSONS.md`.
