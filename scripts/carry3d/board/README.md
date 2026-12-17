# who-leads run board

One page that shows every carry3d run (running, planned, ended) without asking an agent. Ported from
co-carry-lab `scripts/board/`; run status is **read from the machines**, the ledger only adds what a machine
cannot know (why, guess, keep/kill bar, verdict, asks).

```
scripts/carry3d/board/board.sh start     # start collector + web page (safe to run twice); prints the URL
scripts/carry3d/board/board.sh status    # collector up? page up? how old is board.json?
scripts/carry3d/board/board.sh stop
scripts/carry3d/board/board.sh restart   # after editing watch.sh or the app
uv run --no-sync python scripts/carry3d/board/collect.py   # one manual refresh
```

Page: **http://127.0.0.1:4181/** (localhost only; co-carry-lab's board uses 4180, so both can run).
Two detached `screen` sessions: `wlboard` (collector, refresh every 3 min) and `wlboard-web` (`vite preview`).
Output and logs (`board.json`, plain fallback `index.html`, `watch.log`, `web.log`, `build.log`):
`~/agent-workbench/scratch/who-leads/board/`. The React app lives outside the repo in
`~/agent-workbench/scratch/who-leads/board-app/` (a copy of co-carry-lab's app; its `vite.config.ts` serves
`/board.json` from the folder above). If that folder is gone, see co-carry-lab `scripts/board/README.md`,
"Rebuilding the app from nothing".

## Config

- `config.json` (committed, nothing private): hosts, task blocks by id prefix (`PF` Post Floor, `POOL`
  One-Post pool, `EV` Evaluations, `OP` One-Post Floor, anything else Earlier), timings, this repo's ledger.
- `config.local.json` (gitignored; template `config.example.json`; `$BOARD_CONFIG_LOCAL` may point elsewhere):
  `runs_dir` (the runs folder on the hosts, `$REMOTE_ROOT/runs/who-leads`), `rssh` (the ssh wrapper),
  `note_ledgers` (older ledgers read for notes only, e.g. co-carry-lab's), `orca`, `orca_workspaces`.
  The account name and remote root stay out of the repo, as `AGENTS.md` asks.

## How it works (read-only on the hosts)

- `probe.py` runs on each host over one shared ssh connection (`rssh host 'BOARD_RUNS=... python3 -'`), **one
  call per host per refresh**. It lists `runs_dir/<ID>/`, reads `cmd.log` (last line `<time> done (exit N)`),
  `outcomes.jsonl`, `eval.json`, counts checkpoints, and reports cores, load, memory and tmux sessions. No writes,
  no `du`, no walks.
- Live runs come from `ps`: a python process belongs to `<ID>` when its `--output-dir` (sb3_pair via
  `run_remote.sh`) or its first argument after the script (`onepost_cross_eval.py OUT ...`) is under `runs_dir`.
- An eval folder made of shard sub-folders (`EVpool1/<shard>/run.log`, as `run_host.sh` writes them) shows as one
  run with `ended / total shards`; the same id on several hosts merges into one card (host `ws7+ws8`). It is
  finished when every shard's `run.log` ends in `done (exit 0)`, failed if any shard exited non-zero.
- `collect.py` merges the probes with the ledgers and writes the page; status rules are in `status.py` (tested in
  `tests/carry3d/test_board_status.py`). Shown: folders with `outcomes.jsonl`, shard eval folders, folders named
  in a ledger, and any live run. Status words: see co-carry-lab `scripts/board/README.md`.

## Ledgers and logging

This repo's ledger is `docs/carry3d/runs/ledger.jsonl` (append-only, last entry wins per field; the repo
`.gitignore` ignores `runs/`, so add it with `git add -f`). Older ledgers in `note_ledgers` are read-only: they add
notes to run folders found on the hosts, never runs, asks or agents of their own, and their `task` is ignored.
Only this repo's ledger can plan a run or hold asks.

```
B="uv run --no-sync python scripts/carry3d/board/log.py --by <your name>"
$B run --id PF_x_s1 --host ws2 --title "<plain words>" --change "<the single change>" \
   --guess "expect X; if Y it means Z" --bar "<keep/kill bar>" [--status planned] [--kind eval] [--task postfloor]
$B verdict --id PF_x_s1 --verdict pass|fail|killed|inconclusive --note "..."
$B stop --id PF_x_s1 --reason "..."
$B restart --id PF_x_s1 --note "..."
$B ask --text "<decision waiting on the user>"
$B resolve --ask 1 --note "user said ..."
$B agent --name <who> --doing "<one line>"
uv run --no-sync python scripts/carry3d/board/log.py show
```
