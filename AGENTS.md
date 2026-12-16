# Agent rules: carry3d part of who-leads

These are Lucas's agent rules for the **carry3d** work (MuJoCo 3D bar carry past a post, IPPO), migrated from
his co-carry-lab repo. Teammates and their agents may follow them; they do not override Mario's repo rules in
`README.md` (pinned upstream commits, paired trials, bootstrap intervals over seeds), which apply to everyone.

## Start here
1. Read `docs/carry3d/DIRECTION.md` (research question, principles, design decisions), then `docs/carry3d/CURRENT.md` (top 5-line block first): active direction, live jobs, deadlines.
2. Then `docs/carry3d/RESULTS.md` for numbers and `docs/carry3d/findings/IDEAS.md` for what is alive or dead.
3. Before debugging, launching runs, or changing training/eval code: grep `docs/carry3d/LESSONS.md` by symptom.
4. Terms and run names: `docs/carry3d/GLOSSARY.md`. Hosts and launching: `docs/carry3d/COMPUTE.md`.

## Working with the user
- Keep messages short, plain and jargon-free; define every acronym the first time.
- Keep the active direction frozen unless the user asks to pivot (Dec 18 poster freeze, Dec 21 soft poster,
  Dec 28 demo).
- **Check-in before any new training design**: send 5 plain lines (what the robots physically do now, the single
  change, the 10-minute keep/kill bar) and wait for approval. Eval-only runs of existing checkpoints need none.
- **One orchestrator** talks to the user and keeps `docs/carry3d/CURRENT.md` current whenever direction or live
  jobs change. Hand legwork (run watching, builds, analysis) to short-lived subagents that report to the
  orchestrator. Run one copy of each run. When the user says "just discussing", discuss only.
- Prefer generalizable reinforcement learning (RL) design principles over task-specific hand-made mechanisms or
  "more diverse data" answers.
- Commit on your own branch when it helps; ask before committing on `main` or pushing. Commits carry no AI
  attribution (no co-author trailer, no "generated with" line).

## RL workflow: physics before specs
- Start every idea with its **crux**: one sentence naming the one thing that must be true for it to work. Test
  the crux in its cheapest form first; geometry, realism and extra arms come after it passes.
- Prove a stripped-down easy baseline learns (>80% success in a ~5-minute run) before multi-ticket specs, extra
  arms or code audits; then add one realism constraint at a time (lesson 0052).
- Before each run, write a one-line guess in the run table: "expect X; if Y instead, it means Z".
- **Bars before data**: write every keep/kill bar and win rule before the data, and keep it as written. An
  override (by the user) is recorded openly next to the unchanged bar.
- One question at a time: no sweeps of one-change variants. Rank anything only with **≥ 2 seeds and ≥ 128 test
  episodes** (a 32-trip gate moves about ±10 points).
- After any failed training run, look at a 2D trajectory plot or rollout GIF of ~4 randomly picked rollouts
  before proposing hypotheses or code changes.
- **Three fails, step back**: after three failed runs in the same framing, call a skeptic or bring the user a
  reframe.
- Skeptic = a single-round, fresh-context subagent handed the run table, plots and code diff (not your
  conclusion), asked for the cheapest test that would prove the idea wrong. Use it after results exist, at a
  three-fail step-back, or before a major compute spend. Say in any report when it is the same model family.

## Two modes: Debug vs. Claim
- **Debug mode** (until RL clears learnability): 1 seed, 5–10 minute runs, visual trajectory checks, compact run
  table. Skip pre-registration, multi-seed sweeps and full-grid evals of 0%-passing checkpoints.
- **Claim mode** (once a method works): freeze code; pre-register the rule and win bar in a file; have the eval
  code, environment and observations reviewed for anything that could inflate the number; evaluate on fresh
  scene seeds across all actor-index × bar-end assignments; report success, 8 cm docking and Detach together.
  Self-play scores are never stranger evidence. **Dev-seed gains never count as claims** (lesson 0018). Report
  failures as failures.

## Processes and machines
- Kill only verified PIDs: print the run's process list, check it is non-empty and names that run, then act.
- Local: `uv run ...` inside the project directory; `OMP_NUM_THREADS=1` for parallel CPU evals.
- Remote lab hosts: everything lives under `$REMOTE_ROOT` (the account's `/tmp2` area, never NFS `$HOME`). The
  real account name, `$REMOTE_ROOT` and the ssh wrapper's location are in the user's private agent memory; they
  stay out of this repo. Reach hosts with few, batched calls over one reused ssh connection. Install CPU-only
  PyTorch wheels (lesson 0051).
- **Lab cap** (the account was whole-host killed six times on Dec 16): 3200% CPU and 100 GB per person per `ws*`
  host, 1600% / 30 GB per meow host, shared by every agent and helper on the one account. An admin monitor
  checks every 5 minutes (minutes ending in 2 or 7) and kills **every** process of the account on a host in
  breach. So:
  - put `nice -n 19` and `taskset` in every launch line; budget one core per lane at peak (64-lane runs do not fit);
  - at most 2 new training jobs per host, one launch per host per 5-minute mark, none while `/proc/loadavg` is high;
  - after a kill, leave that host alone and tell the user;
  - aim pause/kill/renice/taskset at one named run's printed, non-empty process list, never at the whole account.
- Unattended loops (cron, run scripts): verify real artifact/log growth each round rather than exit code 0, and
  stop after 2 empty rounds (lesson 0037).

## Logging
- Lessons: reusable code, infra, physics, eval or RL-math traps only, appended to `docs/carry3d/LESSONS.md` with
  a reason; one-off run outcomes go in `docs/carry3d/RESULTS.md` or a run table (lesson 0053).
- Archived pre-registrations and the old run ledger in `docs/carry3d/runs/` stay unedited; add new files beside them.
