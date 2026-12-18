# rolecarry — progress log

Newest first. Plan and decision rules: `PLAN.md`.

## 2026-12-19 (night, meow2)

- 00:30 The user approved batch 1 and the night budget:
  - at most 16 GPU-h tonight (the user keeps the rest of the day's 24 for the morning);
  - CPU unlimited;
  - long jobs under cron;
  - check `nvidia-smi` first and prefer an idle GPU.
- 00:40 Committed the migration locally: `4e4623b` on `uuuu9923/zsc-carry`, not pushed.
- 00:45 Partner pools (`--pool axis | binary | quad`):
  - "axis": one authority axis, leaders of varied strength (strong / weak steady / taps);
  - "binary": full-strength leaders only (the control);
  - "quad": the 2D v7 five families, unchanged.
  - The role head predicts partner authority only by default (`--role-targets a`).
  - New one-axis evaluation scenarios (`--roles axis`): `leader_strong`, `leader_weak`, `leader_tap`,
    `follower`, `hesit`; switches `leader>follower`, `follower>leader`, `leader>mind`.
  - 14 rolecarry tests pass.
- 00:50 The first bank build died with a session restart (it was a child of the session). Relaunched
  detached (`setsid`); all long jobs now go through `scripts/rolecarry/watchdog.sh` under cron.
- 00:55 Scene banks done (512 scenes each, about 50 MB each):
  - T1: 104 scenes without a decision, 408 with one;
  - T4: 162 / 269 / 75 / 6 with 0 / 1 / 2 / 3 decisions;
  - T8: 280 / 152 / 64 / 14 / 2 with 0–4 decisions;
  - route lengths 6.6–17.6 m.
- 01:00 Benchmarks (`scripts/rolecarry/benchmark.py`): a PPO update of 32k samples takes 2.8 s on CPU
  when the machine is quiet (13 s under load) and 1.0 s on a GPU, so all runs share **one** GPU
  (`runs/rolecarry/gpu_index`; the quota charges per card). Rollout: about 290 decisions/s per worker
  under random actions.
- 01:02–01:52 Every launch of the batch died within seconds, together with the Claude session and the
  cron-launched jobs. The user's systemd manager restarted at each one (journal: 00:48, 01:02, 01:05,
  01:15, 01:20, 01:30, 01:35, 01:52). **Root cause: meow2 caps each user at 2048 threads**
  (`ulimit -u`, `/etc/security/limits.d/wslab.conf`). Each numpy / torch process opens about 48
  threads per pool by default; 20 processes hit the cap, after which nothing of the user (ssh, cron,
  the runs) can start a thread. Fixes:
  - `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` for everything the watchdog launches
    (a run now uses about 12 threads);
  - `scripts/rolecarry/keeper.sh`, a never-exiting cron job (flock) that runs the watchdog every 2 min
    and keeps a session open;
  - tool calls from Claude kept under a minute.
- Also found: **the user's cgroup allows 16 CPUs** (`cpu.max`) and about 31 GB of memory, not the
  machine's 48 cores. So batch 1 is cut to **2 arms × 2 seeds** (4 runs × 3 workers × 32 envs, segment
  128 = 12,288 samples per iteration), not 2 × 3 as planned. Seed 3 goes later.
- 01:55 Batch 1 running:
  - `B1_axis_s1`, `B1_binary_s1`, `B1_axis_s2`, `B1_binary_s2` on GPU 2 (shared), about 1,000
    decisions/s each;
  - `--stop-at 2026-12-19T07:00`: expect about 18M decisions per run;
  - evaluation is queued for 07:00 (cron sets `eval_max` to 1): validation scenes key 1, val tier,
    T1 / T4 / T8 × 32 scenes, both seats, one-axis roles, paired follow (base / weak / tap_slow), plus
    the geo and comply baselines;
  - GPU guard: GPU use stops when the quota left drops below 10 h (the night uses at most 14 of the
    16 GPU-h allowed).
