# Post Floor runs: table, guesses and bars (written before any data, Dec 17 ~04:00 Taipei)

Plan: `PLAN.md` (same folder). User OK Dec 17 ~03:45: waypoint bonus paid at success only (option b), keep the
12.5% -> 80% ramp of the in-the-way share, one quick check run, then a batch of up to ~10 runs across hosts.
Bars below are fixed; an override by the user is written next to the unchanged bar.

Recipe R = `--task postfloor --symmetric --post-goal-frame --both-informed-frac 1.0 --gamma 0.998 --trip-progress
--route-progress --route-margin 0.70 --robot-steps 10000000 --lanes 16 --n-steps 4096 --batch-size 16384
--eval-modes both --torch-threads 4 --blocked-share 0.125 --blocked-share-ramp 8000000 --blocked-share-final 0.8`
(launched with `scripts/carry3d/run_remote.sh ID CORES ...`: nice 19, taskset of 15 cores, 2 runs per host).

## 0. Quick check run (code check, not a result)
| Run | Host | Args | Pass bar (all must hold) |
|---|---|---|---|
| PFcheck_wp5 | ws4 | R + `--waypoint-bonus 5 --seed 99 --robot-steps 400000 --blocked-share-ramp 250000` | ends with exit 0; `progress.csv` `scene/blocked_frac` near 0.125 in the first rows (one row: about 0.0-0.35) and 0.65-0.95 in rows after 250k steps; `waypoint/<case>_n` present for end0 / end1 / both / none; end-of-run eval has rows for all 4 cases; saved `vecnormalize.pkl` records waypoint `pay_on = success` and task postfloor; speed measured (robot steps per second). Learning is not judged. |

Guess: passes; about 1,000-1,500 robot steps per second without numba. If it fails, fix the code and rerun the check
before any batch launch.

## 1. Batch (launch only after the check passes; at most one launch per host per 5-minute mark)
| Run | Host, cores | Args | Why |
|---|---|---|---|
| PF_base_s21 | ws2, 0-14 | R `--seed 21` | crux of the new task; plain partner |
| PF_base_s22 | ws3, 0-14 | R `--seed 22` | second seed |
| PF_base_s23 | ws4, 0-14 | R `--seed 23` | more plain partners for the later pool |
| PF_base_s24 | ws6, 0-14 | R `--seed 24` | (practice vs held-out split decided later, by seed) |
| PF_wp5_s25 | ws2, 15-29 | R `--waypoint-bonus 5 --seed 25` | does a robot pass its own spot and still finish? |
| PF_wp5_s26 | ws3, 15-29 | R `--waypoint-bonus 5 --seed 26` | second seed |
| PF_wp12_s27 | ws4, 15-29 | R `--waypoint-bonus 12 --seed 27` | firmer partner (wants its side more) |
| PF_wp12_s28 | ws6, 15-29 | R `--waypoint-bonus 12 --seed 28` | second seed |
| PF_wp1_s29 | ws7, 0-14 (after the POOLsym final test) | R `--waypoint-bonus 1 --seed 29` | gentle partner |
| PF_wp1_s30 | ws8, 0-14 (after the POOLsym final test) | R `--waypoint-bonus 1 --seed 30` | second seed |

The B = 1 / 5 / 12 runs build partners of different firmness for stage 4-5; they are not a ranking of B.

### Guesses (one line each, before data)
- PF_base: expect self-play BLOCKED success >= 50% at 10M (end-of-run eval, both informed); if < 10% and flat at
  3M, the bigger floor / larger posts are too hard at this budget (step back: smaller posts or a shorter trip first).
- PF_wp5: expect single-holder hit rate >= 60% with success within 10 points of PF_base at 10M; if hits stay near
  the matched probe's rate, the robot ignores the spot (bonus too small or input unused).
- PF_wp12: expect higher hit rate than wp5 and maybe a few points lower success; if success falls > 20 points below
  PF_base, the bonus is pulling the bar off the route even with pay-on-success.
- PF_wp1: expect hit rate between the probe's and wp5's; if equal to the probe's, B = 1 is too weak to matter.

### Bars
- 10-minute bar (each run): keep unless it crashes, logs NaN, or has no finished trips; kill only that run's printed,
  non-empty process list.
- 3M bar (about 1 h in): if a run's training success (all trips) is < 10% and flat over its last 1M steps, stop that
  run and bring the user the trajectory plots of 4 random rollouts (no automatic relaunch).
- 10M bars: the guesses above, read from the end-of-run eval. No ranking from these runs alone: ranking needs >= 2
  seeds and >= 128 test episodes per arm (`onepost_eval --task postfloor`, key 20261717, all waypoint cases), run
  after training. The final test key is not used until a pre-registered test.

## Results
(fill after data; never edit the bars above)
