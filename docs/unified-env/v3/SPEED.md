# Training speed (Dec 19): 3-4x more robot steps per second, same numbers

`scripts/tidycarry/train_ppo.py` now collects 3 to 4 times faster on the lab hosts and learns
exactly what it learned before. Commits `0a0358c`, `9430b97`, `7aeb7b8` and the one that adds this
file. All numbers below are from ws10 (2 x Xeon 8352V, cores 0-31, every process under
`nice -n 19 taskset`), with the V3_AD_LG arguments and real PPO runs of 0.45-3M robot steps
(ledger ids `SPD_*`). "Old" is commit `fdd3e59`.

## In one screen

1. **Same flags, old code next to new code** (disjoint cores, same time):

   | lanes x n_steps | cores | update threads | old steps/s | new steps/s | faster |
   |---|---|---|---|---|---|
   | 16 x 512 | 7 | 2 | 1401 | 3515 | 2.5x |
   | 16 x 512 | 14 | 4 | 1320 | 5640 | 4.3x |
   | 32 x 256 | 14 | 4 | 1714 | 6593 | 3.8x |
   | 64 x 128 | 14 | 4 | 2238 | 8044 | 3.6x |
   | 32 x 256 | 28 | 4 | 1630 | 7153 | 4.4x |
   | 64 x 128 | 28 | 4 | 2179 | 9610 | 4.4x |

   The 28-core rows ran alone (old and new one after the other). The 7-core pair ran while 16
   more cores were busy with the equivalence check.
2. **A full host** (30-32 cores in use, all runs at once, update threads = cores of the run):

   | runs x cores | lanes x n_steps | steps/s per run | host total |
   |---|---|---|---|
   | 3 x 10, old code | 16 x 512 | 1298 | 3.9k |
   | 3 x 10 | 16 x 512 | 3827 | 11.5k |
   | 3 x 10, look-ahead 4 (now the default), 6 update threads | 16 x 512 | 4281 | 12.8k |
   | 3 x 10 | 32 x 256 | 4210 | 12.6k |
   | 3 x 10 | 64 x 128 | 4397 | 13.2k |
   | 4 x 8 | 16 x 512 | 3115 | 12.5k |
   | 2 x 16 | 32 x 256 | 5306 | 10.6k |
   | 2 x 16 | 64 x 128 | 6135 | 12.3k |
   | 1 x 17 (14 more cores busy) | 16 x 512 | 6652 | |

   A full host gives 12-13k steps/s however it is split; before it gave 3.9k. Rows without a
   note used look-ahead 2 and as many update threads as cores; look-ahead 4 is worth 3-5%
   (3930 against 3754 in one round), and 6 update threads beat 4 and 10 on 10 cores (4281,
   4126, 3947 in one round; the three runs then differ in their trips, so read these as +-4%).
3. **Nothing about the learning changed.** The data the trainer sees is bit-identical to the old
   code for the same arguments, seed and actions, and whole training runs log the same trips
   (below, "Why the numbers are the same").

## Why it was slow, and what changed

The old code was not short of CPU: more cores did not help. Three things cost the time.

- **The route check of exam-like scenes (T1e) stopped every lane** for 250-300 ms on ws10 each time
  a T1e trip started. The search is now 2-3x faster with the same routes (`scene.route_steps`:
  flat arrays, the same visiting order and tie rule), and runs in slices of about 0.1 ms so
  that the next trips' scenes are built ahead while a worker has nothing to do (`--prefetch`).
- **Sleeping is expensive on the lab hosts.** They run the `powersave` governor: a process that
  sleeps for a millisecond wakes on a slowed-down core. A ping-pong test with about 1 ms of work
  per round took 3.5 ms per round with blocking pipes and 1.2 ms with polling. Workers and trainer
  now poll for a few milliseconds before they block (`--spin-ms`); workers block during the PPO
  update. Side by side on a full host: 4346 steps/s with polling, 2022 with `--spin-ms 0`.
- **One process and one pickled pipe message per lane.** Workers now hold several lanes each and
  share memory with the trainer; one byte per worker crosses per decision.

Smaller: frozen pool partners skip SB3's `predict` overhead (checked bit-equal at load, else
`predict` is used), guess targets are computed without a Python loop over steps, and the update
and the collection have separate thread counts (`--torch-threads`, `--collect-threads`).

New flags: `--vec-env fast|pipe` (default fast; pipe is the old layout), `--workers` (default:
allowed cores less one), `--prefetch` (default 4 trips), `--spin-ms` (default 5),
`--collect-threads` (default 1). `progress.csv` has new `speed/*` columns per rollout: seconds
collecting, updating, waiting for the lanes, worker seconds, scenes not ready.

## Why the numbers are the same

- **One definition of a lane.** `train_ppo.Lane` holds a lane's env, scene and partner draws,
  mirror, Reader, reward and guess targets, in the old order of random draws and env calls. Both
  vec envs drive it; `fast_vec.py` only moves bytes.
- **Tests keep the old code as the reference** (`tests/test_tidycarry_speed.py`, 24 tests): a
  frozen copy of the old worker loop and of the old vec-env assembly, the old route search and the
  old guess-target loop. Every number a lane sends (observations, rewards, ends, final
  observations, trip records, guess targets) is compared for self-play with self-mirror, scripted,
  and pool lanes with mirror and a partner Reader, for both vec envs and several worker,
  look-ahead and polling settings. Seeded bugs (route tie rule, node order, guess targets at trip
  ends, an extra draw on the scene stream, look-ahead using the real stream, wrong mirrored seat,
  partner Reader not reset, ramp off by one step, final observation after reset, trip records out
  of order) each fail these tests.
- **Old tree against new tree on ws10** (`SPD_eq_c2`, old `fdd3e59`, new `7aeb7b8`). The same
  actions replayed for 6000 decisions, digest of every step's observations, rewards, dones, final
  observations, truncation flags, trip records and guess log:

  | arguments | lanes | trips | result |
  |---|---|---|---|
  | V3_AD_LG (pool with mirror, scripted, self-play with self-mirror, Reader 5+5, guess) | 16 | 296 (176 grip loss, 64 collision, 33 timeout, 23 success) | identical |
  | every other switch (scene and penalty and noise ramps, clearance shaping, strain, timeouts as ends, 8 scene kinds, a pool partner with its own Reader) | 9 | 188 | identical |
  | plain self-play, no Reader | 5 | 173 | identical |

  Each row: old code = fast lanes with 7 workers = 3 workers without look-ahead = 5 workers
  without polling = `--vec-env pipe`.
- **Scenes and routes**: 13,152 scenes (T1, T4, T8, Maze; train and eval layouts; meta and every
  route pose) and 1,920 route searches give the same result with the old and the new code; scenes
  built in slices equal scenes built in one go (tests).
- **Whole training runs log the same trips.** With the same seed, old and new runs write the same
  `outcomes.jsonl` rows (every trip's kind, partner and outcome) over 450k steps and 40 PPO
  updates: 16 lanes on 7 and on 14 cores, 32 lanes on 14 cores. With 64 lanes the rows match
  over 600k steps when `--collect-threads 4` is given (the old code collected with the update's
  thread count); with the default of 1 thread they part after 20k steps, because torch rounds an
  88-row forward pass differently with 1 and with 4 threads. Same maths, different last bits.
  To replay an old run bit for bit, pass its `--torch-threads` as `--collect-threads` (slower:
  the extra threads compete with the polling workers unless `--workers` is lowered).

## The limit

Cost per decision on ws10 (measured in the benchmark runs and with each part alone):

| part | cost | note |
|---|---|---|
| one lane's step (worker) | 1.10 ms; 1.40 ms when about 30 cores are busy | MuJoCo and the env's Python around it; a pool lane about 15% more |
| trainer between two steps | 0.80 ms (16 lanes, 22 seats), 0.95 (32), 1.32 (64) | policy forward, VecNormalize, rollout buffer; the bare SB3 loop with a no-op env is 0.57 ms |
| PPO + guess update, per 11,264 transitions | 1.07 s (1 thread), 0.66 (2), 0.33 (4); on a full host with 10 cores: 0.50 (4), 0.40 (6), 0.58 (10) | lanes stand still; workers build scenes ahead, so threads = cores is too many |
| a trip's start | 2.1 ms env reset (MuJoCo model build) + a scene if not ready | every lane waits |

The rules fix the shape of a rollout: all lanes of a decision must finish before the policy can
act again, and the update may not overlap with collection. With C cores and W = C - 1 workers a
rollout cannot take less than

    n_steps x (trainer + ceil(lanes / W) x lane step) + update

(letting the trainer's core step lanes too gives the same ceil in every case below).

| run | this ceiling | measured | share |
|---|---|---|---|
| 16 lanes, 14 cores | 6011 | 5640 | 94% |
| 32 lanes, 14 cores | 7539 | 6593 | 87% |
| 64 lanes, 14 cores | 9054 | 8044 | 89% |
| 64 lanes, 28 cores | 10880 | 9610 | 88% |
| 16 lanes, 17 cores | 7743 | 6652 | 86% |
| 16 lanes, 10 cores, full host | 4434 | 3930 | 89% |

What the remaining 6-14% is: trip starts (the env reset stalls all lanes, 20-30 times per
rollout), and 0.1-0.2 ms per decision of signalling. What it would take to go further, in order of
size:

1. **The lane step itself** is 85-90% of all CPU per transition (on the laptop: MuJoCo 40%, the
   env's per-substep Python 20%, observations 15%). Only a faster env step moves the ceiling
   itself. That is physics code where bit-identity is hard to keep; not attempted.
2. **Trainer time and the update** are 20% and 17% of the wall time at 16 lanes on 14 cores.
   Overlapping either with lane stepping changes what is learned or needs the next observations;
   off-limits.
3. **Building the MuJoCo model ahead**, like the scenes (needs a `model` argument in `env.reset`):
   an estimated 2% at 16 lanes and 5% at 64. Not done.
4. **The host's turbo budget**: the same lanes cost 1.10 ms with half the cores busy and 1.40 ms
   with all of them busy. This is why a full host gives 12-13k steps/s however it is split. Not
   a software matter; turning polling off to rest the cores is far worse (above).

With unlimited cores (one lane per worker) the same formula gives about 8.6k steps/s for 16 x 512
and 17k for 64 x 128; the trainer and the update are then all that is left.

Whole lanes per worker waste cores when lanes / workers is not whole: 16 lanes on 13 workers
step no faster than on 8 by this formula (the busiest worker has 2 lanes either way; not
measured side by side). Cores beyond a whole divisor only help the update and the look-ahead.

## Recommendation for the next wave

- **Keep 16 lanes x 512** (the setting of the current V3_AD_LG runs, so results stay comparable)
  and run **3 runs per 32-core host, 10 cores each** (`taskset -c 0-9`, `10-19`, `20-29`) with
  `--torch-threads 6` and every other speed flag at its default (fast lanes, 9 workers from the
  taskset mask, 1 collection thread, look-ahead 4). Expect about 4k steps/s per run on a full
  host, against 1.3k now: 100M steps in 7 hours, not 21.
- More variants per host: 4 runs x 8 cores: 3.1k each (measured with 8 update threads; 5 should
  be a little better, as 6 was on 10 cores).
- Fewest hours per run: 17 cores (one lane per worker): 6.7k for 16 x 512 (measured with 17
  update threads; about 8 should do).
  Two such runs do not fit under the 32-core cap; pair one with a 10-core run.
- More lanes are faster per core (64 x 128 on 10 cores: 4.4k, +15%; 2 x 16 cores: 6.1k each), but
  n_steps is then smaller, which is a change to the learning setup: the guess head loses the
  rows within 25 decisions of a rollout's end (5% of rows at 512, 9% at 256, 19% at 128) and
  values are bootstrapped at more rollout ends. Take it only as a deliberate choice.
- Always give a run at least workers + 1 cores (the default does), never `--spin-ms 0` on the lab
  hosts, and leave `--collect-threads` at 1.

## How to extend

- A new lane feature (reward term, partner type, Reader layout, lane kind, scene kind) goes into
  `train_ppo.Lane` (and `lane_partners` for what a lane is given). Both vec envs pick it up;
  `fast_vec.py` needs no change unless the *shape* of what a lane returns changes (it carries
  observations, one reward, one done flag, guess targets per seat, and a trip record with final
  observations).
- A new argument must default to the old behaviour. Then `tests/test_tidycarry_speed.py` proves
  nothing else moved: `test_lane_sends_what_the_old_worker_sent` and
  `test_pool_lane_sends_what_the_old_worker_sent` (Lane against the frozen old worker loop) and
  `test_both_vec_envs_give_the_old_stream` (pipe and fast lanes against the old vec env). With
  the new switch on, the old loop cannot be the reference: test the feature on a `Lane`
  directly, and compare the two vec envs with each other through the `_vec_stream` helper of
  that file (they drive the same `Lane`, so they can only differ in transport).
- A new scene kind with a route check: build it through `make_scene_steps` so it can be built
  ahead; `test_train_scene_kinds_in_slices` compares sliced and whole builds.
- Work a lane does ahead of time must never touch its random streams: `Lane._plan` looks ahead
  on a copy (`test_looking_ahead_leaves_the_scene_stream_alone`).
