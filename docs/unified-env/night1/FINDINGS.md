# Night 1 findings (Dec 18, 05:00-12:15): getting past the post, and the first stranger tests

About 80 training runs over five rounds on ws2/3/4/6/7/8, plus three stranger matrices. Ideas came from
Batch 1 and an independent review by Codex (summarized at the end). Every run is in the ledger
(`N1_*`). Most variants have one seed: early signals. Numbers are held-out test trips (64 per trip
type; T1 = 51 blocked + 13 clear), from the best checkpoint where swept, else the end-of-run test.

## In one screen

1. **The post is solved for practical purposes.** Start from the open-floor robot (warm start)
   and train long: T1 went from **0-1/64 (Batch 1) to 42-50/64**, short trips stay 58-64/64.
2. **Training time matters most.** At 10M T1 steps every variant is 3-29/64; at 20M the good ones
   are 33-50; at 35M most stay flat (42-49).
3. **Best recipe ("stack")**: warm start + entropy 0.003 + post first never in the way (ramped in
   over 5M) + punishments ramped in over 5M + bump cost 0.05. Four seeds: 33-50/64 at 20M, 42-49 at
   35M.
4. **Strangers fail, for two different reasons.**
   - Open floor: robots carry with a copy of themselves (54-63/64) but not with strangers (0-2/64).
     They reach the goal, but cannot stop together.
   - T1: every robot learns a fixed side for the post. **Same side: strangers pass 18-32/51. Opposite
     sides: 0-3/51.** This is the team's "tie nothing breaks" failure, now measured.
5. **Practising with a pool of partners helps strangers about 3x on the open floor** (never-met
   partners: mean 38% vs 13% plain), and rescues an incompatible robot on T1 (never-met 22% vs 1%).
   It does **not** yet make a robot follow its partner's side: pool learners keep their own side.
   That is what the intent model (Reader + private knowledge) has to do next.

![T1 by training](t1_by_training.png)

## Round by round

| Round | What | Result |
|---|---|---|
| 1 (05:00) | 15 warm-start variants, 4 from scratch, open-floor extension, 2 open-floor seeds | Warm start fixes the short-trip collapse (53-64/64). T1 4-19/64. From scratch 0-6. |
| 2 (06:40) | Extend the 4 best by 10M; replicate winners; stack them | Extended runs 22-45/64 T1. Stack seeds 11-29 at 10M. |
| 3 (07:08) | Extend 4 more (combo, gentle from scratch) | Gentle punishment from scratch reaches 29/64 at 25M. |
| 4 (08:10) | Extend the top 15 by 15M | Stack 33-50 at 20M; second extensions mostly flat. |
| 5 (09:50) | Extend stacks again; T1 partner pool; rung-1 pool runs; T1 robots from other lineages | See strangers below. |

### What helped, what did not (one change from the warm-start base, 10M; base = 7-10/64)

| Change | T1 | Verdict |
|---|---|---|
| Entropy 0.003 | 21 (seed 1), 6, 7 (seeds 2-3) | Seed-dependent; strong when extended (45, 40) |
| Post first never in the way, ramped in | 15, 17 | Helps; 29-35 extended |
| Punishments ramped in over 5M ("slower punishment") | 12 | Helps when extended (33-34) |
| Bump cost 0.05 (from 0.2) | 14 | Helps when extended (22-25) |
| No reward normalization / timeout as real end / GAE 0.99 | 11 / 9 / 8 | No clear effect |
| Clearance shaping (keep distance from the post) | 10-11 | No clear effect |
| Small posts first | 10 | No effect |
| Fail penalty 2 (from 5) | 3 | Worse |
| lr 1e-4 | 5 | Worse |
| Entropy 0.01 / 0.02 | 12 / 14 | Fine, 29 extended (0.01) |
| Slow-turn wrist (warm from Batch 1's slow-turn run) | 3 | Worse |
| From scratch, any reward | 2-6 at 15M | Learns only after 25M+ (gentle: 29) |

Grip loss after a robot body touches the post is still the main failure in every T1 run (about 15-59 of
64 trips).

## Strangers

![open floor and first T1 matrix](strangers.png)

### Open floor (rung 1): pool practice vs never-met partners

Pool learners practised with frozen open-floor robots 1-3 (8 or 12 of 16 lanes); tested against
open-floor robots 4-6, which no learner ever met. Both seat orders, 128 trips per pair.

| Robot | With itself | Never-met 4 / 5 / 6 | Mean |
|---|---|---|---|
| pool, 8 lanes (seed 11) | 30/64 | 3 / 114 / 86 | 53% |
| pool, 8 lanes (seed 12) | 61/64 | 46 / 0 / 0 | 12% |
| pool, warm start, 8 lanes | 61/64 | 1 / 86 / 66 | 40% |
| pool, 12 lanes | 32/64 | 0 / 79 / 97 | 46% |
| plain open1 (+10M) | 60/64 | 3 / 9 / 109 | 32% |
| plain open2 | 60/64 | 0 / 0 / 0 | 0% |
| plain open3 | 63/64 | 30 / 0 / 0 | 8% |

Pool mean 38% vs plain 13%. Two pool runs got worse with themselves (30-32/64). Open4 is hard
for everyone; open1 and open6 happen to share a style.

### T1: side habits decide

![T1 stranger matrix](strangers_t1.png)

- Each robot's own side (self-play, blocked trips): right for stack 1/2/4, pen, ent+bump, both T1-pool
  robots; left for ent, clr, stack C. Every robot in a block of the same colour above passes with
  the others; across blocks, almost never.
- All these T1 robots descend from the same open-floor robot (open1): they are cousins. T1 robots
  trained from open2 and open3 (other lineages, 15 and 23/64 with themselves) fail with everyone
  (0-4/51).
- T1 pool (warm from a stack robot, half its lanes paired with ent/pen/clr/stackC): from stack 2,
  never-met partners rise from 1% to 22% (blocked) and pool members from 12% to 28%. From stack 1,
  no gain (it was already compatible with right-handers). Both pool robots keep going right.

## Codex review (summary)

Top hypotheses: (1) passing the post needs both robots to agree on a detour before contact, which
short-horizon credit and independent action noise rarely find; (2) the reward makes "early progress
then grip loss" competitive with "freeze"; (3) mixing T1 into training interferes with carrying.
Its proposed changes that we ran: warm start, in-the-way ramp, fail 2, bump 0.05, no reward
normalization, timeout as terminal, GAE 0.99, entropy 0.003, lr 1e-4, punishment ramp. Not run yet:
route-based progress (distance along a collision-free path), fixed post features appended to the
observation, matched T1/no-post step-zero comparison, a selection key different from the test key
(our checkpoint pick uses the first 32 of the 64 test scenes, so "best" numbers are slightly
optimistic; end-of-run numbers are not affected).

## What this means for the plan

- **Stage 0 (body carries) and the T1 base are done**: use the stack recipe from a warm start.
- **Rung 1** has its first answer: pool practice ~3x for never-met partners on the open floor.
- **Rung 2-3 now has a sharp target**: on T1, strangers fail exactly when their side habits differ.
  A robot that reads its partner's pull and switches side (Reader), or follows the one who knows
  (private waypoint), should turn the 0-3/51 cells green. This is the test for the intent model.

## Proposed next steps

1. T1 stranger pool built across lineages (warm starts from open1-6) so partners are true strangers.
2. Add the Reader (memory over own wrist force + bar motion) on the stack recipe, with practice
   partners of both side habits; test: does it follow a left-hander and a right-hander alike?
3. Private waypoint on T1 (one robot knows which side to pass): does the bar go the informed side
   with a stranger?
4. Fix the selection key in `sweep_checkpoints.sh` (fresh scenes for picking).

## Tools added tonight

`train_ppo.py`: `--init-from` (warm start, repairs unseen inputs), `--penalty-ramp`, `--r-clear`,
`T1clear` / `T1small` scenes, `--no-norm-reward`, `--timeout-terminal`, `--pool` / `--pool-lanes`
(frozen practice partners). `cross_eval.py` (stranger matrix), `sweep_checkpoints.sh` (best
checkpoint), `summarize_batch.py`, `analyze_run.py --model/--out`, `run_remote.sh CODE=`.
