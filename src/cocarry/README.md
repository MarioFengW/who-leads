# cocarry: MuJoCo two-robot bar carry

Source: co-carry-lab branch `dev/onepost`, commit `53ba837` (the "v10" code the remote runs use).
Files are byte-identical to that commit except path edits (`scripts/doorway` -> `scripts/carry3d`,
test root `parents[1]` -> `parents[2]`). Training and eval scripts: `scripts/carry3d/`. Tests:
`tests/carry3d/`.

## The environment

Two wheeled planar robots (Movers) hold the two ends of a free 3D Bar in MuJoCo and must carry it to a
goal and hold it there. No messages: each robot runs its own copy of a policy and only feels the other
through the Bar (wrist force/torque). Tasks (`sb3_pair --task`):

- `openfloor`: open arena, goal on a dock line.
- `onepost` (One-Post Floor, `onepost.py`): 8 x 8 m walls, one round post; half the scenes BLOCKED (post on
  the start-goal line, the pair must pick a side), half CLEAR. 2 s goal hold, 32 s limit.
- `corridor` (`corridor.py`): 8 x 2.2 m corridor, one post near the centre line, all BLOCKED.

Core physics: `env.py` (`CarryingEnv`); task wrapper and observation masking: `doorway.py`
(`HiddenGoalDoorway`); per-lane physics and reward used by the SB3 trainer: `doorway_train.py`
(`_PhysicsLane`). `train.py`, `certify.py`, `oracle.py`, `classical.py`, `cross_eval.py`, `eval.py`,
`export.py`, `_disturbances.py` are older Pillar-task code carried only because the modules above import
from them.

## Timing

One physics Step = 20 ms (10 MuJoCo substeps of 2 ms). One decision = 2 physics Steps (40 ms, 25 Hz).
An episode is at most 800 decisions = 32 s. `--action-hold K` repeats each policy action for K decisions.

## Speed path (`_fastphys.py`)

`env.py` is no longer byte-identical to 53ba837: `CarryingEnv.step` runs the sub-steps of a Step through
a numba kernel (`_fastphys.py`) that calls MuJoCo's C functions directly and reproduces numpy's
summation orders (probed per CPU), so results are bit-for-bit the same as the numpy loop
(`tests/carry3d/test_bitwise_reference.py`, reference recorded before the change). Without numba, or with
`COCARRY_FAST=0`, the numpy loop runs. On a lab host without numba in the venv, install it beside the code
(`uv pip install --target <dir>/_deps --no-deps numba==0.68.1 llvmlite==0.50.0`) and put `<dir>/_deps` on
`PYTHONPATH`; set `NUMBA_CACHE_DIR` to a `/tmp2` folder. Benchmarks: `scripts/carry3d/bench/`.

## Observation

Each robot sees its own history of 4 frames (oldest first), 120 numbers per frame:

| Slice | Content |
|---|---|
| `[0:7]` | own Mover state |
| `[7:14]` | partner Mover state: all zeros in the per-robot input (partner hidden) |
| `[14:23]` | Bar state |
| `[23:29]` | own wrist wrench (force, torque) |
| `[29:32]` | own grasp command |
| `[32:36]` | goal (index 35 = goal seen flag) |
| `[36:48]` | four wall half-planes |
| `[48:120]` | eight obstacle slots of 9 numbers |

Obstacle slots: 0-1 = the two parked doorway boxes (zeros with `--blank-parked`); slot 2 (`66:75`) =
the post; slot 3 (`75:84`) = post in the Bar-to-goal frame (`--post-goal-frame`); slot 4 (`84:93`) =
lookahead clearance gaps (`--lookahead`); slot 5 y entry (index 96) = told side, +1 left, -1 right,
0 not told (`--side-told`, `sidetold.py`). With `--time-obs` a time-left number is appended.

## Action

Per robot, 3 numbers in [-1, 1]: twist `vx, vy` (in the Bar frame, scaled to 0.45 m/s) and `turn`
(yaw rate, scaled to 0.9 rad/s). The env takes the pair as shape (2, 3).

## Training: `scripts/carry3d/sb3_pair.py` main flags

Run from the repo root. Full list: `uv run python scripts/carry3d/sb3_pair.py --help`.

| Flag | What |
|---|---|
| `--output-dir DIR` | where `model.zip`, `vecnormalize.pkl`, `progress.csv`, `checkpoints/` go (required) |
| `--task {openfloor,onepost,corridor}` | which task |
| `--robot-steps N` | training length in Mover-steps (default 12M) |
| `--lanes N` | parallel env lanes (default 16), one subprocess each |
| `--in-process` | run all lanes in one process (DummyVecEnv) instead of subprocesses |
| `--seed N` | training seed |
| `--init-from DIR` | warm start from a saved run |
| `--recurrent` | RecurrentPPO (sb3-contrib) instead of PPO |
| `--symmetric` | mirror-equivariant policy (`sb3_symmetric.py`) |
| `--mirror-aug` | left/right mirror data augmentation (`sb3_mirror_aug.py`) |
| `--side-told FRAC` | tell one or both robots which side to pass in a FRAC share of BLOCKED scenes |
| `--post-goal-frame`, `--lookahead` | extra post inputs in obstacle slots 3 and 4 |
| `--route-progress`, `--trip-progress` | progress shaping along the route around the post, per trip |
| `--clearance-band M` | cost for Mover bodies or Bar closer than M m to the post or a wall |
| `--post-range M` | sense the post only within M metres of the Bar |
| `--action-hold K` | apply each action for K decisions |
| `--time-obs` | append time left to the input |
| `--checkpoint-every N` | save model + normalizer every N Mover-steps |
| `--lr`, `--n-steps`, `--batch-size`, `--n-epochs`, `--gamma`, `--ent-coef` | PPO settings |
| `--torch-threads N` | torch threads per process (default 1) |
| `--partner pool --partner-specs SPEC ... [--block K]` | every lane: one learner next to a frozen saved robot (own normalizer and inputs, half mirrored, either Bar end; `sb3_pool.py`); success split by partner in `outcomes.jsonl` |

## Evaluation scripts (`scripts/carry3d/`)

- `onepost_eval.py`: success / crash / timeout on fixed One-Post (or corridor) eval scenes, self-play.
- `onepost_cross_eval.py`: pairs two different runs (one at each end) to test conventions.
- `sidetold_eval.py`: side-told runs: does the untold robot follow the told side.
- `sb3_stranger_eval.py`: loading helpers (`load`, `Seat`) and open-floor stranger pairing.
- `corridor_check.py`: sanity checks and plots of corridor scene sampling.
- `onepost_plot.py`, `sb3_paths.py`: 2D trajectory plots; `sb3_eval_checkpoint.py`: score a checkpoint.
- `deploy_remote.sh HOST`: copy `src/` and `scripts/` to a lab host (reuses the co-carry-lab venv there); `run_remote.sh ID CORES ARGS`: one `sb3_pair` run on the host (nice, taskset, cmd.log).
