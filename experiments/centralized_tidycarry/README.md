# Centralized PPO on TidyCarry (unified env spec v3)

One policy reads both robots' observations (2 x 93 values) and outputs both robots' actions (2 x 3).
This breaks the spec's no-communication rule on purpose, so it is a reference baseline and can't be
paired with a separately trained robot. The robots, physics and scoring rules are unchanged.

| Success | Trips | T1 | T4 | T8 |
|---|---|---|---|---|
| `joint21`: each robot's own frame | 32 (key 42) | 19 | 4 | 0 |
| `bar21`: one frame at the bar's center | 32 (key 42) | 17 | 2 | 0 |
| `joint21` | 64 (`EVAL_KEY`) | 35 | 8 | 0 |
| `bar21` | 64 (`EVAL_KEY`) | 30 | 8 | 0 |

- 50M steps, one seed (21) each. Trained on T1, T1e and empty-short, never on T4 or T8.
- The checkpoint was picked on separate validation scenes (`selection.json`): 42.5M steps for
  `joint21` and 40M for `bar21`. Only those two are stored here.
- These are smaller tests than the spec's benchmark, which asks for at least 128 trips per task.
- With one seed, the gap between the two runs is too small to rank them.

Score a stored model on the key 42 scenes (rewrites its `key42/` files):

    .venv/bin/python scripts/tidycarry/joint_key42.py experiments/centralized_tidycarry/joint21

Train again with `scripts/tidycarry/joint_run.sh full` or `scripts/tidycarry/joint_run.sh full bar`.
The exact settings are in each run's `cmd.txt`.
