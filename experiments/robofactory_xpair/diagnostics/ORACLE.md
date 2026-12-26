# Lift Barrier timing controller screen

The screen runs scenes 1000–1009 across normal timing, arm 1 six targets late, arm 1 at half speed and arm 0 six targets late (reverse). Every condition runs vanilla, fixed wait, grasp, lift and both. The 40-decision cap and CPU backend match the diagnostic screen. Frozen seed 100 checkpoints at epoch 150.

## Protocol

Each decision still samples the stock diffusion policies and generates six interpolated targets per arm. A gate may replace joint or gripper commands at the start of a target and holds that mask through its physics steps. The next scheduled target is used on release. Held commands are not queued. This can cause a jump after a hold. Observations use executed targets. Policies replan every six targets, including while waiting.

- Fixed holds arm 0's entire command for six targets, once, starting when its proposed gripper command first falls to 0.8 or lower. Same arm and duration in every condition, including reverse and normal. No privileged inputs.
- Grasp begins checking when either arm proposes a closing command of 0.8 or lower. Until both end effectors are within 30 mm of their respective annotated points on the moving barrier, freeze each arrived arm and hold the previous gripper command on approaching arms while letting them move. If both are already near at the first check this gate passes through. It does not force simultaneous contact.
- Lift waits for both arms to have reached a measured opening at most 12 mm with previous command at most −0.65. Hold the earlier arm's joints and allow its fingers to continue closing. Readiness latches once per arm. Closed fingers can still miss the barrier.
- Both applies the grasp and lift rules. Each adaptive gate has a 48-target wait budget and then releases. These are privileged heuristics, not perfect grasp estimators or an upper bound on all controllers.

The settings were selected after examining the diagnostic scenes. These are exploratory paired trials, not held-out validation. Repeat on new scenes before claiming generalization. Success is the stock task test at decision boundaries. A transient height crossing inside a chunk may not count.

## Reproduce and inspect

From this directory on the PC, use `python3 test_gates.py`, then `python3 screen.py` to run or resume with up to three CPU workers. Never mix versions in the same result folder. Logs are under `~/rf_logs/oracle-lb-v1/<mode>/`. Each log contains commands, state, hold masks on changed targets and a hash of the PyTorch CPU RNG state at each policy call. A companion .waits file counts holds.

Each comparison uses a fresh vanilla rollout under the same perturbation. Random draws are checked for the common prefix of policy calls within this comparison. Draw order can differ between normal and delayed conditions because the simulator skips the first call of a fully delayed arm. The report rejects unmatched RNG prefixes and trace differences before the first gate. No-gate runs must match throughout.

`screen.py` refreshes `~/coop-lift/logs/oracle-lb-v1/report.md` and `scenes.csv` as trials finish. A win flips a vanilla failure. A loss flips a vanilla success. Recovery counts only scenes that succeeded with normal vanilla and failed under perturbed vanilla. The last section further requires that the intervention retain its own normal success on each rescued scene. Compare the total normal losses too. A 7/10 to 7/10 tie can conceal regressions. Partial rows have different subsets until the full 200 trials validate.
