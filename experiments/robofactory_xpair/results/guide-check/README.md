# Does the ranking change when the other hand arrives?

CPU-only offline check on the PC. No new training or simulator episodes. These tests use the original lockstep guide, not a reactive checkpoint.

## Reproduce the paired decision check

In the RoboFactory Python environment from this directory, with the pilot model.py available, run

```bash
export PYTHONPATH="$PWD/../../compat":$PYTHONPATH
python decision_probe.py ~/rf_logs/compat-lift-orig-01/arm0.pt \
  ~/RoboFactory/robofactory/data/zarr_data/LiftBarrierJit-rf_Agent{0,1}_150.zarr replication.csv
```

For tonight's reactive guide, swap the guide path and keep both Jit stores identical if these episodes are independent of its training set. If testing on the guide's own paired stores use --validation-only. Never use the recorded partner future in deployment.

In 58 of 150 jittered demonstrations arm 0 was already stationary at the grasp site while arm 1 still had to approach. For each eligible episode compare two histories 12 recorded steps apart. The last step of the first history is early, the second is the beginning of scripted closure. Both are pre-action images. The same two candidate chunks, holding the last pre-close command or using the recorded six-step closing sequence, are scored at both times. This measures agreement with the demonstration, not whether closing early is physically harmful. See decision_probe.py for thresholds. Each decisions.csv score is close minus hold. Correct pairs require early < 0 and ready > 0.

| Partner input to scorer | Both choices correct |
|---|---:|
| Training mean | 0/58 |
| Local forecast | 4/58 |
| Replace only the seven forecast joint targets with recorded targets | 3/58 |
| Replace only the gripper channel with recorded future commands | 43/58 |
| Entire recorded future | 41/58 |

All modes chose close at the ready point in all 58 episodes. Gripper commands are synchronized by the planner. This oracle can reveal the answer directly. Hybrid futures can be unrealistic. These interventions diagnose the scorer and do not establish a deployable gain. Test on episodes varying grip command timing independently of physical readiness to distinguish copying from coordination.

## Frozen DP samples

At the two histories above for 15 randomly selected eligible episodes (NumPy default_rng seed 2026), the original seed-100 DP's mean closing progress was higher at the ready point in all 15. The ranking guide can be wrong even when sampled actions change appropriately. Both single and mixed seeds offered at least one hold in all 15 early windows and at least one close in 11/15 ready windows. Both offered a within-window choice between holding and closing in just 2/30 windows. Mixing increased mean standardized spread from 0.00942 to 0.01225 without increasing that count. Hold means <25% and close means >75% of the six-step demo gripper displacement by the final target. Thresholds are exploratory. Even a small motion may matter at contact.

For the 15 original guide validation episodes at grasp and lift onset the mean spreads were 0.00653 and 0.00706. These are event-specific, not random windows. Saved CPU tensors in jitter.pt (delayed, early/ready) and output.pt (original, close/lift) contain alternating time indices idx, x (four original seed 100 samples), y (two original seed 200 samples), hist (three prior commands), demo (six target commands), and scale (guide training standard deviations). Open via torch.load with weights_only=True. Mixed K=4 uses x[:, :2] and y. Samples used pre-action RGB through t and previous commands through t-1, matching rollout command indexing. The original pilot's diag.py used recorded state through t, which equals the target command at t in these stores. For future offline tests lag state by one when using this conversion.
