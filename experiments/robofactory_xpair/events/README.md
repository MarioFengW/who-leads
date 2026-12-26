# Event-conditioned diffusion for two Panda arms

## December 19 command predictor update

[The refit guide](PREDICTOR.md) covers the saved model, measurements and quick replay. **Use this branch's evaluator for the new checkpoint** so it computes the motion features. Old checkpoints remain compatible. The original setup below describes the parent experiment. New command fits use balanced sampling and motion features by default. Pass --legacy-forecast to reproduce the original classifier. Arrival training is unchanged.

## Original experiment

Local branch `codex/event-conditioned-dp`, based on `codex/compatibility-dp` at 2df71d4. Work in `robofactory_xpair/events`. Existing Claude worktrees, RoboFactory code, DP checkpoints and datasets stay untouched. The sibling `compat` guide is a separate experiment. No guide weights from it are needed.

**Question.** If an arm anticipates when its partner will be ready, can it generate a different response before committing to a six-command chunk? First check whether changing the event alone moves its predicted gripper. Then check whether local prediction and closed-loop coordination improve. The most economical experiment uses the original DP and existing delayed demos on the PC. No extra rental is needed to start.

## PC run

Use the existing RoboFactory Python environment (tested Python 3.9, torch 2.6, zarr 2.x). Only load trusted DP checkpoints because the upstream loader uses dill. The following commands assume the PC paths and checkpoint names that were present during implementation. Start when the GPU has room. The training launcher runs immediately.

```bash
cd ~/coop-lift-predictor/robofactory_xpair/events
export RF_PY_BIN=$HOME/miniconda3/envs/robofactory/bin
export PATH=$RF_PY_BIN:$PATH
export RF=$HOME/RoboFactory/robofactory
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
export C0=LiftBarrier-rf_Agent0_150_seed100_ep150
export C1=LiftBarrier-rf_Agent1_150_seed100_ep150
export EP=150
export CK=$RF/checkpoints/$C0/$EP.ckpt
export Z=$RF/data/zarr_data/LiftBarrierJit-rf
export RUN=$HOME/rf_logs/event-command-motion-01
python -m unittest -v
bash pilot.sh
```

Each run needs a fresh absolute directory. The pilot fits the arm-0 event predictor (15 epochs) and conditioning weights (8 epochs), then samples 48 validation windows. Pass `--batch 16 --encode-batch 8` to pilot.sh for smaller batches. For a wiring check only use `SMOKE=1 DEVICE=cpu RUN=$HOME/rf_logs/event-smoke-01 bash pilot.sh`. CPU sampling is slow. This tiny configuration uses four episodes, two adapter batches, and two offline examples. It is not an effectiveness test.

Outputs include train.jsonl, fit/run.json, fit/best.pt, windows.csv and windows.txt. Check the event counts, validation recall, false-alarm rate and paired metrics. The reported recall requires the exact direction and time bin on non-empty labels. Most frames have no event, making raw accuracy misleading. Validation episodes are held out from the adapter and predictor only. The base DP can have seen the scenes.

### Check action sensitivity before simulator runs

```bash
export EVENT_ARM0=$RUN/fit/best.pt
unset EVENT_ARM1
python offline.py "$CK" "$EVENT_ARM0" "$RUN/pairs.csv" --pairs \
  --modes base prior soft map multi oracle force_none force_close
```

This Lift Barrier test takes two histories from the same scene, 12 recorded steps apart. Arm 0 must already be stationary while arm 1 approaches, followed by demonstrated closure. A successful pair holds early and closes later. The threshold is half the demonstrated six-command decrease in gripper command at closure. Inspect continuous differences in proposed_drop as well. With PC jitter data and seed 100 only **five** of the 15 validation scenes qualify. Original lockstep data can have zero pairs. Do not report these as manipulation success.

For independent evaluation on different demonstrations, append `--stores /absolute/arm0.zarr /absolute/arm1.zarr`. This explicitly evaluates across all episodes there. Do not use it on training data. Default evaluation uses saved paths and validation IDs. If moving between machines, preserve the paths or run on independent stores. A reactive-trained adapter tested on independent PC jitter data is a useful generalization check. For tasks without simultaneous grasp omit --pairs.

**Decision points**

1. Compare force_close with force_none on matched observations and noise. If the action barely moves relative to the demonstrated change, more partner hypotheses alone are unlikely to help. Inspect the adapter before buying compute. The smoke weights showed exactly this failure.
2. Compare oracle with prior and base on event windows. If the privileged input helps but soft does not, focus on forecasting. For command targets, the oracle can leak scripted synchronization. Try arrival and the proprioception-only control.
3. If soft improves paired decisions, test closed-loop success on matched scenes. If multi always selects the most likely event or produces negligible spread, use the cheaper single-pass modes. Evaluate nearby delays to avoid a floor at the hardest setting.

### Closed-loop comparison

PC evaluation uses the **reactive evaluator** with the same original policies symlinked into its checkpoints folder. Confirm the requested folders exist under that RF path. Only the evaluator needs rendering. The local launcher sources the existing CPU Vulkan setup. ManiSkill still calls CUDA synchronization.

```bash
export RF=$HOME/RoboFactory_rx/robofactory
export SEED0=1000 SEED1=1009 NPAR=1 MAXSTEPS=100
export MODES="base prior soft map multi plan"
ROOT=$RUN/normal EXTRA="" bash compare.sh
ROOT=$RUN/short EXTRA="--late-agent=1 --late-sub=3" bash compare.sh
ROOT=$RUN/late EXTRA="--late-agent=1 --late-sub=6" bash compare.sh
ROOT=$RUN/slow EXTRA="--slow-agent=1 --slow-factor=0.5" bash compare.sh
python summarize.py "$RUN/late"
```

Start with one condition or `MODES="base prior soft"` to save time. Never include plan when using arrival, guiding both arms or perturbing the ego. Results include per-seed logs, binary outcomes, and paired wins/losses. Each output directory must be new. Check the logs before increasing parallelism. The same scene seeds, frozen checkpoints and step caps apply across modes. Seeds control DP noise per decision, with an isolated generator on the adapted arm. Physical histories may diverge after the first action. This wrapper's seeds need not match old logs, so rerun base. The simulator interpolates targets. Six sub-actions are not a guaranteed number of seconds. The Lift Barrier success condition checks height only.

### Alternative fits and Vast

Restore the training RF path on PC after simulation. Reuse the same split and base checkpoint to isolate the forecast target.

```bash
export RF=$HOME/RoboFactory/robofactory
TARGET=arrival RUN=$HOME/rf_logs/event-arrival-01 bash pilot.sh
RUN=$HOME/rf_logs/event-proprio-01 bash pilot.sh --proprio
RUN=$HOME/rf_logs/event-teacher-01 bash pilot.sh --teacher 1
```

For an existing Vast setup transfer this branch's robofactory_xpair directory, enter events, and source `../vast/env.sh`. Set Z to `$RF/data/zarr_data/LiftBarrierRx-rf`, EP to the completed checkpoint epoch, and C0/C1 to its actual arm folder names, for example `LiftBarrierRx-rf_Agent0_150_seed100_ep${EP}`. Recompute CK and choose a new absolute RUN. Keep RF pointing at the patched Vast checkout throughout. Set PYTHONPATH as in the PC example before invoking offline.py directly. Run pilot.sh, the offline checks, then compare.sh only when the device has room. The existing Vast evaluation wait loop recognizes upstream train.py jobs, not this new trainer. Never overlap jobs solely on the assumption that the loop will catch them.

For arm 1 invoke train.py directly with its own checkpoint, the same ordered arm0 and arm1 stores, a new output path and --arm 1. Set EVENT_ARM1 to that best.pt. For other tasks also change CONFIG, Z, C0, C1, EP and the episode cap. Use stores from the same conversion in the same scene order. Episode boundaries are checked but stores lack per-scene IDs. A different base invalidates the learned embedding. Checkpoint folder and filename are validated, not file hashes.

## Architecture

| Mode | Conditioning during generation |
|---|---|
| base | Original global features only |
| prior | Fixed training class frequencies, using the trained adapter |
| soft | Locally predicted five-way probability vector |
| map | One-hot most probable event |
| multi | Up to EVENT_K (default 3) most probable observed event classes, each generating its own chunk |
| oracle | Offline only, recorded future event label |
| force_none / force_close | Offline only, same observation with a fixed event intervention |
| plan | Privileged simulation comparison, next proposed gripper commands of agent 1 |

The predictor reads three local RGB frames at 64 by 80 and three normalized prior commands. With --proprio it uses only command history. The original DP always keeps its camera. The Zarr converter duplicates action[t] in state[t], so for pre-action image t we use command t−1. Windows and labels never cross episodes. Deployment starts with the actual initial arm pose and pads short histories using RoboFactory's runner.

The five labels are no onset in the next six targets, closing in offsets 0–1 or 2–5, and opening in those same bins. Training detects departure from the ±1 gripper endpoints at ±0.99. For arrival, use the final contiguous interval within 0.015 radians in seven-joint Euclidean distance of the pose just before the command. Once in that neighborhood, mark imminent through onset. This is an estimate of reaching the planned pose. It cannot establish contact, grasp success or intent. Opening and closing labels depend on the Panda command convention.

The original image encoder and denoising U-Net remain frozen. Cache their per-frame observation features in RAM. A small CNN predicts the event distribution by cross-entropy. For the legacy or arrival predictor, select by validation negative log likelihood. For the revised command predictor, select by exact timing F1 under a false-alarm budget. Freeze the predictor and add a learned linear projection of the event vector to the flattened global condition before denoising. The projection starts at zero. Training minimizes noise MSE over the six executed targets. Half of conditioning inputs use the recorded label by default, the rest use the local forecast. The adapter sees extra event windows. Checkpoint selection uses soft denoising error on a fixed enriched validation set. The separate offline sampler uses actual reverse diffusion.

Multi runs the same diffusion process with identical random draws for each proposed event. It selects the actual proposal minimizing posterior-weighted squared distance to the other proposals over normalized commands, with probabilities renormalized over the retained classes. This is a discrete event model and a distance-based decision rule. It does not predict full multimodal partner trajectories or learn a second compatibility critic. Two proposals generally reduce to the higher-weight choice. Logs include retained probability mass, action spread and selection. Compute scales with the number of hypotheses.

Plan gives agent 0 privileged access to agent 1's upcoming command chunk and reuses that exact sample when agent 1 acts. It accounts for the reactive evaluator's initial holds and speed interpolation, using a ±0.95 threshold for noisy commands. It does not see actual future contact. Use it only with the matching reactive evaluator and arm 1 perturbations. No local mode reads the other arm at execution.

## Verification scope

CPU unit tests cover onset labels, arrival, window boundaries, a zero-adapter identity check, gradient flow, common-noise intervention, proposal selection and partner timing. CPU smoke runs loaded the PC epoch-150 policy, fit both target variants on four jitter episodes, and sampled all local modes plus recorded oracle. An independent pair exercised forced interventions. A one-decision simulator run exercised soft, multi and plan on one scene under partial delay. All three timed out as expected under that cap. Tiny fits had zero positive validation recall. Full training, GPU behavior, other tasks and task-level gains remain unverified.
