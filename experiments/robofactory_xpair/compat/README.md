# Compatibility-guided Diffusion Policy

## Pilot setup

This is a research prototype for two Panda arms in simulation.

**First experiment** — Freeze both existing Lift Barrier policies. Fit one small guide for arm 0 using their paired reactive demonstrations. Perturb only arm 1. Compare choosing the first sample, ranking with a constant partner, and ranking with a locally predicted partner. Test whether partner information improves results at fixed sampling cost. No full training or success-rate evaluation has been performed here.

## Prior art and claim boundary

- [CARE, Before We Act](https://arxiv.org/html/2610.14551v1) is the closest precedent. It already selects alternative chunks from local history on RoboFactory. It constructs alternatives around a nominal plan, evaluates matched reactive and replay branches, and supervises candidate-dependent response and advantage. Do not claim to invent decentralized partner-aware ranking.
- [CLS-DP](https://arxiv.org/html/2606.22982v2) distills privileged joint trajectories into a latent that conditions diffusion. [MIMIC-D](https://arxiv.org/abs/2509.14159) jointly trains decentralized diffusion policies for multimodal coordination.
- [CollaParte and Fermata](https://arxiv.org/abs/2612.17541) study partner timing shifts and waiting behavior. Include their timing problem in the discussion if using delays.

The narrower hypothesis is that synchronized demonstrations alone can train a useful post-hoc ranking signal for a frozen policy. The signal measures association between chunks. It does not estimate causal response, feasibility or a calibrated probability of task success. No exact match surfaced in the literature search, which does not establish priority.

## Setup and fit

Run from this folder in the existing RoboFactory environment (tested with Python 3.9, PyTorch 2.6, Zarr 2.x and NumPy). For the GPU host first source ../vast/env.sh and activate the RF environment. RF must be the inner robofactory directory containing policy, checkpoints, data and configs. Use the already patched evaluator from the reactive setup for late/slow options. Use only trusted base checkpoints because RoboFactory loads them with dill.

```bash
export RF=${RF:-$HOME/RoboFactory/robofactory}
export PATH=${RF_PY_BIN:-$HOME/miniconda3/envs/robofactory/bin}:$PATH
python -m unittest -v
export RUN=$HOME/rf_logs/compat-lift-01
mkdir -p "$RUN"
Z=$RF/data/zarr_data/LiftBarrierRx-rf
export CG_ARM0=$RUN/arm0.pt
python train.py "${Z}_Agent0_150.zarr" "${Z}_Agent1_150.zarr" "$CG_ARM0" \
  --ego 0 --device cuda --epochs 30 --batch 128 --seed 100 > "$RUN/fit.log"
```

Use LiftBarrier-rf for the original synchronized data. For a quick check use a new output name with `--limit 3 --epochs 1 --batch 32 --device cpu`. Always pass stores in order 0, 1 even for --ego 1. Check both come from the same conversion in identical episode order. The loader checks boundaries but the stores lack scene identifiers. It needs data/action in both, data/head_camera (NCHW uint8) in ego, and meta/episode_ends. The existing partner_future field is unused. Frames are cached in host memory at about 15 KiB/frame. Output is the best validation loss checkpoint. Existing outputs are refused.

## Evaluate

Set EP to the actual checkpoint number present for both arms. C0 and C1 are folder names inside RF/checkpoints. The following example uses the existing original-data epoch 150 policies. Use corresponding Rx folders and epoch for the reactive experiment. Verify both files before starting. Keep separate results for each task, training recipe, seed, K and disturbance.

```bash
export EP=150
export C0=LiftBarrier-rf_Agent0_150_seed100_ep150
export C1=LiftBarrier-rf_Agent1_150_seed100_ep150
ls "$RF/checkpoints/$C0/$EP.ckpt" "$RF/checkpoints/$C1/$EP.ckpt"
export CONFIG=configs/table/lift_barrier.yaml CG_K=4 NPAR=1
export SEED0=1000 SEED1=1009 MAXSTEPS=250
unset CG_ARM1
export ROOT=$RUN/normal
EXTRA="" bash compare.sh && python summarize.py "$ROOT"
export ROOT=$RUN/late
EXTRA="--late-agent=1 --late-sub=6" bash compare.sh && python summarize.py "$ROOT"
export ROOT=$RUN/slow
EXTRA="--slow-agent=1 --slow-factor=0.5" bash compare.sh && python summarize.py "$ROOT"
```

The root must be new and absolute. On Vast the existing launcher waits for GPU availability and applies its initial delay per mode. With the older PC evaluator use `--delay-agent=1 --delay-steps=1` instead of late-sub. Sub-actions undergo planner interpolation, so measure simulation time before labeling seconds. For a second task use PassShoeRx-rf stores, matching policies and configs/table/pass_shoe.yaml. Fit separately per task and ego. To guide both arms train --ego 1 too and export CG_ARM1 as its absolute path. Increase to 50–100 matched scenes after the pilot, repeat across training seeds, and report both ordinary and perturbed performance. Use new scene seeds for final estimates after tuning.

## Implementation and interpretation

1. train.py splits whole episodes (10% validation, rounded down with at least one). Windows never cross episode boundaries. Three RGB frames ending at t and the three previous issued commands ending at t−1 forecast the other arm's next six 8D joint/gripper targets starting at t. The current command is deliberately excluded. History padding at rollout start and variable simulator interpolation can cause train/test mismatch.
2. model.py standardizes commands per arm on training windows. A small CNN plus MLP minimizes standardized forecast MSE. Two separate MLPs map the ego and true partner chunks to unit vectors. The score is cosine similarity divided by 0.07. Training uses symmetric row/column cross entropy with synchronized diagonal positives and off-diagonal minibatch negatives. Total loss is this contrastive loss plus forecast MSE. Towers see only chunks. The forecast is deterministic and shared across all candidates. There is no candidate-conditioned response model.
3. evaluate.py batches K diffusion samples using the unmodified local DP and returns one six-target chunk through DPRunner. The guide never reads the other arm at runtime. Sampling uses isolated scene/arm/decision seeds. At identical histories all modes have the same candidate draws. States can diverge after a different selection. first always takes index 0, mean ranks against the training mean, guided ranks against the forecast. K=1 disables selection. The first mode matches sampling cost and is distinct from a stock single-sample latency benchmark.
4. Logs contain CG JSON records with chosen index, logits and mean across-coordinate standard deviation of standardized candidates. summarize.py reports decision-level change rate and spread plus paired scene wins/losses. Lift Barrier success measures height alone. Review grasps and tilt before describing successful cooperation.

**Checks before scaling.** Validation retrieval measures how often a partner chunk retrieves its paired ego chunk within the batch. Compare true partner, predicted partner and shuffled forecasts at fixed batch size. Values are averages over batches including the smaller final batch. The validation split applies to the guide only. The base policy may have seen these episodes. Use independent simulation scenes for performance claims.

If true retrieval is weak, inspect repeated holds and equivalent negatives. If predictions tie shuffled inputs, inspect forecast errors and whether the partner is visible. If spread is tiny, replay alternative candidates from identical saved states before spending on larger K. The contrastive score can exploit scene geometry and shared timing. A useful hard test holds the scene fixed and changes only partner timing. Even high retrieval can coexist with poor closed-loop performance. Report failures and test whether the mean control explains any gain.

## Local smoke test, December 18

Three unit tests passed. One CPU epoch on the first three original Lift Barrier episodes exercised loading, optimization, validation and saving. With the original epoch-150 seed-100 policies and K=2, all three modes ran in the simulator on scene 1000 for a deliberate two-decision cap. All timed out. First-step spread was 0.0237 across modes, and guided and mean both chose index 1 while first chose index 0. This checks integration only. CUDA training, reactive data, other tasks and full rollouts remain unverified.
