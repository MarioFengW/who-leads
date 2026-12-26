# Lift Barrier command predictor fix

The saved arm-0 model is **~/rf_logs/event-predictor-fix-01/best.pt**. The original checkpoint and all controller parameters are unchanged. Load it with this branch's event_model.py. Old evaluation code ignores the motion flag and would feed the wrong features.

## What changed

The pilot missed all imminent closure frames. Fewer than 2% of its training windows contained this label. The new forecaster uses the latest image and normalized prior command plus two consecutive differences in each modality. Image differences are multiplied by 16 and command differences by 25. The history still ends at image t and issued command t−1.

Every training epoch reserves about half its windows for balanced draws from the observed event classes, with replacement. The other half follows natural frequencies. Oversampling inflates event probabilities, so on a separate tuning split we compare five strengths of log-prior correction. Selection prefers models within the target 0.5% no-event false-alarm rate, then higher macro F1 over positive bins, then lower log loss. When none meets the target, the smallest excess wins. The selected shift becomes part of the classifier bias. No extra runtime threshold is needed.

The saved refit used 120 episodes to train, 15 from the original training pool to tune, and preserved the pilot's original 15 validation episodes for comparison. The forecaster saw no frames from those 15 during fitting or checkpoint selection. The prior experiment and design were informed by this split, so use fresh scenes for independent confirmation. Best epoch was 5 of 16, prior correction 0.75. The previous diffusion policy, action adapter and class prior were kept. The refit checks exact adapter weight equality before saving.

## Audit and reproduce

Run in the PC RoboFactory environment. No GPU is needed to audit an existing checkpoint. Only use trusted base-policy checkpoints. The code loads them with dill.

```bash
cd ~/coop-lift-predictor/robofactory_xpair/events
export RF=$HOME/RoboFactory_rx/robofactory
export RF_PY_BIN=$HOME/miniconda3/envs/robofactory/bin
export PATH=$RF_PY_BIN:$PATH
export PYTHONPATH="$RF/policy/Diffusion-Policy:$(dirname "$RF"):${PYTHONPATH:-}"
export OLD=$HOME/rf_logs/event-command-01/fit/best.pt
export RUN=$HOME/rf_logs/event-predictor-fix-01
export EVENT_ARM0=$RUN/best.pt
unset EVENT_ARM1
python -m unittest -q
python audit_predictor.py "$OLD" "$EVENT_ARM0"
```

For a new fit use a fresh output directory. This takes the source adapter's existing paired stores, checks the boundaries, skips the ResNet feature cache and retrains only the local classifier.

```bash
python refit.py "$OLD" "$HOME/rf_logs/event-predictor-fix-02" --device cuda
```

Use --checkpoint and --stores with refit.py if the original data moved. Preserve episode order. For audit_predictor.py, --stores instead evaluates all episodes in a separate dataset. The ordinary train.py and pilot.sh train both components with the new classifier for command targets, so their results need not match this frozen-adapter refit.

## Validation

Each positive frame must match the correct timing bin. An imminent prediction in the earlier bin is a timing mistake. A no-event false alarm means predicting either event on a negative frame.

| Same 15 jittered scenes | Pilot | Refit |
|---|---:|---:|
| Correct imminent closure frames | 0/30 | 20/30 |
| Episodes with at least one imminent hit | 0/15 | 13/15 |
| Correct 2–5 step closure frames | 34/60 | 49/60 |
| False alarms on no-event frames | 2/1706 | 7/1706 |
| Macro event F1 | 0.309 | 0.762 |
| Negative log likelihood | 0.0759 | 0.0444 |
| Paired wait and close, soft mode | 22/25 | 25/25 |

Of 24 imminent predictions, 20 were on time and four were early. The paired check uses five eligible episodes with five diffusion seeds, not 25 independent scenes. To reproduce it run offline.py with the original base checkpoint, each adapter, --pairs --modes soft and --seed 0 through 4. Use a different CSV filename each time.

On the separate 150 synchronized demonstrations, imminent hits rose from 0/300 to 217/300. No-event false alarms rose from 141/12977 to 228/12977. These are demonstrations used by the base DP, not a new simulator benchmark.

## Simulator check

```bash
export C0=LiftBarrier-rf_Agent0_150_seed100_ep150
export C1=LiftBarrier-rf_Agent1_150_seed100_ep150 EP=150
export MODES=soft MAXSTEPS=22 SEED0=1000 NPAR=4
ROOT=$RUN/replay-normal SEED1=1009 EXTRA="" bash compare.sh
ROOT=$RUN/replay-late SEED1=1003 EXTRA="--late-agent=1 --late-sub=6" bash compare.sh
```

The short cap is a diagnostic. Compare with the first 22 decisions of old logs on identical scene IDs, counting later successes as timeouts. Use MAXSTEPS=100 and new output roots to repeat the original full protocol. Timing labels refer to demonstration frames. The simulator interpolates sub-actions and resamples only once per six targets, so a two-frame opportunity can fall between decisions.

To check the short run against the original logs without rerunning the controllers, use the following commands. They check checkpoint names, evaluation arguments, seed coverage and the cutoff. The imminent list indicates at least one top prediction of close_0_1. There is no recorded ground-truth event label in these rollout logs.

```bash
python report_screen.py "$HOME/rf_logs/event-command-01/normal" "$RUN/normal22"
python report_screen.py "$HOME/rf_logs/event-command-01/late" "$RUN/late22"
```

Normal scenes 1000–1009 completed 10/10 with the base, 8/10 with the old soft adapter, and 6/10 after the predictor swap. One old failure recovered and three previously successful scenes timed out. Imminent closure became the most probable class in 7 of 10 normal rollouts, up from zero. This is a prediction fix only. Do not replace the working controller based on offline metrics.

On the four delayed scenes 1000–1003 all three controllers timed out by decision 22. The refit made an imminent prediction in one scene. This small subset cannot estimate performance across the full delay suite.
