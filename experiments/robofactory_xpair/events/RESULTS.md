# Event-conditioned DP: Lift Barrier pilot on the PC (Dec 18)

Question: does predicting interaction events and conditioning the frozen diffusion policy on them change generated actions, and does that improve coordination under unfamiliar partner timing?

## Setup (shared by all rows)

| Item | Value |
|---|---|
| Code | branch `codex/event-conditioned-dp` @ c97c647 (this branch adds only this file and `run_closed.sh`) |
| Base policy (frozen) | original lockstep `LiftBarrier-rf_Agent{0,1}_150_seed100_ep150`, epoch 150 |
| Predictor + adapter data | `LiftBarrierJit-rf_Agent{0,1}_150.zarr` (Part 3 jittered demos, 150 episodes, 15 held out for validation) |
| Adapted arm | arm 0 only (`EVENT_ARM1` unset) |
| Training | `pilot.sh` defaults: 15 predictor epochs, 8 adapter epochs, batch 64, teacher 0.5, seed 100. ~3 min on the 4070 Ti, ~1 GB GPU |
| Offline pairs | `offline.py --pairs`, 5 qualifying held-out scenes (hold window, then close window 12 steps later), DDPM noise seeds 0-4 (25 pair trials per mode) |
| Closed loop | `compare.sh` via `run_closed.sh`, RF=~/RoboFactory_rx, scenes 1000-1009, MAXSTEPS=100, NPAR=4, CPU Vulkan |
| Logs | `~/rf_logs/event-command-01`, `~/rf_logs/event-arrival-01` on the PC |

Commands:

```bash
# command target
RUN=$HOME/rf_logs/event-command-01 bash pilot.sh
# arrival target
TARGET=arrival RUN=$HOME/rf_logs/event-arrival-01 bash pilot.sh
# paired diagnostic, per noise seed s in 0..4
python offline.py $CK $RUN/fit/best.pt $RUN/pairs_s$s.csv --pairs --seed $s \
  --modes base prior soft map multi oracle force_none force_close
# closed loop
CONDS="late normal slow" bash run_closed.sh
```

## 1-2. Event predictor (held-out validation frames)

Label counts (train / val): command target none 15066 / 1706, close_0_1 270 / 30, close_2_5 540 / 60, no open events. Arrival target: none 12624 / 1430, close_0_1 2712 / 306, close_2_5 540 / 60.

| Target | Best-NLL epoch | NLL | Recall (exact direction + time bin, positives) | False alarm (on none frames) |
|---|---|---|---|---|
| command | 15 | 0.076 | 0.38 | 0.0012 |
| arrival | 15 | 0.050 | 0.92 | 0.0028 |

Command-target recall swings between 0.04 and 0.64 across epochs (few positives, 90 val frames), so treat 0.38 as rough.

Adapter denoising MSE on the enriched validation set (epoch 8): command base 0.0260, prior 0.0177, soft 0.0158, oracle 0.0149. Arrival base 0.0525, prior 0.0375, soft 0.0191, oracle 0.0200. Note that prior already removes most of the gap for the command target: a large part of the gain is a constant shift (lockstep-trained base on jitter data), not event information.

## 3. Paired wait/close diagnostic (does the action respond?)

"both" = hold window kept open AND close window closed (threshold half the demonstrated 0.6 drop). Summed over noise seeds 0-4, 25 trials per cell.

| Mode | command target | arrival target |
|---|---|---|
| base | 23/25 | 23/25 |
| prior | 14/25 | 14/25 |
| soft | 22/25 | 23/25 |
| map | 19/25 | **25/25** |
| multi | 22/25 | **25/25** |
| oracle | 25/25 | 25/25 |
| force_none | 13/25 | 13/25 |
| force_close | 0/25 (hold windows all close) | 25/25 (hold windows stay held) |
| median gripper move, force_close minus force_none | 0.34-0.49 | 0.03-0.08 |

Reading:

- **Command target: the policy clearly responds to the event.** Forcing "close" moves the gripper by most of the demonstrated drop on every window, and forcing "none" breaks closures. Oracle fixes the remaining pairs. But the forecaster on close windows gives p_close about 0.55-0.65 and usually picks the later time bin (close_2_5), which the adapter treats as "wait", so soft/map/multi do not beat base. Bottleneck: forecast timing, not conditioning.
- **Arrival target: the forecaster is good, but the event barely moves the action** (force_close leaves hold windows held). MAP/multi reach 25/25 vs base 23/25, a 2-trial gain on 5 scenes, which is within noise.
- prior is worse than base for both: once trained with event inputs, the adapter treats "no close evidence" as "wait".
- Base already solves 23/25 pairs, so this in-distribution test has very little headroom.

## 4. Closed loop (command-target adapter on arm 0, arm 1 perturbed)

Success out of 10 scenes (1000-1009), cap 100 decisions.

| Condition | base | prior | soft | map | multi |
|---|---|---|---|---|---|
| late (arm 1 late-sub 6) | 1/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| normal | 10/10 | 7/10 | 8/10 | 7/10 | 8/10 |
| slow (factor 0.5) | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |

Slow-partner notes: every mode fails every scene within the 100-decision cap, ties everywhere; multi spread 0.006, never picks a non-MAP proposal.

Normal-partner notes: the adapter hurts with an on-time partner. Paired soft vs base 0 wins, 2 losses, 8 ties; total decisions used rise from 137 (base) to 305-394, so the adapted arm hesitates (consistent with prior < base offline: without confident close evidence it waits). Multi spread 0.008, non-MAP pick 2%.

Late-partner notes: paired soft vs base 0 wins, 1 loss, 9 ties. Multi spread 0.006 (normalized), retained mass ~1.0, picked a non-MAP proposal 0.4% of the time, so multi collapses to MAP, like the compat guide's candidates. The forecaster's P(close) passes 0.5 in only 4/10 scenes, always at decisions 6-8 (early in the episode), and never again later while arm 1 is still arriving. It is a forecast of arm 0's own scripted close timing from arm 0's camera, so it carries no information about the late partner.

## 4b. Closed loop, arrival-target adapter on arm 0

Same setup, seeds and caps as section 4; only `EVENT_ARM0` points at `event-arrival-01/fit/best.pt`. Normal ran on the PC (`run_normal_after.sh`); late and slow run on meow2 (handoff in the project library, `events_meow2_code.tar.gz`, MEOW2.md).

| Condition | base | prior | soft | map | multi | machine |
|---|---|---|---|---|---|---|
| normal | 10/10 | 7/10 | 8/10 | 8/10 | 8/10 | PC |
| late | | | | | | meow2, pending |
| slow | | | | | | meow2, pending |

Normal-partner notes: almost identical to the command adapter. Paired soft vs base 0 wins, 2 losses, 8 ties; decisions used rise from 137 to ~305. Multi spread 0.015 (double the command adapter's, still small), non-MAP pick 0.3%. Both adapters make the on-time arm hesitate, so the cost likely comes from the shared adapter shift rather than from which event is predicted.

## 5. Arrival vs command target

See tables above. Arrival is much easier to predict (recall 0.92 vs 0.38) but carries little steering power; command is hard to predict at the right time bin but steers strongly. Closed-loop comparison of the arrival adapter: not yet run.
