# How much does coordination help on RoboFactory?

Two independent diffusion policies learned from the same joint demonstrations. We swapped partners, varied their timing and tested what changed when we shared commands or controlled both arms together. The [companion Coop Lift experiment](../coop_lift/) studies partner adaptation through touch.

![Success on 50 matched scenes per task](results/communication/comparison.png)

[Print figure](results/communication/comparison.pdf) · [Matched scores](results/communication/scenes.csv) · [Design and caveats](results/communication/results.md)

## What we learned

**Stack Cube depended strongly on the controller.** Joint control gained 26 scenes and lost 3 compared with independent control. Place Food went the other way, with 4 gains and 9 losses. Each task used 150 demonstrations and one training seed. The joint network had about 97M parameters compared with 194M for the two separate networks combined. Joint control also changed the visual input and action generation. This comparison cannot isolate the fraction of failures caused by coordination.

**The two roles were unequal.** In a separate Stack Cube rollout, scripting the arm placing the base cube yielded 43/50 successes. Scripting the top arm yielded 4/50. The scripted controller could use privileged information. Compare only within that rollout because its sampling noise differs from the main experiment.

**Timing mattered differently across tasks.** Replaying scripted Stack Cube successes with either arm idle failed all 50 scenes. Delaying either arm by two seconds preserved all 50 successes. On Lift Barrier, demonstrations that taught the arm to wait helped with one late partner in the first run, but the gain did not replicate.

| Lift Barrier condition | Lockstep seed 100 | Reactive seed 100 | Lockstep seed 200 | Reactive seed 200 |
|---|---:|---:|---:|---:|
| Normal | 40/50 | 32/50 | 47/50 | 6/50 |
| Arm 1 late by six targets | 2/30 | 23/30 | 3/30 | 3/30 |
| Arm 1 at half speed | 0/30 | 6/30 | 0/30 | 0/30 |

Seed 200 regenerated demonstrations on a different machine. The slow condition recovered no extra successes when extended from 100 to 200 decisions. In a separate Place Food run, reactive demonstrations reduced normal success from 14/50 to 6/50. They improved arm-0 delay from 3/30 to 10/30 and arm-1 delay from 2/30 to 15/30.

## Experiment guide

| Question | Methods and evidence |
|---|---|
| Do arms depend on their original partner? | [Crossed seeds, split demonstrations, jitter and delay](CROSS_PAIRING.md) |
| Can demonstration diversity teach waiting? | [Reactive protocol and seed 100](REACTIVE_RESULTS.md), [seed 200](results/lift_seed200.csv), [Place Food](results/place_food_timing.csv) |
| Can we rerank diffusion samples? | [Compatibility guide](compat/RESULTS.md), [offline hold versus close probe](results/guide-check/) |
| Does predicting the next event help execution? | [Command and arrival pilots](events/RESULTS.md), [predictor refit](events/PREDICTOR.md), [retraining](events/HANDOFF.md), [final scores](events/CLOSED_LOOP.md) |
| Can a privileged timing controller help? | [Controller definitions](diagnostics/ORACLE.md), [fixed wait and three gates](results/oracle-pilot/report.md), [50-scene replication](results/oracle50/STATUS.md) |
| What information do the arms need? | [Policy design](communication/), [timing, direction and bandwidth](results/communication/channels.csv), [replay controls](results/communication/replays.csv) |

The communication sweep compressed one fixed adapter. Ten scenes per setting were insufficient to establish a minimum bit budget. The PC and rented GPU used different renderers. Keep comparisons within the same machine, task and scene set.

## Reproduce or inspect

Run `python3 summarize_archive.py` here to recompute paired results with the standard library. The script reads the archived CSVs without a GPU. [Setup](SETUP.md) describes the original Python 3.9 environment. For the reactive and communication experiments, start at [RoboFactory 218216f](https://github.com/MARS-EAI/RoboFactory/tree/218216f9d5b647cb12b7edaf68e396ffd878947c) and apply robofactory.patch followed by robofactory_rx.patch from its repository root. The first patch alone is for early pairing runs. Obtain simulator assets and demonstrations separately.

The original launchers assume Linux, local RoboFactory and RoboFactory_rx checkouts under the home directory and external checkpoints. Inspect paths and GPU settings before running them. The optional WSL CPU rendering templates in wsl/ use @RF_VK@ for the absolute rf_vk directory. The workstation scripts require a configured SSH alias, a verified known-hosts file and RPL_SCRATCH. For the remote event report set RPL_ADAPTER_DIR to the remote run directory. Use `bash communication/partners.sh --resume-local` for the two local model pairs.

The research notes preserve dates, original branch names and historical run instructions. This snapshot combines the pairing study (764f712), reactive and oracle studies (f2b115c), compatibility guide (86fc666), event adapter retrain (d1bd42c), and the final communication working files. See the linked results above for outcomes that supersede earlier pilot notes.
