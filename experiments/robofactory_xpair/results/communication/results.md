# Does sharing past commands help two arms cooperate?

## Suggested poster caption

On Stack Cube, a centralized diffusion policy succeeded in 29 of 50 scenes, compared with 6 for independent arms and 3 for arms sharing recent commands. On Place Food, the corresponding counts were 9, 14 and 16. Sharing past commands showed no consistent benefit across tasks.

## Study design

For each task we used the same 150 demonstrations (147 training, 3 validation), training seed 100, scenes 1000–1049 and a 200-decision cap. Each independent arm used its own camera and command history. The sharing variant replaced zero padding with the partner's three most recent 8D commands. The centralized model encoded both views together and generated both arms' commands jointly. It also has a different parameter budget. This comparison cannot isolate how many failures coordination caused or establish a performance ceiling.

| Task | Independent | Command sharing | Centralized | Sharing gained / lost vs independent | Centralized gained / lost vs independent |
|---|---:|---:|---:|---:|---:|
| Stack Cube | 6/50 | 3/50 | 29/50 | 1 / 4 | 26 / 3 |
| Place Food | 14/50 | 16/50 | 9/50 | 10 / 8 | 4 / 9 |

Gains are scenes where only the alternative succeeded. Losses are scenes where only the independent baseline succeeded. Results describe one trained set of policies. Scene counts do not measure training variability.

## Follow-up for discussion

We replaced one learned arm at a time with a scripted expert. The first arm places the base cube or handles food. The second places the top cube or handles the lid.

| Task | Both learned (DD) | First scripted (ED) | Second scripted (DE) | Both scripted (EE) |
|---|---:|---:|---:|---:|
| Stack Cube | 1/50 | 43/50 | 4/50 | 50/50 |
| Place Food | 21/50 | 38/50 | 32/50 | 38/50 |

The Stack Cube result points to a bottleneck involving base placement. Scripted arms have privileged information and change the partner's timing. This experiment used different diffusion noise and a separate execution loop. Compare within this table only. The sub_ columns in scenes.csv refer to this experiment.

In a separate replay of 50 scripted Stack Cube successes, holding either arm idle eliminated all successes. Delaying either arm's commands by two seconds preserved all 50. This tests fixed expert trajectories and that particular delay only.

## Exploratory pilots

Each cell is successes out of 10. The frozen-policy adapter used predicted intent. The bit sweep compressed messages with fixed codebooks. Each direction is named by sender and receiver.

| Pilot | Self | Full | 0 → 1 | 1 → 0 | 1 bit | 2 bits | 4 bits | 8 bits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lift Barrier, PC | 9 | 9 | 9 | 10 | 9 | 8 | 9 | 10 |
| Stack Cube, Vast | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 2 |

The separate PC Stack Cube check gave 2/10 self, 1/10 partner state and 0/10 full. Keep renderers separate. Event windows and directional variants showed no persuasive advantage. These pilots do not identify a minimum bandwidth.

## Supporting data

See [scene scores](scenes.csv), [communication trials](channels.csv) and [replay controls](replays.csv). Blank message statistics denote older runs without packet logging. The two independent policies together have 193,752,976 weights and biases. The joint policy has 96,890,832.
