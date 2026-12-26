# 2D findings (VMAS, zsc-carry) — what the 3D port starts from

These numbers come from the 2D prototype (VMAS `DemoCarry`: two point agents, a rigid rod of 0.5 units,
force actions at 10 Hz, 120 s episodes, a bank of multi-obstacle layouts with real left/right decisions).
They do **not** carry over to TidyCarry as numbers: the robot, the physics, the actions and the timing all
changed (see `../PORTING.md`), and every 3D result has to be retrained and re-evaluated. They are the
evidence behind the recipe (`../RECIPE.md`) and the 2D chapter of the story (`HISTORY-2D.md`).

Source: private repo `uuuu9923/zsc-carry`, branch `g5b-v5`, commit `13d73b6` (Dec 17, 2026).
- Raw per-episode JSON (about 1,350 files, 107 MB) stays there: `results/g5b/role/r_*.json`,
  `results/g5b/adaptq/*.json`.
- The tables below are translated from `results/g5b/role/summary_v7.md` and
  `results/g5b/adaptq/summary_abl.md`.
- The key checkpoints also stay there (`results/g5b/ckpts/`, about 740 KB each). They run only on the VMAS
  env.

## 1. Before v7: the role framework (Dec 13–14)

| # | Result | Numbers |
|---|---|---|
| R1 | Agents trained together grow a private convention (which side to pass a symmetric pillar); with a new partner they fail | self-play 1.00, cross-play 0.40; different conventions 0 % |
| R2 | Stubborn × stubborn always fails, in two ways: side choice disagrees → stuck; effort split disagrees → overshoot | 0/16 |
| R3 | A generic follower trained against a pool of frozen leaders works with 15 unseen leaders | 100 % (3 seeds) |
| R4 | The split must be asymmetric: leader stubbornness α = 0 with a partner of α ≈ 0.8 is best | |
| R5 | Information asymmetry: a blind follower trained separately coordinates zero-shot; one trained jointly does not | 0.94–0.99 vs 0.31 |
| R6 | Force, velocity and position all reveal the intent; they differ only in how fast | with velocity: step 3; position only: steps 8–10 |

R2, R5 and R6 matched the team's early MuJoCo results. Reading the partner is easy; agreeing on the
split of roles is the hard part. This led to the **role map**, which has two axes measured from behaviour:

| | high effort | low effort |
|---|---|---|
| **decides the direction** | leader | steer (points the way, lets the partner do the work) |
| **does not decide** | assist | passive |

## 2. The v7 batch (Dec 16–17): role-map partner pool + memory + role head

Runs:
- **v7** = role-map partner pool, force traces, role head (aux 0.2), role-complementary tug penalty
  (0.02), min-std 0.1.
- **noaux** = v7 without the head.
- **nominstd** = v7 with min-std 0.
- **pop** = v7 with the v6 partner mixture.

Each run is 100M steps; the checkpoint shown is it 375.

| Metric (it 375) | v7 s1 | **v7 s2** | v7 s3 | noaux s1 | nominstd s1 | pop s1 | Reference |
|---|---|---|---|---|---|---|---|
| Training success (last 10 it) | 0.95 | 0.96 | **0.65** | 1.00 (970 steps / ep) | 0.93 | 0.98 | |
| Held-out slow-tap follow | 0.60 | 0.84 | 0.90 | 0.88 | 0.71 | 0.46 | v5 0.64; v6s1 it175 0.44; v6 it750 0.01 / 0.05 |
| Held-out 0.6× force follow | 0.91 | 0.94 | 0.96 | 0.94 | 0.91 | 0.92 | v5 0.90; v6 it750 0.64 / 0.48 |
| Val: success with a passive partner | 0.89 | 0.97 | **0.30** | **0.00** | 0.78 | 1.00 | v6s1 it175 0.95 |
| Val: partner authority, steady steer | 0.33 | 0.63 | 0.67 | 0.77 | 0.45 | **0.12** | v6s0 it750 0.10 |
| Full eval: dead (partner passive to the end) | 0.93 | 0.98 | 0.34 | 0.00 | 0.77 | 0.98 | v5 0.22; v6s1 it175 0.92 |
| Full eval: tug | 0.030 | 0.017 | 0.016 | 0.016 | 0.032 | 0.022 | v5 0.041; v6 it750 0.08 |
| Full eval: POST (change of mind after commit) | 0.41 | 0.39 | 0.50 | 0.56 | 0.41 | 0.51 | v5 0.55; v6s1 it175 0.53; script 0.86 |
| Full eval: success after an off-goal drag ends | 0.51 | 0.92 | 0.18 | 0.00 | 0.48 | 0.95 | v5 0.23; v6s1 it175 0.68 |
| Cooperative: contact hits / episode | 1.80 | 0.65 | 1.16 | 1.49 | 1.13 | 0.34 | v5 0.60 |

**Resistance by time the partner has been leading.** Training style, scripted leader on a testing route.
Columns are seconds since the partner began leading; smaller means more compliant.

| | 0–1 s | 1–3 s | 3–6 s | > 6 s |
|---|---|---|---|---|
| v7 s2 | 0.12 | 0.01 | 0.01 | 0.01 |
| v7 s3 | 0.08 | 0.03 | 0.01 | 0.02 |
| v6s1 it175 | 0.10 | 0.06 | 0.07 | 0.06 |
| **v6s0 it750** | 0.17 | 0.11 | 0.14 | **0.24** |
| geo (shortest route, ignores the partner) | 0.14 | 0.18 | 0.29 | 0.77 |

**E1, validation tier.** Cells are success / partner authority a / policy effort share e.

| Subject | leader_eff | leader_test | steer_cont | steer_tap | assist | passive | hesit |
|---|---|---|---|---|---|---|---|
| v7 s2 it375 | 0.98 / a0.50 / e0.58 | 0.97 / a0.75 / e0.58 | 0.89 / a0.63 / e0.80 | 0.89 / a0.67 / e0.72 | 0.97 / e0.58 | 0.97 / e1.00 | 0.97 / e0.81 |
| v7 s3 it375 | 0.94 / a0.57 / e0.50 | 0.92 / a0.80 / e0.50 | 0.45 / a0.67 / e0.70 | 0.52 / a0.69 / e0.60 | 0.34 / e0.45 | 0.30 / e1.00 | 0.36 / e0.68 |
| pop s1 it375 | 1.00 / a0.47 / e0.55 | 0.92 / a0.74 / e0.54 | 0.98 / a0.12 / e0.86 | 0.70 / a0.46 / e0.73 | 1.00 / e0.58 | 1.00 / e1.00 | 0.98 / e0.83 |
| script (compliant) | 1.00 / a0.59 / e0.43 | 0.66 / a0.86 / e0.43 | 0.00 / a0.80 / e0.72 | 0.00 / a0.73 / e0.56 | 0.00 / e0.45 | 0.00 / e1.00 | 0.00 / e0.73 |
| geo | 1.00 / a0.00 / e0.57 | 0.94 / a0.06 / e0.62 | 1.00 / a0.00 / e0.83 | 1.00 / a0.05 / e0.75 | 1.00 / e0.59 | 1.00 / e1.00 | 1.00 / e0.81 |
| v6s0 it750 | 0.98 / a0.41 / e0.59 | 0.86 / a0.69 / e0.57 | 1.00 / a0.10 / e0.87 | 0.97 / a0.21 / e0.78 | 1.00 / e0.61 | 1.00 / e1.00 | 0.97 / e0.84 |

**Conclusions of the batch**
1. **Authority drift is fixed.** v7 resists a little, then yields. v6 pushed harder the longer the partner
   led, until the partner gave up.
2. **The steer cell is read correctly.** This comes from the role-map pool: with the v6 mixture (pop), a
   weak but persistent partner gets no authority (0.12).
3. **Seed variance is large, and some seeds do not lead a passive partner.** s3 scores 0.30 and noaux
   0.00. The likely cause (not verified) is that the pool has almost no partner that stays passive to the
   end, so "wait for the partner to start" almost always pays during training.
4. **POST did not improve** (v7 s2 0.39 vs v5 0.55).
5. **The role head.** Its error on a is 0.17–0.27 on the training styles and 0.22–0.33 on validation. It
   catches a new role 1–3 s after a switch (leader → assist takes 7–10 s). Whether the head helps is still
   open (only noaux s1 finished).

The pre-registered selection rules (validation, mean over seeds) were not met by the v7 recipe as a whole.
s3 pulls the mean down, and POST stays below v6. The planned fix was **v7b**: add "passive to the end" to
the pool. v7b was paused when the team moved to the 3D env; the 3D pool includes that option
(`../RECIPE.md`).

## 3. Ablations of the v5 recipe

Seed 1 only. Each run is 50M steps.

| Run | Held-out slow-tap follow | Held-out 0.6× force follow | follow | tug | dead | POST |
|---|---|---|---|---|---|---|
| A0 (v5 recipe) | 0.40 | 0.91 | 0.92 | 0.050 | 0.41 | 0.49 |
| A1 (no shaping clip) | 0.34 | 0.86 | 0.93 | 0.057 | 0.75 | 0.51 |
| **A2 (field v1)** | **0.08** | **0.17** | **0.38** | **0.457** | 0.74 | 0.18 |
| A3 (force history 3 steps) | 0.56 | 0.93 | 0.92 | 0.043 | 0.00 | 0.45 |
| A4 (no tap / intent partners) | 0.06 | – | – | – | – | – |

- **Field v2 is the most important ingredient.** It makes blocked cells rise with depth and turns virtual
  walls into ridges; without it, follow collapses and tug grows tenfold. The 3D route fields use v2
  (`../../../src/who_leads/rolecarry/routes.py`).
- **The tapping and intent partners are where reading taps comes from.**

## 4. Figures copied here

`figs/` holds the Dec 16 figures (v5 and v6 era). They are kept as 2D background; none show v7.

| File | Shows |
|---|---|
| `fig01_follow_vs_lead.png` | follow rate vs success with passive partners (the two axes), v1–v6 |
| `fig02_training_degrades.png` | v6: held-out follow falls as training goes on (authority drift) |
| `fig03_training_curves.png` | training curves v3–v6 |
| `fig04_drag_heatmap.png` | responses to an off-goal drag |
| `fig05_follow_per_decision.png` | follow rate per decision j (testing players double back at later decisions) |
| `fig06_heldout_players.png` | held-out player styles |
