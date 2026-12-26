# Coop Lift and RoboFactory

How much can a robot learn about its partner through a shared object? We tested this first with two Kinova3 arms carrying a pot around a pillar in robosuite. In [RoboFactory](../robofactory_xpair/) we then tested whether the arms benefit from demonstrations with varied timing, explicit messages or joint control.

| Study | Result | Evidence |
|---|---|---|
| Pot carry | Residual PPO raised mean success from 64% to 89% after behavior cloning and self-imitation. Training from demonstrations by a force-aware teacher gave 83%. | [Three seeds, eight pairings, 30 episodes per cell](pot_results.csv) |
| Camera robustness | In the first camera run, hiding the pot reduced success from 87.5% to 0%. Hiding the other arm left it at 81.25%. | [Per-partner camera and augmentation tests](camera_results.csv) |
| RoboFactory | Joint control improved Stack Cube success from 12% to 58%. Sharing recent commands achieved 6%. On Place Food the corresponding scores were 28%, 18% and 32%. | [Figure, paired scores and limits](../robofactory_xpair/results/communication/results.md) |

The robosuite and RoboFactory studies have different robots, observations and success checks. Neither uses the TidyCarry arena. The [experiment record](RESULTS.md) includes early pilots, the corrected pot-lift check, failed replications, role probes and partner diversity tests. For the three-seed comparison use the corrected seed-0 files beginning with eval7_fix and the seed-1 and seed-2 files beginning with eval_seed.

| Shared route | Mismatched routes |
|---|---|
| ![Expert pair carries the pot](media/expert_success.gif) | ![Experts choose different routes](media/expert_mismatch_routes.gif) |

## Running the pot simulation

Use a separate Python 3.10 environment from this directory. The TidyCarry MuJoCo version is incompatible with robosuite 1.5.2. On a Linux host with EGL support run

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install robosuite==1.5.2 mujoco==3.3.7 torch stable-baselines3 gymnasium imageio pillow
export MUJOCO_GL=egl
python run_expert.py 1
python probe.py
```

To reproduce the training workflow in a fresh copy, generate both demonstration pools and run one seed. Each command below writes local outputs. Save the archived evaluations separately before rerunning a seed.

```bash
mkdir -p data logs rl_models
python gen_pool_demos.py 320 data/pool_demos.npy
FEEL=1 python gen_pool_demos.py 240 data/feel_demos.npy
bash run_seed.sh 1 13 12 30
```

[run_seed.sh](run_seed.sh) trains behavior cloning, collects two rounds of successful practice, then learns residual actions for one arm. [run_phase8.sh](run_phase8.sh) trains camera students. For those runs, provide the trained arm pair in policies_practice and the teacher in rl_models/rl1_pc.zip, or update the paths in cam_student.py. [run_robust.sh](run_robust.sh) tests camera perturbations. [run_stageC.sh](run_stageC.sh) varies the number of partner styles.

This snapshot combines coop-lift revision 915e604 with the saved evaluation outputs and role probes. Training datasets, optimizer state, large policy weights and machine logs are excluded. To recompute the main summaries from the checked-in data, run `python ../robofactory_xpair/summarize_archive.py`.
