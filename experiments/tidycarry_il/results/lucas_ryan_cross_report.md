# Lucas (IPPO) x Ryan (`rolecarry` PPO) Zero-Shot Cross-Family Evaluation

Loaded Lucas checkpoints via `cross_eval.ModelSeat` (`VecNormalize` + `Reader` + `_obs` + `push`) and Ryan checkpoints via `RoleCarryFocalPolicy` on fixed spec-v3 `TidyCarryEnv`.

## 1. Lucas Checkpoints on Form 1 (`ProbeTidyCarry`, 1 N, 20 seeds) & Form 2 (T1, 24 seeds)

| Lucas Model | Auth pass | Auth assrt | Span [95% CI] | Yield (%) | Switch ph2 (%) | self | mirror | easy | firm | mild | changer | side_bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_stackC_24M` | 0.81 | 0.59 | +0.22 [+0.15, +0.29] | 30.0 | 10.0 | 75.0% | 0.0% | 0.0% | 20.8% | 16.7% | 33.3% | 0.83 |
| `LG_W4c_s1` | 0.82 | 0.52 | +0.29 [+0.18, +0.42] | 5.0 | 30.0 | 62.5% | 66.7% | 37.5% | 54.2% | 58.3% | 50.0% | 0.56 |
| `LG_G2_s1` | 0.82 | 0.61 | +0.22 [+0.14, +0.31] | 30.0 | 15.0 | 70.8% | 58.3% | 37.5% | 62.5% | 50.0% | 66.7% | 0.05 |

## 2. Zero-Shot Cross-Team Matrix on Spec T1 Scenes (32 scenes x both seat orders)

| Pairing Group | Episodes | Success | Rate [95% CI] | Side bias | Failure phases (launch / pass / settle) | Outcomes |
|---|---:|---:|---:|---:|---|---|
| Lucas G2 (adaptive) x Ryan P3S (adaptive) | 128 | 118 | 92.2% [87.5, 96.1] | 0.03 | 0 / 8 / 2 | success:118, timeout:6, collision:3, detach:1 |
| Lucas W4c (adaptive) x Ryan P3S (adaptive) | 128 | 118 | 92.2% [87.5, 96.9] | 0.34 | 0 / 10 / 0 | success:118, collision:8, detach:2 |
| Lucas G2 (adaptive) x Ryan S2IB (adaptive) | 128 | 118 | 92.2% [87.5, 96.9] | 0.03 | 0 / 6 / 4 | success:118, timeout:7, collision:3 |
| Lucas W4c (adaptive) x Ryan S2IB (adaptive) | 128 | 123 | 96.1% [92.2, 99.2] | 0.20 | 0 / 5 / 0 | success:123, detach:2, timeout:2, collision:1 |
| Lucas plain (stackC) x Ryan P3S (adaptive) | 128 | 0 | 0.0% [0.0, 0.0] | 0.74 | 7 / 51 / 70 | detach:59, timeout:58, collision:11 |
| Lucas G2 (adaptive) x Ryan B640x4 (rigid) | 128 | 82 | 64.1% [55.5, 72.7] | 0.42 | 25 / 21 / 0 | success:82, detach:44, collision:2 |
| Lucas W4c (adaptive) x Ryan B640x4 (rigid) | 128 | 33 | 25.8% [18.8, 33.6] | 0.43 | 19 / 76 / 0 | detach:94, success:33, collision:1 |
| Lucas plain (stackC) x Ryan B640x4 (rigid) | 128 | 1 | 0.8% [0.0, 2.3] | 0.94 | 45 / 62 / 20 | detach:111, timeout:14, collision:2, success:1 |
| Ref: Lucas G2 x Lucas W4c (cross-family) | 64 | 59 | 92.2% [84.4, 98.4] | 0.13 | 0 / 3 / 2 | success:59, collision:3, timeout:2 |
| Ref: Lucas G2 x Lucas plain (stackC) | 64 | 35 | 54.7% [42.2, 67.2] | 0.64 | 1 / 24 / 4 | success:35, collision:16, timeout:9, detach:4 |
| Ref: Ryan P3S x Ryan P3S (cross-seed) | 64 | 56 | 87.5% [79.7, 95.3] | 0.24 | 3 / 3 / 2 | success:56, detach:4, collision:2, timeout:2 |
| Ref: Ryan B640x4 x Ryan B640x4 (rigid) | 64 | 0 | 0.0% [0.0, 0.0] | 1.00 | 64 / 0 / 0 | detach:64 |

## 3. Per-Ordered-Pair Breakdown (seat0 vs seat1, n=32 spec T1 scenes each)

| Seat 0 | Seat 1 | Succ / n | Rate | launch / pass / settle | Outcomes |
|---|---|---:|---:|---|---|
| `lucas:LG_G2_s1` | `ryan:P3S_s72` | 29/32 | 90.6% | 0 / 2 / 1 | success:29, timeout:3 |
| `ryan:P3S_s72` | `lucas:LG_G2_s1` | 30/32 | 93.8% | 0 / 2 / 0 | success:30, collision:1, detach:1 |
| `lucas:LG_G2_s1` | `ryan:P3S_s73` | 29/32 | 90.6% | 0 / 3 / 0 | success:29, timeout:2, collision:1 |
| `ryan:P3S_s73` | `lucas:LG_G2_s1` | 30/32 | 93.8% | 0 / 1 / 1 | success:30, timeout:1, collision:1 |
| `lucas:LG_W4c_s1` | `ryan:P3S_s72` | 30/32 | 93.8% | 0 / 2 / 0 | success:30, collision:1, detach:1 |
| `ryan:P3S_s72` | `lucas:LG_W4c_s1` | 30/32 | 93.8% | 0 / 2 / 0 | success:30, detach:1, collision:1 |
| `lucas:LG_W4c_s1` | `ryan:P3S_s73` | 28/32 | 87.5% | 0 / 4 / 0 | success:28, collision:4 |
| `ryan:P3S_s73` | `lucas:LG_W4c_s1` | 30/32 | 93.8% | 0 / 2 / 0 | success:30, collision:2 |
| `lucas:LG_G2_s1` | `ryan:S2IB_s52` | 28/32 | 87.5% | 0 / 3 / 1 | success:28, timeout:3, collision:1 |
| `ryan:S2IB_s52` | `lucas:LG_G2_s1` | 29/32 | 90.6% | 0 / 1 / 2 | success:29, timeout:2, collision:1 |
| `lucas:LG_G2_s1` | `ryan:S2IB_s53` | 31/32 | 96.9% | 0 / 1 / 0 | success:31, timeout:1 |
| `ryan:S2IB_s53` | `lucas:LG_G2_s1` | 30/32 | 93.8% | 0 / 1 / 1 | success:30, collision:1, timeout:1 |
| `lucas:LG_W4c_s1` | `ryan:S2IB_s52` | 29/32 | 90.6% | 0 / 3 / 0 | success:29, timeout:2, detach:1 |
| `ryan:S2IB_s52` | `lucas:LG_W4c_s1` | 32/32 | 100.0% | 0 / 0 / 0 | success:32 |
| `lucas:LG_W4c_s1` | `ryan:S2IB_s53` | 31/32 | 96.9% | 0 / 1 / 0 | success:31, detach:1 |
| `ryan:S2IB_s53` | `lucas:LG_W4c_s1` | 31/32 | 96.9% | 0 / 1 / 0 | success:31, collision:1 |
| `lucas:plain_stackC_24M` | `ryan:P3S_s72` | 0/32 | 0.0% | 1 / 13 / 18 | detach:18, timeout:11, collision:3 |
| `ryan:P3S_s72` | `lucas:plain_stackC_24M` | 0/32 | 0.0% | 1 / 14 / 17 | detach:19, timeout:11, collision:2 |
| `lucas:plain_stackC_24M` | `ryan:P3S_s73` | 0/32 | 0.0% | 2 / 13 / 17 | timeout:18, detach:11, collision:3 |
| `ryan:P3S_s73` | `lucas:plain_stackC_24M` | 0/32 | 0.0% | 3 / 11 / 18 | timeout:18, detach:11, collision:3 |
| `lucas:LG_G2_s1` | `ryan:B640x4_s26` | 18/32 | 56.2% | 7 / 7 / 0 | success:18, detach:14 |
| `ryan:B640x4_s26` | `lucas:LG_G2_s1` | 20/32 | 62.5% | 8 / 4 / 0 | success:20, detach:12 |
| `lucas:LG_G2_s1` | `ryan:B640x4_s27` | 21/32 | 65.6% | 6 / 5 / 0 | success:21, detach:9, collision:2 |
| `ryan:B640x4_s27` | `lucas:LG_G2_s1` | 23/32 | 71.9% | 4 / 5 / 0 | success:23, detach:9 |
| `lucas:LG_W4c_s1` | `ryan:B640x4_s26` | 5/32 | 15.6% | 6 / 21 / 0 | detach:27, success:5 |
| `ryan:B640x4_s26` | `lucas:LG_W4c_s1` | 5/32 | 15.6% | 7 / 20 / 0 | detach:27, success:5 |
| `lucas:LG_W4c_s1` | `ryan:B640x4_s27` | 12/32 | 37.5% | 3 / 17 / 0 | detach:19, success:12, collision:1 |
| `ryan:B640x4_s27` | `lucas:LG_W4c_s1` | 11/32 | 34.4% | 3 / 18 / 0 | detach:21, success:11 |
| `lucas:plain_stackC_24M` | `ryan:B640x4_s26` | 0/32 | 0.0% | 10 / 16 / 6 | detach:26, timeout:5, collision:1 |
| `ryan:B640x4_s26` | `lucas:plain_stackC_24M` | 1/32 | 3.1% | 9 / 15 / 7 | detach:26, timeout:4, success:1, collision:1 |
| `lucas:plain_stackC_24M` | `ryan:B640x4_s27` | 0/32 | 0.0% | 13 / 17 / 2 | detach:30, timeout:2 |
| `ryan:B640x4_s27` | `lucas:plain_stackC_24M` | 0/32 | 0.0% | 13 / 14 / 5 | detach:29, timeout:3 |
| `lucas:LG_G2_s1` | `lucas:LG_W4c_s1` | 30/32 | 93.8% | 0 / 1 / 1 | success:30, timeout:1, collision:1 |
| `lucas:LG_W4c_s1` | `lucas:LG_G2_s1` | 29/32 | 90.6% | 0 / 2 / 1 | success:29, collision:2, timeout:1 |
| `lucas:LG_G2_s1` | `lucas:plain_stackC_24M` | 14/32 | 43.8% | 1 / 14 / 3 | success:14, collision:9, timeout:5, detach:4 |
| `lucas:plain_stackC_24M` | `lucas:LG_G2_s1` | 21/32 | 65.6% | 0 / 10 / 1 | success:21, collision:7, timeout:4 |
| `ryan:P3S_s72` | `ryan:P3S_s73` | 27/32 | 84.4% | 1 / 3 / 1 | success:27, detach:2, collision:2, timeout:1 |
| `ryan:P3S_s73` | `ryan:P3S_s72` | 29/32 | 90.6% | 2 / 0 / 1 | success:29, detach:2, timeout:1 |
| `ryan:B640x4_s26` | `ryan:B640x4_s27` | 0/32 | 0.0% | 32 / 0 / 0 | detach:32 |
| `ryan:B640x4_s27` | `ryan:B640x4_s26` | 0/32 | 0.0% | 32 / 0 / 0 | detach:32 |
