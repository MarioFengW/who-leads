# Unified TidyCarry Probe & Symmetry Evaluation (Option B)

Pinned upstream sources:
- `TidyCarry` env & `ProbeTidyCarry` (1 N planar probe, `min_force=0.5 N`): `origin/crasni/unified-env @ 767ccda`
- Ryan `rolecarry` PPO checkpoints (14 checkpoints, 5 families): `origin/uuuu9923/zsc-carry @ 731de3d`
- Mario `TidyCarryACT` IL checkpoints (9 checkpoints, 3 arms): `feat/tidycarry-il-probes @ fcac13c`

## 1. Form 1: ProbeTidyCarry Authority Span, Yield Rate & Switch Yield (20 paired seeds/ckpt)

| Policy / Family | Seeds | Auth passive | Auth assertive | Authority span [95% CI] | Yield rate (%) | Med. lat (steps) | Switch ph2 yield (%) | Role head (pass -> assrt) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `rigid:heading` | 1 | 1.00 | 0.48 | +0.52 [+0.47, +0.57] | 0.0 | - | 0.0 | - |
| `compliant:bar` | 1 | 0.99 | 0.18 | +0.81 [+0.74, +0.86] | 100.0 | 1 | 65.0 | - |
| `scripted:firm` | 1 | 0.83 | 0.53 | +0.31 [+0.20, +0.42] | 25.0 | 0 | 40.0 | - |
| `scripted:mild` | 1 | 0.83 | 0.54 | +0.30 [+0.20, +0.40] | 25.0 | 0 | 35.0 | - |
| Mario ACT `fixed_side` | 3 | 0.57 | 0.31 | +0.25 (3-seed mean) | 11.7 | - | 20.0 | - |
| Mario ACT `mirror_fixed` | 3 | 0.82 | 0.27 | +0.55 (3-seed mean) | 0.0 | - | 20.0 | - |
| Mario ACT `varied_pool` | 3 | 0.85 | 0.22 | +0.64 (3-seed mean) | 0.0 | - | 28.3 | - |
| **Ryan `B640x4`** | 2 | 0.77 | 0.60 | +0.16 [+0.11, +0.22] | 2.5 | 2 | 5.0 | 0.00 -> 0.00 |
| **Ryan `S2G`** | 2 | 0.82 | 0.56 | +0.26 [+0.18, +0.33] | 20.0 | 3 | 2.5 | 0.61 -> 0.65 |
| **Ryan `S2IB`** | 4 | 0.79 | 0.57 | +0.22 [+0.18, +0.26] | 18.8 | 3 | 10.0 | 0.55 -> 0.56 |
| **Ryan `S2GB`** | 4 | 0.81 | 0.59 | +0.22 [+0.18, +0.26] | 20.0 | 3 | 10.0 | 0.56 -> 0.58 |
| **Ryan `P3S`** | 2 | 0.75 | 0.51 | +0.24 [+0.17, +0.30] | 17.5 | 3 | 7.5 | 0.49 -> 0.56 |

### Paired Form 1 Contrasts vs Ryan Stage 1 (`B640x4`, fixed-passive baseline, paired over seeds 0..19)

| Contrast | Delta Authority Span [95% CI] | Delta Auth Assertive [95% CI] | Delta Yield Rate (pp) [95% CI] | Delta Switch Ph2 Yield (pp) [95% CI] |
|---|---:|---:|---:|---:|
| `S2G - B640x4` | +0.09 [+0.00, +0.19] | -0.04 [-0.10, +0.01] | +17.5 [+5.0, +30.0] | -2.5 [-10.0, +5.0] |
| `S2IB - B640x4` | +0.06 [+0.00, +0.11] | -0.03 [-0.09, +0.03] | +16.2 [+2.5, +32.5] | +5.0 [-5.0, +16.2] |
| `S2GB - B640x4` | +0.06 [-0.00, +0.11] | -0.01 [-0.08, +0.05] | +17.5 [+8.8, +27.5] | +5.0 [-5.0, +16.2] |
| `P3S - B640x4` | +0.08 [+0.02, +0.13] | -0.09 [-0.14, -0.04] | +15.0 [+0.0, +32.5] | +2.5 [-7.5, +12.5] |

## 2. Form 2: T1 Cross-Play & Symmetry (24 paired seeds/ckpt, Lucas scripted partners + self/mirror)

| Policy / Family | self | mirror_self | easy | firm | mild | changer | wrong | self side_bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mario ACT `fixed_side` | 0.0% | 0.0% | 45.8% | 6.9% | 23.6% | 6.9% | 1.4% | 1.00 |
| Mario ACT `mirror_fixed` | 0.0% | 0.0% | 36.1% | 4.2% | 16.7% | 4.2% | 0.0% | 1.00 |
| Mario ACT `varied_pool` | 4.2% | 2.8% | 4.2% | 18.1% | 19.4% | 18.1% | 0.0% | 0.16 |
| **Ryan `B640x4`** | 0.0% | 0.0% | 27.1% | 8.3% | 27.1% | 8.3% | 0.0% | 1.00 |
| **Ryan `S2G`** | 41.7% | 39.6% | 0.0% | 50.0% | 50.0% | 50.0% | 0.0% | 0.03 |
| **Ryan `S2IB`** | 66.7% | 67.7% | 0.0% | 58.3% | 56.2% | 58.3% | 2.1% | 0.19 |
| **Ryan `S2GB`** | 74.0% | 70.8% | 0.0% | 59.4% | 58.3% | 59.4% | 0.0% | 0.27 |
| **Ryan `P3S`** | 79.2% | 75.0% | 0.0% | 60.4% | 56.2% | 60.4% | 0.0% | 0.00 |

## 3. True Zero-Shot Neural Stranger Matrix on T1 (both seat orders, 24 paired seeds = 48 eps/pair)

None of Ryan's checkpoints ever trained with another neural network (only scripted partners), so every row below is a never-met stranger pairing.

| Pairing Group | Pairs | Episodes | Success [95% CI] | Side bias | Main outcomes |
|---|---:|---:|---:|---:|---|
| B640x4 x B640x4 (cross-seed) | 1 | 48 | 0.0% [0.0, 0.0] | 1.00 | detach:48 |
| S2IB x S2IB (cross-seed) | 2 | 96 | 64.6% [55.2, 74.0] | 0.14 | success:62, timeout:24, collision:7, detach:3 |
| S2GB x S2GB (cross-seed) | 2 | 96 | 67.7% [58.3, 77.1] | 0.38 | success:65, timeout:14, collision:12, detach:5 |
| P3S x P3S (cross-seed) | 1 | 48 | 72.9% [60.4, 85.4] | 0.04 | success:35, timeout:11, detach:1, collision:1 |
| P3S x S2IB (cross-family) | 2 | 96 | 67.7% [58.3, 77.1] | 0.13 | success:65, timeout:24, collision:6, detach:1 |
| P3S x S2GB (cross-family) | 2 | 96 | 70.8% [61.5, 79.2] | 0.08 | success:68, timeout:18, detach:7, collision:3 |
| P3S x B640x4 (adaptive vs rigid) | 2 | 96 | 69.8% [60.4, 79.2] | 0.14 | success:67, collision:13, detach:11, timeout:5 |
| S2IB x B640x4 (adaptive vs rigid) | 2 | 96 | 68.8% [59.4, 78.1] | 0.14 | success:66, detach:17, collision:9, timeout:4 |
| P3S x ACT_varied (RL x IL) | 2 | 96 | 6.2% [2.1, 11.5] | 0.05 | collision:66, timeout:15, detach:9, success:6 |
| P3S x ACT_fixed (RL x IL) | 2 | 96 | 10.4% [5.2, 16.7] | 0.66 | collision:38, detach:31, timeout:17, success:10 |
| S2IB x ACT_varied (RL x IL) | 2 | 96 | 8.3% [3.1, 14.6] | 0.00 | collision:63, timeout:17, success:8, detach:8 |

## 4. Diagnostic Note: Why Ryan Stage 2/3 Score 0% on Lucas `Scripted('easy')`

Despite scoring 79.2% (`self`), 72.9% (never-met `P3S x P3S`), 60.4% (`firm`/`changer`), and 77.1% against Ryan's own `ComplianceAgent`, every Stage 2/3 policy scores 0% against Lucas's `Scripted('easy')` (`P3S_s72`: 14 timeouts, 10 collisions, 0 detaches). Step-level inspection (`seeds 2000-2002`) shows `P3S_s72` carries the bar to within `0.28-0.73 m` of the goal, where `Scripted('easy')`'s active force-amplification law (`follow = bar_v + felt / 8.0 * max_speed`) generates `3.4-4.7 N` residual pushes that trigger false-positive leadership detection (`role_hat` reaches `0.80-0.94`), causing `P3S` to yield and drift away from the goal. Rigid `B640x4` (`role_hat = 0.00`) ignores the push and completes 27.1%.

## 5. Per-Checkpoint Breakdown (Ryan `rolecarry`)

| Checkpoint | Family | Auth pass | Auth assrt | Span | Yield (%) | Switch ph2 (%) | Role head (p->a) | self | mirror | easy | firm | changer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B640x4_s26` | `B640x4` | 0.78 | 0.61 | +0.18 | 5 | 0 | 0.00->0.00 | 0% | 0% | 21% | 8% | 8% |
| `B640x4_s27` | `B640x4` | 0.75 | 0.60 | +0.15 | 0 | 10 | 0.00->0.00 | 0% | 0% | 33% | 8% | 8% |
| `S2G_s50` | `S2G` | 0.75 | 0.55 | +0.21 | 25 | 5 | 0.62->0.65 | 46% | 50% | 0% | 50% | 50% |
| `S2G_s51` | `S2G` | 0.88 | 0.58 | +0.30 | 15 | 0 | 0.61->0.65 | 38% | 29% | 0% | 50% | 50% |
| `S2IB_s52` | `S2IB` | 0.78 | 0.57 | +0.21 | 25 | 5 | 0.51->0.54 | 62% | 58% | 0% | 54% | 54% |
| `S2IB_s53` | `S2IB` | 0.76 | 0.59 | +0.17 | 20 | 10 | 0.56->0.56 | 79% | 71% | 0% | 62% | 62% |
| `S2IB_s66` | `S2IB` | 0.79 | 0.57 | +0.22 | 20 | 10 | 0.51->0.54 | 54% | 62% | 0% | 54% | 54% |
| `S2IB_s67` | `S2IB` | 0.83 | 0.55 | +0.29 | 10 | 15 | 0.59->0.61 | 71% | 79% | 0% | 62% | 62% |
| `S2GB_s60` | `S2GB` | 0.77 | 0.57 | +0.20 | 20 | 10 | 0.55->0.57 | 75% | 67% | 0% | 54% | 54% |
| `S2GB_s61` | `S2GB` | 0.84 | 0.64 | +0.20 | 5 | 5 | 0.63->0.65 | 79% | 79% | 0% | 62% | 62% |
| `S2GB_s64` | `S2GB` | 0.88 | 0.59 | +0.29 | 25 | 10 | 0.59->0.55 | 71% | 50% | 0% | 58% | 58% |
| `S2GB_s65` | `S2GB` | 0.75 | 0.56 | +0.19 | 30 | 15 | 0.48->0.53 | 71% | 88% | 0% | 62% | 62% |
| `P3S_s72` | `P3S` | 0.79 | 0.51 | +0.27 | 10 | 15 | 0.47->0.56 | 79% | 83% | 0% | 67% | 67% |
| `P3S_s73` | `P3S` | 0.71 | 0.51 | +0.20 | 25 | 0 | 0.51->0.55 | 79% | 67% | 0% | 54% | 54% |
