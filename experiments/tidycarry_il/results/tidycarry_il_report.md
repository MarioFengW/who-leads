# TidyCarry 3D Imitation Learning (`TidyCarryACT`) + ProbeTidyCarry Results

Base branch: `origin/crasni/unified-env @ 767ccda`. 300 T1 demos/arm, 3 training seeds.

## 1. Form 1: ProbeTidyCarry Authority Span & Yield Rate (1 N planar probe)

| Policy / Arm | Auth passive | Auth assertive | Authority span | Yield rate (%) | Switch phase-2 yield (%) |
|---|---:|---:|---:|---:|---:|
| `rigid:heading` | 1.00 | 0.48 | +0.52 | 0.0 | 0.0 |
| `scripted:firm` | 0.83 | 0.53 | +0.31 | 25.0 | 40.0 |
| `scripted:mild` | 0.83 | 0.54 | +0.30 | 25.0 | 35.0 |
| `fixed_side` (3 seeds) | 0.57 | 0.31 | +0.25 | 11.7 | 20.0 |
| `mirror_fixed` (3 seeds) | 0.82 | 0.27 | +0.55 | 0.0 | 20.0 |
| `varied_pool` (3 seeds) | 0.85 | 0.22 | +0.64 | 0.0 | 28.3 |

## 2. Form 2: T1 Cross-Play & Symmetry (Success %, side bias on self)

| Arm | self | mirror_self | easy | firm | mild | changer | wrong | self side_bias |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_side` | 0.0 | 0.0 | 45.8 | 6.9 | 23.6 | 6.9 | 1.4 | 1.00 |
| `mirror_fixed` | 0.0 | 0.0 | 36.1 | 4.2 | 16.7 | 4.2 | 0.0 | 1.00 |
| `varied_pool` | 4.2 | 2.8 | 4.2 | 18.1 | 19.4 | 18.1 | 0.0 | 0.16 |
