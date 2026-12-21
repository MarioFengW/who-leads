# Form 1 (Rigid Authority): Handover Authority Span & Dominance Drift

Computed from saved 3-seed paired evaluations of `rpl-bimanual-chunk-commitment` (pinned `main @ 1751b60`, `feat/sensing-ablation @ fcc2a6f`). All intervals are cell-stratified paired 95% percentile bootstrap intervals (10,000 resamples, seed 0).

## 1. Dominance Drift under Practice (Act 1, Learned Givers 3x3 = 900 eps/cell)

Two complementary takeover labels are shown: **No-open yank** (`handover == 'forced_pull'`: receiver extracts bar while giver never commands open) and **Strict forced pull** (`handover_strict == 'forced_pull'`: bar leaves closed giver hand before opening).

| Condition | Arm | Success (%) | No-open yank (%) | No-open - R0 (pp) | Strict coop (%) | Strict forced (%) | Strict forced - R0 (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| `base` | `R0` | 96.1 | 4.8 | 0.0 (ref) | 49.6 | 46.6 | 0.0 (ref) |
| `base` | `P_norm` | 96.9 | 2.2 | -2.6 [-4.2, -1.0] | 48.4 | 48.4 | +1.9 [-0.9, +4.8] |
| `base` | `P_imp` | 97.9 | 2.9 | -1.9 [-3.6, -0.3] | 52.6 | 45.3 | -1.2 [-4.3, +1.9] |
| `base` | `P_late` | 95.2 | 1.8 | -3.0 [-4.4, -1.6] | 49.9 | 45.3 | -1.2 [-4.1, +1.7] |
| `base` | `C1` | 97.6 | 2.3 | -2.4 [-4.1, -0.9] | 49.6 | 48.0 | +1.4 [-1.4, +4.3] |
| `base` | `C2v` | 96.2 | 4.7 | -0.1 [-1.9, +1.7] | 50.3 | 45.9 | -0.7 [-3.8, +2.4] |
| `base` | `C3_imp` | 95.8 | 24.0 | +19.2 [+16.2, +22.2] | 57.1 | 38.7 | -7.9 [-10.9, -4.9] |
| `base` | `C3_late` | 92.7 | 2.6 | -2.2 [-3.9, -0.6] | 51.0 | 41.7 | -4.9 [-7.9, -1.9] |
| `impatient_150` | `R0` | 28.1 | 0.0 | 0.0 (ref) | 27.3 | 0.8 | 0.0 (ref) |
| `impatient_150` | `P_norm` | 28.7 | 0.0 | +0.0 [+0.0, +0.0] | 27.7 | 1.0 | +0.2 [-0.7, +1.1] |
| `impatient_150` | `P_imp` | 42.7 | 0.0 | +0.0 [+0.0, +0.0] | 41.8 | 0.9 | +0.1 [-0.7, +0.9] |
| `impatient_150` | `P_late` | 32.1 | 0.0 | +0.0 [+0.0, +0.0] | 31.6 | 0.6 | -0.2 [-1.0, +0.6] |
| `impatient_150` | `C1` | 34.0 | 0.0 | +0.0 [+0.0, +0.0] | 33.6 | 0.4 | -0.3 [-1.0, +0.3] |
| `impatient_150` | `C2v` | 35.9 | 0.0 | +0.0 [+0.0, +0.0] | 34.9 | 1.0 | +0.2 [-0.6, +1.0] |
| `impatient_150` | `C3_imp` | 53.0 | 0.0 | +0.0 [+0.0, +0.0] | 51.4 | 1.6 | +0.8 [-0.1, +1.8] |
| `impatient_150` | `C3_late` | 36.4 | 0.0 | +0.0 [+0.0, +0.0] | 35.9 | 0.6 | -0.2 [-1.0, +0.6] |
| `late_150` | `R0` | 90.0 | 52.2 | 0.0 (ref) | 18.8 | 71.2 | 0.0 (ref) |
| `late_150` | `P_norm` | 88.3 | 56.1 | +3.9 [+0.3, +7.3] | 21.1 | 67.2 | -4.0 [-7.3, -0.8] |
| `late_150` | `P_imp` | 86.9 | 49.0 | -3.2 [-6.9, +0.4] | 21.1 | 65.8 | -5.4 [-8.9, -2.0] |
| `late_150` | `P_late` | 87.0 | 45.9 | -6.3 [-10.1, -2.6] | 19.6 | 67.4 | -3.8 [-7.3, -0.2] |
| `late_150` | `C1` | 83.4 | 46.8 | -5.4 [-9.2, -1.8] | 19.1 | 64.3 | -6.9 [-10.3, -3.4] |
| `late_150` | `C2v` | 88.1 | 45.7 | -6.6 [-10.2, -3.0] | 23.1 | 65.0 | -6.2 [-9.7, -2.8] |
| `late_150` | `C3_imp` | 80.8 | 52.9 | +0.7 [-2.9, +4.2] | 20.1 | 60.7 | -10.6 [-14.1, -7.0] |
| `late_150` | `C3_late` | 90.6 | 38.3 | -13.9 [-17.7, -10.0] | 25.4 | 65.1 | -6.1 [-9.9, -2.3] |

## 2. Handover Authority Span (Passive vs Assertive Probes)

### Learned Givers Cross-Play (all 9 cells, n=900/probe): stay (passive) vs come (assertive)

| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|---:|---:|
| `R0` | 6.6 / 5.9 / 89.8 | 31.4 / 19.2 / 12.2 | -6.3 [-8.9, -3.8] | +18.6 [+16.0, +21.1] | +6.1 [+4.2, +8.1] |
| `two_mode` | 98.0 / 60.4 / 61.7 | 83.7 / 68.8 / 14.9 | +45.6 [+41.7, +49.4] | +31.2 [+27.1, +35.4] | +38.4 [+34.6, +42.3] |
| `varied` | 96.9 / 72.7 / 75.0 | 90.6 / 78.7 / 11.9 | +60.8 [+57.3, +64.1] | +54.4 [+50.7, +58.1] | +57.6 [+54.2, +61.0] |
| `varied250` | 95.3 / 77.6 / 81.4 | 90.6 / 83.8 / 6.8 | +70.8 [+67.7, +73.8] | +66.0 [+62.4, +69.3] | +68.4 [+65.3, +71.4] |
| `varied_hold` | 96.8 / 73.4 / 75.9 | 78.7 / 68.4 / 10.2 | +63.2 [+59.9, +66.6] | +45.1 [+41.0, +49.2] | +54.2 [+50.8, +57.7] |

### Learned Givers Cross-Seed Only (6 cross cells, n=600/probe): stay vs come

| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|---:|---:|
| `R0` | 4.8 / 4.2 / 86.2 | 32.5 / 19.8 / 12.7 | -8.5 [-11.5, -5.5] | +19.2 [+16.0, +22.3] | +5.3 [+3.0, +7.7] |
| `two_mode` | 97.8 / 61.0 / 62.4 | 83.8 / 69.5 / 14.3 | +46.7 [+42.0, +51.3] | +32.7 [+27.5, +37.8] | +39.7 [+35.0, +44.3] |
| `varied` | 96.7 / 71.2 / 73.6 | 89.7 / 77.7 / 12.0 | +59.2 [+55.0, +63.3] | +52.2 [+47.5, +56.8] | +55.7 [+51.4, +59.8] |
| `varied250` | 95.5 / 77.0 / 80.6 | 90.8 / 83.5 / 7.3 | +69.7 [+65.8, +73.5] | +65.0 [+60.7, +69.2] | +67.3 [+63.5, +71.1] |
| `varied_hold` | 96.7 / 73.3 / 75.9 | 77.8 / 67.2 / 10.7 | +62.7 [+58.7, +66.7] | +43.8 [+38.8, +49.0] | +53.2 [+49.2, +57.5] |

Paired span contrasts (all 9 cells, pp [95% CI]):
- `varied250_minus_R0`: takeover +77.1 [+72.9, +81.3], yield +47.4 [+43.1, +51.7], role-adapt +62.3 [+58.6, +66.1]
- `varied250_minus_two_mode`: takeover +25.2 [+20.6, +29.9], yield +34.8 [+29.9, +39.8], role-adapt +30.0 [+25.5, +34.6]
- `varied_minus_R0`: takeover +67.1 [+62.8, +71.3], yield +35.9 [+31.4, +40.3], role-adapt +51.5 [+47.5, +55.4]
- `varied_minus_varied250`: takeover -10.0 [-14.6, -5.4], yield -11.6 [-16.2, -6.8], role-adapt -10.8 [-15.1, -6.3]

### Scripted Static Probes (CUDA, 3 seeds x 100 = 300/probe): in_stay vs in_come

| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|---:|---:|
| `oracle` | 100.0 / 70.0 / 70.0 | 82.0 / 62.0 / 20.0 | +50.0 [+39.0, +61.0] | +32.0 [+20.0, +44.0] | +41.0 [+30.0, +52.0] |
| `R0` | 7.0 / 6.7 / 95.2 | 32.0 / 18.3 / 13.7 | -7.0 [-11.7, -2.7] | +18.0 [+13.7, +22.3] | +5.5 [+2.0, +9.0] |
| `two_mode` | 99.7 / 68.0 / 68.2 | 84.0 / 69.0 / 15.0 | +53.0 [+47.0, +59.0] | +37.3 [+30.7, +44.0] | +45.2 [+39.2, +51.2] |
| `varied` | 99.7 / 79.3 / 79.6 | 94.0 / 75.7 / 18.3 | +61.0 [+55.0, +66.7] | +55.3 [+49.0, +61.3] | +58.2 [+52.2, +64.0] |
| `varied250` | 97.3 / 86.0 / 88.4 | 95.7 / 82.3 / 13.3 | +72.7 [+66.7, +78.3] | +71.0 [+65.3, +76.7] | +71.8 [+66.3, +77.2] |

### Scripted Mid-Episode Switch Probes (CUDA, 300/probe): come_then_stay vs stay_then_come

| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|---:|---:|
| `oracle` | 43.0 / 22.0 / 51.2 | 85.0 / 66.0 / 19.0 | +3.0 [-10.0, +15.0] | +45.0 [+31.0, +58.0] | +24.0 [+13.0, +34.5] |
| `R0` | 7.0 / 2.7 / 38.1 | 39.0 / 21.7 / 17.3 | -14.7 [-19.0, -10.7] | +17.3 [+12.7, +22.0] | +1.3 [-2.3, +5.2] |
| `two_mode` | 54.7 / 42.0 / 76.8 | 74.3 / 65.0 / 9.3 | +32.7 [+26.0, +39.3] | +52.3 [+45.7, +59.0] | +42.5 [+37.0, +47.8] |
| `varied` | 68.3 / 53.0 / 77.6 | 88.0 / 77.7 / 10.3 | +42.7 [+35.7, +49.3] | +62.3 [+56.3, +68.3] | +52.5 [+46.7, +58.2] |
| `varied250` | 83.7 / 68.7 / 82.1 | 89.3 / 79.3 / 10.0 | +58.7 [+52.3, +64.7] | +64.3 [+58.3, +70.0] | +61.5 [+56.2, +66.7] |

### Sensing Ablation — Static Probes (CPU-matched, 300/probe): in_stay vs in_come

| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|---:|---:|
| `varied250` | 97.3 / 86.0 / 88.4 | 95.0 / 81.7 / 13.3 | +72.7 [+66.7, +78.3] | +70.3 [+64.3, +76.0] | +71.5 [+65.8, +76.8] |
| `blind` | 93.0 / 77.0 / 82.8 | 79.0 / 59.0 / 20.0 | +57.0 [+50.3, +63.3] | +43.0 [+36.3, +49.7] | +50.0 [+44.0, +56.0] |

### Sensing Ablation — Switch Probes (CPU-matched, 300/probe): come_then_stay vs stay_then_come

| Arm | Passive succ / forced / takes (%) | Assertive succ / coop / forced (%) | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|---:|---:|
| `varied250` | 83.3 / 68.3 / 82.0 | 90.0 / 79.3 / 10.7 | +57.7 [+51.3, +63.7] | +64.3 [+58.3, +70.3] | +61.0 [+55.5, +66.3] |
| `blind` | 41.3 / 26.0 / 62.9 | 84.0 / 72.0 / 12.0 | +14.0 [+7.3, +20.3] | +56.7 [+50.3, +63.0] | +35.3 [+29.8, +40.5] |

Sensing ablation paired contrasts (`blind - varied250`, CPU-matched, pp [95% CI]):
- `blind_minus_varied250_static`: takeover -15.7 [-24.0, -7.0], yield -27.3 [-35.7, -19.0], role-adapt -21.5 [-29.3, -13.7]
- `blind_minus_varied250_switch`: takeover -43.7 [-52.0, -35.7], yield -7.7 [-15.7, +0.3], role-adapt -25.7 [-32.5, -18.8]
