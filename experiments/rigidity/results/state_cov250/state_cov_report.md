# OvercookedV2 State-Coverage Control (`state_cov250`) — 2x2 Factorial (250 Demos)

All four arms use **250 demos, 120 epochs, 3 training seeds**, evaluated on identical paired seeds `3000..3099` with cell-stratified paired 95% bootstrap CIs (10,000 resamples).

## 1. Learned Givers Cross-Play (3x3 = 900 eps/cell): Success / Strict Coop (%)

| Arm | base | impatient_150 | late_150 | come | stay |
|---|---:|---:|---:|---:|---:|
| `R0` | 96.1 / 49.6 | 28.1 / 27.3 | 90.0 / 18.8 | 31.4 / 19.2 | 6.6 / 0.7 |
| `state_cov250` | 47.9 / 20.0 | 18.0 / 16.7 | 41.8 / 6.7 | 25.8 / 12.6 | 12.7 / 6.6 |
| `two_mode` | 79.9 / 52.2 | 31.9 / 31.3 | 72.0 / 5.7 | 83.7 / 68.8 | 98.0 / 37.6 |
| `varied250` | 94.9 / 70.6 | 56.0 / 55.3 | 78.2 / 32.8 | 90.6 / 83.8 | 95.3 / 17.8 |

## 2. Handover Authority Span — Learned Givers (`stay` vs `come`, n=900/probe)

| Arm | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) | Cross-seed role-adapt (pp) |
|---|---:|---:|---:|---:|
| `R0` | -6.3 [-8.9, -3.8] | +18.6 [+16.0, +21.1] | +6.1 [+4.2, +8.1] | +5.3 [+3.0, +7.7] |
| `state_cov250` | -7.1 [-9.8, -4.6] | +6.0 [+3.3, +8.7] | -0.6 [-2.6, +1.4] | -1.2 [-3.7, +1.3] |
| `two_mode` | +45.6 [+41.7, +49.4] | +31.2 [+27.1, +35.4] | +38.4 [+34.6, +42.3] | +39.7 [+35.0, +44.3] |
| `varied250` | +70.8 [+67.7, +73.8] | +66.0 [+62.4, +69.3] | +68.4 [+65.3, +71.4] | +67.3 [+63.5, +71.1] |

Paired learned cross-play span contrasts (pp [95% CI]):
- `state_cov250_minus_R0`: takeover -0.8 [-4.6, +2.9], yield -12.6 [-16.2, -8.9], role-adapt -6.7 [-9.6, -3.8]
- `varied250_minus_state_cov250`: takeover +77.9 [+73.8, +81.9], yield +60.0 [+55.6, +64.3], role-adapt +68.9 [+65.2, +72.6]
- `two_mode_minus_state_cov250`: takeover +52.7 [+47.9, +57.6], yield +25.2 [+20.2, +30.3], role-adapt +38.9 [+34.6, +43.4]

## 3. OOD & Mid-Episode Switch Probes (3 seeds x 100 = 300 eps/cond): Success (%)

| Condition | R0 | state_cov250 | two_mode | varied250 | state_cov250 - R0 (pp) | varied250 - state_cov250 (pp) |
|---|---:|---:|---:|---:|---:|---:|
| `in_come` | 32.0 | 69.0 | 84.0 | 95.7 | +37.0 [+30.0, +43.7] | +26.7 [+21.0, +32.3] |
| `in_stay` | 7.0 | 28.3 | 99.7 | 97.3 | +21.3 [+15.7, +27.0] | +69.0 [+63.7, +74.0] |
| `dx_m08` | 9.3 | 9.7 | 7.7 | 28.3 | +0.3 [-4.3, +5.0] | +18.7 [+13.0, +24.3] |
| `dx_p12` | 0.0 | 0.0 | 0.0 | 91.3 | +0.0 [+0.0, +0.0] | +91.3 [+88.0, +94.3] |
| `dy_p05` | 0.0 | 62.0 | 0.0 | 81.3 | +62.0 [+57.0, +67.3] | +19.3 [+12.7, +25.7] |
| `dy_m05` | 0.7 | 90.7 | 1.0 | 90.7 | +90.0 [+86.3, +93.3] | +0.0 [-4.7, +4.7] |
| `delay200` | 89.0 | 91.3 | 75.0 | 84.7 | +2.3 [-2.0, +6.7] | -6.7 [-11.7, -1.7] |
| `come_then_stay` | 7.0 | 16.7 | 54.7 | 83.7 | +9.7 [+4.7, +14.7] | +67.0 [+61.7, +72.3] |
| `stay_then_come` | 39.0 | 68.0 | 74.3 | 89.3 | +29.0 [+22.3, +35.3] | +21.3 [+15.3, +27.3] |

## 4. Mid-Episode Switch Authority Span (`come_then_stay` vs `stay_then_come`, n=300)

| Arm | Takeover span (pp) | Yield span (pp) | Role-adapt span (pp) |
|---|---:|---:|---:|
| `R0` | -14.7 [-19.0, -10.7] | +17.3 [+12.7, +22.0] | +1.3 [-2.3, +5.2] |
| `state_cov250` | -35.3 [-41.3, -29.3] | +16.0 [+10.3, +22.0] | -9.7 [-14.7, -4.7] |
| `two_mode` | +32.7 [+26.0, +39.3] | +52.3 [+45.7, +59.0] | +42.5 [+37.0, +47.8] |
| `varied250` | +58.7 [+52.3, +64.7] | +64.3 [+58.3, +70.0] | +61.5 [+56.2, +66.7] |

Paired switch span contrasts (pp [95% CI]):
- `state_cov250_minus_R0`: takeover -20.7 [-28.3, -13.0], yield -1.3 [-9.0, +6.3], role-adapt -11.0 [-17.5, -4.5]
- `varied250_minus_state_cov250`: takeover +94.0 [+85.3, +102.3], yield +48.3 [+40.0, +56.3], role-adapt +71.2 [+63.8, +78.2]
