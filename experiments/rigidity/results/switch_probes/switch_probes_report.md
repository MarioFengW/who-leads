# Counterfactual Mid-Episode Switch Probes & Acting Order (CPU-only)

Paired non-switch vs switch trials on identical seeds (`threshold = 1.5 cm`, `hold = 5` steps, `window = 200` steps after `switch_step = lift + 40`).

## 1. Causal Switch Response Rate & Latency

| Arm | Takeover (`come->stay`) resp % [95% CI] | Takeover median latency (IQR) | Yield (`stay->come`) resp % [95% CI] | Yield median latency (IQR) | Max pre-switch diff (m) |
|---|---:|---:|---:|---:|---:|
| `oracle` | 100.0 [100.0, 100.0] | 20 (19-22) | 100.0 [100.0, 100.0] | 28 (24-32) | 0.00e+00 |
| `R0` | 88.7 [83.3, 93.3] | 43 (38-54) | 82.0 [76.0, 87.3] | 55 (36-72) | 0.00e+00 |
| `two_mode` | 100.0 [100.0, 100.0] | 27 (23-31) | 100.0 [100.0, 100.0] | 31 (28-38) | 0.00e+00 |
| `varied250` | 100.0 [100.0, 100.0] | 24 (21-27) | 100.0 [100.0, 100.0] | 30 (28-33) | 0.00e+00 |
| `blind` | 100.0 [100.0, 100.0] | 24 (21-29) | 99.3 [98.0, 100.0] | 29 (26-33) | 0.00e+00 |

Paired response-rate contrasts (pp [95% CI]):
- `varied250_minus_R0`: takeover +11.3 [+6.7, +16.7], yield +18.0 [+12.7, +24.0]
- `varied250_minus_two_mode`: takeover +0.0 [+0.0, +0.0], yield +0.0 [+0.0, +0.0]
- `blind_minus_varied250`: takeover +0.0 [+0.0, +0.0], yield -0.7 [-2.0, +0.0]

## 2. Acting Order & Strict Outcomes (CPU-only rollouts)

| Arm | Condition | Success (%) | Strict coop (%) | Forced pull (%) | Receiver first (%) | Median giver_open - rec_close (steps) |
|---|---|---:|---:|---:|---:|---:|
| `oracle` | `in_come` | 84.0 | 64.0 | 20.0 | 90.0 | 47 |
| `oracle` | `come_then_stay` | 38.0 | 24.0 | 14.0 | 44.0 | 42 |
| `oracle` | `in_stay` | 100.0 | 32.0 | 68.0 | 100.0 | 60 |
| `oracle` | `stay_then_come` | 88.0 | 72.0 | 16.0 | 94.0 | 56 |
| `R0` | `in_come` | 33.3 | 16.7 | 16.7 | 69.3 | 49 |
| `R0` | `come_then_stay` | 8.7 | 6.7 | 2.0 | 52.0 | 58 |
| `R0` | `in_stay` | 6.7 | 0.0 | 6.7 | 52.7 | 69 |
| `R0` | `stay_then_come` | 35.3 | 18.7 | 16.7 | 72.7 | 46 |
| `two_mode` | `in_come` | 83.3 | 70.7 | 12.7 | 100.0 | 45 |
| `two_mode` | `come_then_stay` | 53.3 | 14.7 | 38.7 | 92.0 | 74 |
| `two_mode` | `in_stay` | 100.0 | 32.7 | 67.3 | 100.0 | 69 |
| `two_mode` | `stay_then_come` | 76.0 | 64.0 | 12.0 | 98.0 | 45 |
| `varied250` | `in_come` | 93.3 | 86.7 | 6.7 | 100.0 | 48 |
| `varied250` | `come_then_stay` | 82.0 | 13.3 | 68.7 | 98.7 | 100 |
| `varied250` | `in_stay` | 97.3 | 12.0 | 85.3 | 100.0 | 105 |
| `varied250` | `stay_then_come` | 89.3 | 78.7 | 10.7 | 100.0 | 42 |
| `blind` | `in_come` | 76.0 | 56.0 | 20.0 | 96.7 | 48 |
| `blind` | `come_then_stay` | 39.3 | 16.7 | 22.7 | 100.0 | 70 |
| `blind` | `in_stay` | 91.3 | 14.0 | 77.3 | 100.0 | 74 |
| `blind` | `stay_then_come` | 83.3 | 73.3 | 10.0 | 97.3 | 53 |
