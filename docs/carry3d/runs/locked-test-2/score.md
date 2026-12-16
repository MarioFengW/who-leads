# Locked-test scoring, key 20261223, ok25 % (Detach %), both told, both orders, 144 scenes per order

## Q1 never-met pairs inside each group

| group | robots | pairs | group score | min robot | min pair | Detach | timeout inside 25 cm counted | simulator success |
|---|---|---|---|---|---|---|---|---|
| plain0 | 8 | 28 | 97.2 | 89.9 | 81.6 | 1.4 | 0.00 | 97.2 |
| plain1 | 8 | 28 | 84.3 | 71.6 | 31.2 | 6.3 | 0.00 | 84.3 |
| sym0 | 8 | 28 | 92.3 | 69.2 | 52.8 | 6.7 | 0.01 | 92.3 |
| sym1 | 8 | 28 | 99.8 | 99.5 | 97.6 | 0.2 | 0.00 | 99.8 |

Disjoint pairs (seed order): plain0: A0lr6_s4:6000000-A0lr6_s5:6000000, A0lr6_s6:6000000-A0lr6_s7:6000000, A0lr6_s8:6000000-A0lr6_s9:6000000, A0lr6_s10:6000000-A0lr6_s11:6000000; plain1: A1lr6_s4:6000000-A1lr6_s5:6000000, A1lr6_s6:6000000-A1lr6_s7:6000000, A1lr6_s8:6000000-A1lr6_s9:6000000, A1lr6_s10:6000000-A1lr6_s11:6000000; sym0: A0lr6sym_s4:3000000-A0lr6sym_s5:3000000, A0lr6sym_s6:3000000-A0lr6sym_s7:3000000, A0lr6sym_s8:3000000-A0lr6sym_s9:3000000, A0lr6sym_s10:3000000-A0lr6sym_s11:3000000; sym1: A1lr6sym_s4:3000000-A1lr6sym_s5:3000000, A1lr6sym_s6:3000000-A1lr6sym_s7:3000000, A1lr6sym_s8:3000000-A1lr6sym_s9:3000000, A1lr6sym_s10:3000000-A1lr6sym_s11:3000000

1. symmetric groups >= 95.0: sym0 92.3, sym1 99.8 -> False
2. symmetric - plain: never blind -4.9 (bar +15.0), blind practice +15.5 (bar +6.0) -> False
3. disjoint pairs, blocked by (practice stratum, seed pair) [never blind: s4-s5 (100.0 vs 87.2), s6-s7 (100.0 vs 100.0), s8-s9 (52.8 vs 94.4), s10-s11 (100.0 vs 100.0); blind practice: s4-s5 (100.0 vs 99.7), s6-s7 (100.0 vs 61.8), s8-s9 (99.7 vs 91.0), s10-s11 (100.0 vs 93.1)]: T = sum over strata of the mean within-block difference = +6.34; exact one-sided permutation p = 0.2969 over 256 relabellings (smallest possible 0.0039; bar < 0.01) -> False
Q1 LOSS

## Q2 strangers: pool robots vs plain blind-practice robots, all plain robots as strangers

| strangers | pool mean | plain blind-practice mean | difference |
|---|---|---|---|
| all | 97.2 | 88.5 | +8.7 |
| never-blind | 97.7 | 92.8 | +5.0 |
| blind-practice | 96.7 | 84.3 | +12.4 |
Q2 is description only: no p-value and no win/loss. The pool and plain scores are not exchangeable (plain robots are part of the stranger panel and share plain-plain pair outcomes), so no label permutation test applies.
