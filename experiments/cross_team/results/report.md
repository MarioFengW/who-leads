# Cross-team follow-up results

Rules: `PLAN.md`. Scene key 42. Rates are percentages with 95% intervals.

## E1. Felt force (T1)

| Condition | Trips | Success % | Minus intact | Outcomes | Same side as intact |
|---|---:|---:|---:|---|---:|
| intact | 512 | 91.2 [86.5, 95.3] |  | success 91%, collision 5%, timeout 2%, detach 2% | 100% |
| mean_both | 512 | 0.0 [0.0, 0.0] | -91.2 [-95.3, -86.5] | detach 100% | 100% |
| swap_both | 512 | 0.0 [0.0, 0.0] | -91.2 [-95.3, -86.5] | detach 100% | 100% |
| swap_lucas | 512 | 33.8 [26.6, 41.4] | -57.4 [-63.9, -50.8] | detach 51%, success 34%, timeout 8%, collision 7% | 96% |
| swap_ryan | 512 | 9.8 [4.9, 15.6] | -81.4 [-87.7, -74.6] | detach 88%, success 10%, timeout 2%, collision 1% | 94% |

Verdict by the rule: **needed**.

By Lucas policy (success %):

- LG_W4c_s1: intact 91, mean_both 0, swap_both 0, swap_lucas 34, swap_ryan 4
- LG_G2_s1: intact 91, mean_both 0, swap_both 0, swap_lucas 34, swap_ryan 16

## E2. New scenes, seeds and tasks

| Task | Group | Trips | Success % | Outcomes |
|---|---|---:|---:|---|
| T1 | both adaptive | 1024 | 92.4 [88.3, 95.9] | success 92%, collision 4%, timeout 2%, detach 1% |
| T1 | W4c x P3S | 256 | 91.4 [85.2, 96.5] | success 91%, collision 4%, detach 3%, timeout 2% |
| T1 | W4c x S2IB | 256 | 94.1 [88.7, 98.4] | success 94%, collision 2%, timeout 2%, detach 2% |
| T1 | W4c x rigid | 128 | 14.8 [6.2, 24.2] | detach 84%, success 15%, collision 1% |
| T1 | G2 x P3S | 256 | 92.6 [86.7, 97.7] | success 93%, collision 6%, detach 1%, timeout 1% |
| T1 | G2 x S2IB | 256 | 91.4 [84.0, 97.3] | success 91%, collision 5%, timeout 3%, detach 0% |
| T1 | G2 x rigid | 128 | 68.0 [57.8, 77.3] | success 68%, detach 27%, collision 5%, timeout 1% |
| T1 | plain x adaptive | 256 | 1.6 [0.0, 4.3] | timeout 56%, detach 26%, collision 16%, success 2% |
| T1 | plain x rigid | 128 | 2.3 [0.0, 6.2] | detach 75%, timeout 18%, collision 5%, success 2% |
| T4 | both adaptive | 1024 | 45.0 [34.7, 55.2] | success 45%, collision 35%, timeout 13%, detach 7% |
| T4 | W4c x P3S | 256 | 42.6 [30.9, 53.5] | success 43%, collision 37%, timeout 11%, detach 10% |
| T4 | W4c x S2IB | 256 | 48.8 [37.1, 60.2] | success 49%, collision 33%, detach 9%, timeout 9% |
| T4 | W4c x rigid | 128 | 13.3 [4.7, 25.0] | detach 70%, collision 16%, success 13% |
| T4 | G2 x P3S | 256 | 44.9 [30.5, 60.2] | success 45%, collision 37%, timeout 15%, detach 4% |
| T4 | G2 x S2IB | 256 | 43.8 [30.1, 57.8] | success 44%, collision 35%, timeout 17%, detach 4% |
| T4 | G2 x rigid | 128 | 32.8 [21.9, 44.5] | detach 41%, success 33%, collision 23%, timeout 2% |
| T4 | plain x adaptive | 256 | 0.8 [0.0, 2.7] | collision 48%, detach 26%, timeout 25%, success 1% |
| T4 | plain x rigid | 128 | 0.0 [0.0, 0.0] | detach 88%, collision 10%, timeout 2% |
| T8 | both adaptive | 1024 | 6.0 [2.2, 10.6] | collision 65%, detach 18%, timeout 10%, success 6% |
| T8 | W4c x P3S | 256 | 7.8 [2.3, 14.8] | collision 58%, detach 22%, timeout 12%, success 8% |
| T8 | W4c x S2IB | 256 | 5.9 [1.2, 12.1] | collision 65%, detach 19%, timeout 10%, success 6% |
| T8 | W4c x rigid | 128 | 0.8 [0.0, 3.1] | detach 75%, collision 22%, timeout 2%, success 1% |
| T8 | G2 x P3S | 256 | 4.7 [0.8, 9.8] | collision 71%, detach 15%, timeout 9%, success 5% |
| T8 | G2 x S2IB | 256 | 5.5 [1.2, 10.9] | collision 67%, detach 17%, timeout 10%, success 5% |
| T8 | G2 x rigid | 128 | 0.8 [0.0, 3.1] | detach 80%, collision 20%, success 1% |
| T8 | plain x adaptive | 256 | 0.0 [0.0, 0.0] | collision 64%, detach 30%, timeout 6% |
| T8 | plain x rigid | 128 | 0.0 [0.0, 0.0] | detach 91%, collision 9%, timeout 1% |

Claim (lower end at least 80%): T1: **holds**; T4: **does not hold**; T8: **does not hold**.

T1 success by Ryan seed, both Lucas policies (%): P3S_s72 90, P3S_s73 91, P3S_s78 92, P3S_s79 95, S2IB_s52 90, S2IB_s53 95, S2IB_s66 94, S2IB_s67 93

## E3. Rigid partner (T1, 96 scenes)

| Robot | Scenes | Trips | Success % | To the rigid side | Opposed, first 4 s | Outcomes |
|---|---|---:|---:|---:|---:|---|
| LG_W4c_s1 | no conflict | 144 | 16.7 [10.2, 23.4] | 90% of 113 | 30% | detach 82%, success 17%, collision 1% |
| LG_W4c_s1 | conflict | 161 | 20.5 [13.3, 28.0] | 99% of 114 | 47% | detach 78%, success 20%, collision 2% |
| LG_G2_s1 | no conflict | 106 | 50.9 [38.8, 61.7] | 97% of 63 | 37% | success 51%, detach 43%, collision 5%, timeout 1% |
| LG_G2_s1 | conflict | 220 | 70.9 [64.5, 76.5] | 99% of 161 | 41% | success 71%, detach 23%, collision 6%, timeout 0% |

G2 minus W4c: no conflict 34.3 [20.1, 48.0], conflict 50.4 [42.3, 58.6]; difference of gaps 16.1 [0.7, 31.1].

Verdict by the rule: yielding explanation **supported**.

Trips left out (no side for one robot): {'LG_G2_s1': 58, 'LG_W4c_s1': 79}.

Median time of failure (s): LG_W4c_s1 16.9, LG_G2_s1 4.5
