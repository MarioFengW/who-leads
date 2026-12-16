Side-told test: $REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000 + $REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000  key 20261717  64 BLOCKED scenes x 7 conditions (model trained with --side-told [0.5, 0.5])

| told | z | n | success | on side z | success on z | collision | detach | timeout | passed L / R / none |
|---|---|---|---|---|---|---|---|---|---|
| end0 | left | 64 | 57 | 44 (69%) | 44 | 7 | 0 | 0 | 44 / 13 / 7 |
| end0 | right | 64 | 57 | 43 (67%) | 43 | 7 | 0 | 0 | 14 / 43 / 7 |
| end0 | ALL | 128 | 114 | 87 (68%) | 87 | 14 | 0 | 0 | 58 / 56 / 14 |
| end1 | left | 64 | 61 | 46 (72%) | 46 | 3 | 0 | 0 | 46 / 15 / 3 |
| end1 | right | 64 | 55 | 43 (67%) | 43 | 9 | 0 | 0 | 12 / 43 / 9 |
| end1 | ALL | 128 | 116 | 89 (70%) | 89 | 12 | 0 | 0 | 58 / 58 / 12 |
| one | left | 128 | 118 | 90 (70%) | 90 | 10 | 0 | 0 | 90 / 28 / 10 |
| one | right | 128 | 112 | 86 (67%) | 86 | 16 | 0 | 0 | 26 / 86 / 16 |
| one | ALL | 256 | 230 | 176 (69%) | 176 | 26 | 0 | 0 | 116 / 114 / 26 |
| both | left | 64 | 56 | 51 (80%) | 51 | 8 | 0 | 0 | 51 / 5 / 8 |
| both | right | 64 | 54 | 49 (77%) | 49 | 10 | 0 | 0 | 5 / 49 / 10 |
| both | ALL | 128 | 110 | 100 (78%) | 100 | 18 | 0 | 0 | 56 / 54 / 18 |
| none | - | 64 | 60 | - | - | 4 | 0 | 0 | 31 / 29 / 4 |

one = end0 and end1 together (exactly one Mover told). none = nobody told (the model's own habit).

Told-side share over one-told trips (passes on told side / passes past the post):
- end0 told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000: 87/114 = 0.763  no-pass 14/128  success 114
- end1 told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000: 89/116 = 0.767  no-pass 12/128  success 116
- told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000: 176/230 = 0.765  no-pass 26/256  success 230
