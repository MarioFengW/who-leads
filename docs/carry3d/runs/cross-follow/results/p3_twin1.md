Side-told test: $REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000 + $REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000  key 20261717  64 BLOCKED scenes x 7 conditions (model trained with --side-told [0.5, 0.5])

| told | z | n | success | on side z | success on z | collision | detach | timeout | passed L / R / none |
|---|---|---|---|---|---|---|---|---|---|
| end0 | left | 64 | 29 | 14 (22%) | 14 | 35 | 0 | 0 | 14 / 17 / 33 |
| end0 | right | 64 | 32 | 19 (30%) | 16 | 32 | 0 | 0 | 16 / 19 / 29 |
| end0 | ALL | 128 | 61 | 33 (26%) | 30 | 67 | 0 | 0 | 30 / 36 / 62 |
| end1 | left | 64 | 32 | 16 (25%) | 16 | 32 | 0 | 0 | 16 / 19 / 29 |
| end1 | right | 64 | 28 | 17 (27%) | 15 | 36 | 0 | 0 | 13 / 17 / 34 |
| end1 | ALL | 128 | 60 | 33 (26%) | 31 | 68 | 0 | 0 | 29 / 36 / 63 |
| one | left | 128 | 61 | 30 (23%) | 30 | 67 | 0 | 0 | 30 / 36 / 62 |
| one | right | 128 | 60 | 36 (28%) | 31 | 68 | 0 | 0 | 29 / 36 / 63 |
| one | ALL | 256 | 121 | 66 (26%) | 61 | 135 | 0 | 0 | 59 / 72 / 125 |
| both | left | 64 | 31 | 15 (23%) | 15 | 33 | 0 | 0 | 15 / 16 / 33 |
| both | right | 64 | 34 | 20 (31%) | 18 | 30 | 0 | 0 | 16 / 20 / 28 |
| both | ALL | 128 | 65 | 35 (27%) | 33 | 63 | 0 | 0 | 31 / 36 / 61 |
| none | - | 64 | 30 | - | - | 34 | 0 | 0 | 14 / 19 / 31 |

one = end0 and end1 together (exactly one Mover told). none = nobody told (the model's own habit).

Told-side share over one-told trips (passes on told side / passes past the post):
- end0 told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000: 33/66 = 0.5  no-pass 62/128  success 61
- end1 told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000: 33/65 = 0.508  no-pass 63/128  success 60
- told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000: 66/131 = 0.504  no-pass 125/256  success 121
