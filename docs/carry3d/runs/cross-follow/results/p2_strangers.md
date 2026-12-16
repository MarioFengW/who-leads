Side-told test: $REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000 + $REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000  key 20261717  64 BLOCKED scenes x 7 conditions (model trained with --side-told [0.5, 0.5])

| told | z | n | success | on side z | success on z | collision | detach | timeout | passed L / R / none |
|---|---|---|---|---|---|---|---|---|---|
| end0 | left | 64 | 4 | 6 (9%) | 2 | 60 | 0 | 0 | 6 / 3 / 55 |
| end0 | right | 64 | 4 | 2 (3%) | 1 | 60 | 0 | 0 | 3 / 2 / 59 |
| end0 | ALL | 128 | 8 | 8 (6%) | 3 | 120 | 0 | 0 | 9 / 5 / 114 |
| end1 | left | 64 | 6 | 7 (11%) | 5 | 56 | 0 | 2 | 7 / 3 / 54 |
| end1 | right | 64 | 6 | 6 (9%) | 4 | 58 | 0 | 0 | 4 / 6 / 54 |
| end1 | ALL | 128 | 12 | 13 (10%) | 9 | 114 | 0 | 2 | 11 / 9 / 108 |
| one | left | 128 | 10 | 13 (10%) | 7 | 116 | 0 | 2 | 13 / 6 / 109 |
| one | right | 128 | 10 | 8 (6%) | 5 | 118 | 0 | 0 | 7 / 8 / 113 |
| one | ALL | 256 | 20 | 21 (8%) | 12 | 234 | 0 | 2 | 20 / 14 / 222 |
| both | left | 64 | 8 | 9 (14%) | 6 | 55 | 0 | 1 | 9 / 4 / 51 |
| both | right | 64 | 6 | 5 (8%) | 2 | 57 | 0 | 1 | 4 / 5 / 55 |
| both | ALL | 128 | 14 | 14 (11%) | 8 | 112 | 0 | 2 | 13 / 9 / 106 |
| none | - | 64 | 6 | - | - | 56 | 0 | 2 | 5 / 4 / 55 |

one = end0 and end1 together (exactly one Mover told). none = nobody told (the model's own habit).

Told-side share over one-told trips (passes on told side / passes past the post):
- end0 told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000: 8/14 = 0.571  no-pass 114/128  success 8
- end1 told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000: 13/20 = 0.65  no-pass 108/128  success 12
- told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym:10000000: 8/14 = 0.571  no-pass 114/128  success 8
- told=$REMOTE_ROOT/runs/co-carry-lab/lab/OPstsym_s1:10000000: 13/20 = 0.65  no-pass 108/128  success 12
