#!/bin/bash
# Stage-2 leader-row ceilings, measured ONCE (PLAN Dec 20 16:35 + amendment 16:50).
# Subjects: comply (pure follower) and assist (adds effort along the bar's motion; no route map).
# Key 1, n 16 per task x 3 tasks x 2 seats = 96 per row; fixed + switch rows (axis roles).
# Combinations: geo leaders on tier val2 (acceptance: comply leader_strong >= 0.6),
#               v7 leaders on tier val2 (held-out style), geo leaders on tier train (reference).
set -e
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=results/rolecarry/diag/M_ceiling
for combo in "geo val2" "v7 val2" "geo train"; do
  set -- $combo
  uv run --extra rolecarry python scripts/rolecarry/evaluate.py --subject comply=comply --subject assist=assist \
    --set fixed switch --roles axis --tasks T1 T4 T8 --n 16 --tier $2 --workers 12 --leader-ctl $1 \
    --out $D/${1}_$2 > $D/${1}_$2.log 2>&1
done
touch $D/DONE
