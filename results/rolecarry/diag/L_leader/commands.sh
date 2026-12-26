#!/bin/bash
# Scripted-leader fix (PLAN decision Dec 20 16:05, item 3): v7 vs geo leader controller, paired seeds.
# 1) training distribution (diagnose.py, training banks, pool leaders): ideal followers lazy0.9 / comply
# 2) evaluation protocol (evaluate.py, key 1, tier val, comply as the ideal follower)
set -e
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=results/rolecarry/diag/L_leader
for ctl in v7 geo; do
  uv run --extra rolecarry python scripts/rolecarry/diagnose.py --subjects lazy0.9 comply --pools leaders \
    --n 192 --chunk 16 --workers 12 --seed 7 --partner-kw "{\"leader_ctl\": \"$ctl\"}" --out $D/diag_$ctl.json > $D/diag_$ctl.log 2>&1
done
for ctl in v7 geo; do
  uv run --extra rolecarry python scripts/rolecarry/evaluate.py --subject comply=comply --set fixed switch \
    --roles axis --tasks T1 T4 T8 --n 16 --tier val --workers 12 --leader-ctl $ctl --out $D/eval_val_$ctl > $D/eval_val_$ctl.log 2>&1
done
touch $D/DONE
# 3) (added 16:20) the same rows on tier train (no +-35 deg offset, delay 0.2-0.4 s), to separate
#    the val tier's direction offset from the controller
for ctl in v7 geo; do
  uv run --extra rolecarry python scripts/rolecarry/evaluate.py --subject comply=comply --set fixed --roles axis \
    --only leader_strong leader_weak leader_tap --tasks T1 T4 T8 --n 16 --tier train --workers 12 --leader-ctl $ctl --out $D/eval_train_$ctl
done
