#!/bin/bash
cd /tmp2/b13902044/rpl/who-leads; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
V=results/rolecarry/diag/V4_eval
until grep -q 'episodes\|Error' $V/cand_keys.log; do sleep 5; done
.venv/bin/python $V/sense.py run --workers 56 --out cand_sense --subjects P3S_s72 P3S_s73 P3S_s78 P3S_s79 S2IB_s52 S2IB_s53 S2IB_s66 S2IB_s67 > $V/cand_sense.log 2>&1
