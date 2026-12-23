#!/bin/bash
# P5G on training scenes, after the registered read: two shards on ws8 / ws10, then the table. No verdict.
cd /tmp2/b13902044/rpl/who-leads; D=results/rolecarry/diag/AE_opening; N=$PWD
T="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
k=0; for h in ws8 ws10; do
  rsync -a --relative $D/open_diag.py $D/p5g_rule.py $D/p5g_diag.py results/rolecarry/diag/V4_eval/v4.py runs/rolecarry/P5G_s9[4-7]/final.pt $h:$N/
  ssh -o BatchMode=yes $h "cd $N; $T; .venv/bin/python -W ignore $D/p5g_diag.py 40 $k/2" & k=$((k+1)); done; wait
rsync -a ws8:$N/$D/p5g_diag_0.json $D/; rsync -a ws10:$N/$D/p5g_diag_1.json $D/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; .venv/bin/python -W ignore $D/p5g_diag.py report | tee $D/p5g_diag.log
