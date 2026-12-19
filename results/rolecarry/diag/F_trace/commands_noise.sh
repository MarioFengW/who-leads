#!/bin/bash
# F_cur_cg_hold from real starts: how does the exploration noise level change detach?
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=results/rolecarry/diag/F_trace
C=runs/rolecarry/F_cur_cg_hold/final.pt
T="uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects $C --skip 0 --n 48 --workers 14"
$T --expected-clip --out $D/N_expclip > $D/N_expclip.log 2>&1
for s in 0.25 0.5 0.75; do $T --stochastic --std-scale $s --out $D/N_std$s > $D/N_std$s.log 2>&1; done
echo done > $D/N_DONE
