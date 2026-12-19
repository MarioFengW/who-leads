#!/bin/bash
# Traces of the F ablation runs (same paired scenes as commands.sh).
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=results/rolecarry/diag/F_trace
S="runs/rolecarry/F_cur/final.pt runs/rolecarry/F_cur_cg/final.pt runs/rolecarry/F_cur_cg_hold/final.pt"
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects $S --skip 0 --n 48 --workers 10 --out $D/F_skip0 > $D/F_skip0.log 2>&1
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects $S --skip 0.8 --n 48 --workers 10 --out $D/F_skip08 > $D/F_skip08.log 2>&1
echo done > $D/F_DONE
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects runs/rolecarry/F_cur_cg_hold/final.pt runs/rolecarry/F_cur/final.pt --stochastic --skip 0 --n 48 --workers 12 --out $D/F_skip0_stoch > $D/F_skip0_stoch.log 2>&1
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects runs/rolecarry/G_cont/final.pt runs/rolecarry/G_anneal/final.pt --skip 0 --n 48 --workers 14 --out $D/G_skip0 > $D/G_skip0.log 2>&1
