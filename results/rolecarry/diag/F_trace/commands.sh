#!/bin/bash
# Episode traces on the training distribution (passive pool, train banks), paired scenes per k.
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=results/rolecarry/diag/F_trace
S="geo runs/rolecarry/E_rep3_rev/final.pt runs/rolecarry/E_rep3/final.pt"
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects $S --skip 0.8 --n 48 --workers 12 --out $D/skip08 > $D/skip08.log 2>&1
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects $S --skip 0 --n 48 --workers 12 --out $D/skip0 > $D/skip0.log 2>&1
uv run --extra rolecarry python scripts/rolecarry/trace.py run --subjects runs/rolecarry/E_rep3_rev/final.pt --stochastic --skip 0.8 --n 48 --workers 12 --out $D/skip08_stoch > $D/skip08_stoch.log 2>&1
echo done > $D/DONE
