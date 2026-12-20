#!/bin/bash
# Night of Dec 20: traces for the route-start runs (paired scenes, seed 5, passive pool).
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
D=results/rolecarry/diag/F_trace
T="uv run --extra rolecarry python scripts/rolecarry/trace.py run"
# baseline: G_anneal placed 40 % down the route (does it follow the route once on it?)
$T --subjects geo runs/rolecarry/G_anneal/final.pt --skip 0.4 --n 48 --workers 4 --out $D/G_skip04 > $D/G_skip04.log 2>&1
# H runs after 12M decisions: real starts and 40 % down the route (03:30)
S="runs/rolecarry/H_ctrl/final.pt runs/rolecarry/H_route/final.pt runs/rolecarry/H_route_s2/final.pt"
$T --subjects $S --skip 0 --n 48 --workers 14 --out $D/H_skip0 > $D/H_skip0.log 2>&1
$T --subjects $S --skip 0.4 --n 48 --workers 14 --out $D/H_skip04 > $D/H_skip04.log 2>&1
# Phase 2 warm-start arms after 12M (06:25)
$T --subjects runs/rolecarry/I_ctrl/final.pt runs/rolecarry/I_ray/final.pt --skip 0 --n 48 --workers 4 --out $D/I_skip0 > $D/I_skip0.log 2>&1
# fresh scenes (trace seed 6) for the same two (06:35)
$T --subjects geo runs/rolecarry/I_ctrl/final.pt runs/rolecarry/I_ray/final.pt --seed 6 --skip 0 --n 48 --workers 4 --out $D/I_skip0_s6 > $D/I_skip0_s6.log 2>&1
