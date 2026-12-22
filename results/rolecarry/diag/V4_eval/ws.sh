#!/bin/bash
# run v4.py on this host, 1 thread per process: ws.sh WORKERS NAME ROWS... -- SUBJECTS... [--flags]
cd /tmp2/b13902044/rpl/who-leads; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
W=$1; OUT=$2; shift 2; R=(); while [ "$1" != "--" ]; do R+=("$1"); shift; done; shift
.venv/bin/python results/rolecarry/diag/V4_eval/v4.py --rows "${R[@]}" --subjects "$@" --workers $W --out results/rolecarry/diag/V4_eval/$OUT > results/rolecarry/diag/V4_eval/$OUT.log 2>&1
