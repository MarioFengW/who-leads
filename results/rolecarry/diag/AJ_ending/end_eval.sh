#!/bin/bash
# end_eval.sh OUT VARIANTS NAMES...  : three shards on ws8 / ws9 / ws10
cd /tmp2/b13902044/rpl/who-leads; D=results/rolecarry/diag/AJ_ending; N=$PWD; O=$1; V=$2; shift 2; k=0
T="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
for h in ws8 ws9 ws10; do ( for r in "$@"; do rsync -a --relative runs/rolecarry/$r/final.pt $h:$N/; done
  rsync -a --relative $D/end_eval.py $D/picked48_key1.json results/rolecarry/diag/AI_flf/flf_trace.py $h:$N/
  ssh -o BatchMode=yes $h "cd $N; $T; .venv/bin/python -W ignore $D/end_eval.py 60 $k/3 $O $V $*" && rsync -a $h:$N/$D/${O}_$k.json $D/ ) & k=$((k+1)); done; wait; echo done
