#!/bin/bash
# controls geo1m / stoch, and the closed final-stretch arms on the 8 v3 rows of v4 (key 1), existing checkpoints
cd /tmp2/b13902044/rpl/who-leads; D=results/rolecarry/diag/AI_flf; N=$PWD; k=0
T="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
A=(S2GB_s60 S2GB_s61 S2GB_s64 S2GB_s65 P4MG_s84 P4MG_s85)
for h in ws8 ws9 ws10; do
  a="${A[$((2*k))]} ${A[$((2*k+1))]}"
  ( for r in $a; do rsync -a --relative runs/rolecarry/$r/final.pt $h:$N/; done; rsync -a --relative $D/flf_trace.py results/rolecarry/diag/V4_eval/v4.py results/rolecarry/diag/V4_eval/ws.sh $h:$N/
    ssh -o BatchMode=yes $h "cd $N; $T; .venv/bin/python -W ignore $D/flf_trace.py 48 $k/3 p3s2 geo1m,stoch P3S_s72 P3S_s73 P3S_s78 P3S_s79; .venv/bin/python -W ignore results/rolecarry/diag/V4_eval/v4.py --rows follower 'leader>follower' detour_strong detour_weak detour_tap 'follower>leader' 'F>L>F' 'L>F>L' --subjects $a --key 1 --workers 48 --out $D/final_$k"
    rsync -a $h:$N/$D/p3s2_$k.json $h:$N/$D/final_$k.jsonl $D/ ) & k=$((k+1)); done; wait; echo done
