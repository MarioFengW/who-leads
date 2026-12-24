#!/bin/bash
# stand-in data for the dry run of score_p5h.py (S2GB for P5H, S2IB for P5C), on the two hosts without a training run
cd /tmp2/b13902044/rpl/who-leads; D=results/rolecarry/diag/AJ_ending; V=results/rolecarry/diag/V4_eval; N=$PWD
T="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
A="S2GB_s60 S2GB_s61 S2GB_s64 S2GB_s65"; C="S2IB_s52 S2IB_s53 S2IB_s66 S2IB_s67"; P="P3S_s72 P3S_s73 P3S_s78 P3S_s79"
k=0; for h in ws4 ws5; do
  for r in $A $C $P; do rsync -a --relative runs/rolecarry/$r/final.pt $h:$N/; done
  rsync -a --relative $V/v4.py $V/ws.sh $V/picked_key1.json $D/end_eval.py $D/picked48_key1.json results/rolecarry/diag/AI_flf/flf_trace.py results/rolecarry/diag/AE_opening/open48.py results/rolecarry/diag/V3_scorecard/v3.py $h:$N/
  ( if [ $k = 0 ]; then ssh -o BatchMode=yes $h "$N/$V/ws.sh 70 dry_keys cyc intent push open sudden hold holdrel -- $A"; rsync -a $h:$N/$V/dry_keys.jsonl $V/
    else ssh -o BatchMode=yes $h "cd $N; $T; .venv/bin/python -W ignore results/rolecarry/diag/AE_opening/open48.py 70 open48_dry $A"; rsync -a $h:$N/results/rolecarry/diag/AE_opening/open48_dry.jsonl results/rolecarry/diag/AE_opening/; fi
    ssh -o BatchMode=yes $h "cd $N; $T; .venv/bin/python -W ignore $D/end_eval.py 70 $k/2 dry_lead lead $A $P; .venv/bin/python -W ignore $D/end_eval.py 70 $k/2 dry_end own $A $C $P"
    rsync -a $h:$N/$D/dry_lead_$k.json $h:$N/$D/dry_end_$k.json $D/ ) & k=$((k+1)); done; wait; echo done
