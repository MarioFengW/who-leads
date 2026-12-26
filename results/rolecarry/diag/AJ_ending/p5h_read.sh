#!/bin/bash
# P5H (PLAN Dec 23, 23:18): wait for all eight runs, then the registered episodes, once. Reads no result.
cd /tmp2/b13902044/rpl/who-leads; V=results/rolecarry/diag/V4_eval; D=results/rolecarry/diag/AJ_ending; O=results/rolecarry/diag/AE_opening; N=$PWD
A="P5H_s72 P5H_s73 P5H_s78 P5H_s79"; C="P5C_s72 P5C_s73 P5C_s78 P5C_s79"; P="P3S_s72 P3S_s73 P3S_s78 P3S_s79"
T="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
while :; do ok=1; for r in $A $C; do [ -f runs/rolecarry/$r/final.pt ] || ok=0; done; [ $ok = 1 ] && break; sleep 60; done
sleep 60; echo "$(date '+%m-%d %H:%M') all eight final.pt present"
sha256sum $V/v4.py $O/open48.py $D/end_eval.py results/rolecarry/diag/AI_flf/flf_trace.py
S=(ws8 ws9 ws10 ws4)
for h in ${S[@]}; do ( for r in $A $C $P; do rsync -a --relative runs/rolecarry/$r/final.pt $h:$N/; done
  rsync -a --relative $V/v4.py $V/ws.sh $V/picked_key1.json $O/open48.py $D/end_eval.py $D/picked48_key1.json results/rolecarry/diag/AI_flf/flf_trace.py results/rolecarry/diag/V3_scorecard/v3.py $h:$N/ ) & done; wait
one() { ssh -o BatchMode=yes $1 "cd $N; $T; $2"; }
( one ws10 "$V/ws.sh 60 p5h_keys cyc intent push open sudden hold holdrel -- $A"; rsync -a ws10:$N/$V/p5h_keys.jsonl ws10:$N/$V/p5h_keys.log $V/ ) &
( one ws9 "$V/ws.sh 60 p5h_v3 follower 'leader>follower' detour_strong detour_weak detour_tap 'follower>leader' 'F>L>F' 'L>F>L' follower_dec -- $A $C"; rsync -a ws9:$N/$V/p5h_v3.jsonl ws9:$N/$V/p5h_v3.log $V/ ) &
( one ws8 ".venv/bin/python -W ignore $O/open48.py 60 open48_p5h $A"; rsync -a ws8:$N/$O/open48_p5h.jsonl $O/ ) &
( one ws4 ".venv/bin/python -W ignore $D/end_eval.py 60 0/1 p5h_lead lead $A $P"; rsync -a ws4:$N/$D/p5h_lead_0.json $D/ ) & wait
k=0; for h in ${S[@]}; do ( one $h ".venv/bin/python -W ignore $D/end_eval.py 60 $k/4 p5h_end own $A $C $P"; rsync -a $h:$N/$D/p5h_end_$k.json $D/ ) & k=$((k+1)); done; wait
cat $V/p5h_keys.log $V/p5h_v3.log; wc -l $V/p5h_keys.jsonl $V/p5h_v3.jsonl $O/open48_p5h.jsonl; ls -la $D/p5h_*.json; echo "$(date '+%m-%d %H:%M') episodes done"
