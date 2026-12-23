#!/bin/bash
# P5G (PLAN Dec 23, 12:16): wait for all four runs, then the registered episodes, once. Reads no result.
cd /tmp2/b13902044/rpl/who-leads; V=results/rolecarry/diag/V4_eval; D=results/rolecarry/diag/AE_opening; N=$PWD; C="P5G_s94 P5G_s95 P5G_s96 P5G_s97"
while :; do ok=1; for r in $C; do [ -f runs/rolecarry/$r/final.pt ] || ok=0; done; [ $ok = 1 ] && break; sleep 60; done
sleep 60; echo "$(date '+%m-%d %H:%M') all four final.pt present"
sha256sum $V/v4.py $D/open48.py
for h in ws8 ws9 ws10; do for r in $C; do rsync -a --relative runs/rolecarry/$r/final.pt $h:$N/; done; rsync -a --relative $V/v4.py $V/ws.sh $V/picked_key1.json $D/open48.py results/rolecarry/diag/V3_scorecard/v3.py $h:$N/; done
ssh -o BatchMode=yes ws10 "$N/$V/ws.sh 56 p5g_keys cyc intent push open sudden hold holdrel -- $C" &
ssh -o BatchMode=yes ws9 "$N/$V/ws.sh 60 p5g_v3 follower 'leader>follower' detour_strong detour_weak detour_tap 'follower>leader' 'F>L>F' 'L>F>L' follower_dec -- $C" &
ssh -o BatchMode=yes ws8 "cd $N; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1; .venv/bin/python -W ignore $D/open48.py 48 open48_p5g $C" &
wait
rsync -a ws10:$N/$V/p5g_keys.jsonl ws10:$N/$V/p5g_keys.log $V/; rsync -a ws9:$N/$V/p5g_v3.jsonl ws9:$N/$V/p5g_v3.log $V/; rsync -a ws8:$N/$D/open48_p5g.jsonl $D/
cat $V/p5g_keys.log $V/p5g_v3.log; wc -l $V/p5g_keys.jsonl $V/p5g_v3.jsonl $D/open48_p5g.jsonl; echo "$(date '+%m-%d %H:%M') episodes done"
