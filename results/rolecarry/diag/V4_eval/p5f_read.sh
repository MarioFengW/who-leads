#!/bin/bash
# P5F (PLAN Dec 22): wait for all four runs, then the registered v4 episodes, once. Reads nothing.
cd /tmp2/b13902044/rpl/who-leads; V=results/rolecarry/diag/V4_eval; N=$PWD; C="P5F_s90 P5F_s91 P5F_s92 P5F_s93"
while :; do ok=1; for r in $C; do [ -f runs/rolecarry/$r/final.pt ] || ok=0; done; [ $ok = 1 ] && break; sleep 60; done
sleep 60; echo "$(date '+%m-%d %H:%M') all four final.pt present"
sha256sum $V/v4.py
for h in ws9 ws10; do for r in $C; do rsync -a --relative runs/rolecarry/$r/final.pt $h:$N/; done; rsync -a --relative $V/v4.py $V/ws.sh $V/picked_key1.json $h:$N/; done
ssh -o BatchMode=yes ws10 "$N/$V/ws.sh 56 p5f_keys cyc intent push open sudden hold holdrel -- $C" &
ssh -o BatchMode=yes ws9 "$N/$V/ws.sh 60 p5f_v3 follower 'leader>follower' detour_strong detour_weak detour_tap 'follower>leader' 'F>L>F' 'L>F>L' follower_dec -- $C" &
wait
rsync -a ws10:$N/$V/p5f_keys.jsonl ws10:$N/$V/p5f_keys.log $V/; rsync -a ws9:$N/$V/p5f_v3.jsonl ws9:$N/$V/p5f_v3.log $V/
cat $V/p5f_keys.log $V/p5f_v3.log; echo "$(date '+%m-%d %H:%M') episodes done"
