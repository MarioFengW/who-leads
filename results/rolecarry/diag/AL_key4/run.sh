#!/bin/bash
# run.sh KEY [--final-read]: all shards of final4.py, once, on six hosts (60 workers each, 1 thread per process). Reads no result.
cd /tmp2/b13902044/rpl/who-leads; K=$1; X=$2; N=$PWD; D=results/rolecarry/diag; F=$D/AL_key4; H=(ws3 ws6 ws7 ws1 ws10 ws8)
T="export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1"
ls $F/key${K}_*.jsonl 2>/dev/null && { echo "episodes exist, stop"; exit 1; }
CK=$(for n in P3S_s72 P3S_s73 P3S_s78 P3S_s79 P5H_s72 P5H_s73 P5H_s78 P5H_s79 S2IB_s52 S2IB_s53 S2IB_s66 S2IB_s67 B640x4_s26 B640x4_s27; do echo results/rolecarry/checkpoints/$n; done)
for h in ${H[@]}; do rsync -a --relative src $D/V4_eval/{v4,sense}.py $D/V3_scorecard/v3.py $D/N_oracle/oracle.py $F/final4.py $F/picked_key$K.json $CK $h:$N/ & done; wait
SUM='find src/who_leads '"$D/V4_eval/v4.py $D/V4_eval/sense.py $D/V3_scorecard/v3.py $D/N_oracle/oracle.py $F/final4.py $F/picked_key$K.json $(echo $CK)"' -type f ! -name "*.pyc" -print0 | sort -z | xargs -0 sha256sum | sha256sum'
me=$(eval "$SUM"); echo "local  $me"
for h in ${H[@]}; do o=$(ssh -o BatchMode=yes $h "cd $N; $SUM"); echo "$h $o"; [ "$o" = "$me" ] || { echo "files differ on $h, stop"; exit 1; }; done
echo "$(date '+%m-%d %H:%M') start key $K"
k=0; for h in ${H[@]}; do ( ssh -o BatchMode=yes $h "cd $N; $T; .venv/bin/python -W ignore $F/final4.py run $K $k/6 60 $X" 2>&1 | tail -4; rsync -a $h:$N/$F/key${K}_$k.jsonl $F/ ) & k=$((k+1)); done; wait
echo "$(date '+%m-%d %H:%M') done"; wc -l $F/key${K}_*.jsonl
