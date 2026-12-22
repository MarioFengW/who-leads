#!/usr/bin/env bash
set -euo pipefail
source ~/rpl-env.sh
cd /tmp2/b13902044/rpl/who-leads
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
PAIRS=(
  "P3S_s78:ws9"
  "P3S_s79:ws3"
  "P4M_s80:ws2"
  "P4M_s81:ws6"
  "P4MD_s82:ws4"
  "P4MD_s83:ws7"
  "P4MG_s84:ws10"
  "P4MG_s85:ws1"
)
P4_RUNS="P3S_s78 P3S_s79 P4M_s80 P4M_s81 P4MD_s82 P4MD_s83 P4MG_s84 P4MG_s85"

echo "[$(date +%H:%M:%S)] Waiting for all 8 Phase-4 runs to produce final.pt..."
while true; do
  done_n=0
  summary=""
  for pair in "${PAIRS[@]}"; do
    N="${pair%:*}"; H="${pair#*:}"
    if $SSH "$H" "test -f '$PWD/runs/rolecarry/$N/final.pt'" 2>/dev/null; then
      done_n=$((done_n + 1))
      summary+=" $N:DONE"
    else
      it=$($SSH "$H" "python3 -c 'import json; d=json.load(open(\"$PWD/runs/rolecarry/$N/status.json\")); print(d[\"iteration\"])' 2>/dev/null || echo ?" 2>/dev/null || echo "?")
      summary+=" $N:$it"
    fi
  done
  echo "[$(date +%H:%M:%S)] ($done_n/8)$summary"
  if [ "$done_n" -eq 8 ]; then
    break
  fi
  sleep 120
done

echo "[$(date +%H:%M:%S)] All 8 final.pt ready! Pulling runs & evaluate.py outputs..."
bash scripts/rolecarry/ws_dispatch.sh || true
for pair in "${PAIRS[@]}"; do
  N="${pair%:*}"; H="${pair#*:}"
  mkdir -p "runs/rolecarry/$N"
  rsync -a -e "$SSH" --exclude pid --exclude tries --exclude device --exclude STOP \
    "$H:$PWD/runs/rolecarry/$N/" "runs/rolecarry/$N/"
done

echo "[$(date +%H:%M:%S)] Syncing scripts & checkpoints to ws9, ws3, ws2, ws6..."
for H in ws9 ws3 ws2 ws6; do
  $SSH "$H" "mkdir -p '$PWD/results/rolecarry/diag/P4_screen' '$PWD/results/rolecarry/diag/V3_scorecard' '$PWD/results/rolecarry/diag/Z_demo_suite' '$PWD/results/rolecarry/diag/U_wave1' '$PWD/results/rolecarry/diag/S_diag' '$PWD/results/rolecarry/diag/N_oracle'"
  rsync -a --relative -e "$SSH" \
    results/rolecarry/diag/V3_scorecard/v3.py \
    results/rolecarry/diag/Z_demo_suite/suite.py \
    results/rolecarry/diag/P4_screen/nodelay_rev.py \
    results/rolecarry/diag/U_wave1/endscan.py \
    results/rolecarry/diag/S_diag/headprobe.py \
    results/rolecarry/diag/N_oracle/oracle.py \
    "$H:$PWD/"
done

P4_FILES=()
for n in $P4_RUNS; do P4_FILES+=("runs/rolecarry/$n/final.pt"); done
EXTRA_FILES=(
  "results/rolecarry/checkpoints/S2IB_s52/final.pt"
  "results/rolecarry/checkpoints/S2IB_s53/final.pt"
  "results/rolecarry/checkpoints/S2IB_s66/final.pt"
  "results/rolecarry/checkpoints/S2IB_s67/final.pt"
  "results/rolecarry/checkpoints/P3S_s72/final.pt"
  "results/rolecarry/checkpoints/P3S_s73/final.pt"
)

for H in ws9 ws3 ws6; do
  rsync -a --relative -e "$SSH" "${P4_FILES[@]}" "$H:$PWD/" &
done
rsync -a --relative -e "$SSH" "${P4_FILES[@]}" "${EXTRA_FILES[@]}" "ws2:$PWD/" &
wait

P4_CKPTS=""
for n in $P4_RUNS; do P4_CKPTS+=" --ckpt $n=runs/rolecarry/$n/final.pt"; done
ALL_ND_CKPTS="--ckpt S2IB_s52=results/rolecarry/checkpoints/S2IB_s52/final.pt --ckpt S2IB_s53=results/rolecarry/checkpoints/S2IB_s53/final.pt --ckpt S2IB_s66=results/rolecarry/checkpoints/S2IB_s66/final.pt --ckpt S2IB_s67=results/rolecarry/checkpoints/S2IB_s67/final.pt --ckpt P3S_s72=results/rolecarry/checkpoints/P3S_s72/final.pt --ckpt P3S_s73=results/rolecarry/checkpoints/P3S_s73/final.pt $P4_CKPTS"

echo "[$(date +%H:%M:%S)] Launching 4 parallel key-1 screening jobs (ws9, ws3, ws2, ws6)..."
$SSH ws9 "cd $PWD && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && .venv/bin/python results/rolecarry/diag/V3_scorecard/v3.py run --key 1 --no-refs --workers 64 $P4_CKPTS --out results/rolecarry/diag/P4_screen/p4_v3_key1" > results/rolecarry/diag/P4_screen/ws9_v3.log 2>&1 &
PID1=$!

$SSH ws3 "cd $PWD && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && .venv/bin/python results/rolecarry/diag/Z_demo_suite/suite.py run --key 1 --no-refs --workers 64 $P4_CKPTS --out results/rolecarry/diag/P4_screen/p4_demo_key1" > results/rolecarry/diag/P4_screen/ws3_demo.log 2>&1 &
PID2=$!

$SSH ws2 "cd $PWD && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && .venv/bin/python results/rolecarry/diag/P4_screen/nodelay_rev.py --key 1 --workers 64 $ALL_ND_CKPTS --out results/rolecarry/diag/P4_screen/p4_nodelay_rev.jsonl" > results/rolecarry/diag/P4_screen/ws2_nodelay.log 2>&1 &
PID3=$!

$SSH ws6 "cd $PWD && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 && .venv/bin/python results/rolecarry/diag/U_wave1/endscan.py --workers 48 $P4_CKPTS --out results/rolecarry/diag/P4_screen/p4_end > results/rolecarry/diag/P4_screen/p4_end.log 2>&1 && .venv/bin/python results/rolecarry/diag/S_diag/headprobe.py --workers 48 $P4_CKPTS --out results/rolecarry/diag/P4_screen/p4_head > results/rolecarry/diag/P4_screen/p4_head.log 2>&1" > results/rolecarry/diag/P4_screen/ws6_diag.log 2>&1 &
PID4=$!

wait $PID1 $PID2 $PID3 $PID4
echo "[$(date +%H:%M:%S)] All 4 remote jobs finished! Pulling outputs..."
for H in ws9 ws3 ws2 ws6; do
  rsync -a -e "$SSH" "$H:$PWD/results/rolecarry/diag/P4_screen/" results/rolecarry/diag/P4_screen/
done
# Also pull any evaluate.py json/log that finished after dispatch
bash scripts/rolecarry/ws_dispatch.sh || true
echo "[$(date +%H:%M:%S)] PHASE4_SCREEN_ALL_DONE"
