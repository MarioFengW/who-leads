#!/usr/bin/env bash
# Stage-2 role scorecard (results/rolecarry/diag/Q_scorecard/calib.py: rows + detour rows) of
# finished runs, on the workstation each run lives on. The keeper does not do this step.
#
#   scorecard.sh auto  NAME:HOST ...   on meow2: wait for each run's final.pt, start its scorecard on
#                                      HOST, wait, pull the files back. Safe to run again: it never
#                                      starts a scorecard that exists or is running on HOST.
#   scorecard.sh start NAME HOST       on meow2: start one now (refuses if one exists on HOST)
#   scorecard.sh pull  NAME HOST       on meow2: copy eps_NAME.jsonl, eps2_NAME.jsonl, run_NAME.log
#   scorecard.sh run   NAME            on the host itself (what start launches)
#
# Then read every arm by the registered rule:
#   .venv/bin/python results/rolecarry/diag/U_wave2/rule2.py
# Detached use:  setsid nohup scripts/rolecarry/scorecard.sh auto A:ws4 B:ws6 \
#                    >> runs/rolecarry/scorecard.log 2>&1 < /dev/null &
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO" || exit 1
D=results/rolecarry/diag/Q_scorecard
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
now() { date "+%m-%d %H:%M:%S"; }

start() {  # NAME HOST
  rsync -a --relative "$D/calib.py" results/rolecarry/diag/N_oracle/oracle.py \
    scripts/rolecarry/scorecard.sh "$2:$REPO/" || return 1
  $SSH "$2" "test -e '$REPO/$D/run_$1.log'" && { echo "$(now) $1: already on $2"; return 0; }
  $SSH "$2" "test -f '$REPO/runs/rolecarry/$1/final.pt'" || { echo "$(now) $1: no final.pt on $2"; return 1; }
  timeout 20 ssh -f "$2" "setsid nohup bash '$REPO/scripts/rolecarry/scorecard.sh' run '$1' </dev/null >/dev/null 2>&1 &"
  echo "$(now) $1: scorecard started on $2"
}
finished() { $SSH "$2" "grep -qx DONE '$REPO/$D/run_$1.log'" 2>/dev/null; }
pull() {  # NAME HOST
  local r="$2:$REPO/$D"
  rsync -a "$r/eps_$1.jsonl" "$r/eps2_$1.jsonl" "$r/run_$1.log" "$D/" && echo "$(now) $1: pulled from $2"
}

case "${1:-}" in
  run)
    c="$2=runs/rolecarry/$2/final.pt"; log="$D/run_$2.log"
    .venv/bin/python $D/calib.py run --no-refs --workers 32 --ckpt "$c" --out "$D/eps_$2" > "$log" 2>&1 &&
      .venv/bin/python $D/calib.py run2 --no-refs --workers 32 --ckpt "$c" --out "$D/eps2_$2" >> "$log" 2>&1 &&
      echo DONE >> "$log" || echo FAILED >> "$log" ;;
  start) start "$2" "$3" ;;
  pull) finished "$2" "$3" && pull "$2" "$3" || { echo "$2: not finished on $3"; exit 1; } ;;
  auto)
    shift; left=("$@")
    while [ ${#left[@]} -gt 0 ]; do
      next=()
      for p in "${left[@]}"; do
        r=${p%:*}; h=${p#*:}
        if finished "$r" "$h"; then pull "$r" "$h" || next+=("$p"); continue; fi
        next+=("$p")
        if [ -f "runs/rolecarry/$r/final.pt" ] && [ ! -f "$D/.started_$r" ]; then
          start "$r" "$h" && touch "$D/.started_$r"
        fi
      done
      left=("${next[@]}"); [ ${#left[@]} -gt 0 ] && sleep "${EVERY:-120}"
    done
    echo "$(now) all scorecards pulled" ;;
  *) sed -n 2,16p "$0"; exit 2 ;;
esac
