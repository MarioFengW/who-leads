#!/usr/bin/env bash
# rolecarry cron watchdog (run every 5 minutes from crontab). Keeps training runs and evaluation jobs alive
# across crashes and session restarts, and keeps GPU use inside a budget.
#
#   */5 * * * * /bin/bash /path/to/who-leads/scripts/rolecarry/watchdog.sh >> /path/to/who-leads/runs/rolecarry/watchdog.log 2>&1
#
# Files in runs/rolecarry/ (RC below):
#   queue.txt      training runs, one per line:  NAME|cpu-or-gpu-or-wsN|train.py arguments (without --name)
#                  (wsN: run on workstation wsN, CPU only; see ws_dispatch.sh)
#                  a run is done when RC/NAME/final.pt exists; dead runs restart from latest.pt (--resume)
#   evalq.txt      evaluation jobs, one per line: OUT|evaluate.py arguments (without --out)
#                  a job is done when OUT.json exists; it waits for every checkpoint path it names
#   GPU_ENABLE     GPU runs may use a GPU only while this file exists
#   gpu_index      the one GPU all GPU runs share (written at the first GPU start; delete to re-pick)
#   gpu_guard      "MIN_REMAINING_SECS" from ws-status: below it, GPU runs get a STOP file and are
#                  restarted on CPU (from latest.pt)
#   train_max      at most this many training processes at once (default 6)
#   eval_max       at most this many evaluation processes at once (default 2)
#   STOP_ALL       pause: start nothing new
# Each run folder gets pid, device, tries; a run is abandoned after 6 tries.
set -u
# meow2 caps each user at 2048 threads (ulimit -u, /etc/security/limits.d/wslab.conf). numpy / torch open
# a pool of ~48 threads per process by default; 20 such processes hit the cap, and then nothing of the
# user (ssh, cron jobs, these runs) can start a thread: everything falls over. One thread per worker.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RC="$REPO/runs/rolecarry"
PY="$REPO/.venv/bin/python"
mkdir -p "$RC/logs"
cd "$REPO" || exit 1
now() { date "+%m-%d %H:%M:%S"; }
alive() { [ -n "${1:-}" ] && kill -0 "$1" 2>/dev/null; }
TRAIN_MAX=$(cat "$RC/train_max" 2>/dev/null || echo 6)
EVAL_MAX=$(cat "$RC/eval_max" 2>/dev/null || echo 2)
[ -f "$RC/STOP_ALL" ] && { echo "$(now) STOP_ALL present, nothing started"; exit 0; }

# --- CPU workstations: push their queue lines, pull their results (scripts/rolecarry/ws_dispatch.sh) ---
/bin/bash "$REPO/scripts/rolecarry/ws_dispatch.sh" || echo "$(now) ws_dispatch failed"
ROUTED="$RC/ws/routed_evals.txt"

# --- GPU budget (ws-status is the authority) ---------------------------------------------------
GPU_OK=0
REMAIN=$(ws-status 2>/dev/null | sed -n 's/.*GPU quota remaining: \([0-9]*\) secs.*/\1/p' | head -1)
GUARD=$(cat "$RC/gpu_guard" 2>/dev/null || echo 999999999)
if [ -f "$RC/GPU_ENABLE" ] && [ -n "$REMAIN" ] && [ "$REMAIN" -gt "$GUARD" ]; then GPU_OK=1; fi
echo "$(now) gpu_remaining=${REMAIN:-?}s guard=${GUARD}s gpu_ok=$GPU_OK"

pick_gpu() {  # the pinned GPU (gpu_index; all runs share ONE card: the quota charges per card), else the
  # GPU with the lowest utilisation (then memory), which is then pinned
  if [ -f "$RC/gpu_index" ]; then cat "$RC/gpu_index"; return; fi
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null \
    | sort -t, -k2,2n -k3,3n | head -1 | cut -d, -f1 | tr -d ' '
}

# --- training ------------------------------------------------------------------------------------
n_train=0
if [ -f "$RC/queue.txt" ]; then
  while IFS='|' read -r NAME PREF ARGS; do
    [ -z "${NAME// }" ] && continue
    case "$NAME" in \#*) continue;; esac
    case "$PREF" in ws[0-9]*) continue;; esac  # runs on a workstation (ws_dispatch.sh)
    D="$RC/$NAME"; mkdir -p "$D"
    [ -f "$D/final.pt" ] && continue
    PID=$(cat "$D/pid" 2>/dev/null || true)
    if alive "$PID"; then
      n_train=$((n_train + 1))
      # over the GPU budget: ask a GPU run to save and stop; it is restarted on CPU next time
      if [ "$(cat "$D/device" 2>/dev/null)" = "cuda" ] && [ "$GPU_OK" = 0 ] && [ ! -f "$D/STOP" ]; then
        touch "$D/STOP"; echo "$(now) $NAME: GPU budget reached or disabled, STOP sent"
      fi
      continue
    fi
    [ "$n_train" -ge "$TRAIN_MAX" ] && continue
    TRIES=$(cat "$D/tries" 2>/dev/null || echo 0)
    if [ "$TRIES" -ge 6 ]; then echo "$(now) $NAME: abandoned after $TRIES tries"; continue; fi
    rm -f "$D/STOP"
    RES=""; [ -f "$D/latest.pt" ] && RES="--resume $D/latest.pt"
    DEV=cpu; ENVV="CUDA_VISIBLE_DEVICES="
    if [ "$PREF" = gpu ] && [ "$GPU_OK" = 1 ]; then
      G=$(pick_gpu); if [ -n "$G" ]; then DEV=cuda; ENVV="CUDA_VISIBLE_DEVICES=$G"; echo "$G" > "$RC/gpu_index"; fi
    fi
    echo $((TRIES + 1)) > "$D/tries"; echo "$DEV" > "$D/device"
    # shellcheck disable=SC2086
    setsid nohup env $ENVV nice -n 5 "$PY" scripts/rolecarry/train.py --name "$NAME" --device "$DEV" $ARGS $RES \
      >> "$D/stdout.log" 2>&1 < /dev/null &
    echo $! > "$D/pid"
    n_train=$((n_train + 1))
    echo "$(now) $NAME: started on $DEV ($ENVV) try $((TRIES + 1)) ${RES:+(resume)}"
  done < "$RC/queue.txt"
fi

# --- evaluation ----------------------------------------------------------------------------------
n_eval=$(pgrep -u "$(id -u)" -f "scripts/rolecarry/evaluate.py" | wc -l)
n_eval=$((n_eval / 1))
if [ -f "$RC/evalq.txt" ]; then
  while IFS='|' read -r OUT ARGS; do
    [ -z "${OUT// }" ] && continue
    case "$OUT" in \#*) continue;; esac
    [ -f "$OUT.json" ] && continue
    [ -f "$ROUTED" ] && grep -qxF "$OUT" "$ROUTED" && continue  # evaluated on a workstation
    [ -f "$OUT.running" ] && alive "$(cat "$OUT.running")" && continue
    [ "$n_eval" -ge "$EVAL_MAX" ] && continue
    ready=1
    for f in $(echo "$ARGS" | grep -o '[^ =]*\.pt'); do [ -f "$f" ] || ready=0; done
    [ "$ready" = 1 ] || continue
    mkdir -p "$(dirname "$OUT")"
    # shellcheck disable=SC2086
    setsid nohup env CUDA_VISIBLE_DEVICES= nice -n 8 "$PY" scripts/rolecarry/evaluate.py --out "$OUT" $ARGS \
      > "$OUT.log" 2>&1 < /dev/null &
    echo $! > "$OUT.running"
    n_eval=$((n_eval + 1))
    echo "$(now) eval started: $OUT"
  done < "$RC/evalq.txt"
fi
echo "$(now) training processes: $n_train, evaluations: $n_eval"
