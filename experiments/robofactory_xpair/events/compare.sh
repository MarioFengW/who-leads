#!/usr/bin/env bash
# Paths and checkpoints follow ../eval_jobs.sh. Files are never written in RF.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
: "${RF:?inner RoboFactory directory}" "${ROOT:?fresh absolute output directory}" "${C0:?checkpoint folder}" "${C1:?checkpoint folder}" "${EP:?epoch}"
[[ "$ROOT" = /* && "$RF" = /* && -n "${EVENT_ARM0:-}${EVENT_ARM1:-}" ]] || exit 2
for guide in "${EVENT_ARM0:-}" "${EVENT_ARM1:-}"; do
  if [[ -n "$guide" && ( "$guide" != /* || ! -f "$guide" ) ]]; then
    echo "Missing adapter or relative path: $guide" >&2; exit 2
  fi
done
for folder in "$C0" "$C1"; do
  [[ -f "$RF/checkpoints/$folder/$EP.ckpt" ]] || { echo "Missing $folder/$EP.ckpt" >&2; exit 2; }
done
export RF EP C0 C1 ROOT EVENT_ARM0 EVENT_ARM1
export RF_EVAL_SCRIPT="$D/evaluate.py" EVENT_K=${EVENT_K:-3}
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
export SEED0=${SEED0:-1000} SEED1=${SEED1:-1009} NPAR=${NPAR:-1}
export CONFIG=${CONFIG:-configs/table/lift_barrier.yaml} MAXSTEPS=${MAXSTEPS:-100}
export MODES=${MODES:-"base prior soft map multi"}
(( SEED1 >= SEED0 && NPAR > 0 )) || exit 2
mkdir -p "$(dirname "$ROOT")"
mkdir "$ROOT"
printf '%s\n' "modes=$MODES seeds=$SEED0..$SEED1 cap=$MAXSTEPS k=$EVENT_K" \
  "checkpoints=$C0,$C1 epoch=$EP config=$CONFIG extra=${EXTRA:-}" \
  "guides=${EVENT_ARM0:-},${EVENT_ARM1:-}" > "$ROOT/run.txt"
for mode in $MODES; do
  case "$mode" in base|prior|soft|map|multi|plan) ;; *) echo "Unknown mode: $mode" >&2; exit 2;; esac
  export EVENT_MODE=$mode
  bash "$D/../eval_jobs.sh" "$mode:$C0:$C1"
  export EVAL_START_DELAY=0
  for seed in $(seq "$SEED0" "$SEED1"); do
    f="$ROOT/$mode/$seed"
    if [[ ! -s "$f.txt" ]] || ! grep -q '^EVENT ' "$f.log"; then
      echo "Missing result or trace. Inspect $f.log" >&2
      exit 1
    fi
  done
done
"${RF_PY_BIN:-$HOME/miniconda3/envs/robofactory/bin}/python" "$D/summarize.py" "$ROOT"
