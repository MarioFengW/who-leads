#!/bin/bash
# Run from the existing RoboFactory environment. eval_jobs.sh launches one process per seed.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
: "${RF:?RoboFactory robofactory directory}" "${C0:?checkpoint folder name}" "${C1:?checkpoint folder name}" "${EP:?epoch}" "${ROOT:?fresh absolute results directory}"
: "${CG_ARM0:?absolute arm 0 guide path}"
[[ "$ROOT" = /* && "$CG_ARM0" = /* && -f "$CG_ARM0" ]] || exit 2
export RF C0 C1 EP ROOT CG_ARM0
export RF_EVAL_SCRIPT="$D/evaluate.py" CG_K=${CG_K:-4}
export SEED0=${SEED0:-1000} SEED1=${SEED1:-1009} NPAR=${NPAR:-1}
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
mkdir -p "$(dirname "$ROOT")"
mkdir "$ROOT"
for mode in first mean guided; do
  export CG_MODE=$mode
  bash "$D/../eval_jobs.sh" "$mode:$C0:$C1"
  for seed in $(seq "$SEED0" "$SEED1"); do
    f="$ROOT/$mode/$seed"
    if [[ ! -s "$f.txt" ]] || ! grep -q '^CG ' "$f.log"; then
      echo "Missing result or guide trace. Inspect $f.log" >&2
      exit 1
    fi
  done
done
