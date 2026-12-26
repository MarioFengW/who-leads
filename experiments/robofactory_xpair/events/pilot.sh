#!/usr/bin/env bash
# Run from anywhere in the existing RF environment. Does not launch a simulator.
set -eo pipefail
D=$(cd "$(dirname "$0")" && pwd)
export RF=${RF:-$HOME/RoboFactory/robofactory}
export PATH=${RF_PY_BIN:-$HOME/miniconda3/envs/robofactory/bin}:$PATH
export PYTHONPATH="$(dirname "$RF"):$RF/policy/Diffusion-Policy:${PYTHONPATH:-}"
: "${RUN:?choose a new absolute results directory}"
[[ "$RUN" = /* && "$RF" = /* ]] || exit 2
# PC defaults use the existing jittered data and the original epoch-150 policy.
Z=${Z:-$RF/data/zarr_data/LiftBarrierJit-rf}
C0=${C0:-LiftBarrier-rf_Agent0_150_seed100_ep150}
EP=${EP:-150}
CK="$RF/checkpoints/$C0/$EP.ckpt"
N=${N:-150}
for path in "$CK" "${Z}_Agent0_${N}.zarr" "${Z}_Agent1_${N}.zarr"; do
  [[ -e "$path" ]] || { echo "Missing: $path" >&2; exit 2; }
done
mkdir -p "$(dirname "$RUN")"
mkdir "$RUN"
args=()
if [[ "${SMOKE:-0}" == 1 ]]; then
  args=(--limit 4 --forecast-epochs 1 --epochs 1 --max-batches 2 --batch 8)
fi
python "$D/train.py" "$CK" "${Z}_Agent0_${N}.zarr" "${Z}_Agent1_${N}.zarr" "$RUN/fit" \
  --device "${DEVICE:-cuda}" --target "${TARGET:-command}" "${args[@]}" "$@" | tee "$RUN/train.jsonl"
if [[ "${SMOKE:-0}" == 1 ]]; then
  args=(--count 2 --batch 2)
else
  args=(--count 48)
fi
python "$D/offline.py" "$CK" "$RUN/fit/best.pt" "$RUN/windows.csv" --device "${DEVICE:-cuda}" \
  "${args[@]}" | tee "$RUN/windows.txt"
echo "Adapter saved to $RUN/fit/best.pt"
