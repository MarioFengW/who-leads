#!/bin/bash
# Runs on meow2. One existing gpuq worker serializes all jobs.
set -eo pipefail
[[ $(hostname) == meow2 ]]
cd ${RPL_SCRATCH:?Set RPL_SCRATCH}/RPL/oracle50
exec 9>submit.lock
flock -n 9 || exit 1
for fam in LS RX; do
  until [[ -e smoke/complete && -e $fam.ready ]]; do sleep 30; done
  [[ ! -e "$fam.submitted" ]] || continue
  cat > "$fam.sh" <<'EOF'
#!/bin/bash
set -eo pipefail
# gpuq may reuse the last device even if it has become busy. Prefer a genuinely
# idle GPU at launch. Wait inside this serialized job if they are all occupied.
while true; do
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
  while IFS=, read -r index uuid util; do
    if ! grep -qxF "$uuid" <<< "$apps" && [[ "$util" -le 5 ]]; then
      export CUDA_VISIBLE_DEVICES=$index
      break 2
    fi
  done < <(nvidia-smi --query-gpu=index,uuid,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  sleep 120
done
EOF
  echo "exec bash ${RPL_SCRATCH:?Set RPL_SCRATCH}/RPL/oracle50/meow50.sh $fam" >> "$fam.sh"
  ../gpuq/gpuq.sh add "$fam.sh" "oracle50-$fam" | tee "$fam.submitted"
done
