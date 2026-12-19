#!/usr/bin/env bash
# usage (on the host): bash .../stop_at.sh RUN_ID STEPS
# Shorten a running train_ppo job: wait until it has saved a checkpoint at >= STEPS robot steps
# (model and vecnormalize), copy that checkpoint to model.zip / vecnormalize.pkl (the final model the
# sweep and evaluations read), then stop the job's processes. run_remote.sh then records the exit and
# whatever follows it in the session (sweep_checkpoints.sh) runs on the checkpoints up to STEPS.
# --robot-steps cannot be changed on a running job; this is the way to cut it. Exits at once if the
# job already ended. Run it in tmux next to the job.
set -euo pipefail
id=${1:?usage: stop_at.sh RUN_ID STEPS}; steps=${2:?}
REMOTE_ROOT=${REMOTE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
L=$REMOTE_ROOT/runs/who-leads/$id
[ -f "$L/cmd.log" ] || { echo "$id: no cmd.log" >&2; exit 1; }
running() { ! grep -q 'done (exit' "$L/cmd.log"; }
pick() {  # the first checkpoint at >= steps whose vecnormalize is also saved
  local best=""
  for m in "$L"/checkpoints/model_*_steps.zip; do
    [ -e "$m" ] || continue
    n=${m##*/model_}; n=${n%_steps.zip}
    [ "$n" -ge "$steps" ] && [ -s "$L/checkpoints/vecnormalize_${n}_steps.pkl" ] || continue
    if [ -z "$best" ] || [ "$n" -lt "$best" ]; then best=$n; fi
  done
  echo "$best"
}
while running; do
  n=$(pick)
  if [ -n "$n" ]; then
    sleep 5  # let the vecnormalize write finish
    cp "$L/checkpoints/model_${n}_steps.zip" "$L/model.zip"
    cp "$L/checkpoints/vecnormalize_${n}_steps.pkl" "$L/vecnormalize.pkl"
    echo "$(date +%F_%T) stop_at: final model = checkpoint $n (>= $steps); stopping" >> "$L/cmd.log"
    pkill -TERM -f -- "--output-dir $L " || true
    exit 0
  fi
  sleep 60
done
echo "$id already ended"
