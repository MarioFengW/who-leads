#!/usr/bin/env bash
# usage (on the host): bash $REMOTE_ROOT/who-leads-unified/scripts/tidycarry/run_remote.sh ID CORES [train_ppo args]
# One train_ppo.py run; output in $REMOTE_ROOT/runs/who-leads/ID (where the run board looks). nice 19 + taskset
# CORES (lab cap: count every job of the account on the host). Refuses an ID whose cmd.log exists. Run it in tmux:
#   tmux new-session -d -s ID "bash .../run_remote.sh ID 0-17 --scenes T1 ..."
set -euo pipefail
id=${1:?usage: run_remote.sh ID CORES ARGS...}; cores=${2:?}; shift 2
REMOTE_ROOT=${REMOTE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
VENV_PY=${VENV_PY:-$REMOTE_ROOT/co-carry-lab/.venv/bin/python}
D=${CODE:-$REMOTE_ROOT/who-leads-unified}; L=$REMOTE_ROOT/runs/who-leads/$id
[ -e "$L/cmd.log" ] && { echo "$id exists ($L/cmd.log)"; exit 1; }
mkdir -p "$L"
set +u; [ -f "$REMOTE_ROOT/env.sh" ] && source "$REMOTE_ROOT/env.sh" >/dev/null; set -u
export XDG_DATA_HOME=${XDG_DATA_HOME:-/tmp2/$(id -un)/.local/share} OMP_NUM_THREADS=1 MUJOCO_GL=disable
cd "$D"
echo "$(date +%F_%T) rev $(cat REVISION) [$(basename $D) $(hostname -s), taskset $cores, nice 19] train_ppo $*" > "$L/cmd.log"
rc=0
PYTHONPATH="$D/src" nice -n 19 taskset -c "$cores" "$VENV_PY" scripts/tidycarry/train_ppo.py --output-dir "$L" "$@" \
  > "$L/run.out" 2>&1 || rc=$?
echo "$(date +%F_%T) done (exit $rc)" >> "$L/cmd.log"
