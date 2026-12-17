#!/usr/bin/env bash
# usage (on the host): bash $REMOTE_ROOT/who-leads/scripts/carry3d/run_remote.sh ID CORES [sb3_pair args ...]
#
# One sb3_pair run from the deployed who-leads copy (scripts/carry3d/deploy_remote.sh), output in
# $REMOTE_ROOT/runs/who-leads/ID. Reuses the co-carry-lab venv with PYTHONPATH=who-leads/src first; launched with
# nice -n 19 and taskset -c CORES (lab cap: count every job of the account on the host). Refuses an ID whose
# cmd.log exists (a delayed relaunch must never overwrite a run). Run it inside tmux, e.g.
#   tmux new-session -d -s ID "bash .../run_remote.sh ID 0-19 --task onepost ..."
set -euo pipefail
id=${1:?usage: run_remote.sh ID CORES ARGS...}; cores=${2:?usage: run_remote.sh ID CORES ARGS...}; shift 2
# REMOTE_ROOT = the folder that holds this deployed copy ($REMOTE_ROOT/who-leads/scripts/carry3d/run_remote.sh)
REMOTE_ROOT=${REMOTE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
VENV_PY=${VENV_PY:-$REMOTE_ROOT/co-carry-lab/.venv/bin/python}
D=$REMOTE_ROOT/who-leads
L=$REMOTE_ROOT/runs/who-leads/$id
for a in "$@"; do case $a in --output-dir|--output-dir=*) echo "do not pass --output-dir (it is runs/who-leads/ID)"; exit 2;; esac; done
[ -e "$L/cmd.log" ] && { echo "$id exists ($L/cmd.log)"; exit 1; }
mkdir -p "$L"
set +u; source "$REMOTE_ROOT/env.sh" >/dev/null; set -u
export XDG_DATA_HOME=${XDG_DATA_HOME:-/tmp2/$(id -un)/.local/share} OMP_NUM_THREADS=1
cd "$D"
echo "$(date +%F_%T) rev $(cat REVISION) [who-leads $(hostname -s), taskset $cores, nice 19] sb3_pair $*" > "$L/cmd.log"
rc=0
PYTHONPATH="$D/src" nice -n 19 taskset -c "$cores" "$VENV_PY" scripts/carry3d/sb3_pair.py --output-dir "$L" "$@" \
  > "$L/run.out" 2>&1 || rc=$?
echo "$(date +%F_%T) done (exit $rc)" >> "$L/cmd.log"
