#!/usr/bin/env bash
# usage (on the host): bash .../val_eval.sh CORES RUN_ID...
# Score runs on the validation suite (AUDIT-SPEC E2): for each run, the checkpoint of every mark
# k*STEP (default STEP 5000000; the model_<N>_steps.zip with the smallest N from k*STEP up to
# k*STEP + STEP/10, since train_ppo saves on the first rollout past a mark) and the final model.zip are played
# by val_suite.py against the pinned validation set (VAL_SET, default docs/unified-env/val_set.json:
# pool, stranger, n, kind) on the validation scenes (the picking key, SELECT_KEY), into
# RUN/val/<hash>/<tag>.json; then RUN/val_<hash>.json is written from the tags selected in this
# call (val_eval.py build: per tag the summary, group rates, and per partner the share of its
# ceiling, and "best"), and its path printed. <hash> is the validation-set hash, so each set has
# its own files and a call reads and writes only its own set's. The ceilings are measured once per
# validation set on this host into runs/who-leads/_val/ and reused while they are fresh.
# A result is fresh only if its identity (validation-set hash, sha256 of every model file played,
# its normalizer and its run's cmd.txt, and a hash of the evaluator code, strangers.json and lineage_index.json)
# equals what is on disk now and val_suite's lineage check, run again, finds the lineage the
# result recorded; a stale tag is played again. FORCE=1 replays every tag and measures the
# ceilings again. ALLOW_UNRESOLVED=1 passes --allow-unresolved (recorded; such numbers are not for
# decisions, and results made with it are not reused by a call without it).
# Skipped and reported, the other runs going on (exit status 1; 2 if the ceilings failed):
# a RUN_ID that is not a plain folder name, a run folder or RUN/val, RUN/val/<hash>, its lock or
# RUN/val_<hash>.json that is a symlink (checked before anything is written), a folder without
# cmd.txt and a run that another call holds locked: these are left as they are. A run with no
# selected model, one that val_suite refuses (for example the stranger is its relative) or fails
# on, one whose val_<hash>.json cannot be built (also when a selected tag went missing or stale after
# it was verified; the reason names the tags), and every run when the ceilings failed: its
# val_<hash>.json is replaced by a record with best null and the reason, so no earlier result
# survives. nice 19 + taskset CORES; val_suite gets --jobs = the number of cores in CORES.
# VAL_SET is copied once at the start into a private temporary file (removed on exit), and only
# that copy is read for val_suite's options, the hash and every val_eval.py call: an edit of
# VAL_SET during the call changes nothing in it. Every val_eval.py command that writes gets
# --expect-hash with the hash computed from the copy and refuses a set with another hash, so a call
# never writes another set's files.
set -uo pipefail
exec 3>&1
cores=${1:?usage: val_eval.sh CORES RUN_ID...}; shift
[ $# -gt 0 ] || { echo "usage: val_eval.sh CORES RUN_ID..." >&2; exit 2; }
REMOTE_ROOT=${REMOTE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
VENV_PY=${VENV_PY:-$REMOTE_ROOT/co-carry-lab/.venv/bin/python}
D=${CODE:-$REMOTE_ROOT/who-leads-unified}; R=$REMOTE_ROOT/runs/who-leads
VAL_SET=${VAL_SET:-$D/docs/unified-env/val_set.json}
STEP=${STEP:-5000000}
export PYTHONPATH="$D/src" OMP_NUM_THREADS=1 MUJOCO_GL=disable
[[ $STEP =~ ^[1-9][0-9]*$ ]] || { echo "STEP must be a positive integer without leading zeros, got '$STEP'" >&2; exit 2; }
slack=$((STEP / 10)); [ "$slack" -ge 1 ] || slack=1  # how far past a mark its checkpoint may lie
np=$(OMP_NUM_THREADS='' taskset -c "$cores" nproc)  # nproc follows OMP_NUM_THREADS
E=$D/scripts/tidycarry/val_eval.py
py() { nice -n 19 taskset -c "$cores" "$VENV_PY" "$@"; }
allow=(); [ "${ALLOW_UNRESOLVED:-0}" = 1 ] && allow=(--allow-unresolved)
force=(); [ "${FORCE:-0}" = 1 ] && force=(--force)

# one copy of the validation set for the whole call
snap=$(mktemp --tmpdir val_set.XXXXXXXX) || { echo "no temporary file for the validation set" >&2; exit 2; }
trap 'rm -f -- "$snap"' EXIT
trap 'exit 129' HUP; trap 'exit 130' INT; trap 'exit 143' TERM
cp -- "$VAL_SET" "$snap" || { echo "validation set $VAL_SET could not be read" >&2; exit 2; }
mapfile -t set_args < <(py "$E" args "$snap" "$R")
[ "${#set_args[@]}" -eq 4 ] || { echo "validation set $VAL_SET could not be read" >&2; exit 2; }
h=$(py "$E" hash "$snap" "$R")
[[ $h =~ ^[0-9a-f]{12}$ ]] || { echo "validation set $VAL_SET: no hash" >&2; exit 2; }
mkdir -p "$R/_val"
# one call at a time measures the ceilings; a second call waits here and then reuses them
ceilings_ok=1
( flock 9 && py "$E" ceilings "$snap" "$R" --expect-hash "$h" --jobs "$np" "${force[@]}" "${allow[@]}" ) \
  9> "$R/_val/ceilings.lock" || { echo "ceilings failed; every run is skipped" >&2; ceilings_ok=0; }

skipped=()
skip() { echo "$1: $2; skipped" >&2; skipped+=("$1"); }
# skip a run that this call holds locked, replacing its val_<hash>.json with a record of why
record() {
  skip "$1" "$2"
  py "$E" skipped "$snap" "$R" --expect-hash "$h" "$1" "$2" || echo "$1: the skip record could not be written" >&2
}
for id in "$@"; do
  # a plain folder name under runs/who-leads (the val_suite name rule), checked before any write
  if [[ ! $id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ || $id == *..* ]]; then skip "$id" "not a run folder name"; continue; fi
  run=$R/$id; dir=$run/val/$h
  # nothing is written through a symlink: checked before mkdir, the lock and any result file
  if [ -L "$run" ] || [ -L "$run/val" ] || [ -L "$dir" ] || [ -L "$dir/.lock" ] || [ -L "$run/val_$h.json" ]; then
    skip "$id" "the run folder or one of its validation paths is a symlink"; continue
  fi
  if [ ! -f "$run/cmd.txt" ]; then skip "$id" "no run folder with cmd.txt"; continue; fi
  mkdir -p "$dir"
  exec {lock}> "$dir/.lock"
  if ! flock -n "$lock"; then exec {lock}>&-; skip "$id" "locked by another val_eval call"; continue; fi
  if [ "$ceilings_ok" != 1 ]; then record "$id" "ceilings failed"; exec {lock}>&-; continue; fi
  # train_ppo saves on the first rollout past each mark (model_5000006_steps for the 5M mark of a
  # 22-lane run), so the checkpoint of mark k*STEP is the smallest N with k*STEP <= N < k*STEP + slack
  models=(); mark_n=(); mark_m=()
  for m in "$run"/checkpoints/model_*_steps.zip; do
    [ -e "$m" ] || continue
    n=${m##*/model_}; n=${n%_steps.zip}
    [[ $n =~ ^[0-9]+$ ]] || continue
    n=$((10#$n)); k=$((n / STEP))
    [ "$k" -ge 1 ] && [ $((n % STEP)) -lt "$slack" ] || continue
    if [ -z "${mark_n[k]:-}" ] || [ "$n" -lt "${mark_n[k]}" ]; then mark_n[k]=$n; mark_m[k]=$m; fi
  done
  for k in "${!mark_m[@]}"; do models+=("${mark_m[k]}"); done  # indexed arrays list keys in order
  [ -e "$run/model.zip" ] && models+=("$run/model.zip")
  if [ "${#models[@]}" -eq 0 ]; then
    record "$id" "no checkpoint at a mark of $STEP and no model.zip"; exec {lock}>&-; continue
  fi
  ok=1; tags=()
  for m in "${models[@]}"; do
    tag=$(basename "$m" .zip); out=$dir/$tag.json; tags+=("$tag")
    if [ "${FORCE:-0}" != 1 ] && py "$E" fresh "$snap" "$R" "${allow[@]}" "$m" "$out"; then
      echo "$id $tag: already scored"; continue
    fi
    before=$(py "$E" identity "$snap" "$R" "$m") || { ok=0; break; }
    if ! py "$D/scripts/tidycarry/val_suite.py" "$out" "x=$m" "${set_args[@]}" --jobs="$np" "${allow[@]}" \
        || ! py "$E" stamp "$snap" "$R" --expect-hash "$h" "$m" "$out" "$before"; then
      echo "$id $tag: val_suite refused or failed" >&2; ok=0; break
    fi
  done
  if [ "$ok" = 1 ]; then
    # build's stdout (the result path) goes to ours; its last stderr line becomes the skip reason
    if ! err=$(py "$E" build "$snap" "$R" --expect-hash "$h" "${allow[@]}" "$id" "${tags[@]}" 2>&1 >&3); then
      record "$id" "val_$h.json could not be built: ${err##*$'\n'}"
    fi
  else
    record "$id" "not scored: val_suite refused or failed on $tag"
  fi
  exec {lock}>&-
done
[ "$ceilings_ok" = 1 ] || exit 2
if [ "${#skipped[@]}" -gt 0 ]; then echo "skipped: ${skipped[*]}" >&2; exit 1; fi
