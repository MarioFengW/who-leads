#!/usr/bin/env bash
# usage: scripts/carry3d/deploy_remote.sh HOST
#
# Copies this checkout's src/ and scripts/ to $REMOTE_ROOT/who-leads on HOST (rsync over one shared ssh
# connection; many short logins get blocked) and records the commit in $REMOTE_ROOT/who-leads/REVISION.
# No venv is built: runs reuse the existing co-carry-lab venv on the host ($VENV_PY) with
# PYTHONPATH=$REMOTE_ROOT/who-leads/src first, so the venv's editable co-carry-lab install of `cocarry` cannot
# shadow this code (scripts/carry3d/run_remote.sh sets it; this script checks the import resolves here).
#
# Refuses: uncommitted changes in src/ or scripts/ (commit first, so remote code = a commit), and any process on
# HOST whose working directory is $REMOTE_ROOT/who-leads or below it (symlinks resolved; never change code under
# a running job).
# SSH_BIN overrides the ssh program (tests). Optional: POOL_MODELS_DIR=DIR also copies DIR/<NAME>/{model.zip,vecnormalize.pkl,cmd.log,SOURCE} to
# $REMOTE_ROOT/zoo/models/<NAME> for every NAME in POOL_MODELS, never overwriting a file already there, then
# refuses if the host's model.zip / vecnormalize.pkl differ from DIR's (sha256).
set -euo pipefail
host=${1:?usage: deploy_remote.sh HOST}
# REMOTE_ROOT: from the environment, else from the gitignored scripts/carry3d/remote.local.sh (the account path
# stays out of the repo; copy remote.local.sh.example and fill it in)
local_cfg="$(dirname "$0")/remote.local.sh"
[ -z "${REMOTE_ROOT:-}" ] && [ -f "$local_cfg" ] && . "$local_cfg"
REMOTE_ROOT=${REMOTE_ROOT:?set REMOTE_ROOT or create scripts/carry3d/remote.local.sh}
VENV_PY=${VENV_PY:-$REMOTE_ROOT/co-carry-lab/.venv/bin/python}
POOL_MODELS=${POOL_MODELS:-"OFbig75r_s1 OPu_big75r_s2 OPu_big85_s1 OPpgf_s1 OPstsym_s1"}  # pool-base ADDENDUM-1
repo=$(cd "$(dirname "$0")/../.." && pwd)
dest=$REMOTE_ROOT/who-leads
mkdir -p "$HOME/.cache/sshcm"
SSH=("${SSH_BIN:-ssh}" -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ControlMaster=auto
     -o ControlPersist=30m -o "ControlPath=$HOME/.cache/sshcm/%C")

cd "$repo"
if [ -n "$(git status --porcelain -- src scripts)" ]; then
  echo "uncommitted changes in src/ or scripts/: commit first" >&2; exit 1
fi
rev=$(git rev-parse --short HEAD)

busy=$("${SSH[@]}" "$host" "d=\$(readlink -f '$dest' 2>/dev/null || echo '$dest'); for p in /proc/[0-9]*; do c=\$(readlink \$p/cwd 2>/dev/null) || continue; case \$c/ in \$d/*) echo \${p#/proc/};; esac; done; true")
if [ -n "$busy" ]; then
  echo "$host: processes running in $dest (PIDs: $busy); not changing their code" >&2; exit 1
fi

"${SSH[@]}" "$host" "mkdir -p '$dest'"
for d in src scripts; do
  rsync -a --delete --exclude __pycache__ --exclude '*.pyc' -e "${SSH[*]}" "$repo/$d/" "$host:$dest/$d/"
done
"${SSH[@]}" "$host" "echo $rev > '$dest/REVISION'"

if [ -n "${POOL_MODELS_DIR:-}" ]; then
  for m in $POOL_MODELS; do
    [ -f "$POOL_MODELS_DIR/$m/model.zip" ] && [ -f "$POOL_MODELS_DIR/$m/vecnormalize.pkl" ] \
      || { echo "missing $POOL_MODELS_DIR/$m/{model.zip,vecnormalize.pkl}" >&2; exit 1; }
    "${SSH[@]}" "$host" "mkdir -p '$REMOTE_ROOT/zoo/models/$m'"
    rsync -a --ignore-existing --include model.zip --include vecnormalize.pkl --include cmd.log --include SOURCE \
      --exclude '*' -e "${SSH[*]}" "$POOL_MODELS_DIR/$m/" "$host:$REMOTE_ROOT/zoo/models/$m/"
    for f in model.zip vecnormalize.pkl; do
      here=$(sha256sum < "$POOL_MODELS_DIR/$m/$f" | cut -d' ' -f1)
      there=$("${SSH[@]}" "$host" "sha256sum < '$REMOTE_ROOT/zoo/models/$m/$f'" | cut -d' ' -f1)
      [ "$here" = "$there" ] || { echo "$host: zoo/models/$m/$f differs from $POOL_MODELS_DIR/$m/$f" >&2; exit 1; }
    done
  done
fi

# the import must resolve to this copy, not the venv's co-carry-lab install
"${SSH[@]}" "$host" "cd '$dest' && PYTHONPATH='$dest/src' OMP_NUM_THREADS=1 nice -n 19 taskset -c ${CHECK_CORE:-0} '$VENV_PY' -c \
  'import sys; sys.path.insert(0, \"scripts/carry3d\"); import cocarry, sb3_pool; \
   assert cocarry.__file__.startswith(\"$dest/src/\"), cocarry.__file__; print(\"cocarry from\", cocarry.__file__)'"
echo "$host: who-leads $rev deployed to $dest"
