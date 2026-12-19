#!/usr/bin/env bash
# usage: scripts/tidycarry/deploy_remote.sh HOST
# Copies this checkout's src/, scripts/ and the stranger registry (docs/unified-env/strangers.json,
# lineage_index.json) to $REMOTE_ROOT/who-leads-unified on HOST over one shared ssh
# connection and records the commit in REVISION. Runs reuse the co-carry-lab venv on the host (it has mujoco,
# stable-baselines3 and CPU torch) with PYTHONPATH=who-leads-unified/src first. Refuses uncommitted changes in
# src/ or scripts/, and any process whose working directory is inside the destination (never change code under
# a running job). REMOTE_ROOT comes from the environment or the gitignored scripts/carry3d/remote.local.sh of
# the main checkout ($REMOTE_LOCAL points at it).
set -euo pipefail
host=${1:?usage: deploy_remote.sh HOST}
cfg=${REMOTE_LOCAL:-$(dirname "$0")/remote.local.sh}
[ -z "${REMOTE_ROOT:-}" ] && [ -f "$cfg" ] && . "$cfg"
REMOTE_ROOT=${REMOTE_ROOT:?set REMOTE_ROOT or REMOTE_LOCAL}
repo=$(cd "$(dirname "$0")/../.." && pwd); dest=$REMOTE_ROOT/who-leads-unified
mkdir -p "$HOME/.cache/sshcm"
SSH=(ssh -T -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ControlMaster=auto
     -o ControlPersist=30m -o "ControlPath=$HOME/.cache/sshcm/%C")
cd "$repo"
[ -z "$(git status --porcelain -- src scripts docs/unified-env/strangers.json docs/unified-env/lineage_index.json)" ] \
  || { echo "uncommitted changes in src/, scripts/ or the stranger registry" >&2; exit 1; }
rev=$(git rev-parse --short HEAD)
busy=$("${SSH[@]}" "$host" "d=\$(readlink -f '$dest' 2>/dev/null || echo '$dest'); for p in /proc/[0-9]*; do c=\$(readlink \$p/cwd 2>/dev/null) || continue; case \$c/ in \$d/*) echo \${p#/proc/};; esac; done; true")
[ -z "$busy" ] || { echo "$host: processes running in $dest ($busy)" >&2; exit 1; }
"${SSH[@]}" "$host" "mkdir -p '$dest'"
for d in src scripts; do
  rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude remote.local.sh -e "${SSH[*]}" "$repo/$d/" "$host:$dest/$d/"
done
# the held-out stranger rule (lineage.py) reads these two files
"${SSH[@]}" "$host" "mkdir -p '$dest/docs/unified-env'"
rsync -a -e "${SSH[*]}" "$repo/docs/unified-env/strangers.json" "$repo/docs/unified-env/lineage_index.json" \
  "$host:$dest/docs/unified-env/"
"${SSH[@]}" "$host" "echo $rev > '$dest/REVISION'"
echo "$host: who-leads-unified $rev deployed to $dest"
