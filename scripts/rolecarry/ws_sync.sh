#!/usr/bin/env bash
# Copy the rolecarry training environment from this host (meow2) to CPU workstations, at the same
# absolute paths, so that runs started there behave exactly as here:
#
#   scripts/rolecarry/ws_sync.sh ws3 ws7          # code + venv + python + uv
#   CODE_ONLY=1 scripts/rolecarry/ws_sync.sh ws3  # code only (after an edit)
#
# What is copied (paths are absolute and identical on both sides; the venv hard-codes them):
#   - the repo's code and data: src/ scripts/ tests/ cache/ (route banks) pyproject.toml uv.lock;
#   - the repo's .venv (unless CODE_ONLY), its uv-managed python (RPL/python) and uv (RPL/bin).
# Not copied: runs/ and results/ (each host writes its own; the dispatcher pulls them back), .git.
# Needs passwordless ssh (~/.ssh/config: Host ws* with an IdentityFile).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RPL="$(dirname "$REPO")"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10"
for H in "$@"; do
  echo "== $H"
  $SSH "$H" "mkdir -p '$REPO/runs/rolecarry' '$REPO/results/rolecarry/diag' '$RPL/bin' '$RPL/python'"
  rsync -a --delete -e "$SSH" "$REPO/src" "$REPO/scripts" "$REPO/tests" "$REPO/cache" \
    "$REPO/pyproject.toml" "$REPO/uv.lock" "$H:$REPO/"
  if [ -z "${CODE_ONLY:-}" ]; then
    rsync -a --delete -e "$SSH" "$RPL/python/" "$H:$RPL/python/"
    rsync -a -e "$SSH" "$RPL/bin/" "$H:$RPL/bin/"
    rsync -a --delete -e "$SSH" "$REPO/.venv/" "$H:$REPO/.venv/"
  fi
  # check: the venv's python imports the env and the rolecarry package on the remote host
  $SSH "$H" "cd '$REPO' && OMP_NUM_THREADS=1 .venv/bin/python -c \
    'import torch, mujoco, who_leads.rolecarry.runner as r; print(\"ok\", torch.__version__, mujoco.__version__)'"
done
