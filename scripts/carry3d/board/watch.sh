#!/usr/bin/env bash
# Refresh the run board every 3 minutes. Usage: scripts/carry3d/board/watch.sh [cycles]
# (no argument = forever). Each refresh makes one rssh call per host.
cd "$(dirname "$0")/../../.." || exit 1
n=${1:-0}
i=0
while :; do
  uv run --no-sync python scripts/carry3d/board/collect.py || echo "$(date +%T) refresh failed (page keeps old data)"
  i=$((i + 1))
  if [ "$n" -gt 0 ] && [ "$i" -ge "$n" ]; then break; fi
  sleep 180
done
