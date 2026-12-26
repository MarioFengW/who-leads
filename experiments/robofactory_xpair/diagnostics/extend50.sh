#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
out=$HOME/coop-lift/logs/oracle50/pc-ls100
mkdir -p "$out"
exec 8>"$out/lock"
flock -n 8 || exit 1
for s in $(seq 1010 1049); do
  for m in base lift both; do bash trial.sh "$s" normal "$m"; done
  python3 normal50.py "$HOME/rf_logs/oracle-lb-v1" "$out"
done
echo "$(date) done"
