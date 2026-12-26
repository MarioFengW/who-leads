#!/bin/bash
# Mirror only matched summaries and job progress to the PC. Never starts a GPU job.
set -eo pipefail
out=$HOME/coop-lift/logs/oracle50/meow2
mkdir -p "$out"
exec 9>"$out/sync.lock"
flock -n 9 || exit 1
while [[ ! -e "$out/LS/complete" || ! -e "$out/RX/complete" ]]; do
  date
  rsync -rt -e "ssh -oBatchMode=yes -oStrictHostKeyChecking=yes -oUserKnownHostsFile=$HOME/coop-lift/logs/meow2_known_hosts -oConnectTimeout=12 -oServerAliveInterval=30" \
    --include='/LS/' --include='/RX/' --include='/smoke/' --include='report.md' --include='normal.csv' \
    --include='progress' --include='complete' --include='*.submitted' --include='*.ready' --exclude='*' \
    meow2:${RPL_SCRATCH:?Set RPL_SCRATCH}/RPL/oracle50/ "$out/" || echo "sync failed, retrying"
  sleep 180
done
