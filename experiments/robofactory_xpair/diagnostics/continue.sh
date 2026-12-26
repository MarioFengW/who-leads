#!/bin/bash
# Start the rest of the screen after the pilot finishes and the control matches.
set -eo pipefail
cd "$(dirname "$0")"
out=$HOME/rf_logs/failure-lb
while tmux has-session -t '=rpl-failures' 2>/dev/null; do sleep 15; done
for c in normal late slow reverse control; do test -s "$out/1000_$c.log"; done
publish() {
    python3 report.py > "$out/report.tmp"
    python3 summary.py > "$out/summary.tmp"
    python3 pairs.py > "$out/pairs.tmp"
    mv "$out/pairs.tmp" "$out/pairs.csv"
    mv "$out/report.tmp" "$out/report.csv"
    mv "$out/summary.tmp" "$out/summary.txt"
}
publish
for seed in {1001..1009}; do
    END=$seed bash run.sh
    publish
done
echo "$(date) done"
