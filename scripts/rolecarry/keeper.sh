#!/usr/bin/env bash
# rolecarry keeper: a cron job that never exits. It runs watchdog.sh every KEEP_EVERY seconds.
#
# Why: on meow2, when the user's last login session closes (e.g. the remote Claude connection drops at
# night), the user's systemd manager restarts and every process of the user disappears, including jobs
# that cron started and detached. A job that never exits keeps one session open, so the training it
# launches survives. Install (flock makes later cron ticks exit at once while one keeper runs):
#
#   */5 * * * * /usr/bin/flock -n /path/to/who-leads/runs/rolecarry/keeper.lock \
#       /bin/bash /path/to/who-leads/scripts/rolecarry/keeper.sh >> /path/to/who-leads/runs/rolecarry/keeper.log 2>&1
#
# Stop it: touch runs/rolecarry/KEEPER_EXIT (it exits at the next round; the runs keep going until their
# own session closes, so stop runs with their STOP files first).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RC="$REPO/runs/rolecarry"
KEEP_EVERY=${KEEP_EVERY:-120}
echo "$(date '+%m-%d %H:%M:%S') keeper start pid $$"
while true; do
  if [ -f "$RC/KEEPER_EXIT" ]; then rm -f "$RC/KEEPER_EXIT"; echo "$(date '+%m-%d %H:%M:%S') keeper exit"; exit 0; fi
  /bin/bash "$REPO/scripts/rolecarry/watchdog.sh" >> "$RC/watchdog.log" 2>&1
  sleep "$KEEP_EVERY"
done
