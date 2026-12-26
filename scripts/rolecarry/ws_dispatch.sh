#!/usr/bin/env bash
# Dispatch rolecarry runs to CPU workstations and pull their results back. Called by watchdog.sh on the
# main host (meow2) at the start of every round; safe to run by hand.
#
# In runs/rolecarry/queue.txt a line   NAME|wsN|train.py arguments   is a run for host wsN (CPU only).
# In runs/rolecarry/evalq.txt a line whose checkpoint paths name runs/rolecarry/NAME/ of a wsN run is
# evaluated on that host too. Everything else stays with the local watchdog.
#
# Each host runs the same keeper.sh / watchdog.sh from its own crontab, on its own runs/rolecarry/ at the
# same absolute path (scripts/rolecarry/ws_sync.sh puts the code and the venv there). Per round, for every
# host named in queue.txt:
#   1. push: its queue lines (as NAME|cpu|args), its routed eval lines, train_max / eval_max
#      (runs/rolecarry/ws/HOST.train_max, .eval_max; defaults 4 and 2), and STOP files of its runs;
#   2. make sure its crontab has the keeper line (installed once);
#   3. pull: runs/rolecarry/NAME/ of its runs, the routed eval outputs (OUT.json, OUT.log) and its
#      watchdog.log (as runs/rolecarry/ws/HOST.watchdog.log).
# Routed eval outputs are listed in runs/rolecarry/ws/routed_evals.txt; the local watchdog skips them.
# A host that cannot be reached is skipped this round (logged); its runs keep going there.
# Removing a line from queue.txt does not stop a run already started on its host: touch
# runs/rolecarry/NAME/STOP first (pushed while the line is still there), then remove the line.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RC="$REPO/runs/rolecarry"
WS="$RC/ws"; mkdir -p "$WS" "$REPO/../tmp"
CM="$(cd "$REPO/../tmp" && pwd)/cm-%h"
SSH="ssh -o BatchMode=yes -o ConnectTimeout=10 -o ControlMaster=auto -o ControlPath=$CM -o ControlPersist=10m"
now() { date "+%m-%d %H:%M:%S"; }
[ -f "$RC/queue.txt" ] || exit 0

# host of every remote run
declare -A HOST_OF=()
while IFS='|' read -r NAME PREF _; do
  case "$NAME" in ''|\#*) continue;; esac
  case "$PREF" in ws[0-9]*) HOST_OF[$NAME]=$PREF;; esac
done < "$RC/queue.txt"
[ ${#HOST_OF[@]} -eq 0 ] && { : > "$WS/routed_evals.txt"; exit 0; }
HOSTS=$(printf '%s\n' "${HOST_OF[@]}" | sort -u)

# split the queues per host
for H in $HOSTS; do : > "$WS/$H.queue"; : > "$WS/$H.evalq"; done
: > "$WS/routed_evals.txt.new"
while IFS='|' read -r NAME PREF ARGS; do
  case "$NAME" in ''|\#*) continue;; esac
  H=${HOST_OF[$NAME]:-}; [ -n "$H" ] && echo "$NAME|cpu|$ARGS" >> "$WS/$H.queue"
done < "$RC/queue.txt"
if [ -f "$RC/evalq.txt" ]; then
  while IFS='|' read -r OUT ARGS; do
    case "$OUT" in ''|\#*) continue;; esac
    H=""
    for n in $(echo "$ARGS" | grep -o 'runs/rolecarry/[^/ ]*/' | cut -d/ -f3); do
      [ -n "${HOST_OF[$n]:-}" ] && H=${HOST_OF[$n]} && break
    done
    [ -z "$H" ] && continue
    echo "$OUT|$ARGS" >> "$WS/$H.evalq"; echo "$OUT" >> "$WS/routed_evals.txt.new"
  done < "$RC/evalq.txt"
fi
mv "$WS/routed_evals.txt.new" "$WS/routed_evals.txt"

KEEP="*/5 * * * * /usr/bin/flock -n $RC/keeper.lock /bin/bash $REPO/scripts/rolecarry/keeper.sh >> $RC/keeper.log 2>&1"
for H in $HOSTS; do
  if ! $SSH "$H" true 2>/dev/null; then echo "$(now) ws_dispatch: $H unreachable, skipped"; continue; fi
  cat "$WS/$H.train_max" 2>/dev/null > "$WS/$H.tm" || true; [ -s "$WS/$H.tm" ] || echo 4 > "$WS/$H.tm"
  cat "$WS/$H.eval_max" 2>/dev/null > "$WS/$H.em" || true; [ -s "$WS/$H.em" ] || echo 2 > "$WS/$H.em"
  $SSH "$H" "mkdir -p '$RC' '$REPO/results/rolecarry/diag'"
  rsync -a -e "$SSH" "$WS/$H.queue" "$H:$RC/queue.txt"
  rsync -a -e "$SSH" "$WS/$H.evalq" "$H:$RC/evalq.txt"
  rsync -a -e "$SSH" "$WS/$H.tm" "$H:$RC/train_max"
  rsync -a -e "$SSH" "$WS/$H.em" "$H:$RC/eval_max"
  NAMES=$(cut -d'|' -f1 "$WS/$H.queue")
  for N in $NAMES; do
    [ -f "$RC/$N/STOP" ] && $SSH "$H" "mkdir -p '$RC/$N' && touch '$RC/$N/STOP'"
  done
  $SSH "$H" "crontab -l 2>/dev/null | grep -qF 'scripts/rolecarry/keeper.sh' || \
    { (crontab -l 2>/dev/null; echo '$KEEP') | crontab - && echo installed; }" \
    | sed "s/^/$(now) ws_dispatch: $H keeper /"
  # pull results (never the remote pid / tries / device files: they describe the remote process)
  for N in $NAMES; do
    mkdir -p "$RC/$N"
    rsync -a -e "$SSH" --exclude pid --exclude tries --exclude device --exclude STOP \
      "$H:$RC/$N/" "$RC/$N/" 2>/dev/null || true
  done
  while IFS='|' read -r OUT _; do
    [ -z "$OUT" ] && continue
    mkdir -p "$(dirname "$OUT")"
    rsync -a -e "$SSH" "$H:$REPO/$OUT.json" "$H:$REPO/$OUT.log" "$REPO/$(dirname "$OUT")/" 2>/dev/null || true
  done < "$WS/$H.evalq"
  rsync -a -e "$SSH" "$H:$RC/watchdog.log" "$WS/$H.watchdog.log" 2>/dev/null || true
done
