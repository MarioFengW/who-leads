#!/usr/bin/env bash
# Start, stop or check the who-leads run board. Safe to run twice: it never starts a second copy.
#
#   scripts/carry3d/board/board.sh start     # build the app if needed, start collector + web page
#   scripts/carry3d/board/board.sh status    # are both up, and how old is board.json?
#   scripts/carry3d/board/board.sh stop
#   scripts/carry3d/board/board.sh restart   # e.g. after editing collect.py or the app
#
# Two detached `screen` sessions: `wlboard` (collector, refresh every 3 min) and
# `wlboard-web` (vite preview on 127.0.0.1 only). Logs: $OUT/watch.log and $OUT/web.log.
set -u

REPO=$(cd "$(dirname "$0")/../../.." && pwd)
APP=${BOARD_APP:-$HOME/agent-workbench/scratch/who-leads/board-app}
OUT=$HOME/agent-workbench/scratch/who-leads/board
PORT=4181
URL="http://127.0.0.1:$PORT/"
COLLECTOR=wlboard
WEB=wlboard-web

has_session() { screen -ls 2>/dev/null | grep -qE "[0-9]+\.$1[[:space:]]"; }
web_answers() { curl -s -o /dev/null -m 3 "$URL" 2>/dev/null; }
board_age_min() {
  [ -f "$OUT/board.json" ] || { echo "missing"; return; }
  echo $(( ($(date +%s) - $(stat -c %Y "$OUT/board.json")) / 60 ))
}

check_app() {
  if [ ! -f "$APP/package.json" ] || [ ! -d "$APP/src" ]; then
    echo "ERROR: the board app folder is missing: $APP" >&2
    echo "It lives outside the repo in a scratch folder. To rebuild it from nothing see" >&2
    echo "'Rebuilding the app from nothing' in co-carry-lab scripts/board/README.md (see $REPO/scripts/carry3d/board/README.md)." >&2
    echo "Meanwhile the plain page still works once the collector runs: file://$OUT/index.html" >&2
    exit 1
  fi
  if [ ! -d "$APP/node_modules" ]; then
    echo "installing app packages (npm ci) ..."
    (cd "$APP" && npm ci --no-audit --no-fund) || { echo "ERROR: npm ci failed in $APP" >&2; exit 1; }
  fi
}

# Build when dist is missing or any source file is newer than the last build.
needs_build() {
  [ -f "$APP/dist/index.html" ] || return 0
  [ -n "$(find "$APP/src" "$APP/index.html" "$APP/vite.config.ts" "$APP/package.json" "$APP/public" \
          -newer "$APP/dist/index.html" -type f -print -quit 2>/dev/null)" ]
}

build() {
  echo "building the app ..."
  (cd "$APP" && npm run --silent build >"$OUT/build.log" 2>&1) || {
    echo "ERROR: build failed; see $OUT/build.log (the old page, if any, is left as it was)" >&2
    command tail -n 15 "$OUT/build.log" >&2
    exit 1
  }
}

start_collector() {
  if has_session "$COLLECTOR"; then echo "collector: already running"; return; fi
  screen -dmS "$COLLECTOR" bash -c "cd '$REPO' && scripts/carry3d/board/watch.sh 2>&1 | tee -a '$OUT/watch.log'"
  echo "collector: started (first refresh takes about a minute)"
}

start_web() {
  if has_session "$WEB"; then echo "web page: already running"; return; fi
  if web_answers; then
    echo "ERROR: something else already answers on $URL (not the $WEB session); not starting a second server" >&2
    exit 1
  fi
  screen -dmS "$WEB" bash -c "cd '$APP' && ./node_modules/.bin/vite preview 2>&1 | tee -a '$OUT/web.log'"
  for _ in $(seq 1 50); do web_answers && break; sleep 0.2; done
  if web_answers; then echo "web page: started"; else echo "WARNING: web page did not answer yet; see $OUT/web.log" >&2; fi
}

stop_session() {
  if has_session "$1"; then screen -S "$1" -X quit && echo "$2: stopped"; else echo "$2: was not running"; fi
  if [ "$1" = "$WEB" ]; then  # wait until the port is free, so a start right after works
    for _ in $(seq 1 25); do web_answers || break; sleep 0.2; done
  fi
}

status() {
  local ok=0
  if has_session "$COLLECTOR"; then echo "collector: running"; else echo "collector: NOT running"; ok=1; fi
  if has_session "$WEB" && web_answers; then echo "web page: running at $URL"
  elif has_session "$WEB"; then echo "web page: session exists but $URL does not answer (see $OUT/web.log)"; ok=1
  else echo "web page: NOT running"; ok=1; fi
  local age; age=$(board_age_min)
  if [ "$age" = missing ]; then echo "board.json: not written yet"; ok=1
  elif [ "$age" -gt 10 ]; then echo "board.json: $age min old (STALE: refresh every 3 min expected)"; ok=1
  else echo "board.json: $age min old"; fi
  [ -f "$OUT/watch.log" ] && echo "last refresh: $(command tail -n 1 "$OUT/watch.log" | cut -c1-110)"
  return $ok
}

mkdir -p "$OUT"
screen -wipe >/dev/null 2>&1  # forget dead sessions left by a reboot
case "${1:-status}" in
  start)
    check_app
    if needs_build; then
      build
      # a page already being served keeps the old build in memory: restart it
      if has_session "$WEB"; then stop_session "$WEB" "web page (old build)"; fi
    fi
    start_collector
    start_web
    echo "open $URL"
    ;;
  stop)
    stop_session "$WEB" "web page"
    stop_session "$COLLECTOR" "collector"
    ;;
  restart)
    "$0" stop
    exec "$0" start
    ;;
  status) status ;;
  *) echo "usage: $0 start|stop|status|restart" >&2; exit 2 ;;
esac
