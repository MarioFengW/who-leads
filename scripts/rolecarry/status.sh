#!/usr/bin/env bash
# One-page status of rolecarry runs and evaluations (runs/rolecarry/).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RC="$REPO/runs/rolecarry"
date
ws-status 2>/dev/null | grep -i "quota"
echo "run                 alive dev  try  iter  Msteps  succ  detach coll  tout  ep_t  fps"
[ -f "$RC/queue.txt" ] && while IFS='|' read -r NAME PREF ARGS; do
  [ -z "${NAME// }" ] && continue; case "$NAME" in \#*) continue;; esac
  D="$RC/$NAME"; PID=$(cat "$D/pid" 2>/dev/null)
  A=no; kill -0 "$PID" 2>/dev/null && A=yes; [ -f "$D/final.pt" ] && A=done
  ROW=$(tail -1 "$D/log.csv" 2>/dev/null)
  if [ -n "$ROW" ] && [ -f "$D/log.csv" ]; then
    "$REPO/.venv/bin/python" - "$D/log.csv" "$NAME" "$A" "$(cat "$D/device" 2>/dev/null)" "$(cat "$D/tries" 2>/dev/null)" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
r = rows[-1]
last = rows[-10:]
m = lambda k: sum(float(x[k]) for x in last if x[k] not in ("", "nan")) / max(1, len(last))
print(f"{sys.argv[2]:20s}{sys.argv[3]:6s}{sys.argv[4]:5s}{sys.argv[5]:5s}{r['iter']:>5s} {float(r['env_steps'])/1e6:7.1f}"
      f"  {m('success'):.2f}  {m('detach'):.2f}   {m('collision'):.2f}  {m('timeout'):.2f}  {m('ep_time'):5.1f} {r['fps']}")
EOF
  else
    printf "%-20s%-6s%-5s%-5s(no log yet)\n" "$NAME" "$A" "$(cat "$D/device" 2>/dev/null)" "$(cat "$D/tries" 2>/dev/null)"
  fi
done < "$RC/queue.txt"
echo "evaluations:"
[ -f "$RC/evalq.txt" ] && while IFS='|' read -r OUT ARGS; do
  [ -z "${OUT// }" ] && continue; case "$OUT" in \#*) continue;; esac
  S=waiting; [ -f "$OUT.running" ] && kill -0 "$(cat "$OUT.running")" 2>/dev/null && S=running; [ -f "$OUT.json" ] && S=done
  echo "  $S  $OUT"
done < "$RC/evalq.txt"
tail -3 "$RC/watchdog.log" 2>/dev/null
