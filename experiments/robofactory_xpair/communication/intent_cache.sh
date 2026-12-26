#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/intent_env.sh"
exec 9>"$OUT/cache.lock"
flock -n 9 || exit 1
python -u "$C/intent_cache.py" "$OUT" >"$OUT/cache.log" 2>&1
