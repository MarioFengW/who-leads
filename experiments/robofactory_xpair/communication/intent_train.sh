#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/intent_env.sh"
exec 8>"$OUT/train.lock"
flock -n 8 || exit 1
until [[ -s $OUT/arm1.pt ]]; do
    if flock -n "$OUT/cache.lock" true && [[ ! -s $OUT/arm1.pt ]]; then exit 1; fi
    sleep 5
done
python -u "$C/intent_train.py" "$OUT" --smoke >"$OUT/train_check.log" 2>&1
python -u "$C/intent_train.py" "$OUT" >"$OUT/train.log" 2>&1
