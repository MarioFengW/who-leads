#!/usr/bin/env bash
set -eo pipefail
export INTENT_TASK=lift
C=$(cd "$(dirname "$0")" && pwd)
bash "$C/intent_cache.sh"
bash "$C/intent_train.sh"
