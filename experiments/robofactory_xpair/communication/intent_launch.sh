#!/usr/bin/env bash
set -eo pipefail
C=$(cd "$(dirname "$0")" && pwd)
bash "$C/intent_eval.sh" >>"$HOME/rf_logs/intent-stack/eval.log" 2>&1
