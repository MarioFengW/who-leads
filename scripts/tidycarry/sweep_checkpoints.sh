#!/usr/bin/env bash
# usage (on the host): bash .../sweep_checkpoints.sh CORES N RUN_ID...
# Score every saved checkpoint and the final model of each run on N held-out trips per scene kind
# (no replay files) from the PICKING scenes (SELECT_KEY, never the test scenes), then pick the best
# one by the run's own training mix and replay it in full on the TEST scenes (64 trips, replays)
# into RUN/analysis_best, so its test score is not inflated by the pick. The final model is replayed into RUN/analysis. Writes
# RUN/best.json. nice 19 + taskset CORES; one process per core in CORES.
set -euo pipefail
cores=${1:?usage: sweep_checkpoints.sh CORES N RUN_ID...}; n=${2:?}; shift 2
REMOTE_ROOT=${REMOTE_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}
VENV_PY=${VENV_PY:-$REMOTE_ROOT/co-carry-lab/.venv/bin/python}
D=${CODE:-$REMOTE_ROOT/who-leads-unified}; R=$REMOTE_ROOT/runs/who-leads
export PYTHONPATH="$D/src" OMP_NUM_THREADS=1 MUJOCO_GL=disable
SELECT_KEY=8  # = train_ppo.SELECT_KEY
np=$(OMP_NUM_THREADS= taskset -c "$cores" nproc)  # nproc follows OMP_NUM_THREADS
analyze() { nice -n 19 taskset -c "$cores" "$VENV_PY" "$D/scripts/tidycarry/analyze_run.py" "$@" > /dev/null; }
export -f analyze; export cores VENV_PY D
jobs=()  # one line per job: its analyze_run arguments, shell-quoted (paths may hold spaces)
for id in "$@"; do
  rm -rf "$R/$id/ck"  # old scores may come from the test scenes
  for m in "$R/$id"/checkpoints/model_*_steps.zip "$R/$id/model.zip"; do
    tag=$(basename "$m" .zip)
    jobs+=("$(printf '%q ' "$R/$id" --model "$m" --n "$n" --no-replays --key "$SELECT_KEY" --out "ck/$tag")")
  done
  jobs+=("$(printf '%q ' "$R/$id")")  # final model, full replay into analysis/
done
printf '%s\n' "${jobs[@]}" | xargs -d '\n' -P "$np" -n 1 bash -c 'eval "args=($1)"; analyze "${args[@]}"' _
for id in "$@"; do
  best=$("$VENV_PY" - "$R/$id" <<'EOF'
import json, sys
from pathlib import Path
run = Path(sys.argv[1])
cfg = json.loads((run / "cmd.txt").read_text().split("\n", 1)[1])
raw = [(k, float(x or 1)) for k, _, x in (p.partition(":") for p in cfg["scenes"].split(","))]
top = max(x for _, x in raw)  # scale by the largest first: huge weights must not overflow the sum
w = {}
for k, x in raw:
    k = "T1" if k.startswith("T1") else k  # aids score as T1
    k = k[:-1] if k in ("T4e", "T8e") else k  # exam-like kinds score as their task
    w[k] = w.get(k, 0) + x / top
tot = sum(w.values()); scores = {}
for t in sorted((run / "ck").glob("*/trips.jsonl")):
    rows = [json.loads(l) for l in open(t)]
    s = 0.0
    for k, wk in w.items():
        r = [x for x in rows if x["kind"] == k]
        s += wk / tot * (sum(x["outcome"] == "success" for x in r) / max(1, len(r)))
    scores[t.parent.name] = round(s, 3)
best = max(scores, key=lambda k: (scores[k], k != "model"))
(run / "best.json").write_text(json.dumps({"best": best, "pick_scenes": "SELECT_KEY", "scores": scores}, indent=1))
print(best)
EOF
)
  m="$R/$id/checkpoints/$best.zip"; [ "$best" = model ] && m="$R/$id/model.zip"
  analyze "$R/$id" --model "$m" --out analysis_best
  echo "$id best=$best"
done
