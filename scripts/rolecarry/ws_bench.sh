#!/usr/bin/env bash
# Throughput of one training run on this host at 160 envs in total, for several worker counts
# (learner: --threads 4; workers: 1 thread each). Writes runs/rolecarry/_bench/<tag>/ and prints, per
# configuration, the median decisions/s of iterations 3..N and the run's peak thread count.
#   scripts/rolecarry/ws_bench.sh "10x16 20x8 32x5 40x4 80x2" [iters] [concurrent]
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO" || exit 1
CONFS=${1:-"10x16 20x8 32x5 40x4 80x2"}; IT=${2:-12}; CONC=${3:-1}
B=runs/rolecarry/_bench; mkdir -p "$B"
ARGS='--pool passive --ent-coef 0.005 --std-anneal 0.6,0.15 --action-repeat 3 --seg 128 --ckpt-every 1000
 --start-curriculum {"skip0":0.8,"p_normal":0.25,"step":0.1,"up":0.3,"window":20} --critic-goal
 --r-hold-potential 1 --feat-rays 16 --r-proximity-per-s 0.2 --r-proximity-margin 0.2'
for C in $CONFS; do
  W=${C%x*}; E=${C#*x}; pids=""
  for k in $(seq 1 "$CONC"); do
    N="_bench/${C}_c${CONC}_$k"; rm -rf "runs/rolecarry/$N"
    # shellcheck disable=SC2086
    nice -n 5 .venv/bin/python scripts/rolecarry/train.py --name "$N" --device cpu --threads 4 --seed $k \
      --workers "$W" --envs-per-worker "$E" --total-steps $((IT * 160 * 128)) $ARGS > "$B/${C}_c${CONC}_$k.log" 2>&1 &
    pids="$pids $!"
  done
  peak=0
  while kill -0 ${pids%% *} 2>/dev/null || pgrep -u "$(id -u)" -f "train.py --name _bench" >/dev/null; do
    t=$(ps -u "$(id -u)" -L --no-headers | wc -l); [ "$t" -gt "$peak" ] && peak=$t; sleep 5
  done
  for k in $(seq 1 "$CONC"); do
    f="runs/rolecarry/_bench/${C}_c${CONC}_$k/log.csv"
    med=$(awk -F, 'NR>3 {print $6}' "$f" 2>/dev/null | sort -n | awk '{a[NR]=$1} END{print (NR? a[int((NR+1)/2)] : "?")}')
    echo "$(hostname) conf ${C} concurrent ${CONC} run $k: median fps $med  (user threads peak $peak)"
  done
done
