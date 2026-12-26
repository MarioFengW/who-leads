#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$HOME/RoboFactory_rx/robofactory/policy/Diffusion-Policy:$HOME/RoboFactory_rx"
dir=$HOME/coop-lift/logs/oracle50
mkdir -p "$dir"
host=meow2
dest=${RPL_SCRATCH:?Set RPL_SCRATCH}/RPL/oracle50
sshcmd="ssh -oBatchMode=yes -oStrictHostKeyChecking=yes -oUserKnownHostsFile=$HOME/coop-lift/logs/meow2_known_hosts -oConnectTimeout=15 -oServerAliveInterval=30"
for family in LS RX; do
  z=LiftBarrier-rf; ep=150
  if [[ $family == RX ]]; then z=LiftBarrierRx-rf; ep=121; fi
  for arm in 0 1; do
    name=${z}_Agent${arm}_150_seed200_ep$ep
    src=$HOME/RoboFactory_rx/robofactory/checkpoints/$name/$ep.ckpt
    file=$dir/weights/$name/$ep.ckpt
    if [[ ! -s $src ]]; then echo "$(date) waiting for $src"; fi
    until [[ -s $src ]]; do sleep 60; done
    if [[ ! -s $file || $src -nt $file ]]; then
      "$HOME/miniconda3/envs/robofactory/bin/python" export_eval.py "$src" "$file"
    fi
    hash=$(sha256sum "$file" | cut -d' ' -f1)
    echo "$(date) $family $arm $hash"
    until $sshcmd "$host" "test \$(hostname) = meow2 && mkdir -p $dest/weights/$name" && \
      rsync --partial --checksum -e "$sshcmd" "$file" "$host:$dest/weights/$name/" && \
      $sshcmd "$host" "cd $dest && echo '$hash  weights/$name/$ep.ckpt' | sha256sum -c -"; do sleep 90; done
  done
  until $sshcmd "$host" "cd $dest && touch $family.ready"; do sleep 60; done
done
echo "$(date) staged"
