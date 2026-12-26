#!/bin/bash
# go.sh POSE ...: on the MSI, at most three solves at once for all callers together (three lock files); the exact touch test (hub r&d/1575) brings its own environment
cd "$(dirname "$0")/.." && . ./env.sh; echo $$ > logs/still.pid; mkdir -p logs/still
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= WARP_CACHE_PATH=$HOME/work/touch-trial/warp-cache GNM_CACHE_DIR=$PWD/models PYTHONPATH=$PWD/code:$PWD/src:$HOME/work/touch-trial
one() {
  while :; do for i in 1 2 3; do
    exec 9> "logs/slot$i"
    if flock -n 9; then
      nice -n 10 ~/work/touch-trial/venv/bin/python code/still.py "$1" > "logs/still/$1.log" 2>&1; tail -1 "logs/still/$1.log"; return
    fi
  done; sleep 3; done
}
export -f one
printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'one {}'
