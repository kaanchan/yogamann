#!/bin/bash
# go.sh POSE ...: on the MSI, at most three poses at once; the exact touch test (hub r&d/1575) brings its own environment
cd "$(dirname "$0")/.." && . ./env.sh; echo $$ > logs/still.pid; mkdir -p logs/still
export OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= WARP_CACHE_PATH=$HOME/work/touch-trial/warp-cache GNM_CACHE_DIR=$PWD/models PYTHONPATH=$PWD/code:$PWD/src:$HOME/work/touch-trial
printf '%s\n' "$@" | xargs -P 3 -I{} sh -c 'nice -n 10 ~/work/touch-trial/venv/bin/python code/still.py {} > logs/still/{}.log 2>&1; tail -1 logs/still/{}.log'
