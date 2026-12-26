#!/bin/bash
# go.sh POSE ...: on the MSI, at most three poses at once
cd "$(dirname "$0")/.." && . ./env.sh; echo $$ > logs/still.pid; mkdir -p logs/still; export OMP_NUM_THREADS=2
printf '%s\n' "$@" | xargs -P 3 -I{} sh -c 'nice -n 10 venv/bin/python code/still.py {} > logs/still/{}.log 2>&1; tail -1 logs/still/{}.log'
