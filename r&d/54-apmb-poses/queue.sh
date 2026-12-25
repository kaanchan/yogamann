#!/bin/bash
# queue.sh WORKERS SCRIPT NAME [args]: run SCRIPT for all practices in WORKERS processes, book order, skip finished ones
cd "$(dirname "$0")/.." && . ./env.sh
n=$1 s=$2 name=$3; shift 3
for w in $(seq 0 $((n - 1))); do
  THREADS=1 OMP_NUM_THREADS=1 nice -n 10 venv/bin/python "code/$s" --share "$w/$n" "$@" > "logs/$name-$w.log" 2>&1 & echo $! >> "logs/$name.pids"
done
wait; echo "done $(date)" >> "logs/$name.done"
