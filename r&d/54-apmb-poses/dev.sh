#!/bin/bash
# dev.sh OUT ORDER ...: fit a few practices in three processes into another folder and draw them
cd "$(dirname "$0")/.." && . ./env.sh
export OUT=$1 THREADS=1; shift; mkdir -p "$OUT"; a=("$@")
for w in 0 1 2; do l=(); for i in "${!a[@]}"; do [ $((i % 3)) = $w ] && l+=("${a[$i]}"); done; nice -n 10 venv/bin/python code/fit.py "${l[@]}" > "$OUT/log$w" 2>&1 & done; wait
cat "$OUT"/log?
