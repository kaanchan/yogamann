#!/bin/bash
# chain.sh FITNAME TAG: after the fits of this round, solve the movements (3 workers) and render stills as they come
cd "$(dirname "$0")/.." && . ./env.sh
export TAG=$2
until [ -f "logs/$1.done" ]; do sleep 5; done
rm -f "logs/anim-$2.done"
code/queue.sh 3 anim.py "anim-$2" &
until [ -f "logs/anim-$2.done" ]; do venv/bin/python code/shots.py stills >> "logs/stills-$2.log" 2>&1; sleep 30; done
venv/bin/python code/shots.py stills >> "logs/stills-$2.log" 2>&1
echo "done $(date)" >> "logs/chain-$2.done"
