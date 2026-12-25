#!/bin/bash
# start_flow.sh: stop my own earlier run (by its process group number), start run_flow.sh in the background
cd "$(dirname "$0")/.."
[ -f logs/flow.pid ] && kill -- -"$(cat logs/flow.pid)" 2>/dev/null
rm -f logs/flow.log
setsid nohup bash code/run_flow.sh > /dev/null 2>&1 < /dev/null &
echo $! > logs/flow.pid
