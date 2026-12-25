#!/bin/bash
# judge_local.sh [judge args]: starts the vision server under the graphics card lock, judges, stops the server again
cd "$(dirname "$0")/.." && . ./env.sh
exec 9>/srv/apps/gpu.lock; flock 9
L=/srv/apps/llama.cpp/b13649-cuda-12.8
LD_LIBRARY_PATH=$L $L/llama-server -m /srv/models/text/gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf --mmproj models/mmproj-gemma-4-E4B-it-BF16.gguf \
  -c 8192 -np 1 -t 4 --host 127.0.0.1 --port 8091 > logs/llama.log 2>&1 9>&- &
S=$!
trap 'kill $S' EXIT
for i in $(seq 90); do curl -sf http://127.0.0.1:8091/health > /dev/null && break; kill -0 $S || { tail -5 logs/llama.log; exit 1; }; sleep 1; done
[ "$1" = both ] && { shift; venv/bin/python code/judge.py local "$@"; venv/bin/python code/judge.py local --wrong "$@"; exit; }
venv/bin/python code/judge.py local "$@"
