#!/bin/bash
# run_flow.sh: key poses, movement, hands; log in logs/flow.log
cd "$(dirname "$0")/.." && . ./env.sh
P="nice -n 10 venv/bin/python -W ignore"
{ $P code/flow.py keys flow/keys.npz && $P code/flow.py move flow/seq.npz && $P code/handcheck.py flow/seq.npz; } > logs/flow.log 2>&1
echo END >> logs/flow.log
