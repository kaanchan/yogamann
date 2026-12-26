#!/bin/bash
# run_flow.sh: key poses, movement, figure, pack, measures; log in logs/flow.log
cd "$(dirname "$0")/.." && . ./env.sh
P="nice -n 10 venv/bin/python -W ignore"
{ $P code/flow.py keys flow/keys.npz && $P code/flow.py move flow/seq.npz && $P code/figure.py flow/figure.npz && $P code/web.py pack flow/figure.npz flow/seq.npz flow/pack.json && $P code/angles.py flow/seq.npz && $P code/measure.py flow/figure.npz flow/seq.npz; } > logs/flow.log 2>&1
echo END >> logs/flow.log
