#!/bin/sh
# run.sh ARGS...  : looks.py on the MSI with the pose job's python (read only)
cd "$HOME/work/apmb-styles" || exit 1
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec nice -n 10 "$HOME/work/apmb-poses/venv/bin/python" code/looks.py "$@"
