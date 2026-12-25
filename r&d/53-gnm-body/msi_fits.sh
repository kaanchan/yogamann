#!/bin/bash
# On the MSI: photo fits and the self-test, never more than two processes, low priority (the machine is shared).
. /srv/apps/graphics/env.sh
cd /srv/apps/gnm/code
export GNM_WORK=/srv/apps/gnm/work GNM_CACHE_DIR=/srv/apps/gnm/models GNM_THREADS=2 PY=../venv/bin/python
rm -f ../work/fits_*.json ../work/selftest_*.json ../work/fits.done
run() { # tag what names...
  local t=$1; shift
  GNM_TAG=_$t nice -n 10 $PY fit.py "$@" > ../work/run_$t.log 2>&1
}
( run photosa photos photo1 photo2 photo3 photo4 photo5; run on1 selftest Tada Vrik Trik Virab Utka Adho Padm ) &
( run photosb photos wood1 wood2 draw render1 render4; run on2 selftest Pasch Bhuj Dhan Sarv Shir Baka Nata Anan ) &
wait; echo ALLDONE > ../work/fits.done
