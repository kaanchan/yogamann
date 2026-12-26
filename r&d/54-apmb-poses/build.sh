#!/bin/bash
# build.sh: fetch the numbers from the MSI, take the 12 stills, write the page (laptop; the page holds book text and stays local)
set -e; cd "$(dirname "$0")"; export PYTHONUTF8=1
P="C:/Users/kaanchan/.pyenv/pyenv-win/versions/3.12.2/python3.exe"; H=D:/projects-data/yogamann/apmb-poses
scp -q msi:work/apmb-poses/flow/pack.json $H/work/surya-pack.json
"$P" web.py page $H/work/surya-pack.json $H/practices.json $H/surya-namaskara.html
"$P" shoot.py $H/surya-namaskara.html $H/work/surya-steps.jpg --size 480x480 --mode bare --cols 4 --each $H/work/surya-stills s1 s2 s3 s4 s5 s6 s7 s8 s9 s10 s11 s12
"$P" web.py page $H/work/surya-pack.json $H/practices.json $H/surya-namaskara.html $H/work/surya-stills
