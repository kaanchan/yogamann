#!/bin/bash
# look.sh POSE VIEW ...: fetch one solved pose and take pictures of it (laptop)
cd "$(dirname "$0")"; export PYTHONUTF8=1; P="C:/Users/kaanchan/.pyenv/pyenv-win/versions/3.12.2/python3.exe"; W=D:/projects-data/yogamann/apmb-poses/work/still; mkdir -p $W/pages
k=$1; shift
scp -q msi:work/apmb-poses/still/$k.npz msi:work/apmb-poses/still/$k.json msi:work/apmb-poses/still/_mesh.npz $W/
"$P" turnpage.py $W $W/pages $k && "$P" turnshoot.py $W/pages $W/$k.jpg $k "$@"
