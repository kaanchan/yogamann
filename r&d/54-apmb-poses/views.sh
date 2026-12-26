#!/bin/bash
# views.sh OUT.jpg "T T ..." [SIZE COLS]: the same moments from the side and from the front corner, side views on top
cd "$(dirname "$0")"; P="C:/Users/kaanchan/.pyenv/pyenv-win/versions/3.12.2/python3.exe"; H=D:/projects-data/yogamann/apmb-poses/surya-namaskara.html
s=${3:-400}; c=${4:-7}
"$P" shoot.py $H $1.a.jpg --size ${s}x$s --mode bare --cols $c --turn " -1.5708,0.03" $2
"$P" shoot.py $H $1.b.jpg --size ${s}x$s --mode bare --cols $c --turn " -0.5,0.2" $2
"$P" - "$1" <<'P2'
import sys
from PIL import Image
o=sys.argv[1]; a=[Image.open(o+x) for x in (".a.jpg",".b.jpg")]
S=Image.new("RGB",(a[0].width,a[0].height*2)); S.paste(a[0],(0,0)); S.paste(a[1],(0,a[0].height)); S.save(o)
P2
