#!/bin/bash
# sheet.sh OUT "POSE|VIEW|VIEW|..." ...: rows of pictures of solved poses on one sheet (laptop)
cd "$(dirname "$0")"; o=$1; shift; W=D:/projects-data/yogamann/apmb-poses/work/still; n=()
for r in "$@"; do IFS='|' read -ra v <<< "$r"; bash look.sh "${v[@]}" | grep -v "poses$"; n+=("$W/${v[0]}.jpg"); done
C:/Users/kaanchan/.pyenv/pyenv-win/versions/3.12.2/python3.exe - "$W/$o" "${n[@]}" <<'P'
import sys
from PIL import Image
a=[Image.open(x) for x in sys.argv[2:]]
S=Image.new("RGB",(max(m.width for m in a),sum(m.height for m in a)),"white"); y=0
for m in a: S.paste(m,(0,y)); y+=m.height
S.thumbnail((2000,2000)); S.save(sys.argv[1],quality=88)
P
