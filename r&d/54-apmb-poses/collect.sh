#!/bin/bash
# copies the results from the MSI to the page folder and rebuilds the page
D=/d/projects-data/yogamann/apmb-poses
ssh -o BatchMode=yes msi 'cd work/apmb-poses && mkdir -p stills_jpg clips && for f in stills/???.png; do j=stills_jpg/$(basename $f .png).jpg; [ $j -nt $f ] || ffmpeg -y -loglevel error -i $f -q:v 3 $j < /dev/null; done; touch judge-local.jsonl; shopt -s nullglob; tar cf - work/???.json seq/???.json stills_jpg clips/???.mp4 panels/*.png judge-local.jsonl' | tar xf - -C "$D"
mkdir -p "$D/stills" && cp "$D"/stills_jpg/*.jpg "$D/stills/"
PYTHONUTF8=1 "C:/Users/kaanchan/.pyenv/pyenv-win/versions/3.12.2/python3.exe" "$(dirname "$0")/page.py" "D:/projects-data/yogamann/apmb-poses"
