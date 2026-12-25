#!/bin/sh
# Laptop, Git Bash. New pose files on the MSI -> the 12 pictures, the film and the page again (about 1 hour).
set -e
here=$(cd "$(dirname "$0")" && pwd)
py="C:/Users/kaanchan/.pyenv/pyenv-win/versions/3.12.2/python3.exe"
tmp="$LOCALAPPDATA/Temp/yogamann-styles-res"
ssh msi 'cd ~/work/apmb-styles && for f in figure.npz seq.npz seq.json; do cp ~/work/apmb-poses/flow/$f in/ || exit 1; done &&
  sh code/run.sh --look book,xray --step 1-12 && sh code/run.sh --look all --step 2,5 && sh code/run.sh --look book --film'
mkdir -p "$tmp"
ssh msi 'cd ~/work/apmb-styles && tar cf - out/book-??.png out/xray-??.png out/paper-0[25].png out/painted-0[25].png out/clay-0[25].png out/contour-0[25].png out/film-book.mp4 logs/times.jsonl' | (cd "$tmp" && tar xf -)
PYTHONUTF8=1 "$py" "$here/page.py" "$(cygpath -m "$tmp")/out" "$here" "$(cygpath -m "$tmp")/logs/times.jsonl"
