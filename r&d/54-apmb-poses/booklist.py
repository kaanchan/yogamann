"""Table of all practices of the book in reading order -> practices.json (private: holds book text).

    python booklist.py book.epub practices.json

One record per practice: id, name, sub (the line below the title), part, pics [{file, zip}], and the
sentences of the instruction, the breathing part and the rest. Counts are printed; text is not.
"""
from __future__ import annotations

import html
import json
import posixpath
import re
import sys
import zipfile

# headings in bold that end the instruction part
END = re.compile(r"^(awareness|benefits?|contra|sequence|note|practice note|duration|variation|caution|other|time of|preparat)", re.I)
# anchors that are chapters' notes, not practices
NOT = {"awareness", "periodic-rest", "no-strain", "contra-indications", "starting-position", "preparation",
       "general-contra-indications", "general-benefits", "time-of-practice", "chandra-mantras"}  # fmt: skip
NO_ANCHOR = re.compile(r"advanced_1_split\d|mudra_2_split\d|shatkarma_3_split\d")  # titles there are plain paragraphs
BREATH = re.compile(r"^breathing", re.I)
TAG = re.compile(r"<h[1-6][^>]*>.*?</h[1-6]>|<p\b[^>]*>.*?</p>|<img[^>]*>", re.S)


def plain(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s))).strip()


def sentences(s: str) -> list[str]:
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z])", s) if x.strip()]


def spine(z: zipfile.ZipFile) -> list[str]:
    opf = next(n for n in z.namelist() if n.endswith(".opf"))
    t, base = z.read(opf).decode("utf-8"), posixpath.dirname(opf)
    items = {}
    for m in re.findall(r"<item\b[^>]*>", t):
        i, h = re.search(r'\bid="([^"]+)"', m), re.search(r'href="([^"]+)"', m)
        if i and h:
            items[i[1]] = h[1]
    return [posixpath.join(base, items[r]) for r in re.findall(r'<itemref[^>]*idref="([^"]+)"', t)]


def practices(z: zipfile.ZipFile) -> list[dict]:
    out, order = [], 0
    for f in spine(z):
        x = z.read(f).decode("utf-8")
        cur, mode = None, "how"
        waiting = []  # pictures that come before the first heading of a file
        for m in TAG.finditer(x):
            s = m[0]
            if s.startswith("<img") or "<img" in s:
                src = re.search(r'src="([^"]+)"', s)[1]
                pic = posixpath.normpath(posixpath.join(posixpath.dirname(f), src))
                (cur["pics"] if cur else waiting).append(pic)
                continue
            anchor = re.search(r'id="(practice-[^"]+)"', s)
            text = plain(s)
            title = NO_ANCHOR.search(f) and cur is None and re.search(r'class="d?c*n1?"', s)
            if anchor and anchor[1][9:] in NOT:
                cur = None
                continue
            if anchor or title:
                order += 1
                slug = anchor[1][9:] if anchor else re.sub(r"[^a-z]+", "-", text.lower()).strip("-")
                cur = dict(order=order, id=slug, name=text, sub="", part=posixpath.basename(f), pics=waiting,
                           how=[], breath=[], rest=[])  # fmt: skip
                waiting, mode = [], "how"
                out.append(cur)
                continue
            if cur is None or not text:
                continue
            if 'class="sec1"' in s and not cur["sub"]:
                cur["sub"] = text
                continue
            bold = re.match(r"\s*<p[^>]*>\s*<strong>(.*?)</strong>", s, re.S)
            if bold or s.startswith("<h"):
                head = plain(bold[1]) if bold else text
                mode = "breath" if BREATH.match(head) else "rest" if END.match(head) else "how"
                text = re.sub(r"^" + re.escape(head) + r"\s*:?\s*", "", text) if mode != "how" else text
            cur[mode] += sentences(text)
    return out


if __name__ == "__main__":
    L = practices(zipfile.ZipFile(sys.argv[1]))
    json.dump(L, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for p in L:
        print(p["order"], p["id"], "|", p["part"][3:40], "| pics", len(p["pics"]), "| how", len(p["how"]), "| breath", len(p["breath"]))
