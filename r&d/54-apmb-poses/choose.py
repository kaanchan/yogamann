"""Local judge, second form: which of four renders shows the drawing? (Asked "is it the same?", the small model
said yes to every wrong pair, so that question is worthless.) The three others are the closest different poses.

    python choose.py [ORDER ...]      two rounds per pose with other places; judge-local.jsonl gets ok = right both times
"""
from __future__ import annotations

import base64
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from judge import done, fit_box, log

URL = "http://127.0.0.1:8091/v1/chat/completions"
ASK = ("On the left is a line drawing of a person in a yoga posture. On the right are four pictures, numbered 1 to 4, of a 3D figure. Look at the legs, the arms, "
       "the trunk and which way the body is up. Exactly one of the four shows the posture of the drawing. Which number? Answer as JSON.")  # fmt: skip
SKIP = ("root_yaw", "toe", "clav", "wrist", "finger", "knee_rot")


def vector(rec, panel):
    a = rec["panels"][panel]["pic"]["a"]
    return np.array([v for k, v in a.items() if not any(s in k for s in SKIP)])


def others(o, vecs, least=22.0):
    """The three closest poses that differ by at least `least` degrees (root mean square), also after a mirror."""
    d = sorted((float(np.sqrt(np.mean((vecs[o] - v) ** 2))), p) for p, v in vecs.items() if p != o)
    return [p for x, p in d if x >= least][:3]


def ask(img):
    b64 = base64.b64encode(cv2.imencode(".jpg", img, [1, 92])[1]).decode()
    schema = {"type": "object", "properties": {"pick": {"type": "integer", "minimum": 1, "maximum": 4}}, "required": ["pick"]}
    body = dict(temperature=0, max_tokens=20, chat_template_kwargs={"enable_thinking": False}, response_format=dict(type="json_schema", json_schema=dict(name="v", schema=schema)),
                messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + b64)), dict(type="text", text=ASK)])])  # fmt: skip
    r = json.load(urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=180))
    return json.loads(r["choices"][0]["message"]["content"])["pick"], r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    seq = {int(f.stem): json.loads(f.read_text()) for f in sorted((root / "seq").glob("???.json")) if (root / f"stills/{f.stem}.png").exists()}
    recs = {o: json.loads((root / f"work/{o:03d}.json").read_text()) for o in seq}
    vecs = {o: vector(recs[o], seq[o]["panel"]) for o in seq}
    f = root / "judge-local.jsonl"
    old = done(f, False)
    for o in [int(x) for x in sys.argv[1:]] or list(seq):
        tag = seq[o].get("tag", "r1")
        if (o, tag) in old:
            continue
        t, right, ti, to, picks = time.time(), [], 0, 0, []
        for turn in range(2):
            four = [o] + others(o, vecs)
            random.Random(o * 10 + turn).shuffle(four)
            tiles = [fit_box(cv2.imread(str(root / f"stills/{p:03d}.png")), 330, 330) for p in four]
            for n, im in enumerate(tiles):
                cv2.putText(im, str(n + 1), (8, 34), 0, 1.1, (0, 0, 220), 3)
                cv2.rectangle(im, (0, 0), (329, 329), (0, 0, 0), 1)
            right_side = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            left = fit_box(cv2.imread(str(root / f"panels/{seq[o]['panel']}.png")), 560, 660)
            k, i, n = ask(np.hstack([left, right_side]))
            picks.append(four[k - 1])
            right.append(four[k - 1] == o)
            ti, to = ti + i, to + n
        log(f, dict(order=o, tag=tag, wrong=False, ok=all(right), v=dict(match=5 * sum(right), picks=picks, legs="", arms="", trunk="", head=""), tokens_in=ti, tokens_out=to, seconds=round(time.time() - t, 1)))
        print(o, right, picks, flush=True)
