"""Judges for the stills: a local vision model (llama.cpp server on the MSI) and Claude Haiku (from the laptop).

    python judge.py local  [ORDER ...]     asks the server at 127.0.0.1:8091, one picture pair per call
    python judge.py haiku  ORDER [...]     six pairs on one sheet per call, `claude -p --model haiku`

Each pair is the book drawing (A, left) and our render (B, right). Both judges get the same fixed questions.
Every call is logged with its tokens in judge-<who>.jsonl. "--wrong" pairs each drawing with the render of
another practice: the share of these that a judge accepts says how far its "yes" can be trusted.
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PARTS = ("legs", "arms", "trunk", "head")
ASK = ("Picture A (left) is a line drawing of a yoga posture. Picture B (right) is a 3D figure that should show the same posture from about the "
       "same side. Ignore style, clothes, arrows, dotted lines, fingers and face. Compare the body. For legs, arms, trunk and head answer "
       '"same" if the position is the same, "near" if it is a little off, "wrong" if it is clearly another position. Then give "match": '
       "0 (another posture) to 10 (the same posture).")  # fmt: skip
SCHEMA = {"type": "object", "properties": {**{p: {"type": "string", "enum": ["same", "near", "wrong"]} for p in PARTS},
                                           "match": {"type": "integer", "minimum": 0, "maximum": 10}, "why": {"type": "string", "maxLength": 90}},
          "required": [*PARTS, "match", "why"]}  # fmt: skip


def fit_box(im, w, h):
    f = min(w / im.shape[1], h / im.shape[0])
    im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 255, np.uint8)
    y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
    out[y : y + im.shape[0], x : x + im.shape[1]] = im
    return out


def pair(drawing: Path, still: Path, side=384, label=None):
    a, b = cv2.imread(str(drawing)), cv2.imread(str(still))
    top = np.full((26, side * 2 + 8, 3), 255, np.uint8)
    cv2.putText(top, f"{label or ''} A", (6, 19), 0, 0.6, (0, 0, 200), 2)
    cv2.putText(top, f"{label or ''} B", (side + 14, 19), 0, 0.6, (0, 0, 200), 2)
    return np.vstack([top, np.hstack([fit_box(a, side, side), np.zeros((side, 8, 3), np.uint8), fit_box(b, side, side)])])


def ok(v: dict) -> bool:
    """The judge's fixed rule: good match and no part clearly wrong."""
    return v["match"] >= 7 and not any(v[p] == "wrong" for p in PARTS)


def ask_local(img, url="http://127.0.0.1:8091/v1/chat/completions"):
    b64 = base64.b64encode(cv2.imencode(".jpg", img, [1, 90])[1]).decode()
    body = dict(temperature=0, max_tokens=200, chat_template_kwargs={"enable_thinking": False},
                messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="data:image/jpeg;base64," + b64)), dict(type="text", text=ASK + " Answer as JSON.")])],
                response_format=dict(type="json_schema", json_schema=dict(name="v", schema=SCHEMA)))  # fmt: skip
    q = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=180))
    return json.loads(r["choices"][0]["message"]["content"]), r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]


def ask_haiku(sheet: Path, names: list[str]):
    """One call for one sheet of pairs. No project files, hooks or tools but Read, so that the call stays small."""
    schema = {"type": "object", "properties": {n: SCHEMA for n in names}, "required": names}
    text = (f"Read the picture {sheet.as_posix()} . It holds {len(names)} pairs, each with its number, A left and B right: {', '.join(names)}. "
            f"For each pair: {ASK} Be strict; judge each pair by itself. Some pairs do not match at all.")  # fmt: skip
    cmd = ["claude", "-p", "--model", "haiku", "--output-format", "json", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
           "--disable-slash-commands", "--tools", "Read", "--allowedTools", "Read", "--system-prompt", "You compare pictures of body postures and answer with the asked JSON only.",
           "--json-schema", json.dumps(schema)]  # fmt: skip
    p = subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", timeout=300, cwd=sheet.parent, shell=False)
    r = json.loads(p.stdout)
    u = r["usage"]
    out = r.get("structured_output") or json.loads(r["result"][r["result"].index("{"): r["result"].rindex("}") + 1])
    return out, dict(input=u["input_tokens"], cache_write=u.get("cache_creation_input_tokens", 0), cache_read=u.get("cache_read_input_tokens", 0),
                     output=u["output_tokens"], usd=r.get("total_cost_usd"), turns=r.get("num_turns"))  # fmt: skip


def log(f: Path, rec):
    with f.open("a", encoding="utf-8") as h:
        h.write(json.dumps(rec) + "\n")


def done(f: Path, wrong: bool):
    if not f.exists():
        return set()
    return {(r["order"], r.get("tag")) for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if r["wrong"] == wrong}


if __name__ == "__main__":
    who, root = sys.argv[1], Path(sys.argv[sys.argv.index("--root") + 1]) if "--root" in sys.argv else Path(__file__).resolve().parent.parent
    wrong = "--wrong" in sys.argv
    recs = {int(f.stem): json.loads(f.read_text()) for f in sorted((root / "seq").glob("???.json"))}
    have = [o for o in recs if any((root / f"stills/{o:03d}.{e}").exists() for e in ("png", "jpg"))]
    want = [int(x) for x in sys.argv[2:] if x.isdigit()] or have
    f = root / f"judge-{who}.jsonl"
    tag = {o: recs[o].get("tag", "r1") for o in have}
    todo = [o for o in want if o in have and (o, tag[o]) not in done(f, wrong)]
    # a wrong partner from far away in the book order, always the same one
    mate = {o: have[(i + len(have) // 2 + 3) % len(have)] if wrong else o for i, o in enumerate(have)}
    ext = "png" if (root / f"stills/{have[0]:03d}.png").exists() else "jpg"
    pic = lambda o: (root / f"panels/{recs[o]['panel']}.png", root / f"stills/{mate[o]:03d}.{ext}")  # noqa: E731
    if who == "local":
        for o in todo:
            t = time.time()
            v, i, n = ask_local(pair(*pic(o), side=448))
            log(f, dict(order=o, tag=tag[o], wrong=wrong, partner=mate[o], ok=ok(v), v=v, tokens_in=i, tokens_out=n, seconds=round(time.time() - t, 1)))
            print(o, ok(v), v["match"], flush=True)
    else:
        N = 6
        for s in range(0, len(todo), N):
            part = todo[s : s + N]
            ims = [pair(*pic(o), side=330, label=str(o)) for o in part]
            ims += [np.full_like(ims[0], 255)] * (-len(ims) % 2)
            sheet = root / "sheets" / f"haiku-{'w' if wrong else 'r'}-{part[0]:03d}.jpg"
            sheet.parent.mkdir(exist_ok=True)
            cv2.imwrite(str(sheet), np.vstack([np.hstack([ims[i], np.full((ims[0].shape[0], 14, 3), 255, np.uint8), ims[i + 1]]) for i in range(0, len(ims), 2)]))
            t = time.time()
            for attempt in range(2):
                try:
                    out, use = ask_haiku(sheet, [str(o) for o in part])
                    break
                except Exception as e:  # one retry, then the sheet stays unjudged and is asked again next time
                    print("haiku call failed:", type(e).__name__, str(e)[:200], flush=True)
                    out = None
            if out is None:
                continue
            for o in part:
                v = out[str(o)]
                log(f, dict(order=o, tag=tag[o], wrong=wrong, partner=mate[o], ok=ok(v), v=v, share=len(part), use=use, seconds=round(time.time() - t, 1)))
                print(o, ok(v), v["match"], flush=True)
