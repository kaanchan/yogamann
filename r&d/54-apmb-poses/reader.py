"""Second reader: a model turns instruction sentences into key poses in our pose language, where the rules fall short.

    python reader.py haiku|local ORDER [...] --root DIR      -> DIR/read-<who>.json {order: [key poses]}, calls in read-<who>.jsonl

Six practices per call for Haiku, one per call for the local model. The answer uses the same names as rules.py, so
the solver, the checks and the scores stay the same, and the gain is measured on the text-only score.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import rules

PLACES = ("palm elbow forearm shoulder armpit upperarm_out hip_side thigh_top thigh_in thigh_back knee knee_in knee_out shin calf ankle ankle_top sole heel toes instep ear "
          "| without side: seat belly chest back sacrum waist_back neck_back crown forehead chin nose head_back")  # fmt: skip
GUIDE = f"""Turn yoga instructions into key poses for a figure. For each practice give the key poses from the start to the final position (not the way back), 2 to 5 of them, the last one is the final position of the first stage.
A key pose is {{"i": number of the sentence, "base": start family, "set": {{angle: degrees}}, "touch": [[place, place or "floor"], ...]}}. Each key pose is complete by itself: base plus all changes.
Bases: {", ".join(rules.BASE)}. (sit = legs straight in front, trunk upright; prone = on the belly; fours = hands and knees; vajra = sitting on the heels; cross = cross-legged; lotus = padmasana; side = lying on the right side; lunge = right foot in front.)
Angles, 0 = standing straight with arms hanging; write L_ or R_ in front of limb angles, no prefix = both sides:
hip_flex (-40..140, thigh to the front), hip_abd (-30..75, leg to the side), hip_rot (-40..80, knee turns out), knee_flex (0..155), ankle_point (-30 toes up .. 60 pointed), arm_flex (-85 back .. 180 up in front), arm_abd (-40..180 to the side), arm_rot (-80..90), elbow_flex (0..150), wrist_flex (-85 hand bent back..80),
spine_flex (-90 arched back .. 90 rounded forward), spine_side (+ to the left), spine_twist (+ to the left), neck_flex (-60 back .. 50 chin to chest), neck_side, neck_twist (+ to the left),
root_pitch (whole pelvis: 0 upright, 90 face down, 180 upside down after going forward, -90 on the back, -180 upside down after rolling back), root_roll.
A standing forward bend is root_pitch 90 with hip_flex 90. Sitting upright has hip_flex 90.
Places for "touch" (L_ or R_ in front): {PLACES}. Contacts of the base stay unless that limb gets a new one.
Always give the hands' contacts when the text says so."""


def states(items):
    """Model key poses -> state dicts of rules.read(); wrong names are dropped and counted."""
    out, dropped = [], 0
    from body import NAMES

    ok_place = {f"{s}_{p}" for s in "LR" for p in PLACES.split(" | ")[0].split()} | set(PLACES.split("side: ")[1].split()) | {"floor"}
    for k in items:
        if k.get("base") not in rules.BASE:
            dropped += 1
            continue
        s = rules.State(k["base"])
        for n, v in (k.get("set") or {}).items():
            both = [n] if n in NAMES else [f"L_{n}", f"R_{n}"]
            if any(b not in NAMES for b in both) or not isinstance(v, (int, float)):
                dropped += 1
                continue
            s.a.update({b: float(v) for b in both})
        new = [[a, b] + ([0.07] if b != "floor" else []) for a, b in (t[:2] for t in (k.get("touch") or []) if len(t) >= 2) if a in ok_place and b in ok_place and a != b and a != "floor"]
        limb = {"palm": ("palm", "elbow", "wrist", "forearm"), "leg": ("sole", "heel", "ball", "toes", "ankle", "ankle_top", "instep", "knee", "knee_out", "knee_in", "calf", "shin")}
        for a, b, *_ in new:
            if a[:2] in ("L_", "R_"):
                g = "palm" if a[2:] in limb["palm"] else "leg"
                if a[2:] in limb[g] and not any(c[0][:2] == a[:2] and c[0][2:] in limb[g] for c in new[: new.index([a, b, *_])]):
                    s.drop(*limb[g], sides=a[0])
        s.c += new
        # a base contact with the floor that the angles contradict is dropped: raised seat, raised trunk
        out.append(dict(i=int(k.get("i", 0)), a=s.a, c=s.c, fam=s.fam, breath=""))
    return out, dropped


def question(ps):
    parts = [f"PRACTICE {p['order']}\n" + "\n".join(f"{i}: {t}" for i, t in enumerate(p["how"][:16])) for p in ps]
    return GUIDE + '\nAnswer only JSON: {"<practice number>": [key poses], ...}\n\n' + "\n\n".join(parts)


def haiku(text):
    cmd = ["claude", "-p", "--model", "haiku", "--output-format", "json", "--setting-sources", "", "--strict-mcp-config", "--no-session-persistence",
           "--disable-slash-commands", "--tools", "", "--system-prompt", "You turn yoga instructions into pose data. Answer with JSON only."]  # fmt: skip
    r = json.loads(subprocess.run(cmd, input=text, capture_output=True, text=True, encoding="utf-8", timeout=400).stdout)
    u = r["usage"]
    return r["result"], dict(input=u["input_tokens"], cache_write=u.get("cache_creation_input_tokens", 0), cache_read=u.get("cache_read_input_tokens", 0), output=u["output_tokens"], usd=r.get("total_cost_usd"))


def local(text):
    body = dict(temperature=0, max_tokens=1800, chat_template_kwargs={"enable_thinking": False}, response_format={"type": "json_object"}, messages=[dict(role="user", content=text)])
    q = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(q, timeout=400))
    return r["choices"][0]["message"]["content"], dict(input=r["usage"]["prompt_tokens"], output=r["usage"]["completion_tokens"])


if __name__ == "__main__":
    who, root = sys.argv[1], Path(sys.argv[sys.argv.index("--root") + 1])
    L = {p["order"]: p for p in json.load(open(root / "practices.json", encoding="utf-8"))}
    f = root / f"read-{who}.json"
    have = json.loads(f.read_text()) if f.exists() else {}
    todo = [int(x) for x in sys.argv[2:] if x.isdigit() and x not in have]
    n = 6 if who == "haiku" else 1
    for s in range(0, len(todo), n):
        part, t = todo[s : s + n], time.time()
        for _ in range(2):
            try:
                txt, use = (haiku if who == "haiku" else local)(question([L[o] for o in part]))
                ans = json.loads(re.search(r"\{.*\}", txt, re.S)[0])
                break
            except Exception as e:
                print("call failed:", type(e).__name__, str(e)[:150], flush=True)
                ans = None
        if ans is None:
            continue
        drop = 0
        for o in part:
            v = ans.get(str(o)) or (next(iter(ans.values())) if n == 1 and len(ans) == 1 else None)
            if isinstance(v, list):
                have[str(o)] = v
        f.write_text(json.dumps(have))
        with (root / f"read-{who}.jsonl").open("a") as h:
            h.write(json.dumps(dict(orders=part, got=sum(str(o) in have for o in part), use=use, seconds=round(time.time() - t, 1), why="rules did not reach the picture")) + "\n")
        print(part, use, flush=True)
