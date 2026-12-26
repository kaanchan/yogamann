"""The page of poses to turn: turnpage.py STILL_DIR OUT_DIR [NAME ...]   (laptop; the page holds book text and stays local)

Writes OUT/apmb/mesh.js, OUT/apmb/<pose>.js, the book's picture and OUT/index.html without the feedback panel.
"""
from __future__ import annotations

import base64
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path("D:/projects-data/yogamann/apmb-poses")
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()  # noqa: E731
q8 = lambda x: np.clip(np.round(x * 127), -127, 127).astype(np.int8)  # noqa: E731


def free(V, F, focus, d, start, reach=3.0):
    """Is the way from the focus out to the camera free?"""
    a, e1, e2 = V[F[:, 0]], V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]
    o = focus + d * start
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    ok = abs(det) > 1e-12
    f = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - a
    u = f * (s * h).sum(1)
    q = np.cross(s, e1)
    v, t = f * (q @ d), f * (e2 * q).sum(1)
    return not bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < reach)).any())


def close_ups(d, names, F):
    V, P, G = d["V"].astype(float), dict(zip(names, d["P"].astype(float))), dict(zip(names, d["G"].astype(float)))
    body = (P["hips"] + P["neck"]) / 2
    wish = {"face": (P["head"] + G["head"] @ [0, 0.05, 0.05], G["head"] @ [0.25, 0.0, 1.0], 0.17)}
    for s in ("left", "right"):
        mid = (P[f"{s}_hand"] + P[f"{s}_hand_middle_2"]) / 2
        wish[f"{s} hand"] = (mid, mid - body + [0, 0.15, 0.1], 0.14)
        foot = (P[f"{s}_foot"] + P[f"{s}_toe_base"]) / 2
        wish[f"{s} foot"] = (foot, G[f"{s}_foot"] @ [0.3 if s == "left" else -0.3, 0.7, 0.9], 0.18)
    ring = [np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]) for p in np.radians([5, 25, 50, 75]) for y in np.radians(range(0, 360, 24))]
    out = {}
    for n, (at, w, r) in wish.items():
        w = np.array([w[0], max(w[1], 0.02), w[2]])
        w /= np.linalg.norm(w)
        best = next((c for c in [w, *sorted(ring, key=lambda c: -c @ w)] if free(V, F, at, c, 0.09)), w)
        out[n] = dict(at=np.round(at, 3).tolist(), yaw=round(float(np.degrees(np.arctan2(best[0], best[2]))), 1), pitch=round(float(np.degrees(np.arcsin(best[1]))), 1), r=r)
    return out


def main(src, out, *only):
    from asanas import PAGE  # what the page says about each pose

    src, out = Path(src), Path(out)
    (out / "apmb").mkdir(parents=True, exist_ok=True)
    m = np.load(src / "_mesh.npz")
    M = m["M"]
    i16 = lambda V: np.round(np.clip(V * 14000, -32767, 32767)).astype(np.int16)  # noqa: E731
    mesh = dict(F=b64(m["F"].astype(np.uint16)), V=b64(i16(m["V"])), M=b64(np.concatenate([q8(np.clip(M[:, :3] / 0.06, -1, 1)), q8(M[:, 3:4])], 1)),
                E=b64(np.stack([np.round(M[:, 4] * 255), M[:, 5] * 255], 1).astype(np.uint8)))  # fmt: skip
    (out / "apmb/mesh.js").write_text("ASANA.mesh(" + json.dumps(mesh) + ")")
    book = {p["order"]: p for p in json.loads((DATA / "practices.json").read_text(encoding="utf8"))}
    names, poses = [str(n) for n in m["names"]], []
    weight = json.loads((src / "_balance.json").read_text()) if (src / "_balance.json").exists() else {}

    def figure(key):
        d = np.load(src / f"{key}.npz")
        o = dict(V=b64(i16(d["V"])), N=b64(np.concatenate([q8(d["N"]), np.zeros((len(M), 1), np.int8)], 1)), P=d["P"].round(3).tolist(), views=close_ups(d, names, m["F"]))
        (out / f"apmb/{key}.js").write_text(f"ASANA.pose({json.dumps(key)},{json.dumps(o)})")

    for key, g in PAGE.items():
        if not (src / f"{key}.npz").exists() or (only and key not in only):
            continue
        figure(key)
        free = f"{key}_free"
        other = (src / f"{free}.npz").exists() and weight.get(free, 9) < 0
        if other:
            figure(free)
        p = book[g["order"]]
        head, _, eng = p["sub"].partition(" (")
        lines = p[g.get("field", "how")]
        a, b = g.get("range", (1, len(lines)))
        text = [[int(n in g["shows"]), lines[n - 1]] for n in range(a, b + 1)]
        img = None
        if g.get("panel"):
            from PIL import Image

            im = Image.open(DATA / "panels" / g["panel"]).convert("L")
            if g.get("crop"):
                x0, y0, x1, y1 = g["crop"]
                im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
            img = f"{key}.png"
            im.thumbnail((620, 620))
            im.save(out / "apmb" / img, optimize=True)
        poses.append(dict(key=key, name=head, eng=eng.rstrip(")"), page=g["page"], yaw=g["yaw"], pitch=g.get("pitch", 8), face=g.get("face", 0), shade=g.get("shade", 1), mat=g.get("mat", "z"), text=text, seen=g.get("seen", []), img=img, cm=weight.get(key), free=weight.get(free) if other else None))
    from asanas import ALIAS

    data = dict(poses=poses, alias=ALIAS, joints=names, eye=[float(v) for v in m["eyes"][0]], stamp=str(int(time.time())))
    html = (HERE / "turn.html").read_text(encoding="utf8").replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    (out / "index.html").write_text(html, encoding="utf8")
    print(out / "index.html", len(poses), "poses")


if __name__ == "__main__":
    main(*sys.argv[1:])
