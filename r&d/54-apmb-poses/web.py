"""Puts figure, movement and step texts into the one page of the player.

    web.py pack flow/figure.npz flow/seq.npz flow/pack.json      (MSI) numbers only
    web.py page pack.json practices.json OUT.html [STILLS]       (laptop) adds the text from the book: local page only
"""
from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

import surya as SEQ

HERE = Path(__file__).resolve().parent
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()  # noqa: E731


def quats(R):
    """Rotation matrices (T, K, 3, 3) -> (x, y, z, w), without jumps of sign along the time."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat().reshape(*R.shape[:2], 4)
    s = np.sign((q[1:] * q[:-1]).sum(-1))
    s[s == 0] = 1
    q[1:] *= np.cumprod(s, 0)[..., None]
    return q


def breath_line(keys, frames):
    """0 = empty, 1 = full, per frame. The breath moves with the body and never stands quite still, except in step 6."""
    from flow import ease

    y, last = np.zeros(frames), 0.35
    steps = [k for k in keys if k["step"]]
    level = {"in": 0.93, "out": 0.06, "hold": 0.0, "normal": 0.35}
    for n, k in enumerate(steps):
        s, e, br = k["start"], k["end"], SEQ.BREATH[k["step"]]
        a = steps[n - 1]["end"] if n else 0
        i = np.arange(a, min(s, frames))
        goal = level[br]
        if len(i):
            y[i] = last + (goal - last) * ease((i - a) / (s - a))
        i = np.arange(s, min(e, frames))
        u = (i - s) / max(1, e - s)
        wave = {"in": 0.07, "out": -0.05, "hold": 0.0, "normal": 0.30 if n == 0 else 0.29}[br]
        y[i] = goal + wave * np.sin(np.pi * u) ** 2
        last = goal
    return y


def pack(fig, seq, out):
    f, d = np.load(fig), np.load(seq)
    info = json.loads(Path(seq).with_suffix(".json").read_text())
    A = d["A"].astype(np.float64)
    J = f["J"].astype(np.float64)
    P = A[..., 3] + np.einsum("tkij,kj->tki", A[..., :3], J)
    assert np.abs(P).max() < 3.2 and len(f["V"]) < 65536
    q8 = lambda x: np.clip(np.round(x * 127), -127, 127).astype(np.int8)  # noqa: E731
    W = np.round(f["W4"] * 255).astype(int)
    W[:, 0] += 255 - W.sum(1)
    M = f["M"]
    M4 = np.concatenate([q8(np.clip(M[:, :3] / 0.06, -1, 1)), q8(M[:, 3:4])], 1)
    E = np.stack([np.round(M[:, 4] * 255), M[:, 5] * 255], 1).astype(np.uint8)
    V1 = np.concatenate([f["V"], np.ones((len(f["V"]), 1))], 1)
    lo, hi, per = np.full(3, 9.0), np.full(3, -9.0), []
    for t in range(0, len(A), 6):
        m = np.einsum("nk,nkij->nij", f["W4"][::7], A[t][f["I4"][::7]])
        X = np.einsum("nij,nj->ni", m, V1[::7])
        lo, hi = np.minimum(lo, X.min(0)), np.maximum(hi, X.max(0))
        per.append([X[:, 1].max(), X[:, 2].min(), X[:, 2].max()])
    lo[1] = 0
    # a quiet frame for narrow screens: the room needed within 1.6 seconds around, then smoothed (round the seam too)
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    per = np.array(per)
    near = np.stack([maximum_filter1d(per[:, 0], 17, mode="wrap"), -maximum_filter1d(-per[:, 1], 17, mode="wrap"), maximum_filter1d(per[:, 2], 17, mode="wrap")], 1)
    near = gaussian_filter1d(near, 5, axis=0, mode="wrap")
    fps = info["fps"]
    steps = [dict(step=k["step"], start=k["start"] / fps, end=min(k["end"], info["frames"]) / fps, breath=SEQ.BREATH[k["step"]]) for k in info["keys"] if k["step"]]
    out = Path(out)
    out.write_text(json.dumps(dict(
        joints=len(J), frames=info["frames"], fps=fps, J=J.round(5).tolist(), q=b64(np.round(quats(A[..., :3]) * 32767).astype(np.int16)), p=b64(np.round(P * 10000).astype(np.int16)),
        breath=b64(np.round(np.clip(breath_line(info["keys"], info["frames"]), 0, 1) * 255).astype(np.uint8)), V=b64(np.round(f["V"] * 16000).astype(np.int16)),
        N=b64(np.concatenate([q8(f["N"]), np.zeros((len(M), 1), np.int8)], 1)), I=b64(f["I4"].astype(np.uint8)), W=b64(W.astype(np.uint8)), M=b64(M4), E=b64(E), F=b64(f["F"].astype(np.uint16)),
        eye=[float(f["eyes"][0, 0]), float(f["eyes"][0, 1]), float(f["eyes"][0, 2])], near=near.round(3).tolist(), box=[lo.round(3).tolist(), hi.round(3).tolist()], steps=steps)))  # fmt: skip
    print("box", lo.round(2), hi.round(2), "file", round(out.stat().st_size / 1e6, 2), "MB")


def texts(practices):
    """-> per step (name, English name, sentences), from the approved text; steps 8 to 12 stand inside position 7."""
    L = {p["order"]: p for p in json.loads(Path(practices).read_text(encoding="utf8"))}
    out = {}
    head = re.compile(r"^Position (\d+): (.+?) \((.+)\)")
    for o in range(82, 89):
        p = L[o]
        m = head.match(p["sub"])
        now = int(m[1])
        out[now] = [m[2], m[3], []]
        for s in p["how"]:
            if re.match(r"^Positions 13", s):
                break
            h = head.match(s)
            if h:
                now = int(h[1])
                out[now] = [h[2], h[3], []]
            else:
                out[now][2].append(s)
    assert sorted(out) == list(range(1, 13)), sorted(out)
    return out


def page(packed, practices, out, stills=None):
    d = json.loads(Path(packed).read_text())
    t = texts(practices)
    for s in d["steps"]:
        s["name"], s["eng"], s["text"] = t[s["step"]]
    d["stills"] = [base64.b64encode((Path(stills) / f"{i:02d}.jpg").read_bytes()).decode() for i in range(1, 13)] if stills else []
    html = (HERE / "player.html").read_text(encoding="utf8").replace("/*DATA*/", json.dumps(d, ensure_ascii=False).replace("</", "<\\/"))
    Path(out).write_text(html, encoding="utf8")
    print(out, round(len(html) / 1e6, 2), "MB")


if __name__ == "__main__":
    {"pack": pack, "page": page}[sys.argv[1]](*sys.argv[2:])
