"""The private page of the face: facepage.py   (laptop; after face.py). Shapes go into face.js beside the page, nothing of them into git."""
import base64
import json
import subprocess
import sys
import time

import numpy as np

from face import D, Face
from publish import HUB, MODULE

OUT = HUB / "reports/tonight/yogamann/gnm/face"
SAY = {"ahead": "Both eyes look straight ahead.", "nose": "Both eyes meet at the tip of the nose.", "brow": "The eyes turn in and up and meet 2 cm in front of the point between the eyebrows. On the skin itself no eyes can meet.",
       "up": "The eyes look 29 degrees up, the head stays still.", "down": "The eyes look 35 degrees down, the upper lid follows.", "left": "The eyes look to the figure's left, the head stays still.", "right": "The eyes look to the figure's right, the head stays still."}  # fmt: skip
QUESTIONS = [
    dict(id="q-half", ask="Is this the right look for half-closed eyes?", why="The lids stand 4 mm apart; wide open is 8 to 9 mm.", options=["Good", "More open", "More closed"], recommend="Good"),
    dict(id="q-brow", ask="Is this gaze between the eyebrows right?", why="Real eyes cannot meet on the skin itself. Here they meet 2 cm in front of it.", options=["Good", "Turn in less", "Turn in more"], recommend="Good"),
    dict(id="q-tongue", ask="Is the tongue out like this right for simhasana?", why="Mouth wide open, the tongue stretched out and down.", options=["Good", "Further out", "Leave it out"], recommend="Good")]  # fmt: skip


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main():
    f, z, s = Face(), np.load(D / "in.npz"), np.load(D / "set.npz")
    rep = json.loads((D / "measure.json").read_text())
    n0, nk = len(z["X"]), len(f.keep)
    fig = z["pick"][f.keep]  # the point of the dressed figure, -1 for teeth and tongue, which the figure leaves out
    X = np.concatenate([np.where((fig >= 0)[:, None], z["Xall"][np.maximum(fig, 0)] * 1000.0, f.X), z["Xall"][n0:] * 1000.0])
    far = np.tile([-1.0, -1, -1, 0, 0, 0], (nk, 1))
    M = np.concatenate([np.where((fig >= 0)[:, None], z["M"][np.maximum(fig, 0)], far), z["M"][n0:]])
    of = np.r_[np.arange(nk), np.full(len(X) - nk, -2)]  # row in the head's arrays, -2 = knot of hair
    K = z["Fall"][(z["Fall"] >= n0).all(1)] - n0 + nk
    Fr = np.concatenate([f.quads[:, [0, 1, 2]], f.quads[:, [0, 2, 3]], K])
    kind = np.zeros(len(X), int)
    for k, n in ((6, "mouth_sock"), (4, "gums"), (3, "teeth"), (5, "tongue")):
        kind[:nk][f.g[n]] = k
    for k, S in ((1, "L"), (2, "R")):
        kind[:nk][f.on[S]] = k
    drop = np.zeros(len(X), bool)
    drop[:nk] = f.g["eye_interiors"] | np.isin(np.arange(nk), list(f.pocket))
    ok = (X[:, 1] > 1335) & ~drop & (np.abs(X[:, 0]) < 330)
    T = Fr[ok[Fr].all(1)]
    used = np.unique(T)
    new = np.full(len(X), -1)
    new[used] = np.arange(len(used))
    T, X, M, kind, of = new[T], X[used], M[used], kind[used], of[used]
    lash, lip = np.zeros(len(f.keep)), f.g["upper_lip"] | f.g["lower_lip"]
    for S in "LR":
        lash[f.rim[S]["up"]] = 1
    A = np.stack([np.clip(M[:, 0] / 0.06, -1, 1), np.clip(M[:, 2] / 0.06, -1, 1), np.where(of >= 0, lip[np.maximum(of, 0)], 0), np.where(of >= 0, lash[np.maximum(of, 0)], 0)], 1)
    k = 32000 / np.abs(X).max()
    sh = {}
    for name in s.files:
        d = np.where((of >= 0)[:, None], s[name][np.maximum(of, 0)], 0)
        d[(kind == 1) | (kind == 2)] = 0
        i = np.flatnonzero(np.abs(d).max(1) > 0.02)
        sh[name] = dict(i=b64(i.astype(np.uint16)), d=b64(np.round(d[i] * 100).astype(np.int16)))
    lips = f.X[lip]
    data = dict(k=k, X=b64(np.round(X * k).astype(np.int16)), F=b64(T.astype(np.uint16)), K=b64(kind.astype(np.uint8)), M=b64(np.round(A * 127).astype(np.int8)), S=sh, eye=[f.eye["L"].tolist(), f.eye["R"].tolist()], lipz=float(lips[:, 2].max()),
                home=[0, float(f.eye["L"][1] - 12), float(f.eye["L"][2] - 55)], gaze={g: dict(L=rep[g]["angles"]["L"], R=rep[g]["angles"]["R"], say=SAY[g]) for g in SAY})  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "face.js").write_text("window.FACE=" + json.dumps(data))
    t = open("face.html", encoding="utf8").read().replace("/*STAMP*/", str(int(time.time())))
    (OUT / "index.html").write_text(t, encoding="utf8")
    opt = dict(title="Eyes and face of the figure", questions=QUESTIONS, where="Claude's inbox on this computer", sink=True)
    subprocess.run([sys.executable, str(MODULE), "embed", str(OUT / "index.html"), "--page", "review-face-3d", "--options", json.dumps(opt)], check=True)
    print(len(X), "points", len(T), "triangles", round((OUT / "face.js").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
