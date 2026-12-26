"""Where the figure looks in each of the 14 poses: gaze.py -> gaze.json (settings and angles only, no book text) and work/face/figure.npz

basis "text": the book says so in the sentence given; "suggested": the book says nothing for the position shown.
"""
import json
from pathlib import Path

import numpy as np

from face import D, DOWN, GAZE, NASAL, OUT, UP, Face

STILL = D.parent / "still"
# pose: (kind, what, lids, basis, sentence)
WANT = {
    "tadasana": ("front", 4.0, "open", "text", 6), "eka-pada-pranamasana": ("front", 0.0, "open", "text", 2), "dhanurasana": ("head", None, "open", "suggested", None),
    "bhujangasana": ("head", None, "open", "suggested", None), "trikonasana": ("joint", "left_hand_middle_2", "open", "text", 8), "paschimottanasana": ("head", None, "closed", "suggested", None),
    "sarvangasana": ("head", None, "closed", "text", 14), "sirsasana": ("head", None, "closed", "text", 23), "baka-dhyanasana": ("nose", None, "open", "text", 8),
    "bakasana": ("head", None, "open", "suggested", None), "natarajasana": ("joint", "left_hand_index_3", "open", "text", 7), "tandavasana": ("front", 0.0, "open", "text", 7),
    "parvatasana": ("head", None, "open", "suggested", None), "druta-utkatasana": ("head", None, "open", "suggested", None)}  # fmt: skip


def main():
    f, m = Face(), np.load(STILL / "_mesh.npz")
    names, J = [str(n) for n in m["names"]], m["J0"].astype(float) * 1000
    h, out = names.index("head"), {}
    for pose, (kind, what, lids, basis, no) in WANT.items():
        z = np.load(STILL / f"{pose}.npz")
        G, P = z["G"].astype(float), z["P"].astype(float) * 1000
        ang, off, need = {}, {}, {}
        for S, side in (("L", "left_eye"), ("R", "right_eye")):
            eye = P[h] + G[h] @ (f.eye[S] - J[h])
            if kind == "front":  # far away in front, so many degrees above the horizon
                d = G[h].T @ np.array([0, np.sin(np.radians(what)), np.cos(np.radians(what))])
            elif kind == "joint":
                d = G[h].T @ (P[names.index(what)] - eye)
            elif kind == "nose":
                d = f.nose + [0, 0, 1.0] - f.eye[S]
            else:
                d = np.array([0, 0, 1.0])
            ang[side] = f.aim(S, f.eye[S] + d)
            ax = f.turn(*ang[side])[:, 2]
            off[side] = round(float(np.degrees(np.arccos(np.clip(ax @ d / np.linalg.norm(d), -1, 1)))), 1)
            need[side] = [round(float(np.degrees(np.arctan2(d[0], d[2]))), 1), round(float(np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2])))), 1)]
        q = {}
        for side, (yaw, pitch) in ang.items():
            a, b = np.radians(yaw) / 2, np.radians(-pitch) / 2  # turn about Y, then about the eye's own X
            q[side] = [round(float(x), 5) for x in (np.cos(a) * np.sin(b), np.sin(a) * np.cos(b), -np.sin(a) * np.sin(b), np.cos(a) * np.cos(b))]
        yaw, pitch = np.mean(list(ang.values()), axis=0)
        if lids == "closed":
            w = {"closed": 1.0}
        elif kind == "nose":
            w = {"open_nose": 1.0}
        else:
            u, s = np.clip(pitch / (28.8 if pitch > 0 else 28.0), -1, 1), np.clip(yaw / 32, -1, 1)
            w = {"open_up" if u > 0 else "open_down": abs(u), "open_left" if s > 0 else "open_right": abs(s) * (1 - abs(u))}
            w = {k: round(float(v), 2) for k, v in w.items() if v > 0.02}
            w["open_ahead"] = round(1 - sum(w.values()), 2)
        out[pose] = dict(lids=lids, basis=basis, sentence=no, eyes_deg={k: [round(x, 1) for x in v] for k, v in ang.items()}, off_target_deg=off, q=q, shapes=w, mouth="neutral")
        print(pose, lids, "needs", need, "gets", out[pose]["eyes_deg"], "off", off, w)
    Path("gaze.json").write_text(json.dumps(dict(about="angles: [to the figure's left, up] in degrees, eye against head; q: the same as a quaternion x y z w against the parent joint (contract of mooladhara r&d/1581); shapes: weights of the shifts in figure.npz", limits=dict(nasal=NASAL, out=OUT, up=UP, down=DOWN), poses=out), indent=1))
    z, s = np.load(D / "in.npz"), np.load(D / "set.npz")
    n = len(z["Xall"])
    res = {}
    for k in s.files:
        d = np.zeros((n, 3), np.float32)
        a = z["pick"][f.keep]
        d[a[a >= 0]] = s[k][a >= 0] / 1000.0
        res[k] = d
    np.savez_compressed(D / "figure.npz", **res)


if __name__ == "__main__":
    main()
