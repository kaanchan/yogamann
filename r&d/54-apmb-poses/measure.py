"""Measures of a finished movement on the full skin of the dressed figure: measure.py flow/figure.npz flow/seq.npz

Planted hands and feet (cm they move while they should rest), depth in the floor, largest step and largest change of
step of any point between two frames, and points of one body part that lie inside another one (winding number).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

torch.set_num_threads(1)
EVERY = 15  # frames between two looks at the inside


def points(f, A, pick=slice(None)):
    V = torch.tensor(np.concatenate([f["V"], np.ones((len(f["V"]), 1))], 1)[pick], dtype=torch.float32)
    I, W = torch.tensor(f["I4"][pick].astype(np.int64)), torch.tensor(f["W4"][pick], dtype=torch.float32)
    M = (torch.tensor(A)[I] * W[..., None, None]).sum(1)
    return torch.einsum("nij,nj->ni", M, V)


def winding(P, X, F):
    """How often the closed skin (X, F) goes round each point of P: signed crossings of a ray to the top."""
    P, X = P.numpy().astype(np.float64), X.numpy().astype(np.float64)
    T = X[F.numpy()]
    lo, hi = T[..., [0, 2]].min(1), T[..., [0, 2]].max(1)
    top = T[..., 1].max(1)
    order = np.argsort(lo[:, 0])
    T, lo, hi, top = T[order], lo[order], hi[order], top[order]
    wide = (hi[:, 0] - lo[:, 0]).max()
    out = np.zeros(len(P))
    for n, (x, y, z) in enumerate(P + 1e-7):
        s = slice(np.searchsorted(lo[:, 0], x - wide), np.searchsorted(lo[:, 0], x))
        t = T[s][(hi[s, 0] >= x) & (lo[s, 1] <= z) & (hi[s, 1] >= z) & (top[s] > y)]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        e = lambda p, q: (q[:, 0] - p[:, 0]) * (z - p[:, 2]) - (q[:, 2] - p[:, 2]) * (x - p[:, 0])  # noqa: E731
        u, v, w = e(b, c), e(c, a), e(a, b)
        in_ = ((u > 0) & (v > 0) & (w > 0)) | ((u < 0) & (v < 0) & (w < 0))
        s_ = u + v + w
        s_[s_ == 0] = 1
        h = (u * a[:, 1] + v * b[:, 1] + w * c[:, 1]) / s_
        out[n] = np.sign(s_[in_ & (h > y)]).sum()
    return torch.tensor(out)


def planted(keys, frames):
    """[(what, side, first frame, last frame)] from the steps: hands 3 to 10, feet as the practice says."""
    s = {k["step"]: (k["start"], min(k["end"], frames - 1)) for k in keys if k["step"]}
    return [("hand", "L", s[3][0], s[10][1]), ("hand", "R", s[3][0], s[10][1]), ("toes", "R", s[4][0], s[9][1]), ("toes", "L", s[5][0], s[8][1]),
            ("foot", "L", 0, s[4][1]), ("foot", "R", 0, s[3][1]), ("foot", "L", s[9][0], frames - 1), ("foot", "R", s[10][0], frames - 1)]  # fmt: skip


def main(fig, seq):
    f, A = np.load(fig), np.load(seq)["A"]
    info = json.loads(Path(seq).with_suffix(".json").read_text())
    from body import Body

    b = Body(n_skin=10, fingers=True)
    from flow import HALF

    names = [b.rig.names[j] for j in b.keep] + [c for c, _ in HALF]
    own = np.array([names[i] for i in f["I4"][:, 0]])
    strong = f["W4"][:, 0] > 0.9
    n, res = len(A), {}
    for what, side, s, e in planted(info["keys"], n):
        long = "left" if side == "L" else "right"
        sel = np.flatnonzero(strong & np.isin(own, [f"{long}_hand_middle_1"] if what == "hand" else [f"{long}_toe_base"] if what == "toes" else [f"{long}_foot", f"{long}_toe_base"]))
        X = torch.stack([points(f, A[t], sel) for t in range(s, e + 1, 2)])
        d = (X - X.median(0).values).norm(dim=2) * 100
        flat = (X - X.median(0).values)[..., [0, 2]].norm(dim=2) * 100
        res[f"{what} {side} frames {s}-{e}"] = dict(largest_cm=round(float(d.max()), 2), along_the_floor_cm=round(float(flat.max()), 2), at_frame=s + 2 * int(d.max(1).values.argmax()), mean_cm=round(float(d.mean()), 2))
    pick = np.arange(0, len(own), 3)
    X = torch.stack([points(f, A[t], pick) for t in range(n)])
    X = torch.cat([X, X[:2]])  # also over the seam at the repeat
    step, acc = (X[1:] - X[:-1]).norm(dim=2) * 100, (X[2:] - 2 * X[1:-1] + X[:-2]).norm(dim=2) * 100
    low = -X[..., 1].min(1).values * 100
    for k, v in (("largest step of a point between frames, cm", step), ("largest change of that step, cm", acc)):
        i, j = divmod(int(v.argmax()), v.shape[1])
        res[k] = dict(value=round(float(v.max()), 2), at=own[pick[j]], frame=i)
    res["seam, cm"] = round(float(step[n - 1].max()), 3)
    res["deepest in the floor, cm"] = dict(value=round(float(low.max()), 2), frame=int(low.argmax()), mean=round(float(low.mean()), 2))
    # one part inside another
    F = torch.tensor(f["F"].astype(np.int64))
    ends = np.isin(own, [f"{s}_{p}" for s in ("left", "right") for p in ("hand", "hand_middle_1", "elbow", "knee", "foot", "toe_base")] + ["head"]) & strong
    limbs = np.isin(own, [f"{s}_{p}" for s in ("left", "right") for p in ("leg", "arm")]) & (f["W4"][:, 0] > 0.97)
    probe = np.flatnonzero(ends | limbs)[::14]
    V0N = torch.tensor(f["N"][probe])
    worst, rows = {}, []
    rest = np.tile(np.eye(3, 4, dtype=np.float32), (len(f["J"]), 1, 1))
    part = np.array([{"foot": "foot", "toe_base": "foot", "hand": "hand", "hand_middle_1": "hand"}.get(o.split("_", 1)[-1], o.split("_", 1)[-1]) + (o[0] if o[:4] in ("left", "righ") else "") for o in own])
    near = {"foot": ("knee",), "knee": ("foot", "leg"), "leg": ("knee", "hips", "1", "spine"), "hand": ("elbow",), "elbow": ("hand", "arm"), "arm": ("elbow", "shoulder", "3", "2")}

    def inside(A_):
        full = points(f, A_)
        G = torch.tensor(A_)[torch.tensor(f["I4"][probe, 0].astype(np.int64)), :, :3]
        return full, (winding(full[probe] + torch.einsum("nij,nj->ni", G, V0N) * 0.006, full, F).abs() > 0.5).numpy()

    always = inside(rest)[1]  # eyes, mouth, the knot of hair: inside already at rest
    for t in range(0, n, EVERY):
        full, bad = inside(A[t])
        bad = np.flatnonzero(bad & ~always)
        if not len(bad):
            continue
        G = torch.tensor(A[t])[torch.tensor(f["I4"][:, 0].astype(np.int64)), :, :3]
        N = torch.einsum("nij,nj->ni", G, torch.tensor(f["N"]))
        deep = 0.0
        for p in np.unique(part[probe[bad]]):  # how deep: the way out through the skin of the part it lies in
            mine = probe[bad[part[probe[bad]] == p]]
            skip = near.get(p[:-1], ())
            other = np.flatnonzero(part != p)
            d = torch.cdist(full[mine], full[other])
            v, i = d.min(1)
            behind = ((full[mine] - full[other][i]) * N[other][i]).sum(1) < 0  # really under that skin
            crease = np.isin(part[other[i.numpy()]], [s + p[-1] for s in skip]) | np.isin(own[other[i.numpy()]], {"leg": ["hips", "spine_1"], "arm": ["spine_3", "spine_2", "neck"], "hea": ["neck"]}.get(p[:-1], []))
            behind = behind & torch.tensor(~crease)  # the fold of a joint is not a fault
            if behind.any():
                x = float(v[behind].max()) * 100
                deep = max(deep, x)
                q = own[other[int(i[int((v * behind).argmax())])]]
                if x > worst.get(p, (0,))[0]:
                    worst[p] = (round(x, 1), t, str(q))
        if deep > 0.5:
            rows.append((t, round(deep, 1)))
    res["parts inside other parts"] = dict(points_looked_at=len(probe), frames_looked_at=len(range(0, n, EVERY)), frames_with=len(rows), worst_by_part={k: dict(depth_cm=v[0], frame=v[1], inside=v[2]) for k, v in worst.items()}, rows=rows)
    Path(seq).with_name("measure.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(k, v)


if __name__ == "__main__":
    main(*sys.argv[1:3])
