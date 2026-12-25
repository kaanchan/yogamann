"""Movement of one practice: starting position -> instruction steps -> final pose -> held -> back.

The key poses come from fit.py. All frames are solved together (contacts hold, places on the floor do not
slide, neighbours stay close), at 8 a second, then interpolated to 24 a second.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from body import HI, LO, NAMES, T
from solve import Solver

FPS, SOLVE = 24, 8
LONG = 5  # at most this many key poses, so that a clip stays short


def vec(d):
    return torch.tensor([d[n] for n in NAMES], dtype=T)


def main_panel(rec):
    """The panel used for the still: the best finished one, else the best."""
    ps = [(len(v["pic"]["bad"]) > 0, -v["pic"]["joints"] + 10 * v["pic"]["outline"], k) for k, v in rec["panels"].items()]
    return min(ps)[2] if ps else None


def key_path(rec, panel):
    """-> [{"a", "root", "c", "breath"}], the last one is the final pose."""
    f = rec["panels"][panel]["pic"]
    end = vec(f["a"])
    keys = [dict(a=vec(k["a"]), root=torch.tensor(k["root"], dtype=T), c=k["c"], breath=k["breath"], i=k["i"]) for k in rec["keys"]]
    last = len(keys)
    if f["key"].startswith("step"):
        last = next((n for n, k in enumerate(keys) if f["key"] == f"step {k['i']}"), len(keys) - 1)
        br = keys[last]["breath"]
    elif keys:  # the final pose came from elsewhere: go as far as the nearest key pose
        last = int(torch.stack([(k["a"] - end).square().mean() for k in keys]).argmin())
        br = keys[last]["breath"]
    else:
        br = ""
    path = keys[: max(last, 1) if f["key"].startswith("step") else last + 1]
    path = [k for n, k in enumerate(path) if n == 0 or (k["a"] - path[n - 1]["a"]).abs().max() > 8]
    if len(path) > LONG - 1:  # keep the start and the latest steps
        path = path[:1] + path[-(LONG - 2):]
    if path and (path[-1]["a"] - end).abs().max() < 10 and len(path) > 1:
        path.pop()
    path.append(dict(a=end, root=torch.tensor(f["root"], dtype=T), c=f["c"], breath=br, i=-1))
    return path


def timeline(path):
    """-> rows [(key from, key to, share)], solved frames per second SOLVE; hold; back faster."""
    rows, marks = [], []
    n = len(path)

    def move(p, q, sec, label):
        m = max(3, round(sec * SOLVE))
        marks.append((len(rows), len(rows) + m, label))
        rows.extend((p, q, (1 - np.cos(np.pi * (i + 1) / m)) / 2) for i in range(m))

    def hold(k, sec, label):
        m = max(2, round(sec * SOLVE))
        marks.append((len(rows), len(rows) + m, label))
        rows.extend((k, k, 0.0) for _ in range(m))

    hold(0, 0.5, "")
    for k in range(1, n):
        big = float((path[k]["a"] - path[k - 1]["a"]).abs().max())
        move(k - 1, k, 0.9 + min(big, 160) / 130, path[k]["breath"])
        if k < n - 1:
            hold(k, 0.25, path[k]["breath"])
    hold(n - 1, 1.5, "normal")
    if n > 1:
        rev = {"in": "out", "out": "in"}.get(path[-1]["breath"], "")
        for k in range(n - 1, 0, -1):
            big = float((path[k]["a"] - path[k - 1]["a"]).abs().max())
            move(k, k - 1, 0.6 + min(big, 160) / 170, rev)
        hold(0, 0.4, "")
    return rows, marks


def solve(sol, path):
    rows, marks = timeline(path)
    # place the key poses so that shared floor contacts stay where they are, going back from the final pose
    roots = [k["root"].clone() for k in path]
    for k in range(len(path) - 2, -1, -1):
        A = torch.stack([path[k]["a"], path[k + 1]["a"]])
        G, P = sol.b.fk(A, torch.stack([roots[k], roots[k + 1]]))
        same = [c[0] for c in path[k]["c"] if c[1] == "floor" and any(d[0] == c[0] and d[1] == "floor" for d in path[k + 1]["c"])]
        if same:
            d = torch.stack([sol.b.site(G, P, s)[1] - sol.b.site(G, P, s)[0] for s in same]).mean(0)
        else:
            d = P[1].mean(0) - P[0].mean(0)
        roots[k][[0, 2]] += d[[0, 2]]
    a0 = torch.stack([path[p]["a"] * (1 - t) + path[q]["a"] * t for p, q, t in rows]).clamp(LO, HI)
    r0 = torch.stack([roots[p] * (1 - t) + roots[q] * t for p, q, t in rows])
    con = []
    for p, q, t in rows:
        cp, cq = {tuple(c): c for c in path[p]["c"]}, {tuple(c): c for c in path[q]["c"]}
        row = [(c, 1.0) for k, c in cp.items() if k in cq]
        row += [(c, float(max(0, 1 - 6 * t))) for k, c in cp.items() if k not in cq and t < 1 / 6]
        row += [(c, float(max(0, 6 * t - 5))) for k, c in cq.items() if k not in cp and t > 5 / 6]
        con.append(row or [(["seat", "seat", 9.0], 0.0)])
    end = len(path) - 1
    fix = torch.tensor([p == end and q == end for p, q, _ in rows])
    a, root, _ = sol.run(a0, con, steps=170, root0=r0, fix=fix, smooth=1.0, free=0.8, lr=0.8, slide=True)
    checks = sol.check(a, root, [])
    x = np.arange(len(rows)) / SOLVE
    n = int(x[-1] * FPS) + 1
    from scipy.interpolate import CubicSpline, PchipInterpolator

    xs = np.arange(n) / FPS
    af = torch.tensor(PchipInterpolator(x, a.numpy())(xs), dtype=T)
    rf = torch.tensor(CubicSpline(x, root.numpy())(xs), dtype=T)
    fine = sol.check(af, rf, [])
    speed = float((af[1:] - af[:-1]).abs().max()) * FPS
    q95 = lambda k: float(np.percentile([c[k] for c in fine], 95))  # noqa: E731
    score = dict(frames=n, seconds=round(n / FPS, 1), keys=len(path), floor_mm=round(q95("floor_mm")), hover_mm=round(q95("hover_mm")),
                 overlap_mm=round(q95("overlap_mm")), fastest_deg_s=round(speed), slide_mm=round(slide(sol, a, root, con) * 1000), breath=any(m[2] in ("in", "out", "hold") for m in marks))  # fmt: skip
    del checks
    bad = [n for n, x in (("floor", score["floor_mm"] > 30), ("hover", score["hover_mm"] > 25), ("limb through body", score["overlap_mm"] > 45),
                          ("too fast", speed > 420), ("contact slides", score["slide_mm"] > 60), ("no steps read", len(path) < 2)) if x]  # fmt: skip
    marks = [(round(s * FPS / SOLVE), round(e * FPS / SOLVE), m) for s, e, m in marks]
    return af, rf, marks, dict(score, bad=bad)


def slide(sol, a, root, con):
    """Longest way a resting place moves on the floor between two solved frames, 95th percentile."""
    G, P = sol.b.fk(a, root)
    d = []
    for i in range(len(con) - 1):
        now = {c[0] for c, w in con[i] if c[1] == "floor" and w == 1} & {c[0] for c, w in con[i + 1] if c[1] == "floor" and w == 1}
        for s in now:
            p = sol.b.site(G[i : i + 2], P[i : i + 2], s)
            d.append(float((p[1] - p[0])[[0, 2]].norm()))
    return float(np.percentile(d, 95)) if d else 0.0


def transforms(sol, a, root):
    G, P = sol.b.fk(a, root)
    J = sol.b.J0k
    return torch.cat([G, (P - torch.einsum("bkij,kj->bki", G, J))[..., None]], -1).numpy().astype(np.float32)


def view(cam):
    y, p, ld = cam[0], min(max(cam[1], 0.12), 0.7), cam[5]
    return np.array([y, p, float(np.exp(ld))])


def body_file(sol, out: Path):
    """The mesh once, for Blender: rest points, weights, faces, which faces are shorts."""
    from fit import _FULL, mesh

    mesh(sol, torch.zeros(len(NAMES)), torch.zeros(3))
    V, W, F = _FULL["V"], _FULL["W"], _FULL["F"]
    b, i = sol.b, sol.b.rig.idx
    J = b.J0k.double().numpy()
    hip, knee = J[b.pos[i["left_leg"]]], J[b.pos[i["left_knee"]]]
    low, high = hip[1] + 0.45 * (knee[1] - hip[1]), hip[1] + 0.10
    arm = W[:, [b.pos[i[f"{s}_{n}"]] for s in ("left", "right") for n in ("arm", "elbow", "hand")]].sum(1) > 0.3
    dark = np.where(arm, -0.05, np.minimum(V[:, 1] - low, high - V[:, 1]))
    np.savez(out, V0=V.astype(np.float32), W=W.astype(np.float32), F=F.astype(np.int32), dark=dark.astype(np.float32))


if __name__ == "__main__":  # anim.py ORDER ... | --share w/n
    root = Path(__file__).resolve().parent.parent
    seq = root / "seq"
    seq.mkdir(exist_ok=True)
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", 1)))
    sol = Solver()
    if not (root / "body.npz").exists():
        body_file(sol, root / "body.npz")
    todo = [int(x) for x in sys.argv[1:] if x.isdigit()]
    if "--share" in sys.argv:
        w, n = map(int, sys.argv[sys.argv.index("--share") + 1].split("/"))
        todo = [int(f.stem) for f in sorted((root / "work").glob("???.json")) if int(f.stem) % n == w]
        todo = [o for o in todo if not (seq / f"{o:03d}.json").exists()]
    for o in todo:
        try:
            rec = json.loads((root / f"work/{o:03d}.json").read_text())
            k = main_panel(rec)
            if not k:
                continue
            f = rec["panels"][k]["pic"]
            a, r = vec(f["a"])[None], torch.tensor(f["root"], dtype=T)[None]
            S = sol.b.skin(*sol.b.fk(a, r))[0].numpy()
            np.savez(seq / f"{o:03d}-still.npz", A=transforms(sol, a, r), view=view(f["cam"]), box=np.stack([S.min(0), S.max(0)]))
            af, rf, marks, score = solve(sol, key_path(rec, k))
            S = torch.cat([sol.b.skin(*sol.b.fk(af[i : i + 40], rf[i : i + 40])) for i in range(0, len(af), 40)]).numpy()
            np.savez(seq / f"{o:03d}-move.npz", A=transforms(sol, af, rf), view=view(f["cam"]), box=np.stack([S.min((0, 1)), S.max((0, 1))]))
            (seq / f"{o:03d}.json").write_text(json.dumps(dict(order=o, panel=k, marks=marks, tag=__import__("os").environ.get("TAG", "r1"), **score)))
            print(o, rec["id"], k, score, flush=True)
        except Exception as e:  # logged with the practice; the others go on
            import traceback

            traceback.print_exc()
            print(o, "FAILED", type(e).__name__, e, flush=True)
