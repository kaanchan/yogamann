"""One practice: key poses from the rules -> solved poses, compared with (and helped by) the book picture.

    python fit.py ORDER [ORDER ...]        writes work/NNN.json (pose, camera, scores, checks) and work/NNN.jpg

Two results are kept apart: "text" = pose from the instruction only (the picture gives the camera, nothing else);
"pic" = the 2D joints of the picture also pull at the pose. No model is asked here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import rules
from solve import SWAP, Solver, fit_camera, joint_match, names_to_vec, physical, picture_maps, picture_points, swap_cost
from body import NAMES, T

ROOT = Path(__file__).resolve().parent.parent
WORK, PANELS = ROOT / __import__("os").environ.get("OUT", "work"), ROOT / "panels"
TPL = [b for b in rules.BASE if b not in ("sit_lean",)]


def usable(panel):
    """A drawing of a body, not only a hand, a foot or a head."""
    return panel["upper"] or panel["conf"] >= 0.47 and (panel["legs"] >= 0.45 or panel["order"] == 62)


def template(name):
    s = rules.State(name)
    return dict(a=s.a, c=s.c, fam=s.fam)


def silhouette(sol, a, root, cam, size, shape, c):
    """Filled outline of the body in panel pixels, from the skin of the full mesh."""
    V, F = mesh(sol, a, root)
    q = project_like(sol, a, root, cam, V) * size + c
    m = np.zeros(shape, np.uint8)
    for t in np.round(q[F]).astype(np.int32):
        cv2.fillConvexPoly(m, t, 1)
    return m


_FULL = {}


def mesh(sol, a, root):
    """Full skin (V, 3) and quads; the same blend as the solver, on all points."""
    b = sol.b
    if not _FULL:
        m = b.rig.model
        W = np.asarray(m.skinning_weights, float)
        V = np.asarray(m.template_vertex_positions, float)
        W = W if W.shape[0] == len(V) else W.T
        lump = np.zeros((len(V), len(b.keep)))
        for j in range(W.shape[1]):
            k = j
            while k not in b.pos:
                k = b.rig.parents[k]
            lump[:, b.pos[k]] += W[:, j]
        names = [str(n) for n in m.vertex_group_names]
        inside = np.zeros(len(V), bool)
        for n in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue"):
            inside |= np.asarray(m.vertex_groups[names.index(n)]) > 0.5
        q = np.asarray(m.quads)
        _FULL.update(W=lump, V=V, F=q[~inside[q].any(1)])
    G, P = (x[0].double().numpy() for x in b.fk(a[None], root[None]))
    J = b.J0k.double().numpy()
    A = np.concatenate([G, (P - np.einsum("kij,kj->ki", G, J))[..., None]], -1)  # (K, 3, 4)
    M = np.einsum("nk,kij->nij", _FULL["W"], A)
    return np.einsum("nij,nj->ni", M[..., :3], _FULL["V"]) + M[..., 3], _FULL["F"]


def project_like(sol, a, root, cam, V):
    """Project V with the camera that was fitted on the joints (its middle is the middle of the joints)."""
    X = sol.b.coco(*sol.b.fk(a[None], root[None]))[0].double().numpy()
    y, p, s, tx, ty, ld = (float(v) for v in cam)
    q = V - X.mean(0)
    x1, z1 = np.cos(y) * q[:, 0] - np.sin(y) * q[:, 2], np.sin(y) * q[:, 0] + np.cos(y) * q[:, 2]
    y2, z2 = np.cos(p) * q[:, 1] - np.sin(p) * z1, np.sin(p) * q[:, 1] + np.cos(p) * z1
    D = np.exp(ld)
    f = np.exp(s) * D / np.maximum(D - z2, 0.5)
    return np.stack([x1 * f + tx, -y2 * f + ty], 1)


def outline_error(mask, gray, size):
    """Mean distance (in body sizes, at most 0.1) from the outline of the body to the nearest ink, both ways for the black shorts."""
    ink = (gray < 140).astype(np.uint8)
    d = cv2.distanceTransform(1 - ink, cv2.DIST_L2, 5)
    e = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    if not e.any():
        return 0.1
    return float(np.minimum(d[e] / size, 0.1).mean())


def overlay(gray, mask, q, sw):
    im = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    im[mask > 0] = (im[mask > 0] * 0.55 + np.array([200, 150, 60]) * 0.45).astype(np.uint8)
    for a, b in ((5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12), (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)):
        cv2.line(im, tuple(int(v) for v in q[a]), tuple(int(v) for v in q[b]), (0, 160, 0) if a % 2 and b % 2 else (0, 0, 230), 4)
    return im


def pack(sol, a, root, cam, sw, kp, w, contacts, gray, size, c):
    q = sol.project(sol.b.coco(*sol.b.fk(a[None], root[None])), cam[None])[0].numpy()
    k2, w2 = (kp[SWAP], w[SWAP]) if sw else (kp, w)
    hit, err = joint_match(q, k2, w2)
    mask = silhouette(sol, a, root, cam, size, gray.shape, c)
    chk = sol.check(a[None], root[None], contacts)[0]
    return dict(joints=round(hit, 3), err=round(err, 4), outline=round(outline_error(mask, gray, size), 4), check=chk, bad=physical(chk),
                a={n: round(float(v), 1) for n, v in zip(NAMES, a)}, root=[round(float(v), 4) for v in root], cam=[round(float(v), 4) for v in cam],
                swapped=sw, c=contacts), overlay(gray, mask, q * size + c, sw)  # fmt: skip


def fit_panel(sol, panel, key, cands, keep=5):
    """cands: [{"a", "c", "from"}] solved poses. -> (text result, picture result, pictures)"""
    gray = cv2.imread(str(PANELS / f"{key}.png"), cv2.IMREAD_GRAYSCALE)
    kp, w, size, c = picture_points(panel)
    img = None if panel["upper"] else picture_maps(gray, kp, w, size, c)
    A, R = torch.stack([k["av"] for k in cands]), torch.stack([k["rv"] for k in cands])
    ranked = fit_camera(sol, A, R, kp, w, scale=1.3 if panel["upper"] else 0.62)
    text, model = None, None
    for start in ("step", "model"):  # what the instruction alone gives, read by the rules and read by a model
        texts = [r for r in ranked if cands[r[1]]["from"].startswith(start)]
        if texts:
            _, k, sw, cam = texts[0]
            t = pack(sol, A[k], R[k], cam, sw, kp, w, cands[k]["c"], gray, size, c)
            t[0]["key"] = cands[k]["from"]
            text, model = (t, model) if start == "step" else (text, t)
    # starts for the second solve: the best few, not the same pose from the same side twice
    starts = []
    last = [n for n, k in enumerate(cands) if k["from"].startswith("step")][-2:] + [n for n, k in enumerate(cands) if k["from"].startswith("model")][-1:]
    for n in last:  # the latest steps of the instruction always get their chance
        starts.append(next(r for r in ranked if r[1] == n))
    keep += len(last)
    for r in ranked:
        if all((r[1], r[2]) != (s[1], s[2]) or abs(np.angle(np.exp(1j * float(r[3][0] - s[3][0])))) > 0.6 for s in starts):
            starts.append(r)
        if len(starts) == keep:
            break
    a0 = torch.stack([cands[r[1]]["a0"] for r in starts])
    con = [[(x, 1.0 if x[1] == "floor" else 0.6) for x in cands[r[1]]["c"]] for r in starts]
    # one run per side naming, because the target points differ
    best = []
    for sw in (False, True):
        ii = [i for i, r in enumerate(starts) if r[2] == sw]
        if not ii:
            continue
        k2, w2 = (kp[SWAP], w[SWAP]) if sw else (kp, w)
        tg = (torch.tensor(k2, dtype=T), torch.tensor(w2, dtype=T))
        a, root, cam = sol.run(a0[ii], [con[i] for i in ii], steps=280, kp=tg, cam=torch.stack([starts[i][3] for i in ii]),
                               root0=torch.stack([R[starts[i][1]] for i in ii]), free=1.1, img=img, even=0.03)  # fmt: skip
        with torch.no_grad():
            q = sol.project(sol.b.coco(*sol.b.fk(a, root)), cam).numpy()
        for n, i in enumerate(ii):
            cand = cands[starts[i][1]]
            hit, err = joint_match(q[n], k2, w2)
            chk = sol.check(a[n : n + 1], root[n : n + 1], cand["c"])[0]
            away = float(((a[n] - a0[i]) / 40).square().mean().sqrt())
            cost = err * 7 + 0.7 * (1 - hit) + 0.25 * len(physical(chk)) + 0.35 * away + sw * swap_cost(kp, w) + cand.get("late", 0) + (0.45 if cand["from"] == "template" else 0)
            if cand["from"] != "template" and hit >= 0.6:  # the instruction explains the picture: no need for a bare template
                cost -= 0.5
            best.append((cost, a[n], root[n], cam[n], sw, cand))
    best.sort(key=lambda b: b[0])
    cost, a, root, cam, sw, cand = best[0]
    pic = pack(sol, a, root, cam, sw, kp, w, cand["c"], gray, size, c)
    pic[0].update(key=cand["from"], template=cand.get("name"), cost=round(cost, 3))
    if model:
        pic[0]["model_text"] = dict(joints=model[0]["joints"], bad=model[0]["bad"], key=model[0]["key"])
        text = text or model
    return text, pic


def solve_states(sol, states, steps=220):
    if not states:
        return
    a0 = torch.stack([names_to_vec(s["a"]) for s in states])
    for i, s in enumerate(states):  # the book draws the final pose: an early step costs more than a late one
        s["late"] = 0.0 if s["from"] == "template" else 0.4 * (len(states) - 1 - i) / max(1, len(states) - 1)
    a, root, _ = sol.run(a0, [[(c, 1.0) for c in s["c"]] for s in states], steps=steps, upright=True)
    for i, s in enumerate(states):
        s.update(a0=a0[i], av=a[i], rv=root[i])


def practice(sol, p, panels, tpl, library=None, extra=None):
    t0 = time.time()
    r = rules.read(p, library)
    states = [dict(k, **{"from": f"step {k['i']}"}) for k in r["keys"]] + (extra or [])
    solve_states(sol, states)
    out = dict(order=p["order"], id=p["id"], name=p["name"], read=r["read"], unread=r["unread"], panels={}, keys=[
        dict(i=s.get("i"), src=s["from"], c=s["c"], breath=s.get("breath", ""), a={n: round(float(v), 1) for n, v in zip(NAMES, s["av"])}, root=s["rv"].tolist(),
             check=sol.check(s["av"][None], s["rv"][None], s["c"])[0]) for s in states])  # fmt: skip
    pics = []
    for key, panel in panels.items():
        if not usable(panel):
            continue
        use = [t for t in tpl if t["name"] in ("sit", "cross")] if panel["upper"] else tpl  # legs not drawn: take the seat from the text
        text, pic = fit_panel(sol, panel, key, states + use)
        out["panels"][key] = dict(conf=panel["conf"], text=text and text[0], pic=pic[0])
        pics.append((key, text and text[1], pic[1]))
    out["seconds"] = round(time.time() - t0, 1)
    return out, pics


def save(out, pics):
    WORK.mkdir(exist_ok=True)
    (WORK / f"{out['order']:03d}.json").write_text(json.dumps(out))
    for key, t, q in pics:
        cv2.imwrite(str(WORK / f"{key}.jpg"), np.hstack([t if t is not None else np.full_like(q, 255), q]))


if __name__ == "__main__":
    torch.set_num_threads(int(__import__("os").environ.get("THREADS", 2)))
    L = {p["order"]: p for p in json.load(open(ROOT / "code/practices.json", encoding="utf-8"))}
    P = json.load(open(PANELS / "panels.json"))
    sol = Solver()
    extra = {}
    if "--read" in sys.argv:  # key poses read by a model, see reader.py
        import reader

        who = json.loads(Path(sys.argv[sys.argv.index("--read") + 1]).read_text())
        for o, items in who.items():
            st, _ = reader.states(items)
            extra[int(o)] = [dict(k, breath=rules.breath(L[int(o)]["how"][k["i"]] if k["i"] < len(L[int(o)]["how"]) else "", L[int(o)]["breath"]), **{"from": f"model {n}"}) for n, k in enumerate(st)]
        L = {o: p for o, p in L.items() if o in extra}
    tpl = [dict(template(n), name=n, **{"from": "template"}) for n in TPL]
    solve_states(sol, tpl)
    todo = [int(x) for x in sys.argv[1:] if x.isdigit()]
    if "--share" in sys.argv:  # part w of n of the whole book; finished practices are skipped
        w, n = map(int, sys.argv[sys.argv.index("--share") + 1].split("/"))
        todo = [o for o in sorted(L) if o % n == w and any(v["order"] == o and usable(v) for v in P.values())]
        todo = [o for o in todo if not (WORK / f"{o:03d}.json").exists()]
    for o in todo:
        try:
            out, pics = practice(sol, L[o], {k: v for k, v in P.items() if v["order"] == o}, tpl, extra=extra.get(o))
            save(out, pics)
            print(o, L[o]["id"], out["seconds"], "s", {k: (v["text"] and (v["text"]["joints"], v["text"]["outline"]), v["pic"]["joints"], v["pic"]["outline"], v["pic"]["bad"], v["pic"]["key"], v["pic"]["template"]) for k, v in out["panels"].items()}, flush=True)
        except Exception as e:  # one bad practice must not stop the night; the log says which and why
            import traceback

            traceback.print_exc()
            print(o, "FAILED", type(e).__name__, e, flush=True)
