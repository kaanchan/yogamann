"""A whole practice as one smooth movement: key poses -> planted hands and feet -> frames.

    flow.py keys OUT.npz        find the way of the feet and solve the key poses together
    flow.py move OUT.npz        solve all frames; writes flow-seq.npz and flow.json (measures)

Hands and feet are pinned to places in the world (targets per row), not only to "the floor", so they cannot
slide from step to step. Joint angles are interpolated, never points in space.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import surya as SEQ
from angles import MAN
from body import Body, HI, INDEX, LO, NAMES, T, names_to_vec
from solve import SOFT, Solver

torch.set_num_threads(1)
LO, HI = LO.clone(), HI.clone()
for _n, _i in INDEX.items():  # human limits, narrower than those of the solver for single poses
    _k = MAN.get(_n.split("_", 1)[1] if _n[:2] in ("L_", "R_") else _n)
    if _k:
        LO[_i], HI[_i] = _k
_W = {"root_yaw": 4, "root_roll": 4, "spine_twist": 3, "spine_side": 3, "neck_twist": 4, "neck_side": 4, "wrist_dev": 2.5, "ankle_inv": 2, "hip_rot": 1.6,
      "knee_rot": 2.5, "arm_rot": 0.6, "wrist_pron": 0.6, "wrist_flex": 0.7}  # fmt: skip
SCALE = torch.tensor([_W.get(n, _W.get(n.split("_", 1)[1] if n[:2] in ("L_", "R_") else n, float(s))) for n, s in zip(NAMES, SOFT)], dtype=T) / 22.0
_L = torch.tensor([INDEX["R" + n[1:]] if n.startswith("L_") else INDEX["L" + n[1:]] if n.startswith("R_") else i for i, n in enumerate(NAMES)])
_S = torch.tensor([-1.0 if n in ("root_yaw", "root_roll", "spine_twist", "spine_side", "neck_twist", "neck_side") else 1.0 for n in NAMES])


_N = torch.tensor([INDEX["neck_side"], INDEX["neck_twist"]])


def even(a, root, sym):
    """Rows marked in sym become the same left and right (in place)."""
    a[sym] = (a[sym] + a[sym][:, _L] * _S) / 2
    root[sym, 0] = 0
    a[:, _N] = 0  # the head never tilts or turns aside in this practice


def ready(sol):
    """Adds the finger place and the natural heights of the resting places (from the standing body)."""
    b = sol.b
    sol.hand = flat_hands(sol)
    k, _ = b.sites["chin"]
    b.sites["chin"] = (k, torch.tensor([0, 1.496, 0.137], dtype=T) - b.J0k[k])  # the point of the chin; the old place was the lower lip
    a = torch.zeros(1, len(NAMES))
    G, P = b.fk(a, torch.zeros(1, 3))
    y0 = b.skin(G, P)[0, :, 1].min()
    h = {n: b.site(G, P, "L_" + n)[0] - torch.tensor([0, y0, 0]) for n in ("ball", "toes", "heel")}
    sol.h = {n: float(v[1]) for n, v in h.items()}
    sol.h.update(toes_z=float(h["toes"][2] - h["ball"][2]), heel_z=float(h["heel"][2] - h["ball"][2]))
    X, r, grp = b.capsules(P)
    sol.overlap(P)
    m = sol.mask.clone()
    n = len(grp)
    seen = {}
    part = []
    for g in grp:
        part.append(seen.get(g, 0))
        seen[g] = part[-1] + 1
    for i in range(n):
        for j in range(i + 1, n):
            pair = {grp[i], grp[j]}
            if "trunk" not in pair and "head" not in pair:
                sol.rr[i, j] *= 1.25  # limb beside limb: the full thickness
            if "trunk" in pair and len(pair) == 2:  # the far half of thigh and upper arm must stay out of the trunk
                limb = i if grp[j] == "trunk" else j
                if grp[limb].endswith(("thigh", "upperarm")) and part[limb] >= 2:
                    m[i, j] = True
                    if grp[limb].endswith("thigh"):  # the knee passes under the chest, not through it
                        sol.rr[i, j] *= 1.5
    sol.mask = m
    return sol


def flat_hands(sol):
    """Lays the thumb into the plane of the hand (GNM's rest thumb points out of it and would go through the floor)
    and adds three places under each hand. Changes the rest skin of the solver and of the full mesh alike.
    -> {place: (metres along the fingers, metres to the index side) from the middle of the three}"""
    from fit import _FULL, mesh

    b, r = sol.b, sol.b.rig
    mesh(sol, torch.zeros(len(NAMES)), torch.zeros(3))
    W = np.asarray(r.model.skinning_weights, float)
    W = W if W.shape[0] == len(_FULL["V"]) else W.T
    V, J, i = _FULL["V"].copy(), r.J0.double().numpy(), r.idx
    unit = lambda v: v / np.linalg.norm(v)  # noqa: E731
    out = {}
    for s, side in (("L", "left"), ("R", "right")):
        q = lambda n: J[i[f"{side}_hand_{n}"]]  # noqa: E731
        own = W.argmax(1)
        tip = {n: V[own == i[f"{side}_hand_{n}_3"]] for n in ("thumb", "index", "middle", "pinky")}
        along = unit(q("middle_3") - J[i[f"{side}_hand"]])
        normal = unit(np.cross(along, q("index_1") - q("pinky_1")))  # one of the two sides of the palm
        end = tip["thumb"].mean(0)
        if (end - q("index_1")) @ normal < 0:  # the thumb stands on the palm side
            normal = -normal
        way = end - q("thumb_1")
        t = np.arctan2(way @ normal, np.linalg.norm(way - (way @ normal) * normal)) * 0.92
        ax = unit(np.cross(way, normal))
        w = sum(W[:, i[f"{side}_hand_thumb_{n}"]] for n in (1, 2, 3))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        R = np.eye(3) - np.sin(t) * K + (1 - np.cos(t)) * K @ K
        rel = V - q("thumb_1")
        V += w[:, None] * (rel @ R.T - rel)
        place = lambda sel: (lambda X: X[np.argsort(X @ normal)[-6:]].mean(0))(V[sel])  # noqa: E731  # deepest skin on the palm side
        rough = (V - J[i[f"{side}_hand"]]) @ along
        p = {"hand_heel": place((own == i[f"{side}_hand"]) & (rough < 0.045)), "index_tip": place(own == i[f"{side}_hand_index_3"]),
             "pinky_tip": place(own == i[f"{side}_hand_pinky_3"]),
             "knuckles": place(np.isin(own, [i[f"{side}_hand_{q_}_1"] for q_ in ("index", "middle", "ring", "pinky")]))}  # fmt: skip
        p["knuckles"] += ((p["hand_heel"] - p["knuckles"]) @ (n_ := unit(np.cross(p["index_tip"] - p["hand_heel"], p["pinky_tip"] - p["hand_heel"])))) * n_  # into the plane
        mid = np.mean([p[z] for z in ("hand_heel", "index_tip", "pinky_tip")], 0)
        n = unit(np.cross(p["index_tip"] - p["hand_heel"], p["pinky_tip"] - p["hand_heel"]))
        f = unit((p["index_tip"] + p["pinky_tip"]) / 2 - p["hand_heel"])
        c = np.cross(n, f)
        c = c if c @ (p["index_tip"] - p["pinky_tip"]) > 0 else -c
        for name, v in p.items():
            part = f"{side}_hand" if name == "hand_heel" else f"{side}_hand_middle_1"
            b.sites[f"{s}_{name}"] = (b.pos[i[part]], torch.tensor(v - J[i[part]], dtype=T))
            out[name] = (float((v - mid) @ f), float((v - mid) @ c))
        deep = (V[own == i[f"{side}_hand_thumb_3"]] - mid) @ (n if n @ normal > 0 else -n)
        print(side, "thumb turned", round(float(np.degrees(t))), "deg, deepest", round(float(deep.max()) * 1000), "mm through the plane of the hand")
    _FULL["V"] = V
    b.V0 = torch.tensor(V[b.pick], dtype=T)
    return out


def foot_pins(sol, x, state, L):
    """-> {place: (xyz, weight)}"""
    h = sol.h
    if state == "front" or state == "flatback":
        z = 0.0 if state == "front" else -L
        w = 3.0 if state == "front" else 0.35
        return {"ball": ([x, h["ball"], z], 4.0), "toes": ([x, h["toes"], z + h["toes_z"]], 4.0), "heel": ([x, h["heel"], z + h["heel_z"]], w)}
    if state == "back":
        return {"ball": ([x, h["ball"], -L], 4.0), "toes": ([x, h["toes"], -L + h["toes_z"]], 4.0)}
    share, up = state
    return {"ball": ([x, h["ball"] + up, -L * share], 0.6)}


def pins_of(sol, key, L):
    name, step, _a, hands, lf, rf = key
    out = {}
    for s, x, f in (("L", 1, lf), ("R", -1, rf)):
        for n, v in foot_pins(sol, x * SEQ.FX, f, L).items():
            out[f"{s}_{n}"] = v
        for n, (along, across) in sol.hand.items():  # places of the flat hand: heel, knuckles, tips of index and little finger
            if n == "hand_heel" and name in SEQ.FINGERTIPS and hands == "floor":
                continue
            if hands == "floor":
                out[f"{s}_{n}"] = ([x * (SEQ.HX - across), 0.003, SEQ.HZ + along], 1.0)
            elif hands == "pray":  # palms together, fingers up and a little to the front, index side to the chest
                out[f"{s}_{n}"] = ([x * 0.002, SEQ.PY + along * 0.94 + across * 0.34, SEQ.PZ + along * 0.34 - across * 0.94], 1.0)
    for n in SEQ.FLOOR.get(name, []):
        out[n] = ([None, 0.006, None], 0.8)
    out.update(SEQ.NEAR.get(name, {}))
    if name == "prayer":  # upright: hips and shoulders over the ankles
        ankle = sol.h["heel_z"] + 0.05
        for s in "LR":
            out[f"{s}_hip"], out[f"{s}_shoulder"] = ([None, None, ankle + 0.03], 1.0), ([None, None, ankle], 1.0)
    return out


def pin_table(rows):
    """rows of {place: (xyz with None = free, weight)} -> {place: (target (B, 3), weight (B, 3))}"""
    names = sorted({n for r in rows for n in r})
    tab = {}
    for n in names:
        t, w = torch.zeros(len(rows), 3), torch.zeros(len(rows), 3)
        for i, r in enumerate(rows):
            if n in r:
                for k, v in enumerate(r[n][0]):
                    if v is not None:
                        t[i, k], w[i, k] = v, r[n][1]
        tab[n] = (t, w)
    return tab


def solve(sol, a0, root0, pins, steps, track=torch.ones(1), root_track=0.0, smooth=0.0, balance=None, straight=None, lr=1.2, pin=500.0, log=0, start=None, sym=None):
    a = (a0 if start is None else start).clone().clamp(LO, HI).requires_grad_()
    r0 = root0.clone()
    root = root0.clone().requires_grad_()
    opt = torch.optim.Adam([{"params": [a], "lr": lr}, {"params": [root], "lr": lr * 0.008}], betas=(0.85, 0.99))
    scale = SCALE
    pull = None
    for k in range(steps):
        if k in (int(steps * 0.65), int(steps * 0.88)):
            for g in opt.param_groups:
                g["lr"] *= 0.3
        opt.zero_grad()
        G, P = sol.b.fk(a, root)
        S = sol.b.skin(G, P)
        loss = (((a - a0) * scale).square().sum(1) * track).sum() * 0.02
        if root_track:
            loss = loss + (root - r0).square().sum() * root_track
        for n, (t, w) in pins.items():
            d = (sol.b.site(G, P, n) - t) * w.sqrt()
            q = d.square().sum(1)
            loss = loss + (q * pin + (q + 1e-7).sqrt() * 1.0).sum()
        loss = loss + torch.relu(-S[..., 1]).square().sum() * 150 + sol.overlap(P).square().sum() * 260
        if straight is not None:
            loss = loss + (a * straight).square().sum() * 2e-3
        if balance is not None and k >= steps // 3:
            com = sol.b.com(P)
            if k % 20 == 0 or pull is None:
                pull = sol.support_target(S.detach(), com.detach())
            loss = loss + ((com[:, [0, 2]] - pull).square().sum(1) * balance).sum() * 100
        if smooth:
            loss = loss + (a[2:] - 2 * a[1:-1] + a[:-2]).square().sum() * smooth * 1e-3 + (root[2:] - 2 * root[1:-1] + root[:-2]).square().sum() * smooth * 40
        loss.backward()
        opt.step()
        with torch.no_grad():
            if sym is not None:
                even(a, root, sym)
            a.clamp_(LO, HI)
        if log and k % log == 0:
            print(k, round(float(loss), 3), flush=True)
    return a.detach(), root.detach()


def errors(sol, a, root, pins):
    """per row: largest pin error in cm (weight >= 0.5), depth under the floor, overlap, balance"""
    from solve import support_gap

    with torch.no_grad():
        G, P = sol.b.fk(a, root)
        S, ov, com = sol.b.skin(G, P), sol.overlap(P), sol.b.com(P)
        e = {n: (((sol.b.site(G, P, n) - t) * (w >= 0.5)).norm(dim=1) * 100).numpy() for n, (t, w) in pins.items()}
    out = []
    for i in range(len(a)):
        n = max(e, key=lambda n: e[n][i])
        out.append(dict(pin_cm=round(float(e[n][i]), 1), at=n, floor_cm=round(-float(S[i, :, 1].min()) * 100, 1), overlap_cm=round(float(ov[i].max()) * 100, 1),
                        balance_cm=round(support_gap(S[i].numpy(), com[i].numpy())[0] * 100, 1)))  # fmt: skip
    return out


def solve_keys(sol, ways=(1.05, 1.15, 1.25, 1.35, 1.45), steps=700):
    ks = SEQ.keys()
    n = len(ks)
    a0 = torch.stack([names_to_vec(k[2]) for k in ks]).repeat(len(ways), 1)
    rows = [pins_of(sol, k, L) for L in ways for k in ks]
    pins = pin_table(rows)
    # start: put the body so that its pinned places are right on average
    with torch.no_grad():
        G, P = sol.b.fk(a0, torch.zeros(len(a0), 3))
        root = torch.zeros(len(a0), 3)
        for i, r in enumerate(rows):
            use = [(p, v[0]) for p, v in r.items() if None not in v[0]]
            root[i] = torch.stack([torch.tensor(v) - sol.b.site(G[i : i + 1], P[i : i + 1], p)[0] for p, v in use]).mean(0)
    st = torch.zeros(len(a0), len(NAMES))
    for i, k in enumerate(ks * len(ways)):
        for nme in SEQ.STRAIGHT.get(k[0], []):
            st[i, INDEX[nme]] = 1
    bal = torch.tensor([1.0 if k[1] in (1, 2, 3, 10, 11, 12) else 0.0 for k in ks] * len(ways))
    a, root = solve(sol, a0, root, pins, steps, balance=bal, straight=st, sym=torch.tensor([k[0] not in SEQ.UNEVEN for k in ks] * len(ways)), track=torch.tensor([SEQ.STIFF.get(k[0], 1.0) for k in ks] * len(ways)))
    err = errors(sol, a, root, pins)
    return ks, a.view(len(ways), n, -1), root.view(len(ways), n, 3), [err[i * n : (i + 1) * n] for i in range(len(ways))]


def main_keys(out):
    sol = ready(Solver(Body(fingers=True)))
    t = time.time()
    ways = (1.15,)
    ks, a, root, err = solve_keys(sol, ways)
    cost = []
    for i, L in enumerate(ways):
        c = sum(e["pin_cm"] + e["overlap_cm"] + max(0, e["floor_cm"]) for e, k in zip(err[i], ks) if k[1])
        cost.append(c)
        print("feet back", L, "cost", round(c, 1), "worst", max((e["pin_cm"], k[0], e["at"]) for e, k in zip(err[i], ks)))
    b = 0  # the cost is flat over the way (19.6 to 23.6 for 1.05 to 1.45 m); 1.14 m gives the mountain and the rider of the book
    for k, e in zip(ks, err[b]):
        print(k[1], k[0], e)
    np.savez(out, a=a[b].numpy(), root=root[b].numpy(), L=ways[b])
    print("seconds", round(time.time() - t))
    draw(sol, a[b], root[b], ks, str(out).replace(".npz", ".jpg"))


def draw(sol, a, root, ks, out, cols=6, n=330):
    import cv2

    from strip import shade, text

    ims = [text(shade(sol, a[i], root[i], yaw=-np.pi / 2 + 0.35, pitch=0.2, n=n), f"{i} step {k[1]} {k[0]}") for i, k in enumerate(ks)]
    ims += [np.full_like(ims[0], 255)] * (-len(ims) % cols)
    cv2.imwrite(out, np.vstack([np.hstack(ims[i : i + cols]) for i in range(0, len(ims), cols)]))


# ---- helper joints ----------------------------------------------------------------
# Skin between two bones that turn far against each other falls in (shoulders over the head, seat in the forward
# bend). A helper joint at the same place, turned half the way, carries the skin in between.
HALF = [(f"{s}_{c}", f"{s}_{p}" if p != "hips" else p) for s in ("left", "right") for c, p in (("arm", "shoulder"), ("elbow", "arm"), ("leg", "hips"), ("knee", "leg"))]
SIDE_OF = {"arm": ("spine_3", "spine_2", "neck"), "leg": ("spine_1",)}  # these count to the parent's side


def helpers(sol, A):
    """Joint transforms (T, K, 3, 4) -> (T, K + 8, 3, 4)"""
    from scipy.spatial.transform import Rotation

    b, i, out = sol.b, sol.b.rig.idx, [A]
    J = b.J0k.numpy()
    for c, p in HALF:
        kc, kp = b.pos[i[c]], b.pos[i[p]]
        Gp, Gc = A[:, kp, :, :3], A[:, kc, :, :3]
        way = Rotation.from_matrix(np.einsum("tji,tjk->tik", Gp, Gc)).as_rotvec()
        G = np.einsum("tij,tjk->tik", Gp, Rotation.from_rotvec(way / 2).as_matrix())
        P = A[:, kc, :, 3] + np.einsum("tij,j->ti", Gc, J[kc])
        out.append(np.concatenate([G, (P - np.einsum("tij,j->ti", G, J[kc]))[..., None]], -1)[:, None].astype(np.float32))
    return np.concatenate(out, 1)


def helper_weights(sol, W):
    b, i = sol.b, sol.b.rig.idx
    W = np.concatenate([W, np.zeros((len(W), len(HALF)))], 1)
    for n, (c, p) in enumerate(HALF):
        kc = b.pos[i[c]]
        kp = [b.pos[i[q]] for q in (p, *SIDE_OF.get(c.split("_")[1], ()))]
        wc, wp = W[:, kc].copy(), W[:, kp].sum(1)
        m = np.minimum(wc, wp) * 0.95
        W[:, kc] -= m
        W[:, kp] *= (1 - m / np.maximum(wp, 1e-9))[:, None]
        W[:, len(b.keep) + n] = 2 * m
    return W


# ---- the movement ----------------------------------------------------------------
KNOTS, FPS = 10, 30


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


def times(ks):
    """-> (time of every key: (arrive, leave)), total seconds"""
    out, t = [], 0.0
    steps = [i for i, k in enumerate(ks) if k[1]]
    for n, i in enumerate(steps):
        if n:
            sec, p = SEQ.MOVE[ks[i][1]], steps[n - 1]
            for j in range(p + 1, i):
                m = t + sec * (j - p) / (i - p)
                out.append((m, m))
            t += sec
        out.append((t, t + SEQ.HOLD))
        t += SEQ.HOLD
    return out, t


def reference(at, a, root, x):
    from scipy.interpolate import PchipInterpolator

    tt, vv = [], []
    for (s, e), v in zip(at, np.concatenate([a, root], 1)):
        for t in {s, e}:
            tt.append(t)
            vv.append(v)
    o = np.argsort(tt)
    y = PchipInterpolator(np.array(tt)[o], np.array(vv)[o])(np.clip(x, min(tt), max(tt)))
    return torch.tensor(y[:, :-3], dtype=T), torch.tensor(y[:, -3:], dtype=T)


def row_pins(sol, ks, at, L, x):
    """Places and weights at every time x: planted places keep weight 1 and one target; a foot in the air follows an arc."""
    steps = [i for i, k in enumerate(ks) if k[1]]
    P = {i: pins_of(sol, ks[i], L) for i in steps}
    rows = []
    for t in x:
        n = max(j for j, i in enumerate(steps) if at[i][0] <= t + 1e-9)
        i = steps[n]
        if t <= at[i][1] or n + 1 == len(steps):
            rows.append(dict(P[i]))
            continue
        q = steps[n + 1]
        u = (t - at[i][1]) / (at[q][0] - at[i][1])
        A, B, r = P[i], P[q], {}
        near = {"forehead": 0.5}
        for m in set(A) | set(B):
            if m in A and m in B:
                (pa, wa), (pb, wb) = A[m], B[m]
                same = all(c is None or d is None or abs(c - d) < 1e-6 for c, d in zip(pa, pb))
                if same:
                    r[m] = (pa, wa + (wb - wa) * float(ease(u)))
                elif m[2:] in ("ball", "toes", "heel"):
                    v = float(ease((u - 0.1) / 0.8))
                    p = [c + (d - c) * v for c, d in zip(pa, pb)]
                    p[1] += 0.11 * np.sin(np.pi * v) ** 1.0
                    air = np.sin(np.pi * v)
                    r[m] = (p, float(1 + 3.0 * (1 - air)) if m[2:] == "ball" else float((wa + (wb - wa) * v) * max(0.0, 1 - 2.5 * air)))
                else:  # hands from the floor to the chest and back never happen in one move
                    r[m] = (pa, wa * float(1 - ease(u / 0.25))) if u < 0.5 else (pb, wb * float(ease((u - 0.75) / 0.25)))
            elif m in A and m[2:] == "hand_heel" and ks[q][0] in SEQ.FINGERTIPS:  # palm flat on the way, up on the fingers when the chest rises
                r[m] = (A[m][0], A[m][1] * float(1 - ease((u - 0.55) / 0.35)))
            elif m in B and m[2:] == "hand_heel" and ks[i][0] in SEQ.FINGERTIPS:
                r[m] = (B[m][0], B[m][1] * float(ease(u / 0.35)))
            elif m in A:
                r[m] = (A[m][0], A[m][1] * float(1 - ease(u / near.get(m, 0.27))))
            else:
                r[m] = (B[m][0], B[m][1] * float(ease((u - 0.74) / 0.26)))
        rows.append({m: v for m, v in r.items() if v[1] > 1e-4})
    return rows


def even_rows(ks, at, x):
    """True where the pose and its neighbours are the same left and right."""
    out = np.ones(len(x), bool)
    for i, k in enumerate(ks):
        if k[0] in SEQ.UNEVEN:
            out &= ~((x > at[max(0, i - 1)][1] + 1e-6) & (x < at[min(len(ks) - 1, i + 1)][0] - 1e-6))
    return torch.tensor(out)


def main_move(out):
    from scipy.interpolate import CubicSpline

    sol = ready(Solver(Body(fingers=True)))
    d = np.load(out.parent / "keys.npz")
    ks, L = SEQ.keys(), float(d["L"])
    at, total = times(ks)
    t0 = time.time()
    x = np.arange(0, total + 1e-6, 1 / KNOTS)
    a0, r0 = reference(at, d["a"], d["root"], x)
    still = torch.tensor([1.0 if any(k[1] and s <= t <= e for k, (s, e) in zip(ks, at)) else 0.35 for t in x], dtype=T)
    a, r = solve(sol, a0, r0, pin_table(row_pins(sol, ks, at, L, x)), 260, sym=even_rows(ks, at, x), track=still, root_track=3.0, smooth=1.0, lr=0.8, log=60)
    print("knots", len(x), "seconds", round(time.time() - t0), flush=True)
    xs = np.arange(0, round(total * FPS)) / FPS
    af = torch.tensor(CubicSpline(x, a.numpy())(np.clip(xs, 0, x[-1])), dtype=T)
    rf = torch.tensor(CubicSpline(x, r.numpy())(np.clip(xs, 0, x[-1])), dtype=T)
    pins = pin_table(row_pins(sol, ks, at, L, xs))
    af, rf = solve(sol, af, rf, pins, 110, sym=even_rows(ks, at, xs), track=torch.full((len(xs),), 0.5), root_track=5.0, smooth=25.0, lr=0.15, pin=900.0, log=30)
    # the end is the beginning: the difference is spread over the last three seconds
    w = torch.tensor(ease((xs - xs[-1] + 3) / 3), dtype=T)[:, None]
    af, rf = af + w * (af[0] - af[-1]), rf + w * (rf[0] - rf[-1])
    print("frames", len(xs), "seconds", round(time.time() - t0), flush=True)
    from anim import transforms

    A = helpers(sol, transforms(sol, af, rf))
    e = errors(sol, af, rf, pins)
    keys = [dict(step=k[1], name=k[0], start=round(s * FPS), end=round(e_ * FPS)) for k, (s, e_) in zip(ks, at)]
    np.savez(out, A=A, a=af.numpy(), root=rf.numpy())
    out.with_suffix(".json").write_text(json.dumps(dict(fps=FPS, frames=len(xs), way=L, keys=keys)))
    for n in ("pin_cm", "floor_cm", "overlap_cm"):
        v = np.array([q[n] for q in e])
        i = int(v.argmax())
        print(n, "max", v.max(), "at frame", i, e[i]["at"] if n == "pin_cm" else "", "95 %", round(float(np.percentile(v, 95)), 2))
    sp = (af[1:] - af[:-1]).abs()
    i, j = divmod(int(sp.argmax()), sp.shape[1])
    print("largest turn between frames", round(float(sp.max()), 1), "deg", NAMES[j], "frame", i)
    G, P = sol.b.fk(af, rf)
    v = (P[1:] - P[:-1]).norm(dim=2) * 100
    i, j = divmod(int(v.argmax()), v.shape[1])
    acc = (P[2:] - 2 * P[1:-1] + P[:-2]).norm(dim=2) * 100
    i2, j2 = divmod(int(acc.argmax()), acc.shape[1])
    nm = [sol.b.rig.names[q] for q in sol.b.keep]
    print("largest joint step", round(float(v.max()), 2), "cm", nm[j], i, "| largest change of step", round(float(acc.max()), 2), "cm", nm[j2], i2)
    S = sol.b.skin(G, P)
    low = S[..., 1].argmin(1)
    from collections import Counter

    print("deepest part", Counter(sol.b.part[int(q)] for q, y in zip(low, S[..., 1].min(1).values) if y < -0.015).most_common(6))
    # pictures: halfway and step
    show = [i for q, k in enumerate(keys) if k["step"] for i in ([(keys[q]["start"] + keys[q]["end"]) // 2] if not q else [round(keys[p]["end"] + (k["start"] - keys[p]["end"]) * h) for p in [max(z for z in range(q) if keys[z]["step"])] for h in (0.25, 0.5, 0.75)] + [(k["start"] + k["end"]) // 2])]
    draw(sol, af[show], rf[show], [(f"f{i}", "") for i in show], str(out).replace(".npz", ".jpg"), cols=8, n=240)


if __name__ == "__main__":
    {"keys": main_keys, "move": main_move}[sys.argv[1]](Path(sys.argv[2]))
