"""One pose of the book as an exact still: named angles, all ten fingers and the dressed skin solved together.

    still.py NAME ...        solves poses of asanas.py -> still/NAME.npz (dressed points) and still/NAME.json (measures)
    still.py NAME_book ...   the same with the book's picture as a further goal (hub r&d/1595: likeness.py goal -> goal.json, private)
    still.py NAME_skin ...   a pose that is solved already, only its finished skin anew (after a change of shoulder.py or settle)

The solver sees the skin itself, part against part (palm, every finger, foot, thigh, trunk ...), so a hand can close round
an ankle and a sole can rest on a thigh without sinking in. After each round the finished skin (softened joints, clothes)
is put back into the solver as its new rest shape: what is solved is what is drawn.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from angles import MAN
from body import HI, INDEX, LO, NAMES, T, Body, names_to_vec
from flow import SCALE
from rig import rot

torch.set_num_threads(2)
FINGERS = ("index", "middle", "ring", "pinky")
SIDES = (("L", "left", 1.0), ("R", "right", -1.0))
HAND = {}  # name: (low, high) in degrees
for _s, _, _ in SIDES:
    for _f in FINGERS:
        HAND.update({f"{_s}_{_f}_spread": (-24, 24), f"{_s}_{_f}_1": (-30, 92), f"{_s}_{_f}_2": (-2, 105), f"{_s}_{_f}_3": (-2, 75)})
    HAND.update({f"{_s}_thumb_y": (-50, 70), f"{_s}_thumb_x": (-35, 45), f"{_s}_thumb_z": (-30, 50), f"{_s}_thumb_bend": (-10, 70)})
ALL = NAMES + list(HAND)
HANDPARTS = {*FINGERS, "thumb", "palm"}
AT = {n: i for i, n in enumerate(ALL)}
HANDS = {  # curl of the three joints, spread, thumb (y, x, z, bend); after r&d/53 refine.py
    "relaxed": (16, 24, 14, -2, (5, 5, 0, 12)), "flat": (0, 2, 1, 0, (-40, 0, 0, 0)), "straight": (0, 2, 1, -2, (-20, 0, 0, 0)),
    "grip": (28, 30, 20, 0, (35, 15, 10, 15)), "lace": (-15, 40, 25, 10, (0, 5, 5, 20)), "clasp": (30, 45, 30, 8, (0, 5, 5, 20)), "chin": (10, 16, 10, 0, (24, 14, 0, 28)), "head": (30, 30, 15, 2, (-10, 0, 0, 10))}  # fmt: skip
OUTER = {f"{_l}_{c}": (f"{_s}_{p}", r) for _s, _l, _ in SIDES for c, p, r in (("knee", "thigh", 0.10), ("elbow", "upperarm", 0.07), ("leg", "trunk", 0.15), ("arm", "trunk", 0.13), ("hand", "forearm", 0.05), ("foot", "shin", 0.09))}


def rest_shape(b):
    """The template skin, before any clothes; figure.py draws the closed lids."""
    from fit import _FULL, mesh
    class S:
        pass

    s = S()
    s.b = b
    mesh(s, torch.zeros(len(NAMES)), torch.zeros(3))
    return s, _FULL["V"].copy()


class Skin:
    def __init__(self):
        import figure
        from refine import Softener, toes
        from shoulder import Shoulder

        b = self.b = Body(n_skin=10, fingers=True)
        r = self.r = b.rig
        s, V = rest_shape(b)
        self.fig = f = figure.build(s)
        W = np.asarray(r.model.skinning_weights, float)
        self.Wall = W if W.shape[0] == len(V) else W.T
        lump = np.zeros((len(V), len(b.keep)))
        for j in range(self.Wall.shape[1]):
            lump[:, b.home(j)] += self.Wall[:, j]
        self.rest = figure.slim(V, lump, b, r.idx, r.J0.double().numpy())
        self.n0 = int((f["pick"] < len(V)).sum())
        self.pick = f["pick"][: self.n0]
        self.F = f["F"]
        N = figure.normals(self.rest, self._tri())
        self.off = ((f["V"][: self.n0] - self.rest[self.pick]) * N[self.pick]).sum(1)  # how far clothes and hair stand out
        self.knot = f["V"][self.n0:] - r.J0[r.idx["head"]].double().numpy()
        self.soft, self.toes = Softener(r), toes()
        for S in ("left", "right"):  # the shoulder has its own way (shoulder.py)
            self.soft.rounder.blend.pop(r.idx[f"{S}_arm"], None)
        self.whole = Shoulder(self.rest, self._tri(), r.J0.double().numpy(), r.names)
        self.J0, self.Z = r.J0.to(T), r.Z.to(T)
        self._plan()
        self._parts()
        self.set_rest(f["V"][: self.n0], f["N"][: self.n0])

    def _tri(self):
        q = np.asarray(self.r.model.quads)
        return np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])

    # ---- joints -------------------------------------------------------------------
    def _plan(self):
        r, K = self.r, len(self.r.names)
        t = {"hips": [(1, "root_yaw", 1), (0, "root_pitch", 1), (2, "root_roll", 1)]}
        for n, q in zip(("spine_1", "spine_2", "spine_3"), (0.28, 0.34, 0.38)):
            t[n] = [(1, "spine_twist", q), (0, "spine_flex", q), (2, "spine_side", -q)]
        for n in ("neck", "head"):
            t[n] = [(1, "neck_twist", 0.5), (0, "neck_flex", 0.5), (2, "neck_side", -0.5)]
        for S, side, x in SIDES:
            t[f"{side}_leg"] = [(0, f"{S}_hip_flex", -1), (2, f"{S}_hip_abd", x), (1, f"{S}_hip_rot", x)]
            t[f"{side}_knee"] = [(0, f"{S}_knee_flex", 1), (1, f"{S}_knee_rot", x)]
            t[f"{side}_foot"] = [(0, f"{S}_ankle_point", 1), (2, f"{S}_ankle_inv", x)]
            t[f"{side}_toe_base"] = [(0, f"{S}_toe_flex", 1)]
            t[f"{side}_shoulder"] = [(2, f"{S}_clav_up", x), (1, f"{S}_clav_fwd", -x)]
            t[f"{side}_arm"] = [(0, f"{S}_arm_flex", -1), (2, f"{S}_arm_abd", x), (1, f"{S}_arm_rot", x)]
            t[f"{side}_elbow"] = [(0, f"{S}_elbow_flex", -1)]
            t[f"{side}_hand"] = [(1, f"{S}_wrist_pron", -x), (2, f"{S}_wrist_flex", -x), (0, f"{S}_wrist_dev", -1)]
            for i, f in enumerate(FINGERS):
                t[f"{side}_hand_{f}_1"] = [(0, f"{S}_{f}_spread", -1.0), (2, f"{S}_{f}_1", -x)]  # + toward the index side
                t[f"{side}_hand_{f}_2"] = [(2, f"{S}_{f}_2", -x)]
                t[f"{side}_hand_{f}_3"] = [(2, f"{S}_{f}_3", -x)]
            t[f"{side}_hand_thumb_1"] = [(1, f"{S}_thumb_y", -x), (0, f"{S}_thumb_x", 1), (2, f"{S}_thumb_z", -x)]
            t[f"{side}_hand_thumb_2"] = [(0, f"{S}_thumb_bend", 0.45), (2, f"{S}_thumb_bend", -x * 0.4)]
            t[f"{side}_hand_thumb_3"] = [(0, f"{S}_thumb_bend", 0.75), (2, f"{S}_thumb_bend", -x * 0.6)]
        M = torch.zeros(K, 3, len(ALL))
        ax = torch.zeros(K, 3, dtype=torch.long)
        for k, n in enumerate(r.names):
            for i, (a, name, c) in enumerate(t.get(n, [])):
                M[k, i, AT[name]] = c * np.pi / 180
                ax[k, i] = a
        E1, E2 = torch.zeros(K, 3, 3, 3), torch.zeros(K, 3, 3, 3)
        for k in range(K):
            for i in range(3):
                X = torch.zeros(3, 3)
                u, v = (int(ax[k, i]) + 1) % 3, (int(ax[k, i]) + 2) % 3
                X[u, v], X[v, u] = -1, 1
                E1[k, i], E2[k, i] = X, X @ X
        Z = self.Z
        Zp = torch.stack([Z[p] if p >= 0 else torch.eye(3) for p in r.parents])
        fix = torch.stack([torch.eye(3) if n.endswith("_eye") else z.T for n, z in zip(r.names, Zp)])
        Zz = torch.stack([torch.eye(3) if n.endswith("_eye") else z for n, z in zip(r.names, Z)])
        off = torch.stack([self.J0[j] - self.J0[p] if p >= 0 else torch.zeros(3) for j, p in enumerate(r.parents)])
        self.plan = (M, E1, E2, fix, Zz, off)

    def fk(self, a, root):
        M, E1, E2, ZpT, Z, off = self.plan
        t = (M @ a)[..., None, None]
        R = torch.eye(3) + torch.sin(t) * E1 + (1 - torch.cos(t)) * E2
        L = ZpT @ R[:, 0] @ R[:, 1] @ R[:, 2] @ Z
        G, P = [], []
        for j, p in enumerate(self.r.parents):
            if p < 0:
                G.append(L[j]), P.append(root)
            else:
                G.append(G[p] @ L[j]), P.append(P[p] + G[p] @ off[j])
        return torch.stack(G), torch.stack(P)

    # ---- parts and named patches of skin ------------------------------------------------
    def _parts(self):
        r, i = self.r, self.r.idx
        own = self.Wall[self.pick].argmax(1)
        name = np.array(r.names)[own]
        part = np.empty(self.n0, dtype=object)
        for k, n in enumerate(name):
            s, _, q = n.partition("_")
            S = {"left": "L_", "right": "R_"}.get(s)
            if S is None or q in ("eye",):
                part[k] = "head" if n == "head" or q == "eye" else "neck" if n == "neck" else "trunk"
            elif q.startswith("hand_"):
                part[k] = S + q.split("_")[1]
            else:
                part[k] = {"arm": S + "upperarm", "elbow": S + "forearm", "hand": S + "palm", "leg": S + "thigh", "knee": S + "shin", "foot": S + "foot", "toe_base": S + "foot"}.get(q, "trunk")
        self.part, self.own = part, own
        names = [str(n) for n in r.model.vertex_group_names]
        skin = np.asarray(r.model.vertex_groups[names.index("skin_exterior")])[self.pick] > 0.5
        self.outer = skin
        X, N = self.fig["V"][: self.n0], self.fig["N"][: self.n0]
        J = self.J0.double().numpy()
        sets = {}
        for S, side, x in SIDES:
            Zh = self.Z[i[f"{side}_hand"]].double().numpy()
            C = N @ Zh.T  # normals in the frame of the hand: fingers -y, index side +z, palm to -x (left hand)
            inner = -x * C[:, 0]
            on = lambda n: own == i[f"{side}_{n}"]  # noqa: E731
            sets[f"{S}_palmface"] = on("hand") & (inner > 0.75)
            sets[f"{S}_backhand"] = (on("hand") | np.isin(own, [i[f"{side}_hand_{f}_1"] for f in FINGERS])) & (inner < -0.6)
            for f in FINGERS:
                sets[f"{S}_{f}_pad"] = on(f"hand_{f}_3") & (inner > 0.5)
                sets[f"{S}_{f}_low"] = (part == f"{S}_{f}") & (inner > 0.6)
                sets[f"{S}_{f}_tip"] = on(f"hand_{f}_3") & (-C[:, 1] > 0.6)
            sets[f"{S}_fingers"] = np.any([sets[f"{S}_{f}_low"] for f in FINGERS], 0)
            tip = np.flatnonzero(on("hand_thumb_3"))
            d = J[i[f"{side}_hand_thumb_3"]] - J[i[f"{side}_hand_thumb_2"]]
            d /= np.linalg.norm(d)
            Q = (X[tip] - X[tip].mean(0)) - ((X[tip] - X[tip].mean(0)) @ d)[:, None] * d
            nail = np.linalg.svd(Q, full_matrices=False)[2][1]  # the thinner way through the end of the thumb
            to = J[i[f"{side}_hand_index_1"]] - J[i[f"{side}_hand_thumb_3"]]
            nail = nail if nail @ (Zh.T @ [-x, 0, 0]) + 0.2 * nail @ to > 0 else -nail
            sets[f"{S}_thumb_pad"] = on("hand_thumb_3") & (N @ nail > 0.55)
            sets[f"{S}_sole"] = (part == f"{S}_foot") & (N[:, 1] < -0.75)
            sets[f"{S}_heel"] = sets[f"{S}_sole"] & (X[:, 2] < J[i[f"{side}_foot"]][2] + 0.01)
            sets[f"{S}_midsole"] = sets[f"{S}_sole"] & on("foot")
            sets[f"{S}_ball"] = sets[f"{S}_sole"] & (X[:, 2] > J[i[f"{side}_toe_base"]][2] - 0.03) & (X[:, 2] < J[i[f"{side}_toe_base"]][2] + 0.02)
            sets[f"{S}_toes"] = sets[f"{S}_sole"] & (X[:, 2] > J[i[f"{side}_toe_base"]][2] + 0.03)
            sets[f"{S}_instep"] = (part == f"{S}_foot") & (N[:, 1] > 0.5)
            sets[f"{S}_bigtoe"] = on("toe_base") & (X[:, 2] > J[i[f"{side}_toe_base"]][2] + 0.03) & (np.abs(X[:, 0]) < abs(J[i[f"{side}_toe_base"]][0]) - 0.005)
            leg = part == f"{S}_thigh"
            sets[f"{S}_leg_back"] = np.isin(part, [f"{S}_thigh", f"{S}_shin"]) & (N[:, 2] < -0.8)
            sets[f"{S}_thigh_in"] = leg & (-x * N[:, 0] > 0.6)
            sets[f"{S}_kneecap"] = (np.abs(X[:, 1] - J[i[f"{side}_knee"]][1]) < 0.05) & (N[:, 2] > 0.7) & np.isin(part, [f"{S}_thigh", f"{S}_shin"])
            sets[f"{S}_knee_in"] = (np.abs(X[:, 1] - J[i[f"{side}_knee"]][1]) < 0.06) & (-x * N[:, 0] > 0.6) & np.isin(part, [f"{S}_thigh", f"{S}_shin"])
            sets[f"{S}_elbow_back"] = (np.linalg.norm(X - J[i[f"{side}_elbow"]], axis=1) < 0.05) & (N @ (self.Z[i[f"{side}_elbow"]].double().numpy().T @ [0, 0, -1.0]) > 0.6)
            sets[f"{S}_forearm_side"] = (part == f"{S}_forearm") & (N @ (self.Z[i[f"{side}_elbow"]].double().numpy().T @ [0, 0, -1.0]) > 0.6)
        tr = part == "trunk"
        sets["seat"] = tr & (N[:, 1] < -0.5) & (X[:, 1] < J[i["hips"]][1])
        sets["perineum"] = tr & (np.abs(X[:, 0]) < 0.025) & (X[:, 1] < X[tr & skin & (np.abs(X[:, 0]) < 0.02)][:, 1].min() + 0.012)
        sets["belly"] = tr & (N[:, 2] > 0.7) & (X[:, 1] < J[i["spine_2"]][1]) & (X[:, 1] > J[i["hips"]][1])
        sets["pubis"] = tr & (N[:, 2] > 0.5) & (X[:, 1] < J[i["hips"]][1] + 0.02) & (np.abs(X[:, 0]) < 0.05)
        sets["ribs_back"] = tr & (N[:, 2] < -0.6) & (X[:, 1] > J[i["spine_2"]][1] - 0.06) & (X[:, 1] < J[i["spine_3"]][1] + 0.08)
        sets["chest"] = tr & (N[:, 2] > 0.6) & (X[:, 1] > J[i["spine_3"]][1]) & (np.abs(X[:, 0]) < 0.05)
        sets["shoulders_back"] = np.isin(part, ["trunk", "neck"]) & (N[:, 2] < -0.5) & (X[:, 1] > J[i["spine_3"]][1] + 0.12)
        h = part == "head"
        sets["head_back"] = h & (N[:, 2] < -0.75)
        sets["crown"] = h & (N[:, 1] > 0.93)
        sets["forehead"] = h & (N[:, 2] > 0.8) & (X[:, 1] > X[h & skin][:, 1].max() - 0.075)
        nose = X[h & skin & (np.abs(X[:, 0]) < 0.01)]
        nose = nose[nose[:, 2].argmax()]
        sets["chin"] = h & (np.abs(X[:, 0]) < 0.02) & (N[:, 2] > 0.3) & (np.abs(X[:, 1] - nose[1] + 0.07) < 0.012)
        sets["nose"] = np.linalg.norm(X - nose, axis=1) < 0.008
        # the points the solver works with
        many = {"trunk": 800, "head": 320, "neck": 90, "thigh": 420, "shin": 380, "foot": 420, "upperarm": 260, "forearm": 260, "palm": 260, "thumb": 150}
        rng = np.random.default_rng(0)
        keep = np.zeros(self.n0, bool)
        for p in np.unique(part):
            pool = np.flatnonzero((part == p) & skin)
            n = many.get(p.split("_")[-1], 130)
            c = [int(rng.choice(pool))]
            d = np.linalg.norm(X[pool] - X[c[0]], axis=1)
            while len(c) < min(n, len(pool)):
                k = int(pool[d.argmax()])
                c.append(k)
                d = np.minimum(d, np.linalg.norm(X[pool] - X[k], axis=1))
            keep[c] = True
        for v in sets.values():
            q = np.flatnonzero(v & skin)
            keep[q[:: max(1, len(q) // 60)]] = True
        self.sub = np.flatnonzero(keep)
        new = np.full(self.n0, -1)
        new[self.sub] = np.arange(len(self.sub))
        self.sets = {k: torch.tensor(new[np.flatnonzero(v & keep & skin)]) for k, v in sets.items()}
        self.full_sets = {k: np.flatnonzero(v & skin) for k, v in sets.items()}
        assert all(len(v) for v in self.sets.values()), [k for k, v in self.sets.items() if not len(v)]
        self.W = torch.tensor(self.Wall[self.pick][self.sub], dtype=T)
        self.of = {p: torch.tensor(np.flatnonzero(part[self.sub] == p)) for p in np.unique(part)}
        self._pairs(X, J)

    def _pairs(self, X, J):
        """Which parts must stay out of each other, and which of their points (not those in the fold of a shared joint)."""
        i, P = self.r.idx, sorted(set(self.part))
        far = lambda j, rr: np.linalg.norm(X - J[i[j]], axis=1) > rr  # noqa: E731
        self.pairs = {}
        for a in range(len(P)):
            for b in range(a + 1, len(P)):
                p, q = P[a], P[b]
                S, u, v = p[0], p[2:], q[2:]
                same = p[:2] == q[:2] and p[1] == "_"
                side = {"L": "left", "R": "right"}.get(S)
                ok = np.ones(self.n0, bool)
                two = {p, q}
                if two in ({"head", "neck"}, {"neck", "trunk"}):
                    continue
                if same:
                    w = {u, v}
                    if w == {"thigh", "shin"}:
                        ok = far(f"{side}_knee", 0.11)
                    elif w == {"upperarm", "forearm"}:
                        ok = far(f"{side}_elbow", 0.08)
                    elif w in ({"foot", "shin"}, {"palm", "forearm"}) or w == {"palm", "thumb"}:
                        continue
                    elif w <= {*FINGERS, "palm", "thumb"}:
                        for f in w - {"palm"}:
                            ok &= far(f"{side}_hand_{f}_1", 0.036) if f != "thumb" else far(f"{side}_hand_thumb_1", 0.045)
                        if "thumb" in w:
                            ok &= far(f"{side}_hand_index_1", 0.026)
                elif "trunk" in two or "neck" in two:
                    o = (two - {"trunk", "neck"}).pop()
                    z = {"L": "left", "R": "right"}.get(o[0])
                    if o[2:] == "upperarm":
                        ok = far(f"{z}_arm", 0.15)
                    elif o[2:] == "thigh":
                        ok = far(f"{z}_leg", 0.17)
                elif {u, v} == {"thigh"} and p != q:
                    ok = far("hips", 0.24)
                self.pairs[p, q] = ok

    def set_rest(self, X, N):
        """X, N: points and normals of the dressed figure in the rest pose."""
        self.X0, self.N0 = X, N
        self.V0, self.Vn = torch.tensor(X[self.sub], dtype=T), torch.tensor(N[self.sub], dtype=T)

    def weight(self, G, P):
        """centre of gravity, segment weights after de Leva 1996 (numbers from weigh.py)"""
        if not hasattr(self, "_w"):
            d = np.load("com.npz")
            q = [self.r.idx[str(n)] for n in d["names"]]
            self._w = torch.tensor(q), torch.tensor(d["w"], dtype=T), torch.tensor(d["v"], dtype=T)
        q, w, v = self._w
        return w @ P[q] + torch.einsum("kij,kj->i", G[q], v)

    def pose(self, a, root):
        G, P = self.fk(a, root)
        R = torch.einsum("nk,kij->nij", self.W, G)
        t = self.W @ (P - torch.einsum("kij,kj->ki", G, self.J0))
        V = torch.einsum("nij,nj->ni", R, self.V0) + t
        N = torch.einsum("nij,nj->ni", R, self.Vn)
        return G, P, V, N / N.norm(dim=1, keepdim=True).clamp(min=1e-6)

    def touch(self):
        """the exact test of what lies inside what (hub r&d/1575: touch.py, closed parts and winding numbers)"""
        if not hasattr(self, "_tt"):
            from touch import TouchTest

            X = self.fig["V"][: self.n0]
            first, inv = np.unique(np.round(X, 7), axis=0, return_index=True, return_inverse=True)[1:]
            F = self.F[(self.F < self.n0).all(1)]
            F = first[inv.ravel()][F[self.outer[F].all(1)]]
            self._tt = TouchTest(F, self.part.astype(str), self.pairs, self.full_sets)
            self.Wp = torch.tensor(self.Wall[self.pick], dtype=T)
        return self._tt

    def whole_skin(self, a, root):
        """all points of the skin, as the solver sees them (with a gradient)"""
        G, P = self.fk(a, root)
        R = torch.einsum("nk,kij->nij", self.Wp, G)
        return torch.einsum("nij,nj->ni", R, torch.tensor(self.X0, dtype=T)) + self.Wp @ (P - torch.einsum("kij,kj->ki", G, self.J0))

    # ---- the finished skin -------------------------------------------------------------
    def bake(self, a, root):
        """-> dressed points and normals of all n0 points, and the blend that carries them (for the way back)"""
        from figure import normals

        G, P = (x.double().numpy() for x in self.fk(a, root))
        J = self.J0.double().numpy()
        R = np.einsum("nk,kij->nij", self.Wall, G)
        t = self.Wall @ (P - np.einsum("kij,kj->ki", G, J))
        V = np.einsum("nij,nj->ni", R, self.rest) + t
        V = self.whole(self.soft.rounder(self.rest, V, J, P), R)
        V = self.soft(self.rest, V, self.toes)
        N = normals(V, self._tri())
        X = V[self.pick] + N[self.pick] * self.off[:, None]
        return X, N[self.pick], R[self.pick], t[self.pick], G, P

    def back(self, X, N, R, t):
        Ri = np.linalg.inv(R)
        n = np.einsum("nij,nj->ni", Ri, N)
        return np.einsum("nij,nj->ni", Ri, X - t), n / np.linalg.norm(n, axis=1, keepdims=True)


class State:
    """What a pose may ask for: joints, patches of skin, signed distances. Built anew at every step."""

    def __init__(self, sk, a, root):
        self.sk, self.a = sk, a
        self.G, self.P, self.V, self.N = sk.pose(a, root)

    def j(self, n):
        return self.P[self.sk.r.idx[n.replace("L_", "left_").replace("R_", "right_")]]

    def g(self, n):
        k = self.sk.r.idx[n.replace("L_", "left_").replace("R_", "right_")]
        return self.G[k] @ self.sk.Z[k].T  # turn of the part against "standing straight"

    def v(self, *n):
        return self.V[torch.cat([self.sk.sets[k] for k in n])]

    def c(self, *n):
        return self.v(*n).mean(0)

    def n(self, *n):
        x = self.N[torch.cat([self.sk.sets[k] for k in n])].mean(0)
        return x / x.norm()

    def com(self):
        return self.sk.weight(self.G, self.P)

    def ang(self, n):
        return self.a[AT[n]]

    def sd(self, pts, parts):
        """distance of points to the skin of the parts, minus inside"""
        q = torch.cat([self.sk.of[p] for p in ([parts] if isinstance(parts, str) else parts)])
        Y = self.V[q]
        i = torch.cdist(pts.detach(), Y.detach()).argmin(1)
        d = pts - Y[i]
        s = (d * self.N[q][i]).sum(1)
        e = (d.square().sum(1) + 1e-10).sqrt()
        under = (e.detach() < 0.03) & (s.detach() < -0.7 * (e.detach() - 0.004).clamp(min=0) - 1e-4)  # beside an open end of a part is not inside
        return torch.where(under, s, torch.where((e > 0.012) | (s < 0), e, s))

    def touch(self, names, parts, gap=0.001, w=1.0, share=1.0):
        """patches lie on the parts; share < 1: only the nearest share of the points has to"""
        names = [names] if isinstance(names, str) else names
        d = torch.relu(self.sd(self.v(*names), parts) - gap)
        if share < 1:
            d = d.sort().values[: max(3, int(len(d) * share))]
        return (d.square().mean() * 1500 + d.mean() * 6) * w

    def plane(self, S, x, *others):
        """the whole hand stays on its own side of the middle, x = +1 for the left"""
        q = torch.cat([self.sk.of[f"{S}_{p}"] for p in HANDPARTS])
        d = torch.relu(0.0003 - x * self.V[q][:, 0])
        return d.square().sum() * 2500 + d.sum() * 0.6

    def floor(self, *names, w=1.0, share=1.0, y=0.0):
        d = (self.v(*names)[:, 1] - y).abs()
        if share < 1:
            d = d.sort().values[: max(3, int(len(d) * share))]
        return (d.square().mean() * 1500 + d.mean() * 6) * w

    @staticmethod
    def at(p, q, w=1.0, tol=0.0):
        """p comes to q (None = free)"""
        m = torch.tensor([v is not None for v in q]) if isinstance(q, (list, tuple)) else torch.ones(3, dtype=torch.bool)
        t = torch.stack([v if torch.is_tensor(v) else torch.tensor(float(v or 0)) for v in q]) if isinstance(q, (list, tuple)) else q
        d = torch.relu(((p - t)[m].square().sum() + 1e-9).sqrt() - tol)
        return (d * d * 800 + d * 2) * w

    @staticmethod
    def along(d, e, w=1.0, cos=1.0):
        """direction d points like e"""
        e = torch.as_tensor(e, dtype=T)
        return torch.relu(cos - (d / d.norm()) @ (e / e.norm())) * 4 * w

    def grasp(self, S, limb, low=0.05, w=1.0, palm=(1, 0), pads=(-0.75, 0.65), thumb=(-0.2, -1), firm=1.0):
        """Hand S closes round the ankle (or another limb): palm and fingers on the skin, fingers across it, thumb opposite.
        palm, pads, thumb: on which side of the limb they lie, as (outside, front) of that leg."""
        o, k = limb.split("_", 1)
        x = 1.0 if o == "L" else -1.0
        p0, p1 = self.j(f"{o}_foot"), self.j(f"{o}_knee")
        parts, fr = [f"{o}_shin", f"{o}_foot"], self.g(f"{o}_knee")
        ax = (p1 - p0) / (p1 - p0).norm()
        mid = p0 + ax * low
        c = (self.c(f"{S}_palmface") + self.j(f"{S}_hand_middle_1")) / 2
        fd = self.j(f"{S}_hand_middle_1") - self.j(f"{S}_hand")
        fd = fd / fd.norm()
        L = ((c - mid) @ ax).square() * 800 + (fd @ ax).square() * 3
        L = L + self.touch(f"{S}_palmface", parts, w=firm, share=0.7) + sum(self.touch([f"{S}_{f}_low"], parts, w=0.8, share=0.85) for f in FINGERS) + self.touch(f"{S}_thumb_pad", parts, w=2.5, share=0.8)
        rad = lambda v: (lambda q: q / (q.norm() + 1e-6))((v - mid) - ((v - mid) @ ax) * ax)  # noqa: E731
        for v, d, q in ((c, palm, 6.0), (self.c(f"{S}_middle_pad", f"{S}_ring_pad"), pads, 3.0), (self.c(f"{S}_thumb_pad"), thumb, 6.0)):
            e = fr[:, 0] * (x * d[0]) + fr[:, 2] * d[1]
            L = L + torch.relu(0.93 - rad(v) @ (e / e.norm()).detach()) * q
        L = L + torch.relu(((self.c(f"{S}_thumb_pad") - mid) @ ax).abs() - 0.04) * 40
        return L * w


def reach(sk, V):
    """pairs of parts that are near enough to matter now"""
    lo = {p: V[i].min(0).values for p, i in sk.of.items()}
    hi = {p: V[i].max(0).values for p, i in sk.of.items()}
    out = []
    for (p, q), ok in sk.pairs.items():
        if bool(((lo[p] - 0.02 < hi[q]) & (lo[q] - 0.02 < hi[p])).all()):
            o = torch.tensor(ok[sk.sub])
            i, j = sk.of[p], sk.of[q]
            i, j = i[o[i]], j[o[j]]
            if len(i) and len(j) and float(torch.cdist(V[i], V[j]).min()) < 0.03:
                out.append((p, q, i, j, real(V, sk.of, p, q, i, j)))
    return out


def beside(p):
    """the parts that go on where part p ends"""
    S, q = p[:2], p[2:]
    if p in ("trunk", "neck", "head"):
        return {"trunk": ["neck", "L_upperarm", "R_upperarm", "L_thigh", "R_thigh"], "neck": ["head", "trunk"], "head": ["neck"]}[p]
    if q in FINGERS:
        return [S + "palm"]
    return [n if n == "trunk" else S + n for n in {"thumb": ["palm"], "palm": ["forearm", "thumb", *FINGERS], "forearm": ["palm", "upperarm"], "upperarm": ["forearm", "trunk"], "thigh": ["trunk", "shin"], "shin": ["thigh", "foot"], "foot": ["shin"]}[q]]


def real(V, of, p, q, i, j):
    """points i of p that may lie inside q: q itself is nearer than what goes on beyond its open ends (and the other way round)"""
    out = []
    for a, b, x, y in ((p, q, i, j), (q, p, j, i)):
        c = [of[n] for n in beside(b) if n != a]
        dy = torch.cdist(V[x], V[y]).min(1).values
        out.append(dy < torch.cdist(V[x], V[torch.cat(c)]).min(1).values + 0.002 if c else torch.ones(len(x), dtype=torch.bool))
    return out


def inside(V, N, i, j, ok, deepest=0.05):
    """how deep points i lie under the skin j and the other way round (metres, 0 = outside)"""
    D = torch.cdist(V[i].detach(), V[j].detach())
    res = []
    for x, y, k, m in ((i, j, D.argmin(1), ok[0]), (j, i, D.argmin(0), ok[1])):
        d = V[x] - V[y][k]
        s = -(d * N[y][k]).sum(1)
        e = d.detach().norm(dim=1)  # truly under the skin only if the way out is along its normal (not beside the open end of a part)
        good = m & (e < deepest) & (s.detach() > 0.7 * (e - 0.004)) & ((N[x].detach() * N[y][k].detach()).sum(1) < 0.5)
        res.append(torch.relu(s) * good)
    return res


def margin(V, com, near=0.01):
    """metres from the centre of gravity to the edge of the area on the floor (+ inside), nearest edge point, middle of the area"""
    from scipy.spatial import ConvexHull

    q = V[V[:, 1] < V[:, 1].min() + near][:, [0, 2]].astype(float)
    p = com[[0, 2]].astype(float)
    if len(q) < 4:
        return -float(np.linalg.norm(q.mean(0) - p)), q.mean(0), q.mean(0)
    h = q[ConvexHull(q, qhull_options="QJ").vertices]
    e = np.roll(h, -1, 0) - h
    t = np.clip(((p - h) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
    c = h + e * t[:, None]
    d = np.linalg.norm(c - p, axis=1)
    n = np.stack([e[:, 1], -e[:, 0]], 1)
    return float(d.min()) * (1 if ((n * (h - p)).sum(1) >= 0).all() else -1), c[d.argmin()], h.mean(0)


def within(V, com, want=0.018):  # near = 4 cm: a foot that is not quite down yet still counts, or the body would be pulled over the other one
    """where the centre of gravity should go: at least 18 mm inside the edge, if the support is that wide"""
    d, q, mid = margin(V, com, 0.04)
    if d >= want:
        return torch.tensor(com[[0, 2]])
    w = mid - q
    return torch.tensor(q + w * min(1.0, want / max(np.linalg.norm(w), 1e-6)), dtype=T)


_NAT = []


def natural(a):
    """how far the fingers are from bending like a hand: the end joint follows the middle one, neighbours bend alike"""
    if not _NAT:
        at = lambda q: torch.tensor([AT[n] for n in q])  # noqa: E731
        _NAT.extend([at([f"{S}_{f}_2" for S in "LR" for f in FINGERS]), at([f"{S}_{f}_3" for S in "LR" for f in FINGERS])])
        _NAT.extend([at([f"{S}_{f}_{k}" for S in "LR" for f in FINGERS[:3] for k in "123"]), at([f"{S}_{g}_{k}" for S in "LR" for g in FINGERS[1:] for k in "123"])])
    b, c, p, q = _NAT
    return ((a[c] - 0.6 * a[b]) / 10).square().sum() * 0.03 + ((a[p] - a[q]) / 14).square().sum() * 0.02


def give(p, q, least=0.0):
    """how far two parts may press into each other in the solver, metres: calf and thigh squash flat in a closed knee (settle() does it)"""
    return 0.02 if p[:2] == q[:2] and {p[2:], q[2:]} == {"thigh", "shin"} else least


def rhythm(s):
    """The collarbone and the shoulder blade go up with the arm: above 30 degrees about one part of three; the collarbone,
    which carries both in this skeleton, shows some 38 degrees when the arm is right overhead."""
    L = 0
    for S, side, _ in SIDES:
        d = s.j(f"{S}_elbow") - s.j(f"{S}_arm")
        up = torch.rad2deg(torch.acos((-(d @ s.g("spine_3")[:, 1]) / d.norm()).clamp(-0.9999, 0.9999)))
        L = L + ((s.ang(f"{S}_clav_up") - torch.relu(up - 30) * 0.27) / 5).square() * 0.5
    return L


def blades(s):
    """The shoulder blade also slides forward and back with the arm: about 18 degrees when the arm points straight ahead or
    behind, none when it hangs or points to the side. Without this the collarbone ran to its stop (25 degrees) in six poses."""
    L = 0
    for S, side, _ in SIDES:
        d = s.j(f"{S}_elbow") - s.j(f"{S}_arm")
        L = L + ((s.ang(f"{S}_clav_fwd") - 18 * (d @ s.g("spine_3")[:, 2]) / d.norm()) / 5).square() * 0.5
    return L


TOL = 4.0  # degrees: no better than the marks on the picture


def picture(s, goal, w=3.0):
    """The limbs run in the same directions as in the book's picture, seen from the same place, and the head is turned the same way."""
    A, L = torch.tensor(goal["axes"], dtype=T), 0
    at = {"s": "arm", "e": "elbow", "w": "hand", "h": "leg", "k": "knee", "a": "foot"}
    spot = lambda S, x: s.c(f"{S}_toes") if x == "t" else s.j(f"{S}_hand_middle_1") if x == "f" else s.j(f"{S}_{at[x]}")  # noqa: E731
    for S, x, y, u, v, seen in goal["limbs"]:
        d = spot(S, y) - spot(S, x)
        q = A[:2] @ d / d.norm().detach()  # a limb that points at the eye says little
        off = torch.rad2deg(torch.atan2(q[0] * v - q[1] * u, q[0] * u + q[1] * v)).abs()
        L = L + (torch.relu(off - TOL) / 10).square().clamp(max=1e3) * q.norm().detach().clamp(max=1) * w * (0.4 if y in "tf" else 1.0)
        if seen is not None:  # as short in the picture as drawn; the drawn body is not quite ours, so 10 % are free
            L = L + (torch.relu((q.norm() - seen).abs() - 0.10) / 0.15).square() * w * 0.7
    if goal["head"]:
        G, H = s.G[s.sk.r.idx["head"]], torch.tensor(goal["head"], dtype=T)
        off = torch.rad2deg(torch.acos((((G * H).sum() - 1) / 2).clamp(-0.9999, 0.9999)))
        L = L + (torch.relu(off - TOL) / 10).square() * w
    return L


def solve(sk, pose, a, root, steps, lr=1.2, log=0, hand_lr=1.0, cost=None, exact=False):
    lo, hi = pose["lo"], pose["hi"]
    a0, sc = pose["a0"], pose["scale"]
    a, root = a.clone().requires_grad_(), root.clone().requires_grad_()
    nb = len(NAMES)
    opt = torch.optim.Adam([{"params": [a], "lr": lr}, {"params": [root], "lr": lr * 0.006}], betas=(0.85, 0.99))
    near, pull = [], None
    for k in range(steps):
        if k in (int(steps * 0.6), int(steps * 0.85)):
            for g in opt.param_groups:
                g["lr"] *= 0.35
        opt.zero_grad()
        s, loss = State(sk, a, root), 0.0
        if exact:
            for _p, _q, d in sk.touch().overlap_depths(sk.whole_skin(a, root)):
                d = torch.relu(d - give(_p, _q, 0.001))
                n = max(1, len(d) / 40)  # many points share one overlap
                loss = loss + (d.square().sum() * 2500 + d.sum() * 0.6) / n
        elif k % 10 == 0:
            near = [q for q in reach(sk, s.V.detach()) if not pose.get("apart") or not (q[0][:2] == "L_" and q[1][:2] == "R_" and {q[0][2:], q[1][2:]} <= HANDPARTS)]
        u = k / steps
        loss = loss + ((a - a0) * sc).square().sum() * 0.02 + natural(a) + rhythm(s) + (cost or pose["cost"])(s, u)
        if pose.get("goal"):
            loss = loss + blades(s) + picture(s, pose["goal"])
        hard = 0.0 if cost else 1.0 if "guide" in pose else 0.15 + 0.85 * min(1, u / 0.4)  # at first parts may pass each other
        for _p, _q, i, j, ok in near:
            for d in inside(s.V, s.N, i, j, ok):
                d = torch.relu(d - give(_p, _q))
                loss = loss + (d.square().sum() * 2500 + d.sum() * 0.6) * hard
        low = torch.relu(-s.V[:, 1] - pose.get("sink", 0.002))
        loss = loss + low.square().sum() * 2500 * hard + low.sum() * 0.5 * hard
        if pose.get("balance") and u > 0.25 and (not cost or pose.get("guide_balance", True)):
            com = sk.weight(s.G, s.P)
            if k % 20 == 0 or pull is None:
                pull = within(s.V.detach().numpy(), com.detach().numpy())
            loss = loss + (com[[0, 2]] - pull).square().sum() * (24000 if pose.get("goal") else 8000)  # the picture may not tip the body over
        loss.backward()
        a.grad[nb:] *= hand_lr
        opt.step()
        with torch.no_grad():
            a.copy_(torch.minimum(torch.maximum(a, lo), hi))
        if log and k % log == 0:
            print(k, round(float(loss), 3), len(near), flush=True)
    return a.detach(), root.detach()


def settle(sk, pose, X, N):
    """Soft flesh gives way where parts still press into each other or into the floor: the skin moves out of the way, at most 12 mm."""
    from scipy.sparse import coo_matrix, diags

    from figure import normals

    F = sk.F[(sk.F < sk.n0).all(1)]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(sk.n0,) * 2).tocsr()
    A.data[:] = 1
    A = diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
    firm = np.array([0.15 if p[2:] in (*FINGERS, "thumb", "palm") or p == "head" else 0.35 if p[2:] == "foot" else 1.0 for p in sk.part])
    sk.pressed = {}
    sofar = np.zeros_like(X)
    fold = np.array([p[2:] in ("thigh", "shin") for p in sk.part])  # a closed knee squeezes calf and thigh flat
    V, tt = X.copy(), sk.touch()
    for turn in range(10):
        D, n = np.zeros_like(X), np.zeros(sk.n0)
        for p, q, s, tri, w, d in tt._hits(tt._pose(V)):
            if turn == 0:
                sk.pressed[f"{p}/{q}"] = max(sk.pressed.get(f"{p}/{q}", 0), round(float(d.max()) * 1000, 1))
            out = np.einsum("nkj,nk->nj", V[tri], w) - V[s].mean(1)
            fa, fb = firm[s[:, 0]], firm[tri[:, 0]]
            for idx, v in ((s, out * (fa / (fa + fb))[:, None]), (tri, -out * (fb / (fa + fb))[:, None])):
                for k in range(3):
                    np.add.at(D, idx[:, k], v)
                    np.add.at(n, idx[:, k], 1)
        if not n.any():
            break
        D /= np.maximum(n, 1)[:, None]
        for _ in range(3):  # no sharp edge round the pressed place
            D = np.where(n[:, None] > 0, D, A @ D)
        for _ in range(12):  # calf and thigh give way evenly, without lumps
            D = np.where(fold[:, None], A @ D, D)
        sofar += D
        size = np.linalg.norm(sofar, axis=1, keepdims=True)
        sofar *= np.minimum(1, np.where(fold[:, None], 0.02, 0.012) / np.maximum(size, 1e-9))
        V = X + sofar
    y = V[:, 1]
    V[:, 1] = np.where(y < -0.006, 0.0, np.where(y < 0.006, (y + 0.006) ** 2 / 0.024, y))
    return V, normals(V, F)


def report(sk, pose, a, X, N, P, G):
    """What is left on the finished skin, in cm: overlap per pair of parts, floor, gaps of the wanted contacts, limits, balance."""
    V = torch.tensor(X, dtype=T)
    ov = {f"{o.p}/{o.q}": round(o.mm / 10, 2) for o in sk.touch().overlaps(X, 0.5)}
    com = sk.weight(torch.tensor(G, dtype=T), torch.tensor(P, dtype=T)).numpy()
    gaps = {}
    for names, parts in pose.get("contacts", []):
        idx = np.concatenate([sk.full_sets[n] for n in names])
        if parts == "floor":
            d = np.sort(X[idx, 1])
        else:
            t = np.flatnonzero(np.isin(sk.part, parts) & sk.outer)
            D = torch.cdist(V[idx], V[t]).min(1).values.numpy()
            d = np.sort(D)
        gaps[f"{'+'.join(names)} > {parts if isinstance(parts, str) else '+'.join(parts)}"] = [round(float(d[0]) * 100, 2), round(float(np.median(d)) * 100, 2)]
    out = [f"{n} {float(a[k]):.0f} outside {MAN[m]}" for n, k in INDEX.items() for m in [n.split("_", 1)[1] if n[:2] in ("L_", "R_") else n] if m in MAN and not MAN[m][0] - 0.5 <= float(a[k]) <= MAN[m][1] + 0.5]
    return dict(overlap_cm=ov, worst_overlap_cm=max(ov.values(), default=0), floor_cm=round(-float(X[:, 1].min()) * 100, 2), contact_gap_cm_nearest_median=gaps,
                weight_inside_support_cm=round(margin(X, com)[0] * 100, 1), pressed_flesh_mm=sk.pressed, beyond_ordinary_limits=out)  # fmt: skip


def run(sk, name, pose, out):
    if name.endswith("_free"):  # as the text and the picture ask, without any correction of the weight
        pose = dict(pose, balance=False, free=True)
    ready = name.endswith("_skin") and np.load(out / f"{name.removesuffix('_skin')}.npz")  # solved already: only the finished skin anew
    if name.removesuffix("_skin").endswith("_book"):
        pose = dict(pose, goal=json.loads(Path("goal.json").read_text())[name.removesuffix("_skin").removesuffix("_book")])
    t0 = time.time()
    a0 = torch.zeros(len(ALL))
    a0[: len(NAMES)] = names_to_vec(pose["angles"])
    for S, _, _ in SIDES:
        h = pose.get("hands", "relaxed")
        c1, c2, c3, sp, th = HANDS[h if isinstance(h, str) else h["LR".index(S)]]
        for i, f in enumerate(FINGERS):
            for n, v in ((f"{f}_1", c1), (f"{f}_2", c2), (f"{f}_3", c3), (f"{f}_spread", (1.4 - i) * sp)):
                a0[AT[f"{S}_{n}"]] = v
        for n, v in zip(("y", "x", "z", "bend"), th):
            a0[AT[f"{S}_thumb_{n}"]] = v
    for n, v in pose.get("fingers", {}).items():
        a0[AT[n]] = v
    lo, hi = torch.tensor([LIM[n][0] for n in ALL]), torch.tensor([LIM[n][1] for n in ALL])
    for n, (l_, h_) in pose.get("limits", {}).items():
        for q in ([n] if n in AT else [f"L_{n}", f"R_{n}"]):
            lo[AT[q]], hi[AT[q]] = l_, h_
    sc = torch.cat([SCALE, torch.tensor([(1.6 if n.endswith("spread") else 0.7) / 22 for n in HAND])])
    sc = torch.cat([sc[: len(NAMES) - 3], torch.full((3,), 0.6 / 22), sc[len(NAMES):]])
    for n, w in pose.get("stiff", {}).items():
        for q in ([n] if n in AT else [f"L_{n}", f"R_{n}"]):
            sc[AT[q]] *= w
    pose = dict(pose, lo=lo, hi=hi, a0=a0, scale=sc)
    f = sk.fig
    sk.set_rest(f["V"][: sk.n0], f["N"][: sk.n0])
    a = torch.minimum(torch.maximum(a0, lo), hi)
    root = torch.zeros(3)
    with torch.no_grad():
        _, _, V, _ = sk.pose(a, root)
        root = torch.tensor([pose.get("start_x", 0.0), -float(V[:, 1].min()), 0.0])
    n = pose.get("steps", 500)
    if "guide" in pose and not ready:  # first the limbs to their places, without touching
        best = None
        for start in pose.get("starts", [{}]):  # an arm or a leg can turn the wrong way round and stay there: try several, keep the best
            b = a.clone()
            for n_, v in start.items():
                for q in ([n_] if n_ in AT else [f"L_{n_}", f"R_{n_}"]):
                    b[AT[q]] = v
            b, r_ = solve(sk, dict(pose, a0=b), torch.minimum(torch.maximum(b, lo), hi), root, pose.get("guide_steps", 300), 2.0, hand_lr=0.5, cost=pose["guide"])
            c = float(pose["guide"](State(sk, b, r_), 1.0) + (picture(State(sk, b, r_), pose["goal"]) if pose.get("goal") else 0))
            print("start", start, "->", round(c, 1), flush=True)
            if best is None or c < best[0]:
                best = c, b, r_, start
        _, a, root, start = best
        for n_, v in start.items():
            for q in ([n_] if n_ in AT else [f"L_{n_}", f"R_{n_}"]):
                pose["a0"][AT[q]] = v
    for turn, (st, lr) in enumerate(((n, 1.4), (n // 2, 0.6), (n // 3, 0.3))):
        if ready:
            a, root = torch.tensor(ready["a"]), torch.tensor(ready["root"])
        else:
            a, root = solve(sk, pose, a, root, st, lr, log=0, exact=turn == 2)
        X, N, R, t, G, P = sk.bake(a, root)
        if turn < 2:
            sk.set_rest(*sk.back(X, N, R, t))
    X, N = settle(sk, pose, X, N)
    rep = report(sk, pose, a, X, N, P, G)
    s = State(sk, a, root)
    rep["cost"] = round(float(pose["cost"](s, 1.0)), 3)
    rep["angles"] = {n_: round(float(a[k])) for n_, k in AT.items() if abs(float(a[k])) >= 1}
    rep["seconds"] = round(time.time() - t0)
    h = sk.r.idx["head"]
    KV = sk.knot @ G[h].T + P[h]
    KN = f["N"][sk.n0:] @ G[h].T
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / f"{name}.npz", V=np.concatenate([X, KV]).astype(np.float32), N=np.concatenate([N, KN]).astype(np.float32), P=P.astype(np.float32), G=G.astype(np.float32), a=a.numpy(), root=root.numpy())
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1))
    print(name, json.dumps({k: v for k, v in rep.items() if k != "angles"}), flush=True)


LIM = {n: (float(LO[i]), float(HI[i])) for n, i in INDEX.items()}
for _n in list(LIM):
    LIM[_n] = MAN.get(_n.split("_", 1)[1] if _n[:2] in ("L_", "R_") else _n, LIM[_n])
LIM.update(HAND)
for _s in "LR":
    LIM[f"{_s}_clav_up"] = (-10, 42)

if __name__ == "__main__":
    import asanas

    skin = Skin()
    out = Path("still")
    out.mkdir(exist_ok=True)
    f = skin.fig
    np.savez_compressed(out / "_mesh.npz", F=f["F"], M=f["M"], V=f["V"], eyes=f["eyes"], names=np.array(skin.r.names), J0=skin.J0.numpy())
    np.savez_compressed(out / "_sets.npz", part=skin.part.astype(str), outer=skin.outer, **{f"set_{k}": v for k, v in skin.full_sets.items()})
    for nm in sys.argv[1:] or asanas.POSES:
        asanas.FREE, asanas.BOOK = nm.endswith("_free"), "_book" in nm
        run(skin, nm, asanas.POSES[nm.removesuffix("_skin").removesuffix("_free").removesuffix("_book")](), out)
