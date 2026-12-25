"""Fast batched body for the solver: named angles -> joints, named places on the skin, sparse skin points.

Built on rig.py (GNM angles and rest frames). Fingers follow the hand; that is enough for contacts.
Shapes: angles (B, len(NAMES)) in degrees, root position (B, 3) of the hip joint. Y is up, the floor is y = 0.
"""
from __future__ import annotations

import numpy as np
import torch

from rig import COCO_JOINTS, INDEX, LIMITS, NAMES, Rig

T = torch.float32
# place: (joint, along the bone 0..1 to the child joint or None, offset (inner, up, front) in metres in the
# body part's own frame, where the bone hangs down and "inner" points to the middle of the body)
_LIMB = {
    "palm": ("hand", "hand_middle_1", 0.8, (0.022, 0, 0)), "back_hand": ("hand", "hand_middle_1", 0.8, (-0.02, 0, 0)),
    "wrist": ("hand", None, 0, (0, 0, 0)), "elbow": ("elbow", None, 0, (0, 0, -0.03)),
    "elbow_in": ("elbow", None, 0, (0, 0, 0.03)), "upperarm": ("arm", "elbow", 0.6, (0, 0, 0)),
    "upperarm_out": ("arm", "elbow", 0.75, (-0.045, 0, -0.01)), "forearm": ("elbow", "hand", 0.5, (0, 0, 0)),
    "shoulder": ("arm", None, 0, (-0.01, 0.055, 0)), "armpit": ("arm", None, 0, (0.03, -0.07, 0)),
    "hip": ("leg", None, 0, (0, 0, 0)), "hip_side": ("leg", None, 0, (-0.09, 0.03, 0)),
    "thigh_top": ("leg", "knee", 0.45, (0, 0, 0.075)), "thigh_high": ("leg", "knee", 0.25, (0, 0, 0.085)),
    "thigh_in": ("leg", "knee", 0.35, (0.07, 0, 0)), "thigh_back": ("leg", "knee", 0.65, (0, 0, -0.07)),
    "thigh_low": ("leg", "knee", 0.86, (0, 0, 0.06)), "thigh_out": ("leg", "knee", 0.5, (-0.08, 0, 0)),
    "knee": ("knee", None, 0, (0, 0, 0.055)), "knee_in": ("knee", None, 0, (0.055, 0, 0)), "knee_out": ("knee", None, 0, (-0.055, 0, 0)),
    "shin": ("knee", "foot", 0.3, (0, 0, 0.05)), "shin_mid": ("knee", "foot", 0.5, (0, 0, 0.045)),
    "calf": ("knee", "foot", 0.35, (0, 0, -0.06)), "calf_out": ("knee", "foot", 0.4, (-0.055, 0, 0)),
    "ankle": ("foot", None, 0, (0, 0, 0)), "ankle_top": ("foot", None, 0, (0, 0.0, 0.045)),
    "sole": ("foot", None, 0, (0, -0.075, 0.07)), "heel": ("foot", None, 0, (0, -0.065, -0.05)),
    "toes": ("toe_base", None, 0, (0, 0.0, 0.05)), "ball": ("toe_base", None, 0, (0, -0.02, 0.0)),
    "instep": ("foot", None, 0, (0, 0.0, 0.08)),
}  # fmt: skip
_MID = {
    "seat": ("hips", (0, -0.13, -0.05)), "perineum": ("hips", (0, -0.13, 0.0)), "waist_back": ("spine_1", (0, 0.03, -0.12)),
    "belly": ("hips", (0, 0.08, 0.11)), "chest": ("spine_3", (0, 0.0, 0.13)), "back": ("spine_3", (0, 0, -0.11)),
    "sacrum": ("hips", (0, 0.0, -0.13)), "neck_back": ("neck", (0, 0.03, -0.06)),
}  # fmt: skip
_HEAD = {"crown": "crown", "forehead": "forehead", "chin": "chin", "nose": "nose", "head_back": "head_back"}
RADIUS = {"upperarm": 0.042, "forearm": 0.034, "thigh": 0.07, "shin": 0.045}
MASS = {"hips": 0.14, "spine_1": 0.12, "spine_2": 0.12, "spine_3": 0.10, "head": 0.08}  # rest: limbs below
LIMB_MASS = {("arm", "elbow"): 0.028, ("elbow", "hand"): 0.017, ("hand", None): 0.006,
             ("leg", "knee"): 0.10, ("knee", "foot"): 0.0465, ("foot", None): 0.0145}  # fmt: skip
SIDES = (("L", "left", 1.0), ("R", "right", -1.0))
LO = torch.tensor([LIMITS.get(n, (-900, 900))[0] for n in NAMES], dtype=T)
HI = torch.tensor([LIMITS.get(n, (-900, 900))[1] for n in NAMES], dtype=T)


class Body:
    def __init__(self, n_skin=900, seed=0, fingers=False):  # fingers: the four fingers bend together at the knuckles
        self.fingers = fingers
        self.rig = r = Rig()
        r.Z, r.J0 = r.Z.to(T), r.J0.to(T)
        idx = r.idx
        self.keep = [j for j, n in enumerate(r.names) if not ("_hand_" in n or n.endswith("_eye")) or (fingers and n.endswith("_hand_middle_1"))]
        self.pos = {j: k for k, j in enumerate(self.keep)}
        m = r.model
        V = np.asarray(m.template_vertex_positions, float)
        W = np.asarray(m.skinning_weights, float)
        W = W if W.shape[0] == len(V) else W.T
        lump = np.zeros((len(V), len(self.keep)))
        for j in range(W.shape[1]):
            lump[:, self.home(j)] += W[:, j]
        skin = np.flatnonzero(np.asarray(m.vertex_groups)[[str(n) for n in m.vertex_group_names].index("skin")] > 0.5)
        # farthest-point choice spreads the sample evenly over the body
        rng, pool = np.random.default_rng(seed), skin
        pick = [int(rng.choice(pool))]
        d = np.linalg.norm(V[pool] - V[pick[0]], axis=1)
        while len(pick) < n_skin:
            i = int(pool[d.argmax()])
            pick.append(i)
            d = np.minimum(d, np.linalg.norm(V[pool] - V[i], axis=1))
        self.pick = np.array(pick)
        self.W = torch.tensor(lump[pick], dtype=T)
        self.V0 = torch.tensor(V[pick], dtype=T)
        self.part = [r.names[self.keep[k]] for k in lump[pick].argmax(1)]
        self.J0k = r.J0[self.keep]
        head = V[skin][V[skin][:, 1] > float(r.J0[idx["head"], 1])]
        mid = head[abs(head[:, 0]) < 0.012]
        top = mid[:, 1].max()
        front = lambda y: mid[np.argmax(mid[:, 2] - 50 * np.maximum(0, abs(mid[:, 1] - y) - 0.006))]  # noqa: E731
        nose = mid[mid[:, 2].argmax()]
        self.head = {"crown": mid[mid[:, 1].argmax()], "forehead": front(top - 0.055), "nose": nose, "chin": front(nose[1] - 0.065),
                     "head_back": mid[np.argmin(mid[:, 2] + 50 * np.maximum(0, abs(mid[:, 1] - (top - 0.09)) - 0.01))]}  # fmt: skip
        self.sites = self._sites()

    def home(self, j):
        """Place in keep of the part that carries joint j."""
        n = self.rig.names[j]
        if self.fingers and "_hand_" in n and "thumb" not in n:
            return self.pos[self.rig.idx[n.split("_hand_")[0] + "_hand_middle_1"]]
        while j not in self.pos:
            j = self.rig.parents[j]
        return self.pos[j]

    def _sites(self):
        r, out = self.rig, {}

        def add(name, joint, off):
            out[name] = (self.pos[r.idx[joint]], torch.tensor(np.asarray(off, float), dtype=T))

        for S, side, x in SIDES:
            for n, (j, child, t, (inner, up, front)) in _LIMB.items():
                jn = f"{side}_{j}"
                Z = r.Z[r.idx[jn]].double().numpy()
                o = Z.T @ np.array([-x * inner, up, front])
                if child:
                    o = o + t * (r.J0[r.idx[f"{side}_{child}"]] - r.J0[r.idx[jn]]).double().numpy()
                add(f"{S}_{n}", jn, o)
        for n, (j, o) in _MID.items():
            add(n, j, o)
        for n, v in self.head.items():
            add(n, "head", v - r.J0[r.idx["head"]].double().numpy())
        ear = {c: v for c, (_, v) in r.surface.items()}
        V = np.asarray(r.model.template_vertex_positions, float)
        for S, c in (("L", 3), ("R", 4)):
            add(f"{S}_ear", "head", V[ear[c]] - r.J0[r.idx["head"]].double().numpy())
        return out

    def _plan(self):
        """Tables for fk(): per joint up to three turns (axis, share of a named angle), joints by depth."""
        r, K = self.rig, len(self.keep)
        t = {"hips": [(1, "root_yaw", 1), (0, "root_pitch", 1), (2, "root_roll", 1)]}
        for n, q in zip(("spine_1", "spine_2", "spine_3"), (0.24, 0.34, 0.42) if self.fingers else (0.35, 0.35, 0.30)):  # the long movement bends higher up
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
            t[f"{side}_hand_middle_1"] = [(2, f"{S}_finger_flex", -x)]
            t[f"{side}_hand"] = [(1, f"{S}_wrist_pron", -x), (2, f"{S}_wrist_flex", -x), (0, f"{S}_wrist_dev", -1)]
        M = torch.zeros(K, 3, len(NAMES), dtype=T)  # angle of turn i of joint k = M @ a
        E1, E2 = torch.zeros(K, 3, 3, 3, dtype=T), torch.zeros(K, 3, 3, 3, dtype=T)  # sin and 1-cos parts
        for k, j in enumerate(self.keep):
            for i, (ax, n, c) in enumerate(t.get(r.names[j], [])):
                M[k, i, INDEX[n]] = c * np.pi / 180
                X = torch.zeros(3, 3, dtype=T)
                u, v = (ax + 1) % 3, (ax + 2) % 3
                X[u, v], X[v, u] = -1, 1
                E1[k, i], E2[k, i] = X, X @ X
        Zp = torch.stack([r.Z[r.parents[j]] if r.parents[j] >= 0 else torch.eye(3, dtype=T) for j in self.keep])
        off = torch.stack([r.J0[j] - r.J0[r.parents[j]] if r.parents[j] >= 0 else torch.zeros(3, dtype=T) for j in self.keep])
        par = [self.pos[r.parents[j]] if r.parents[j] >= 0 else -1 for j in self.keep]
        depth = []
        for p in par:
            depth.append(0 if p < 0 else depth[p] + 1)
        levels = [[k for k in range(K) if depth[k] == d] for d in range(max(depth) + 1)]
        order = [k for lv in levels for k in lv]
        where = {k: i for i, k in enumerate(order)}
        self.plan = (M, E1, E2, Zp.transpose(1, 2), r.Z[self.keep], off,
                     [(torch.tensor(lv), torch.tensor([where[par[k]] for k in lv])) for lv in levels[1:]], torch.tensor([where[k] for k in range(K)]))  # fmt: skip

    def fk(self, a: torch.Tensor, root: torch.Tensor):
        """-> G (B, K, 3, 3), P (B, K, 3) for the kept joints. Same result as Rig.forward (tested)."""
        if not hasattr(self, "plan"):
            self._plan()
        M, E1, E2, ZpT, Z, off, levels, back = self.plan
        t = torch.einsum("kin,bn->bki", M, a)[..., None, None]
        R = torch.eye(3, dtype=T) + torch.sin(t) * E1 + (1 - torch.cos(t)) * E2
        L = ZpT @ (R[:, :, 0] @ R[:, :, 1] @ R[:, :, 2]) @ Z
        G, P = L[:, :1], root[:, None]  # the hips come first
        for lv, par in levels:
            Gp = G[:, par]
            P = torch.cat([P, P[:, par] + (Gp @ off[lv][None, ..., None])[..., 0]], 1)
            G = torch.cat([G, Gp @ L[:, lv]], 1)
        return G[:, back], P[:, back]

    def skin(self, G, P):
        rel = self.V0[:, None] - self.J0k[None]  # (N, K, 3)
        return torch.einsum("nk,bkij,nkj->bni", self.W, G, rel) + torch.einsum("nk,bki->bni", self.W, P)

    def site(self, G, P, name):
        k, o = self.sites[name]
        return P[:, k] + G[:, k] @ o

    def coco(self, G, P):
        """-> (B, 25, 3): COCO 0..22 and the two middle knuckles (wholebody 100 and 121)."""
        r, V = self.rig, self.rig.model.template_vertex_positions
        out = []
        for c in range(23):
            if c in COCO_JOINTS:
                out.append(P[:, self.pos[r.idx[COCO_JOINTS[c]]]])
            else:
                n, v = r.surface[c]
                j = r.idx[n]
                out.append(P[:, self.pos[j]] + G[:, self.pos[j]] @ (torch.tensor(np.asarray(V[v], float), dtype=T) - r.J0[j]))
        return torch.stack(out + [self.site(G, P, "L_palm"), self.site(G, P, "R_palm")], 1)

    def com(self, P):
        g = lambda n: P[:, self.pos[self.rig.idx[n]]]  # noqa: E731
        c, tot = 0, 0
        for n, m in MASS.items():
            c, tot = c + m * g(n), tot + m
        for _, side, _x in SIDES:
            for (p, q), m in LIMB_MASS.items():
                c, tot = c + m * (g(f"{side}_{p}") if q is None else 0.55 * g(f"{side}_{p}") + 0.45 * g(f"{side}_{q}")), tot + m
        return c / tot

    def capsules(self, P):
        """Points along limbs, trunk and head with radii, for the test that nothing passes through."""
        g = lambda n: P[:, self.pos[self.rig.idx[n]]]  # noqa: E731
        pts, rad, grp = [], [], []
        for S, side, _x in SIDES:
            for part, a, b in (("upperarm", "arm", "elbow"), ("forearm", "elbow", "hand"), ("thigh", "leg", "knee"), ("shin", "knee", "foot")):
                for t in (0.15, 0.38, 0.62, 0.85):
                    pts.append(g(f"{side}_{a}") * (1 - t) + g(f"{side}_{b}") * t)
                    rad.append(RADIUS[part])
                    grp.append(f"{S}_{part}")
        for a, b, rr in (("hips", "spine_1", 0.10), ("spine_1", "spine_2", 0.10), ("spine_2", "spine_3", 0.11), ("spine_3", "neck", 0.10)):
            pts.append((g(a) + g(b)) / 2)
            rad.append(rr)
            grp.append("trunk")
        pts.append((self._site_mid(P)))
        rad.append(0.085)
        grp.append("head")
        return torch.stack(pts, 1), torch.tensor(rad, dtype=T), grp

    def _site_mid(self, P):
        g = lambda n: P[:, self.pos[self.rig.idx[n]]]  # noqa: E731
        d = g("head") - g("neck")
        return g("head") + d / d.norm(dim=-1, keepdim=True) * 0.08


def pair_mask(grp):
    """Which capsule points must keep apart: not the same part, not neighbours at a joint."""
    near = {frozenset(x) for S in "LR" for x in ((f"{S}_upperarm", f"{S}_forearm"), (f"{S}_thigh", f"{S}_shin"), (f"{S}_upperarm", "trunk"),
                                                 (f"{S}_thigh", "trunk"))} | {frozenset(("trunk", "head")), frozenset(("L_thigh", "R_thigh"))}  # fmt: skip
    n = len(grp)
    return torch.tensor([[i < j and grp[i] != grp[j] and frozenset((grp[i], grp[j])) not in near for j in range(n)] for i in range(n)])


def names_to_vec(d: dict) -> torch.Tensor:
    from rig import to_vector

    return to_vector(d).to(T)


__all__ = ["Body", "INDEX", "NAMES", "LO", "HI", "T", "names_to_vec", "pair_mask"]
