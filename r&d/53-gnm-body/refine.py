"""What GNM leaves out, added by us after posing: softer joints, hand shapes, closed eyes, weight on the floor.

Google ships this preview without trained pose corrections. soften() is the known "delta mush" method: smooth the
posed skin, then put the detail of the rest pose back in each point's own frame. It mends sharp folds without training.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from scipy import sparse

from rig import Rig, rot

FINGERS = ("index", "middle", "ring", "pinky")
# Degrees. curl: three finger joints; spread: fingers apart; thumb: (across the palm, bend of its two outer joints, beside the palm)
HANDS = {
    "rest": dict(curl=(6, 10, 6), spread=0, thumb=(0, 0, 0)),
    "relaxed": dict(curl=(16, 24, 14), spread=-2, thumb=(8, 12, 0)),
    "flat": dict(curl=(-6, -6, -4), spread=4, thumb=(0, 0, 45)),  # palm on the floor
    "straight": dict(curl=(-4, -8, -5), spread=-3, thumb=(4, 0, 25)),  # warrior, raised arms, prayer
    "grip": dict(curl=(48, 58, 34), spread=-2, thumb=(38, 32, 0)),  # around an ankle or a foot
    "chin": dict(curl=(10, 16, 10), index=(52, 52, 24), spread=0, thumb=(26, 22, 0)),  # thumb and first finger meet
    "clasp": dict(curl=(38, 48, 26), spread=0, thumb=(20, 20, 0)),  # behind the head
    "drop": dict(curl=(4, 10, 8), spread=0, thumb=(12, 8, 0)),  # the hanging hand of the dancing Shiva
}


def hand_rotations(rig: Rig, left: str, right: str) -> dict:
    """{joint index: canonical 3x3 turn} for the finger joints of both hands."""
    out = {}

    def deg(v):
        return torch.tensor(float(np.radians(v)), dtype=torch.float64)

    for side, x, name in (("left", 1.0, left), ("right", -1.0, right)):
        h = HANDS[name]
        for i, f in enumerate(FINGERS):
            for k, c in enumerate(h.get(f, h["curl"])):
                q = rot(2, deg(-x * c))
                if k == 0:
                    q = rot(0, deg((i - 1.4) * h["spread"])) @ q
                out[rig.idx[f"{side}_hand_{f}_{k + 1}"]] = q
        across, bend, beside = h["thumb"]
        out[rig.idx[f"{side}_hand_thumb_1"]] = rot(1, deg(x * beside)) @ rot(1, deg(-x * across * 0.6)) @ rot(0, deg(across * 0.5))
        for k in (2, 3):
            out[rig.idx[f"{side}_hand_thumb_{k}"]] = rot(0, deg(bend * 0.7)) @ rot(2, deg(-x * bend * 0.6))
    return out


@lru_cache(maxsize=1)
def closed_eyes():
    """Expression numbers that close both eyes: the eye parts of Google's own left and right wink."""
    from gnm.shape import gnm_numpy, semantic_sampler as ss
    from rig import load_model

    names = [str(n) for n in load_model().expression_names]
    s = ss.ExpressionSampler.from_local(gnm_numpy.GNMMajorVersion.V4 if gnm_numpy.GNMMajorVersion.V4 in ss._EXPRESSION_DECODER_PATHS
                                        else next(iter(ss._EXPRESSION_DECODER_PATHS)))  # fmt: skip
    z = np.zeros(len(names), np.float32)
    for cls, part in ((ss.Expression.WINK_LEFT, "left_eye_region"), (ss.Expression.WINK_RIGHT, "right_eye_region")):
        e = np.asarray(s.sample_expression(cls, 32, np.random.default_rng(0))).mean(0)
        pick = [i for i, n in enumerate(names) if n.startswith(part)]
        z[pick] = e[pick]
    return z


class Rounder:
    """Keeps the skin around a bent joint as full as it was. Turning about a joint never changes a point's distance
    to it, but blending two turned positions, as GNM does, cuts the corner and brings the point closer."""

    JOINTS = [f"{s}_{j}" for s in ("left", "right") for j in ("leg", "knee", "foot", "arm", "elbow", "hand", "toe_base",
              *(f"hand_{f}_{k}" for f in (*FINGERS, "thumb") for k in (1, 2, 3)))]  # fmt: skip

    def __init__(self, rig: Rig):
        m, self.rig = rig.model, rig
        W = np.asarray(m.skinning_weights, float)
        kids = {j: [j] for j in range(len(rig.names))}
        for j in reversed(range(1, len(rig.names))):
            kids[rig.parents[j]] += kids[j]
        self.blend = {}
        for n in self.JOINTS:
            j = rig.idx[n]
            share = W[kids[j]].sum(0)  # 1 beyond the joint, 0 before it
            b = np.clip(4 * share * (1 - share), 0, 1)
            pick = np.flatnonzero(b > 0.02)
            self.blend[j] = (pick, b[pick])

    def __call__(self, rest, posed, J0, J):
        out = posed.copy()
        for j, (pick, b) in self.blend.items():
            d0 = np.linalg.norm(rest[pick] - J0[j], axis=1)
            v = out[pick] - J[j]
            d = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
            out[pick] = J[j] + v * (1 + b * (np.clip(d0 / d, 1, 1.8) - 1))[:, None]
        return out


class Softener:
    def __init__(self, rig: Rig, rounds=40):
        self.rounder = Rounder(rig)
        m = self.model = rig.model
        self.rounds = rounds
        q = np.asarray(m.quads)
        n = m.num_vertices
        e = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]])
        A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
        A.data[:] = 1
        self.L = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        self.quads = q
        groups = [str(g) for g in m.vertex_group_names]
        face = np.asarray(m.vertex_groups[groups.index("head")]) > 0.5
        hands = np.zeros(n)
        for g in ("left_hand", "right_hand"):
            hands = np.maximum(hands, np.asarray(m.vertex_groups[groups.index(g)], float))
        w = np.where(face, 0.0, 1.0)
        for _ in range(12):  # soft border at the neck
            w = np.where(face, np.minimum(self.L @ w, 1), self.L @ w)
        self.w = np.clip(w, 0, 1) * (1 - 0.75 * hands)  # fingers are thin: smooth them less

    def _smooth(self, V):
        for _ in range(self.rounds):
            V = 0.5 * V + 0.5 * (self.L @ V)
        return V

    def _frames(self, V):
        """An own set of axes per point from its normal and one steady direction along the skin."""
        q = self.quads
        fn = np.cross(V[q[:, 2]] - V[q[:, 0]], V[q[:, 3]] - V[q[:, 1]])
        N = np.zeros_like(V)
        for k in range(4):
            np.add.at(N, q[:, k], fn)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        T = np.zeros_like(V)
        first = self._neighbour
        T = V[first] - V
        T -= N * (T * N).sum(1, keepdims=True)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
        return np.stack([N, T, np.cross(N, T)], 2)

    @property
    def _neighbour(self):
        if not hasattr(self, "_nb"):
            L = self.L.tocsr()
            self._nb = L.indices[np.minimum(L.indptr[:-1], len(L.indices) - 1)]
        return self._nb

    def __call__(self, rest, posed):
        sr, sp = self._smooth(rest), self._smooth(posed)
        delta = np.einsum("vji,vj->vi", self._frames(sr), rest - sr)
        out = sp + np.einsum("vij,vj->vi", self._frames(sp), delta)
        return posed + self.w[:, None] * (out - posed)


def press(V, sink=0.012):
    """Let the body settle a little into the mat: flat where it carries weight instead of touching at one point."""
    y = V[:, 1] - V[:, 1].min() - sink
    soft = 0.02  # points just above the floor give way too
    y = np.where(y < -soft, 0, np.where(y < soft, (y + soft) ** 2 / (4 * soft), y))
    out = V.copy()
    out[:, 1] = y
    return out


def finish(rig: Rig, softener: Softener, angles, hands=("rest", "rest"), eyes="open", identity=None, sink=0.012):
    """Named angles -> finished vertices on the floor."""
    expr = closed_eyes() if eyes == "closed" else None
    extra = hand_rotations(rig, *hands)
    posed, joints = rig.mesh(angles, identity=identity, ground=False, extra=extra, expression=expr)
    ident = np.zeros(rig.model.identity_dim, np.float32) if identity is None else identity
    rest = np.asarray(rig.model(identity=ident, expression=expr))
    if identity is None:  # joint places are known for the neutral body only
        posed = softener.rounder(rest, posed, rig.J0.numpy(), joints)
    return press(softener(rest, posed), sink)
