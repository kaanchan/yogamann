"""The dressed figure for the player: GNM's body with a top, leggings and hair in the picture agent's colours.

    figure.py OUT.npz     V (rest points), N, I4/W4 (four strongest joints), F (triangles), M (masks), J (rest joints)

Clothes are the skin itself, moved out a few millimetres, with a mask in metres from the edge of each piece.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from body import NAMES, Body
from flow import HALF, helper_weights, ready
from solve import Solver


def smooth(x, a, b):
    u = np.clip((x - a) / (b - a), 0, 1)
    return u * u * (3 - 2 * u)


def normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)


def ball(c, r, squash, nu=20, nv=14):
    """A closed little ball (the knot of hair)."""
    P, F = [], []
    for i in range(nv + 1):
        for j in range(nu):
            t, p = np.pi * i / nv, 2 * np.pi * j / nu
            P.append(c + r * squash * np.array([np.sin(t) * np.cos(p), np.cos(t), np.sin(t) * np.sin(p)]))
    for i in range(nv):
        for j in range(nu):
            a, b = i * nu + j, i * nu + (j + 1) % nu
            F += [(a, b, a + nu), (b, b + nu, a + nu)]
    return np.array(P), np.array(F)


def slim(V, W, b, i, J):
    """An ordinary slender build: the model's middle is wide and its belly stands out, most of all when it bends back."""
    limbs = W[:, [b.pos[i[f"{s}_{n}"]] for s in ("left", "right") for n in ("arm", "elbow", "hand", "hand_middle_1", "knee", "foot", "toe_base")]].sum(1)
    w = np.clip(1 - limbs, 0, 1)
    waist, hip, chest = J[i["spine_1"]][1] + 0.05, J[i["left_leg"]][1] + 0.02, J[i["spine_3"]][1] + 0.02
    g = lambda y, s: np.exp(-(((V[:, 1] - y) / s) ** 2))  # noqa: E731
    side = 1 - w * (0.15 * g(waist, 0.10) + 0.05 * g(chest, 0.12) + 0.03 * g(hip, 0.10))
    deep = 1 - w * (0.20 * g(waist - 0.03, 0.12) + 0.10 * g(chest, 0.10) + 0.07 * g(hip, 0.09))
    out = V.copy()
    out[:, 0] *= side
    back = J[i["spine_1"]][2] - 0.045  # the back keeps its place, the front goes in
    out[:, 2] = np.where(V[:, 2] > back, back + (V[:, 2] - back) * deep, V[:, 2])
    return out


def spread(W, F, firm, rounds=14):
    """Lets the hold of the joints on the skin pass over more softly to the neighbour (no edges at seat, knee, shoulder
    and waist). Head, hands and feet stay as they are."""
    from scipy.sparse import coo_matrix, diags

    a = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = len(W)
    A = coo_matrix((np.ones(2 * len(a)), (np.r_[a[:, 0], a[:, 1]], np.r_[a[:, 1], a[:, 0]])), shape=(n, n)).tocsr()
    A.data[:] = 1
    A = diags(1 / np.maximum(1, np.asarray(A.sum(1)).ravel())) @ A
    go = np.clip(1 - 2 * firm, 0, 1)[:, None] * 0.7
    for _ in range(rounds):
        W = W * (1 - go) + (A @ W) * go
    return W / W.sum(1, keepdims=True)


def build(sol):
    from fit import _FULL, mesh

    mesh(sol, torch.zeros(len(NAMES)), torch.zeros(3))
    b, r = sol.b, sol.b.rig
    V, W, Q = _FULL["V"].copy(), _FULL["W"], _FULL["F"]
    full = np.asarray(r.model.skinning_weights, float)
    full = full if full.shape[0] == len(V) else full.T
    J, i = r.J0.double().numpy(), r.idx
    j = lambda n: J[i[n]]  # noqa: E731
    k = lambda n: b.pos[i[n]]  # noqa: E731
    F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    V = slim(V, W, b, i, J)
    N = normals(V, F)
    top_y = V[:, 1].max()
    arm = {s: W[:, [k(f"{s}_{n}") for n in ("arm", "elbow", "hand", "hand_middle_1")]].sum(1) for s in ("left", "right")}
    arms = arm["left"] + arm["right"]
    leg = {s: W[:, [k(f"{s}_{n}") for n in ("leg", "knee", "foot", "toe_base")]].sum(1) for s in ("left", "right")}
    legs = leg["left"] + leg["right"]
    # the top: under a round neck line, to the wrists, down over the hips
    neck = j("neck")
    c_neck = neck + np.array([0, -0.012, 0.012])
    d_neck = np.linalg.norm((V - c_neck) / [1.0, 0.85, 1.0], axis=1) - 0.088  # a round neck line close to the neck
    up = W[:, k("head")] + W[:, k("neck")]
    low = np.where(V[:, 2] < neck[2], 0.035, 0.01)  # behind, the edge runs straight across the nape
    d_neck = np.where(V[:, 1] > neck[1] + low, np.minimum(d_neck, (0.45 - up) * 0.06), d_neck)  # throat and nape stay free
    d_neck = np.where((V[:, 2] < neck[2] - 0.005) & (V[:, 1] <= neck[1] + 0.035), np.maximum(d_neck, neck[1] + 0.035 - V[:, 1]), d_neck)
    d_wrist = np.full(len(V), 1.0)
    for s in ("left", "right"):
        e, h = j(f"{s}_elbow"), j(f"{s}_hand")
        ax = (h - e) / np.linalg.norm(h - e)
        d = (h - V) @ ax + 0.0
        d_wrist = np.where(arm[s] > 0.35, np.minimum(d_wrist, d), d_wrist)
    hem = j("left_leg")[1] + 0.065  # above the fold of the hip
    d_hem = np.where(arms > 0.35, 1.0, V[:, 1] - hem)
    d_top = np.minimum(np.minimum(d_neck, d_wrist), d_hem)
    # leggings: from under the top to the ankles
    d_leg = np.where(arms > 0.35, -1.0, np.minimum(j("left_leg")[1] + 0.14 - V[:, 1], V[:, 1] - (j("left_foot")[1] + 0.045)))
    # hair: a cap from the forehead over the ears down to the nape
    head = W[:, k("head")] + W[:, k("neck")]
    ear = V[r.surface[3][1]]
    y = V[:, 1] - ear[1]
    z = V[:, 2] - ear[2]
    line = np.interp(z, [-0.09, -0.03, -0.012, 0.02, 0.05, 0.10], [-0.075, -0.055, 0.01, 0.045, 0.075, 0.098])
    d_hair = np.where((head > 0.5) & (V[:, 1] > neck[1] + 0.03), (y - line) * 0.8, -1.0)
    e = np.stack([np.abs(V[:, 0]) - abs(ear[0]) + 0.004, V[:, 1] - ear[1], V[:, 2] - ear[2] + 0.004], 1)
    is_ear = (np.linalg.norm(e / [1.0, 1.35, 1.0], axis=1) < 0.030) & (np.abs(V[:, 0]) > abs(ear[0]) - 0.017)
    d_hair = np.where(is_ear, -0.01, d_hair)
    # cloth and hair lie on the skin
    out = 0.004 * smooth(np.maximum(d_top, d_leg), -0.002, 0.006) + 0.003 * smooth(d_top, -0.02, 0.025) + 0.011 * smooth(d_hair, -0.002, 0.018)
    out *= np.where(is_ear, 0, 1)
    V1 = V + N * out[:, None]
    # which limb, for the lighter near and the darker far one
    side = np.where(arms > legs, arm["left"] - arm["right"], leg["left"] - leg["right"])
    side = np.where(arms > legs, side * smooth(arms, 0.3, 0.9), side * smooth(j("left_leg")[1] + 0.02 - V[:, 1], 0, 0.12))
    # breath: chest and belly
    c, bl = j("spine_3"), j("spine_1")
    g = lambda p, s: np.exp(-(((V - p) / s) ** 2).sum(1))  # noqa: E731
    br = 0.8 * g(c + [0, 0.0, 0.09], [0.13, 0.12, 0.10]) + 1.0 * g(bl + [0, -0.01, 0.10], [0.12, 0.11, 0.09])
    br = np.clip(br * (1 - np.clip(arms, 0, 1)), 0, 1)
    eye = full[:, [i["left_eye"], i["right_eye"]]].sum(1) > 0.5
    # the knot
    nape = V[(np.abs(V[:, 0]) < 0.01) & (np.abs(y + 0.035) < 0.012) & (head > 0.5)]
    p = nape[nape[:, 2].argmin()]
    kv, kf = ball(p + [0, 0.004, -0.024], 0.034, np.array([1.05, 1.0, 0.85]))
    n0 = len(V1)
    V1 = np.concatenate([V1, kv])
    F = np.concatenate([F, kf + n0])
    W = np.concatenate([W, np.tile(np.eye(W.shape[1])[k("head")], (len(kv), 1))])
    M = np.stack([d_top, d_leg, d_hair, side, br, eye * 1.0], 1)
    M = np.concatenate([M, np.tile([-1, -1, 0.05, 0, 0, 0], (len(kv), 1))])
    N = normals(V1, F)
    knot = V1[n0:] - V1[n0:].mean(0)
    N[n0:] = knot / np.linalg.norm(knot, axis=1, keepdims=True)
    used = np.unique(F)
    new = np.full(len(V1), -1)
    new[used] = np.arange(len(used))
    V1, N, W, M, F = V1[used], N[used], W[used], M[used], new[F]
    W = spread(helper_weights(sol, W), F, W[:, [k(n) for n in ("head", "left_hand", "right_hand", "left_hand_middle_1", "right_hand_middle_1", "left_foot", "right_foot", "left_toe_base", "right_toe_base")]].sum(1))
    I4 = np.argsort(-W, 1)[:, :4]
    W4 = np.take_along_axis(W, I4, 1)
    W4 /= W4.sum(1, keepdims=True)
    eyes = np.stack([j("left_eye"), j("right_eye")])
    return dict(V=V1, N=N, I4=I4, W4=W4, F=F, M=M, J=np.concatenate([b.J0k.numpy(), [j(c) for c, _ in HALF]]), eyes=eyes, top=top_y, pick=used)


if __name__ == "__main__":
    f = build(ready(Solver(Body(fingers=True))))
    np.savez_compressed(sys.argv[1], **{k: v.astype(np.float32) if np.asarray(v).dtype.kind == "f" else v for k, v in f.items()})
    print("points", len(f["V"]), "triangles", len(f["F"]), "joints", len(f["J"]), "eyes", f["eyes"].round(3).tolist(), "head top", f["top"])
