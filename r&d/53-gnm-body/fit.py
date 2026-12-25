"""Fit GNM Body to 2D points: joint angles, proportions and place in front of the camera.

The picture gives no depth. What decides it here: joint limits, a pull toward the standing
rest pose, bone lengths that must stay human, and trying many starts. A small error in
pixels therefore does NOT prove that the depth is right; test_fit.py and `selftest` measure that
on bodies whose true pose is known.

    python fit.py photos      fit every picture in work/points.json -> work/fits.json
GNM_TAG, GNM_THREADS and GNM_OVERLAP (weight, 0 = off) in the environment allow parallel runs.
    python fit.py selftest    project the 15 known poses, fit them, compare in 3D -> work/selftest.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

from rig import INDEX, LIMITS, NAMES, ROOT, Rig, to_dict, to_vector
from studio import WORK

N_PROP = 8  # proportions: the first 8 of GNM's 61 correlated bone-length modes; soft shape is not visible in points
FOCAL = 1.4  # assumed focal length, as a share of the longer picture side (about 39 degrees of view)
OVERLAP = float(os.environ.get("GNM_OVERLAP", 0.5))  # weight of "no part passes through another"
HAND = {k + b: (s, f) for s, b in (("left", 91), ("right", 112)) for k, f in ((5, "index"), (9, "middle"), (17, "pinky"))}
BODY = [0, 1, 2, 3, 4, *range(5, 23)]
KEYS = BODY + sorted(HAND)
WEIGHT = torch.tensor([0.5 if k < 5 else 1.0 if k < 17 else 0.5 if k < 23 else 0.35 for k in KEYS], dtype=torch.float64)
_SMALL = ("knee_rot", "ankle_inv", "toe_flex", "clav_up", "clav_fwd", "wrist_dev", "finger_flex", "wrist_flex", "wrist_pron", "thumb_out")


def _sigma(n):
    if n in ROOT:
        return 1e6
    base = n[2:] if n[:2] in ("L_", "R_") else n
    if base in _SMALL:
        return 20.0
    return {"spine_flex": 45, "spine_side": 25, "spine_twist": 25, "neck_flex": 25, "neck_side": 20, "neck_twist": 40,
            "ankle_point": 30, "hip_rot": 45, "hip_abd": 40, "arm_rot": 45}.get(base, 80.0)  # fmt: skip


SIGMA = torch.tensor([_sigma(n) for n in NAMES], dtype=torch.float64)
LO = torch.tensor([LIMITS.get(n, (-1e9, 1e9))[0] for n in NAMES], dtype=torch.float64)
HI = torch.tensor([LIMITS.get(n, (-1e9, 1e9))[1] for n in NAMES], dtype=torch.float64)


def camera(w, h):
    return {"f": FOCAL * max(w, h), "cx": w / 2, "cy": h / 2, "w": int(w), "h": int(h)}


def points3d(rig, a, prop):
    P, pts, G = rig.forward(a, prop)
    for k, (side, f) in HAND.items():
        pts[k] = P[..., rig.idx[f"{side}_hand_{f}_1"], :]
    return P, torch.stack([pts[k] for k in KEYS], -2), G


# Balls inside the body (metres), to notice one part passing through another.
_TORSO = [("hips", 0.06, 0.10), ("spine_1", 0.06, 0.09), ("spine_2", 0.06, 0.09), ("spine_3", 0.07, 0.10)]
_ARM = [("elbow", "elbow", 0, 0.04), ("elbow", "hand", 0.5, 0.035), ("hand", "hand", 0, 0.03), ("hand", "hand_middle_1", 1, 0.025)]
_LEG = [("leg", "knee", 0.45, 0.075), ("leg", "knee", 0.75, 0.06), ("knee", "knee", 0, 0.05), ("knee", "foot", 0.35, 0.05),
        ("knee", "foot", 0.7, 0.04), ("foot", "toe_base", 0.5, 0.035)]  # fmt: skip


def overlap(rig, P, G):
    """How deep arms, legs, trunk and head sink into each other: sum of squares, in units of 2 cm."""
    def balls(side, parts):
        c = [P[..., rig.idx[f"{side}_{a}"], :] * (1 - t) + P[..., rig.idx[f"{side}_{b}"], :] * t for a, b, t, _ in parts]
        return torch.stack(c, -2), torch.tensor([r for *_, r in parts], dtype=P.dtype)

    c, r = [], []
    for n, dx, rad in _TORSO:
        j = rig.idx[n]
        for s in (1, -1):
            c.append(P[..., j, :] + s * dx * G[..., j, :, 0])
            r.append(rad)
    j = rig.idx["head"]
    c.append(P[..., j, :] + 0.08 * G[..., j, :, 1])
    r.append(0.085)
    trunk = (torch.stack(c, -2), torch.tensor(r, dtype=P.dtype))
    la, ra, ll, rl = balls("left", _ARM), balls("right", _ARM), balls("left", _LEG), balls("right", _LEG)
    low_l, low_r = (ll[0][..., 2:, :], ll[1][2:]), (rl[0][..., 2:, :], rl[1][2:])
    total = 0
    for (p, rp), (q, rq) in ((la, trunk), (ra, trunk), (la, ll), (la, rl), (ra, ll), (ra, rl), (la, ra), (ll, low_r), (low_l, rl),
                             (low_l, trunk), (low_r, trunk)):  # fmt: skip
        d = (p[..., :, None, :] - q[..., None, :, :]).square().sum(-1).add(1e-9).sqrt()
        total = total + ((rp[:, None] + rq[None, :] - d).clamp_min(0) / 0.02).square().sum((-1, -2))
    return total


def project(X, t, cam):
    X = X + t[..., None, :]
    z = (-X[..., 2]).clamp_min(0.05)
    return torch.stack([cam["cx"] + cam["f"] * X[..., 0] / z, cam["cy"] - cam["f"] * X[..., 1] / z], -1)


# Plain shapes to start from, written roughly and not tuned to any picture's points.
BASICS = [dict(b) for b in (
    dict(L_hip_flex=85, L_knee_flex=85, R_hip_flex=-25, R_knee_flex=10, arm_flex=170),  # lunge
    dict(L_hip_flex=-25, L_knee_flex=10, R_hip_flex=85, R_knee_flex=85, arm_flex=170),
    dict(hip_flex=115, knee_flex=140, hip_abd=20, arm_flex=60),  # squat
    dict(hip_flex=90, arm_flex=30),  # sitting, legs forward
    dict(L_hip_flex=80, L_hip_abd=30, L_hip_rot=80, L_knee_flex=120, R_hip_flex=-25, R_knee_flex=90, spine_flex=-30),  # pigeon
    dict(R_hip_flex=80, R_hip_abd=30, R_hip_rot=80, R_knee_flex=120, L_hip_flex=-25, L_knee_flex=90, spine_flex=-30),
    dict(root_pitch=85, hip_flex=85, L_hip_abd=-30, R_hip_abd=60, spine_twist=35, arm_flex=70, elbow_flex=90),  # arm balance, legs to one side
    dict(root_pitch=85, hip_flex=85, L_hip_abd=60, R_hip_abd=-30, spine_twist=-35, arm_flex=70, elbow_flex=90),
)]  # fmt: skip


def starts(library):
    """Known poses and a few plain ones, each seen from eight sides."""
    plain = [to_vector(b) for b in ({}, dict(root_pitch=80), dict(root_pitch=-80))]
    base = [*(to_vector(b) for b in BASICS), *plain, *library]
    out = []
    for v in base:
        for yaw in range(0, 360, 45):
            u = v.clone()
            u[INDEX["root_yaw"]] += yaw
            out.append(u)
    return torch.stack(out)


def fit(rig, target, conf, cam, library, coarse=80, fine=350, keep=24, face_seen=False):
    """face_seen: the detector sees a face, so the head may not look away from the camera.
    target (len(KEYS), 2) pixels, conf (len(KEYS),) -> best result as a dict of tensors."""
    w = torch.where(conf > 0.3, conf, torch.zeros_like(conf)) * WEIGHT
    a = starts(library)
    extent = float((target[conf > 0.3].max(0).values - target[conf > 0.3].min(0).values).norm())
    with torch.no_grad():
        X = points3d(rig, a, None)[1]
        size = (X.max(-2).values - X.min(-2).values)[..., :2].norm(dim=-1)
        z = cam["f"] * size / extent
        mid = (target * w[:, None]).sum(0) / w.sum()
        c = (X * w[:, None]).sum(-2) / w.sum()
        t = torch.stack([(mid[0] - cam["cx"]) / cam["f"] * z - c[:, 0], -(mid[1] - cam["cy"]) / cam["f"] * z - c[:, 1], -z - c[:, 2]], -1)
    prop = torch.zeros(len(a), N_PROP, dtype=torch.float64)

    def energy(a, prop, t, soft):
        P, X, G = points3d(rig, a, prop)
        height_px = 1.7 * cam["f"] / (-t[:, 2] - X[..., 2].mean(-1)).clamp_min(0.2)
        e2 = ((project(X, t, cam) - target) ** 2).sum(-1) / height_px.detach()[:, None] ** 2
        data = (w * e2 / (e2 + soft**2) * soft**2).sum(-1) / 0.012**2  # robust: a far-off point stops pulling
        away = 40.0 * (-G[..., rig.idx["head"], 2, 2] - 0.1).clamp_min(0) ** 2 if face_seen else 0.0
        rest = ((a / SIGMA) ** 2).sum(-1)
        through = overlap(rig, P, G) if OVERLAP else 0.0
        return data + 0.6 * rest + 1.0 * (prop**2).sum(-1) + OVERLAP * through + away, e2.sqrt()

    def run(a, prop, t, steps, lr, soft, free_pose):
        a, prop, t = (v.clone().requires_grad_() for v in (a, prop, t))
        groups = [{"params": [a], "lr": lr}, {"params": [t], "lr": 0.02}]
        if free_pose:
            groups.append({"params": [prop], "lr": 0.03})
        opt = torch.optim.Adam(groups)
        mask = torch.tensor([1.0 if free_pose or n in ROOT else 0.0 for n in NAMES], dtype=torch.float64)
        for k in range(steps):
            opt.zero_grad()
            E, _ = energy(a, prop, t, soft)
            E.sum().backward()
            a.grad *= mask
            for g, base in zip(opt.param_groups, (lr, 0.02, 0.03)):
                g["lr"] = base * (0.5 * (1 + math.cos(math.pi * k / steps)) + 0.02)
            opt.step()
            with torch.no_grad():
                a.clamp_(LO, HI)
        with torch.no_grad():
            E, e = energy(a, prop, t, 0.06)
        return a.detach(), prop.detach(), t.detach(), E, e

    a, prop, t, E, _ = run(a, prop, t, coarse, 4.0, 0.3, False)
    # The rough shapes get places of their own: in one common list they once pushed the right squat out of photo 2.
    n = 8 * len(BASICS)
    best = torch.cat([E[:n].argsort()[: keep // 2], n + E[n:].argsort()[:keep]])
    a, prop, t, E, _ = run(a[best], prop[best], t[best], fine, 3.0, 0.15, True)
    best = E.argsort()[:6]
    a, prop, t, E, e = run(a[best], prop[best], t[best], 150, 0.8, 0.06, True)
    order = E.argsort()
    i = order[0]
    return {"angles": a[i], "prop": prop[i], "t": t[i], "energy": float(E[i]), "err": e[i],
            "others": [(float(E[j]), a[j], prop[j], t[j]) for j in order[1:]]}  # fmt: skip


def standing_height(rig, prop):
    V, _ = rig.mesh(torch.zeros(len(NAMES), dtype=torch.float64), prop)
    return float(V[:, 1].max())


def measure(rig, r, target, conf, cam):
    """Error in pixels over the points the detector was sure of; share = divided by the standing height in pixels."""
    P, X, _ = points3d(rig, r["angles"], r["prop"])
    d = (project(X, r["t"], cam) - target).norm(dim=-1)
    height = standing_height(rig, r["prop"])
    height_px = height * cam["f"] / float(-(r["t"][2] + P[:, 2].mean()))
    out = {"height_px": round(height_px, 1), "height_m": round(height, 3)}
    for name, keys in (("body", range(5, 17)), ("all", KEYS)):
        m = torch.tensor([k in keys for k in KEYS]) & (conf > 0.3)
        out[f"{name}_px"] = round(float(d[m].mean()), 1)
        out[f"{name}_px_worst"] = round(float(d[m].max()), 1)
        out[f"{name}_share"] = round(100 * float(d[m].mean()) / height_px, 2)
    return out


def align(A, B):
    """Best turn, size and shift of A onto B (Procrustes), so only the pose itself is compared."""
    a, b = A - A.mean(0), B - B.mean(0)
    U, S, Vt = np.linalg.svd(a.T @ b)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return a @ (U @ D @ Vt) * (S * np.diag(D)).sum() / (a**2).sum() + B.mean(0)


def library_angles(skip=None):
    data = json.loads((WORK / "poses.json").read_text())
    return {n: to_vector(p["angles"]) for n, p in data.items() if n != skip}


JOINTS = ["arm", "elbow", "hand", "leg", "knee", "foot"]


def selftest_one(rig, name, truth, yaw, noise_px=3.0, seed=0, library=None):
    rng = np.random.default_rng(seed)
    a = truth.clone()
    a[INDEX["root_yaw"]] += yaw
    prop = torch.tensor(rng.normal(size=N_PROP) * 0.7)
    cam = camera(800, 800)
    P, X, _ = points3d(rig, a, prop)
    t = -P.mean(0) + torch.tensor([0, 0, -4.0], dtype=torch.float64)
    target = project(X, t, cam) + torch.tensor(rng.normal(size=(len(KEYS), 2)) * noise_px)
    conf = torch.ones(len(KEYS), dtype=torch.float64)
    others = list(library_angles(skip=name).values()) if library is None else library  # never the answer itself
    seen = bool(points3d(rig, a, prop)[2][rig.idx["head"], 2, 2] > 0.1)  # as a detector would tell
    r = fit(rig, target, conf, cam, others, face_seen=seen)
    Q = points3d(rig, r["angles"], r["prop"])[0]
    ids = [rig.idx[f"{s}_{j}"] for s in ("left", "right") for j in JOINTS] + [rig.idx[n] for n in ("head", "neck", "hips")]
    A, B = Q[ids].numpy(), P[ids].numpy()
    height = standing_height(rig, prop)
    big = [i for i, n in enumerate(NAMES) if n.endswith(("hip_flex", "knee_flex", "elbow_flex", "spine_flex"))]
    m = measure(rig, r, target, conf, cam)
    return {"pose": name, "yaw": yaw, "px": m["body_px"], "share": m["body_share"],
            "joint3d_cm": round(100 * float(np.linalg.norm(align(A, B) - B, axis=1).mean()), 1),
            "joint3d_share": round(100 * float(np.linalg.norm(align(A, B) - B, axis=1).mean()) / height, 1),
            "bend_error_deg": round(float((r["angles"] - a)[big].abs().mean()), 1),
            "angles": to_dict(r["angles"]), "prop": r["prop"].tolist(), "t": r["t"].tolist()}  # fmt: skip


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("GNM_THREADS", 4)))
    rig, what, only = Rig(), sys.argv[1], sys.argv[2:]
    tag = os.environ.get("GNM_TAG", "")  # own file per process; merge.py joins them
    store = WORK / ({"photos": "fits", "selftest": "selftest"}[what] + tag + ".json")
    done = json.loads(store.read_text()) if store.exists() else {}
    if what == "photos":
        lib = list(library_angles().values())
        for name, d in json.loads((WORK / "points.json").read_text()).items():
            if only and name not in only:
                continue
            t0 = time.time()
            cam = camera(*d["size"])
            tries = []
            for reading in d["readings"]:
                target = torch.tensor(reading["points"], dtype=torch.float64)[KEYS]
                conf = torch.tensor(reading["conf"], dtype=torch.float64)[KEYS].clamp(0, 1)
                face = float(np.mean(reading["conf"][23:91])) > 0.6
                r = fit(rig, target, conf, cam, lib, face_seen=face)
                tries.append((r["energy"], reading["turn"], r, target, conf))
            tries.sort(key=lambda v: v[0])  # the reading that a human body explains best
            _, turn, r, target, conf = tries[0]
            m = measure(rig, r, target, conf, cam)
            done[name] = {**m, "camera": cam, "angles": to_dict(r["angles"]), "prop": r["prop"].tolist(), "t": r["t"].tolist(),
                          "energy": r["energy"], "turn": turn, "energy_per_turn": {v[1]: round(v[0], 1) for v in tries},
                          "all_turns": {v[1]: {"angles": to_dict(v[2]["angles"]), "prop": v[2]["prop"].tolist(), "t": v[2]["t"].tolist(),
                                               **measure(rig, v[2], v[3], v[4], cam)} for v in tries},
                          "seconds": round(time.time() - t0)}  # fmt: skip
            print(name, m, done[name]["energy_per_turn"], done[name]["seconds"], "s", flush=True)
            store.write_text(json.dumps(done, indent=1))
    else:
        for name, truth in library_angles().items():
            if only and not any(name.lower().startswith(o.lower()) for o in only):
                continue
            for yaw in (20, 65):
                r = selftest_one(rig, name, truth, yaw)
                done[f"{name}@{yaw}"] = r
                print({k: v for k, v in r.items() if k not in ("angles", "prop", "t")}, flush=True)
                store.write_text(json.dumps(done, indent=1))
