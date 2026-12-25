"""Solver: wanted angles + contacts (+ optional 2D joints of the book picture) -> a pose that holds.

A pose is {"a": {angle: degrees}, "c": [contact, ...]}. A contact is a list:
    ["L_palm", "floor"]              the place rests on the floor
    ["L_sole", "R_thigh_in", 0.05]   two places touch (within the distance in metres)
    ["L_palm", "xz:L_shoulder", 0.1] the place stands under / over the other one
Everything runs in batches: several starts for one still, or all frames of an animation.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from body import HI, INDEX, LO, NAMES, T, Body, names_to_vec, pair_mask

torch.set_num_threads(3)
SOFT = torch.tensor([0.3 if n.startswith("root") else 1.6 if n.endswith("knee_rot") or "clav" in n else 0.8 if n.startswith(("spine", "neck")) else 1.0
                     for n in NAMES], dtype=T)  # fmt: skip


class Solver:
    def __init__(self, body: Body | None = None):
        self.b = body or Body()
        self.mask = None

    # ---- the terms -----------------------------------------------------------
    def contact(self, G, P, c):
        """-> (B,) distance in metres beyond what is allowed."""
        p = self.b.site(G, P, c[0])
        if c[1] == "floor":
            return (p[:, 1] - 0.004).abs()
        tol = c[2] if len(c) > 2 else 0.05
        if c[1].startswith("xz:"):
            q = self.b.site(G, P, c[1][3:])
            return torch.relu(((p - q)[:, [0, 2]].square().sum(1) + 1e-8).sqrt() - tol)
        return torch.relu(((p - self.b.site(G, P, c[1])).square().sum(1) + 1e-8).sqrt() - tol)

    def overlap(self, P):
        X, r, grp = self.b.capsules(P)
        if self.mask is None:
            self.mask = pair_mask(grp)
            self.rr = 0.78 * (r[:, None] + r[None])
        d = (X[:, :, None] - X[:, None]).square().sum(-1).add(1e-8).sqrt()
        return torch.relu(self.rr - d) * self.mask

    @staticmethod
    def project(X, cam):
        """cam (B, 6): yaw, pitch (radians), log scale, tx, ty, log distance -> picture points (y down)."""
        y, p, s, tx, ty, ld = cam.unbind(1)
        cy, sy, cp, sp = torch.cos(y), torch.sin(y), torch.cos(p), torch.sin(p)
        # the camera stands at yaw y from the front, raised by p, and looks at the middle of the body
        C = X.mean(1, keepdim=True)
        q = X - C
        x1 = cy[:, None] * q[..., 0] - sy[:, None] * q[..., 2]
        z1 = sy[:, None] * q[..., 0] + cy[:, None] * q[..., 2]
        y2 = cp[:, None] * q[..., 1] - sp[:, None] * z1
        z2 = sp[:, None] * q[..., 1] + cp[:, None] * z1
        D = ld.exp()[:, None]
        f = s.exp()[:, None] * D / (D - z2).clamp(min=0.5)
        return torch.stack([x1 * f + tx[:, None], -y2 * f + ty[:, None]], -1)

    # ---- the solver ----------------------------------------------------------
    def run(self, a0, contacts, steps=260, free=1.0, kp=None, cam=None, w2d=1.0, fix=None, smooth=0.0, root0=None, frames=None, lr=1.6):
        """a0 (B, D) wanted angles; contacts: one list, or per row a list of (contact, weight).

        kp = (points (25, 2) normalised, weights (25,)) for one picture; cam (B, 6) start cameras.
        smooth > 0: rows are frames of one movement and neighbours stay close.
        """
        B = a0.shape[0]
        a = a0.clone().clamp(LO, HI).requires_grad_()
        if root0 is None:
            with torch.no_grad():
                G, P = self.b.fk(a, torch.zeros(B, 3))
                root0 = torch.zeros(B, 3)
                root0[:, 1] = -self.b.skin(G, P)[..., 1].min(1).values
        root = root0.clone().requires_grad_()
        groups = [{"params": [a], "lr": lr}, {"params": [root], "lr": 0.012}]
        if cam is not None:
            cam = cam.clone().requires_grad_()
            groups.append({"params": [cam], "lr": 0.015})
        opt = torch.optim.Adam(groups, betas=(0.85, 0.99))
        uniq, W = self._weights(contacts, B)
        scale = 1.0 / (22.0 * free)
        pull = None
        for k in range(steps):
            if k == int(steps * 0.7):
                for g in opt.param_groups:
                    g["lr"] *= 0.25
            opt.zero_grad()
            G, P = self.b.fk(a, root)
            S = self.b.skin(G, P)
            loss = (((a - a0) * scale * SOFT).square().sum(1) * 0.02).sum()
            if uniq:
                E = torch.stack([self.contact(G, P, c) for c in uniq], 1)
                loss = loss + ((E.square() * 260 + E * 1.2) * W).sum()
            loss = loss + torch.relu(-S[..., 1]).square().sum() * 60 + self.overlap(P).square().sum() * 90
            loss = loss + torch.relu(S[..., 1].min(1).values).square().sum() * 60  # something always rests on the floor
            if k >= steps // 3:
                com = self.b.com(P)
                if k % 20 == 0 or pull is None:
                    pull = self.support_target(S.detach(), com.detach())
                loss = loss + (com[:, [0, 2]] - pull).square().sum() * 25
            if kp is not None:
                q = self.project(self.b.coco(G, P), cam)
                d = (q - kp[0]).square().sum(-1)
                loss = loss + (kp[1] * d / (d + 0.02) * 0.9 + kp[1] * d * 6).sum() * w2d
                loss = loss + torch.relu(cam[:, 1] - 0.75).square().sum() * 20 + torch.relu(-0.02 - cam[:, 1]).square().sum() * 20
                loss = loss + (cam[:, 5] - 1.7).square().sum() * 0.3
            if smooth:
                loss = loss + (a[1:] - a[:-1]).square().sum() * smooth * 1e-3 + (root[1:] - root[:-1]).square().sum() * smooth * 30
                if B > 2:
                    loss = loss + (a[2:] - 2 * a[1:-1] + a[:-2]).square().sum() * smooth * 3e-3
            loss.backward()
            if fix is not None:
                a.grad[fix] = 0
                root.grad[fix] = 0
            opt.step()
            with torch.no_grad():
                a.clamp_(LO, HI)
        return a.detach(), root.detach(), (cam.detach() if cam is not None else None)

    @staticmethod
    def _weights(contacts, B):
        rows = contacts if contacts and isinstance(contacts[0], list) and contacts[0] and isinstance(contacts[0][0], (list, tuple)) \
            and not isinstance(contacts[0][0], str) else [[(c, 1.0) for c in contacts]] * B  # fmt: skip
        uniq, at = [], {}
        for row in rows:
            for c, _ in row:
                k = tuple(c)
                if k not in at:
                    at[k] = len(uniq)
                    uniq.append(c)
        W = torch.zeros(B, len(uniq))
        for i, row in enumerate(rows):
            for c, w in row:
                W[i, at[tuple(c)]] = w
        return uniq, W

    def support_target(self, S, com, margin=0.012):
        """Nearest place inside the support area to the centre of mass, seen from above."""
        out = com[:, [0, 2]].clone()
        for i in range(S.shape[0]):
            d, q = support_gap(S[i].numpy(), com[i].numpy())
            if d > 0:
                out[i] = torch.tensor(q, dtype=T)
        return out

    # ---- the checks ----------------------------------------------------------
    def check(self, a, root, contacts) -> list[dict]:
        with torch.no_grad():
            G, P = self.b.fk(a, root)
            S, com, ov = self.b.skin(G, P), self.b.com(P), self.overlap(P)
            E = [self.contact(G, P, c) for c in contacts]
        out = []
        for i in range(a.shape[0]):
            worst = max(((float(e[i]), c) for e, c in zip(E, contacts)), default=(0.0, None), key=lambda t: t[0])
            out.append({
                "contact_mm": round(worst[0] * 1000), "contact": worst[1], "floor_mm": round(-float(S[i, :, 1].min().clamp(max=0)) * 1000),
                "hover_mm": round(float(S[i, :, 1].min().clamp(min=0)) * 1000), "overlap_mm": round(float(ov[i].max()) * 1000),
                "balance_mm": round(support_gap(S[i].numpy(), com[i].numpy())[0] * 1000),
                "limits_ok": bool(((a[i] >= LO - 0.01) & (a[i] <= HI + 0.01)).all())})  # fmt: skip
        return out


def physical(c: dict) -> list[str]:
    """Names of the physical checks a pose fails."""
    bad = []
    if c["contact_mm"] > 45:
        bad.append("contact")
    if c["floor_mm"] > 25 or c["hover_mm"] > 15:
        bad.append("floor")
    if c["overlap_mm"] > 35:
        bad.append("limb through body")
    if c["balance_mm"] > 40:
        bad.append("balance")
    if not c["limits_ok"]:
        bad.append("joint limit")
    return bad


def support_gap(S, com, height=0.03):
    """-> (distance of the centre of mass outside the support area in m, nearest inside place (x, z))."""
    from scipy.spatial import ConvexHull, QhullError

    f = S[S[:, 1] < S[:, 1].min() + height][:, [0, 2]]
    p = np.array([com[0], com[2]])
    if len(f) < 3:
        q = f.mean(0)
        return float(np.linalg.norm(p - q)), q
    try:
        h = f[ConvexHull(f).vertices]
    except QhullError:
        q = f.mean(0)
        return float(np.linalg.norm(p - q)), q
    e = np.roll(h, -1, 0) - h
    n = np.stack([e[:, 1], -e[:, 0]], 1)
    if ((p - h) * n).sum(1).max() <= 0:
        return 0.0, p
    t = np.clip(((p - h) * e).sum(1) / np.maximum((e * e).sum(1), 1e-9), 0, 1)
    c = h + e * t[:, None]
    i = np.linalg.norm(c - p, axis=1).argmin()
    return float(np.linalg.norm(c[i] - p)), c[i] + (h.mean(0) - c[i]) * 0.1


# ---- the picture ---------------------------------------------------------------
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 20, 21, 22, 17, 18, 19, 24, 23]
KW = np.array([0.6, 0.2, 0.2, 0.4, 0.4] + [1.0] * 12 + [0.4, 0.2, 0.4] * 2 + [0.4, 0.4])


def picture_points(panel: dict):
    """Detector points of a panel -> (points (25, 2) around 0, about 1 body in size; weights (25,), scale in pixels)."""
    p, s = np.array(panel["pts"], float), np.array(panel["score"], float)
    use = list(range(23)) + [100, 121]
    p, s = p[use], np.clip(s[use], 0, 1)
    w = KW * np.where(s > 0.3, s, 0)
    good = w > 0
    c = (p[good].min(0) + p[good].max(0)) / 2
    size = float(np.ptp(p[good], axis=0).max())
    return (p - c) / size, w, size, c


def joint_match(q, kp, w):
    """Share of the 12 main joints (seen by the detector) closer than 8 % / mean error, in body sizes on the picture."""
    d = np.linalg.norm(q - kp, axis=1)[5:17]
    m = w[5:17] > 0
    if m.sum() < 6:
        return 0.0, 1.0
    return float((d[m] < 0.08).mean()), float(d[m].mean())


def start_cameras(n=12, pitch=0.3):
    return torch.tensor([[2 * math.pi * i / n, pitch, math.log(0.62), 0, 0, 1.7] for i in range(n)], dtype=T)


def fit_camera(sol: Solver, a, root, kp, w, steps=120):
    """Camera only, pose fixed. a (K, D): K poses x 12 yaws x 2 (left and right names swapped).
    -> list of (cost, k, swapped, cam) sorted by cost."""
    with torch.no_grad():
        X = sol.b.coco(*sol.b.fk(a, root))
    K = a.shape[0]
    cams = start_cameras().repeat(K * 2, 1).requires_grad_()
    X = X.repeat_interleave(24, 0)
    t = [torch.tensor(np.asarray(v), dtype=T) for v in (kp, w, kp[SWAP], w[SWAP])]
    sw = torch.arange(K * 24) % 24 >= 12
    tgt = torch.where(sw[:, None, None], t[2][None], t[0][None])
    ww = torch.where(sw[:, None], t[3][None], t[1][None])
    opt = torch.optim.Adam([cams], lr=0.05)
    for k in range(steps):
        opt.zero_grad()
        d = (sol.project(X, cams) - tgt).square().sum(-1)
        c = (ww * d / (d + 0.02)).sum(1) + (ww * d).sum(1) * 6
        pen = torch.relu(cams[:, 1] - 0.75).square() * 20 + torch.relu(-0.02 - cams[:, 1]).square() * 20 + (cams[:, 5] - 1.7).square() * 0.3
        (c + pen).sum().backward()
        opt.step()
    c = (c + pen).detach() / float(np.sum(w))
    return sorted(((float(c[i]), i // 24, bool(sw[i]), cams[i].detach()) for i in range(len(c))), key=lambda r: r[0])


__all__ = ["Solver", "INDEX", "names_to_vec", "fit_camera", "joint_match", "physical", "picture_points", "SWAP"]
