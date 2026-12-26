"""Eyes, lids and mouth of the figure from GNM's own controls: face.py   (laptop; private data in work/face)

Reads in.npz (head of the dressed figure, the 383 expression shapes) and ex.npz (the mean of Google's named expressions).
Writes set.npz (one shift per point and setting) and measure.json (lid gap, gaze angles, lips).
Lids: for each gaze the lid edges are put where they belong (over the top of the iris, below it), then half and fully closed.
The lids may never lie inside the eyeball, also not under the turned cornea.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

D = Path("D:/projects-data/yogamann/apmb-poses/work/face")
T = torch.float64
NASAL, UP, DOWN, OUT = 38.0, 30.0, 42.0, 38.0  # how far an eye turns comfortably at most, degrees


class Face:
    def __init__(self):
        z, e = np.load(D / "in.npz"), np.load(D / "ex.npz")
        self.keep = z["keep"]
        self.X = z["V"][self.keep] * 1000.0  # mm
        self.E = z["E"].astype(float)  # (383, n, 3) mm
        self.en, gn = [str(n) for n in z["en"]], [str(n) for n in z["gn"]]
        self.g = {n: z["G"][k][self.keep].astype(float) > 0.5 for k, n in enumerate(gn)}
        jn = [str(n) for n in z["jn"]]
        self.eye = {S: z["J0"][jn.index(f"{s}_eye")] * 1000.0 for S, s in (("L", "left"), ("R", "right"))}
        self.on = {S: z["W"][self.keep][:, jn.index(f"{s}_eye")] > 0.5 for S, s in (("L", "left"), ("R", "right"))}
        self.ex = {k: e[k].astype(float) for k in e.files}
        new = np.full(len(z["V"]), -1)
        new[self.keep] = np.arange(len(self.keep))
        q = new[z["quads"]]
        self.quads = q[(q >= 0).all(1)]
        self._rims()
        n = self.X[self.g["skin_exterior"] & (np.abs(self.X[:, 0]) < 4) & (self.X[:, 1] < self.eye["L"][1] - 15) & (self.X[:, 1] > self.eye["L"][1] - 60)]
        self.nose = n[n[:, 2].argmax()]
        b = self.X[self.g["skin_exterior"] & (np.abs(self.X[:, 0]) < 3) & (np.abs(self.X[:, 1] - self.eye["L"][1] - 16) < 3)]
        self.brow = b.mean(0)

    def _rims(self):
        """the two edges of the lids: skin points of the outside that touch the pocket behind the lids"""
        e = np.concatenate([self.quads[:, [k, (k + 1) % 4]] for k in range(4)])
        e = np.concatenate([e, e[:, ::-1]])
        sock = self.g["eye_sockets"]
        self.rim = {}
        for S, c in self.eye.items():
            x = 1 if S == "L" else -1
            i = np.unique(e[sock[e[:, 1]] & ~sock[e[:, 0]] & (self.X[e[:, 0]][:, 0] * x > 0), 0])
            P = self.X[i]
            a, b = i[P[:, 0].argmin()], i[P[:, 0].argmax()]  # the corners
            t = (P[:, 0] - self.X[a][0]) / (self.X[b][0] - self.X[a][0])
            line = self.X[a][1] + t * (self.X[b][1] - self.X[a][1])
            up = P[:, 1] > line
            pocket, ring = set(np.flatnonzero(sock).tolist()), set(i.tolist())
            hide = pocket - {int(q) for p, q in e if int(p) in ring}  # the pocket behind the first ring lies in the eyeball
            self.pocket = getattr(self, "pocket", pocket) & hide
            self.rim[S] = dict(up=i[up & (t > 0.03) & (t < 0.97)], lo=i[~up & (t > 0.03) & (t < 0.97)], corner=np.array([a, b]))

    def height(self, V, S, which, x):
        i = self.rim[S][which]
        o = np.argsort(V[i][:, 0])
        return np.stack([np.interp(x, V[i][o][:, 0], V[i][o][:, k]) for k in range(3)], -1)

    def gap(self, V, S):
        """opening of the lids in front of the middle of the eye, mm"""
        x = self.eye[S][0] + np.array([-3.0, 0, 3.0])
        return float((self.height(V, S, "up", x) - self.height(V, S, "lo", x))[:, 1].mean())

    # ---- gaze ----
    @staticmethod
    def turn(yaw, pitch):
        """eye turned by yaw (to the figure's left) and pitch (up), degrees"""
        y, p = np.radians(yaw), np.radians(-pitch)
        return np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]) @ np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])

    def aim(self, S, target):
        """angles that point eye S at a place in the head's space, and what an eye can do of it"""
        d = np.asarray(target, float) - self.eye[S]
        yaw, pitch = np.degrees(np.arctan2(d[0], d[2])), np.degrees(np.arctan2(d[1], np.hypot(d[0], d[2])))
        x = 1 if S == "L" else -1
        return float(np.clip(yaw * x, -NASAL, OUT) * x), float(np.clip(pitch, -DOWN, UP))

    def eyes(self, V, ang):
        V = V.copy()
        for S, a in ang.items():
            V[self.on[S]] = (V[self.on[S]] - self.eye[S]) @ self.turn(*a).T + self.eye[S]
        return V

    # ---- lids ----
    def bulge(self, S):
        """distance of the eyeball's surface from its middle, by the angle from its axis"""
        P = self.X[self.on[S] & self.g["eye_exteriors"]] - self.eye[S]
        r = np.linalg.norm(P, axis=1)
        a = np.degrees(np.arccos(np.clip(P[:, 2] / r, -1, 1)))
        x = np.arange(0, 100, 4.0)
        return torch.tensor([r[(np.abs(a - k) < 5)].max() if (np.abs(a - k) < 5).any() else r.min() for k in x], dtype=T)

    def lids(self, ang, up_to=None, lo_to=None, share=1.0, start=None):
        """coefficients of the eye controls: lid edges at the given heights (mm over the middle of the eye); share 0 = closed"""
        z = np.zeros(len(self.en))
        for S, side, wink in (("L", "left", "WINK_LEFT"), ("R", "right", "WINK_RIGHT")):
            k = np.array([i for i, n in enumerate(self.en) if n.startswith(f"{side}_eye_region")])
            c0 = self.eye[S]
            near = np.flatnonzero(self.g["skin_exterior"] & ~self.g["eye_sockets"] & (np.linalg.norm(self.X - c0, axis=1) < 24) & (self.X[:, 2] > c0[2] + 2))
            u, l, m = self.rim[S]["up"], self.rim[S]["lo"], self.rim[S]["corner"]  # noqa: E741
            far = np.flatnonzero(self.g["skin_exterior"] & (np.linalg.norm(self.X - c0, axis=1) > 24) & (np.linalg.norm(self.X - c0, axis=1) < 60))[::4]
            idx = np.concatenate([u, l, m, near, far])
            B, X = torch.tensor(self.E[k][:, idx], dtype=T), torch.tensor(self.X[idx], dtype=T)
            nu, nl, nm, nn = len(u), len(l), len(m), len(near)
            a, b = self.X[m[0]], self.X[m[1]]
            bow = lambda P: np.clip(1 - np.abs((P[:, 0] - (a[0] + b[0]) / 2) / ((b[0] - a[0]) / 2)) ** 2.4, 0, 1)  # noqa: E731  # 1 in the middle, 0 in the corners
            base = lambda P: np.interp(P[:, 0], sorted([a[0], b[0]]), [a[1], b[1]] if a[0] < b[0] else [b[1], a[1]])  # noqa: E731
            Pu, Pl = self.X[u], self.X[l]
            hu, hl = self.height(self.X, S, "up", c0[0])[1] - c0[1], self.height(self.X, S, "lo", c0[0])[1] - c0[1]
            du, dl = (hu if up_to is None else up_to) - hu, (hl if lo_to is None else lo_to) - hl
            yl = Pl[:, 1] + dl * bow(Pl)
            yu = Pu[:, 1] + du * bow(Pu)
            o = np.argsort(Pl[:, 0])
            shut = np.interp(Pu[:, 0], Pl[o][:, 0], yl[o])  # the closed upper lid meets the lower one
            yu = shut + (yu - shut) * share
            ty = torch.tensor(np.concatenate([yu, yl]), dtype=T)
            ax, r = torch.tensor(self.turn(*ang[S])[:, 2], dtype=T), self.bulge(S)
            C = torch.tensor(c0, dtype=T)
            c = torch.tensor(self.ex[wink][k] * (1 - share) if start is None else start[k], dtype=T, requires_grad=True)
            prior = c.detach().clone()
            opt = torch.optim.Adam([c], lr=0.03)
            for step in range(1200):
                if step in (700, 1000):
                    opt.param_groups[0]["lr"] *= 0.3
                opt.zero_grad()
                M = torch.einsum("k,knj->nj", c, B)
                V = X + M
                rim = V[: nu + nl]
                L = (rim[:, 1] - ty).square().mean() * 12 + (M[: nu + nl, 0]).square().mean() * 1.0 + M[nu + nl: nu + nl + nm].square().mean() * 6
                q = V[: nu + nl + nm + nn] - C
                rr = q.norm(dim=1)
                deg = torch.rad2deg(torch.acos((q @ ax / rr).clamp(-0.9999, 0.9999)))
                f = (deg.detach() / 4).clamp(0, len(r) - 1.001)
                j = f.long()
                ball = r[j] * (1 - (f - j)) + r[j + 1] * (f - j)
                front = q[:, 2] > 4
                L = L + (torch.relu(ball + 0.8 - rr) * front).square().sum() * 4
                L = L + torch.relu(rr[: nu + nl] - ball[: nu + nl] - 1.6).square().mean() * 3  # the edges lie on the eye
                L = L + M[nu + nl + nm + nn:].square().mean() * 0.4 + (c - prior).square().sum() * 0.006
                if share == 0:  # closed: the edges meet in depth too, or a slit shows from the side
                    U_, L_ = V[:nu], V[nu: nu + nl]
                    near2 = torch.cdist(U_[:, :1].detach(), L_[:, :1].detach()).topk(2, dim=1, largest=False)
                    wgt = 1 / (near2.values + 0.05)
                    wgt = wgt / wgt.sum(1, keepdim=True)
                    L = L + ((L_[near2.indices] * wgt[..., None]).sum(1)[:, 1:] - U_[:, 1:] + torch.tensor([0.15, 0.0], dtype=T)).square().mean() * 12
                L.backward()
                opt.step()
            z[k] = c.detach().numpy()
        return z

    def shift(self, c):
        return np.tensordot(c, self.E, 1)

    def inside(self, V, ang):
        """deepest place of a lid under the eyeball, mm"""
        worst = 0.0
        for S, c0 in self.eye.items():
            i = np.flatnonzero(self.g["skin_exterior"] & (np.linalg.norm(self.X - c0, axis=1) < 24))
            q, ax = V[i] - c0, self.turn(*ang[S])[:, 2]
            r = np.linalg.norm(q, axis=1)
            a = np.degrees(np.arccos(np.clip(q @ ax / r, -1, 1)))
            worst = max(worst, float((np.interp(a, np.arange(0, 100, 4.0), self.bulge(S).numpy()) - r)[(q[:, 2] > 4)].max()))
        return worst

    def mouth(self, k0, wants, weight=0.02, parts=("lower_face", "tongue")):
        """mouth controls near k0 that also bring points where they are wanted: wants = (points, xyz mm or None each, weight)"""
        k = np.array([i for i, n in enumerate(self.en) if n.startswith(parts)])
        rest = k0.copy()
        rest[k] = 0  # what the controls that stay as they are do already
        X = self.X + self.shift(rest)
        rows, rhs = [np.eye(len(k)) * weight ** 0.5], [k0[k] * weight ** 0.5]
        for idx, to, w in wants:
            for a in range(3):
                if to[a] is not None:
                    rows.append(self.E[k][:, idx, a].mean(1)[None] * w)
                    rhs.append(np.array([(to[a] - X[idx][:, a].mean()) * w]))
        z = k0.copy()
        z[k] = np.linalg.lstsq(np.concatenate(rows), np.concatenate(rhs), rcond=None)[0]
        return z

    def lips(self, V):
        """opening between the lips in the middle, mm; corners: up and out against neutral"""
        u = np.flatnonzero(self.g["upper_lip"] & (np.abs(self.X[:, 0]) < 3))
        l = np.flatnonzero(self.g["lower_lip"] & (np.abs(self.X[:, 0]) < 3))  # noqa: E741
        return float(np.linalg.norm(V[u][:, None] - V[l][None], axis=2).min())


GAZE = {  # name: target in the head's space (mm from the middle between the eyes: left, up, forward) or a place of the face
    "ahead": (0, 0, 3000), "nose": "nose", "brow": "brow", "up": (0, 330, 600), "down": (0, -320, 600), "left": (380, 0, 600), "right": (-380, 0, 600)}  # fmt: skip


def lid_heights(pitch):
    """where the edges of open lids lie for a gaze, mm over the middle of the eye: the upper lid covers the top of the iris"""
    y = 13.0 * np.sin(np.radians(pitch))
    return (4.6 + 0.80 * y if y < 0 else 4.6 + 0.85 * y), (-5.0 + 0.72 * y if y < 0 else -5.0 + 0.40 * y)


def main():
    f = Face()
    mid = (f.eye["L"] + f.eye["R"]) / 2
    print("neutral lids", {S: (round(f.gap(f.X, S), 1), (f.height(f.X, S, "up", f.eye[S][0]) - f.eye[S])[1].round(1), (f.height(f.X, S, "lo", f.eye[S][0]) - f.eye[S])[1].round(1), {k: len(v) for k, v in f.rim[S].items()}) for S in "LR"}, "nose", (f.nose - mid).round(1), "brow", (f.brow - mid).round(1), "lips", round(f.lips(f.X), 2))
    out, rep, ang0 = {}, {}, {}
    for g, t in GAZE.items():
        P = f.nose + [0, 0, 1.0] if t == "nose" else f.brow + [0, 0, 22.0] if t == "brow" else mid + np.array(t, float)
        ang = {S: f.aim(S, P) for S in "LR"}
        ang0[g] = ang
        h = lid_heights(ang["L"][1])
        a = f.lids(ang, *h)
        b = f.lids(ang, *h, share=0.42)
        out[f"open_{g}"], out[f"half_{g}"] = f.shift(a), f.shift(b)
        V, Vh = f.eyes(f.X + out[f"open_{g}"], ang), f.eyes(f.X + out[f"half_{g}"], ang)
        err, meet = {}, []
        for S in "LR":
            ax = V[f.on[S] & f.g["pupils"]].mean(0) - f.eye[S]  # measured on the finished eyeball: middle of the pupil against the middle of the eye
            ax = ax / np.linalg.norm(ax)
            d = P - f.eye[S]
            err[S] = round(float(np.degrees(np.arccos(np.clip(ax @ d / np.linalg.norm(d), -1, 1)))), 1)
            meet.append((f.eye[S], ax))
        (p, u), (q, v) = meet  # where the two lines of sight come nearest
        w = p - q
        A = np.array([[u @ u, -u @ v], [u @ v, -v @ v]])
        s, r = np.linalg.solve(A, [-u @ w, -v @ w]) if abs(np.linalg.det(A)) > 1e-9 else (np.inf, np.inf)
        where = ((p + s * u) + (q + r * v)) / 2 - mid if np.isfinite(s) else None
        rep[g] = dict(angles={S: [round(x, 1) for x in ang[S]] for S in "LR"}, off_target_deg=err, lines_meet_mm=None if where is None else where.round(0).tolist(), target_mm=(P - mid).round(0).tolist(),
                      gap_open=[round(f.gap(V, S), 1) for S in "LR"], gap_half=[round(f.gap(Vh, S), 1) for S in "LR"], lid_in_eye_mm=[round(f.inside(V, ang), 2), round(f.inside(Vh, ang), 2)])  # fmt: skip
        print(g, rep[g], flush=True)
    c = f.lids({S: (0, -8) for S in "LR"}, *lid_heights(-20), share=0.0)
    out["closed"] = f.shift(c)
    V = f.X + out["closed"]
    rep["closed"] = dict(gap=[round(f.gap(V, S), 2) for S in "LR"], widest=[round(float((f.height(V, S, "up", np.linspace(-9, 9, 13) + f.eye[S][0]) - f.height(V, S, "lo", np.linspace(-9, 9, 13) + f.eye[S][0]))[:, 1].max()), 2) for S in "LR"], lid_in_eye_mm=round(f.inside(V, {S: (0, -8) for S in "LR"}), 2))
    print("closed", rep["closed"], flush=True)
    mx = lambda q: np.flatnonzero(q)  # noqa: E731
    up_, lo_, side = f.g["upper_lip"], f.g["lower_lip"], np.abs(f.X[:, 0])
    lips = up_ | lo_
    corner = {S: mx(lips & (f.X[:, 0] * x > f.X[lips][:, 0].max() - 2.0)) for S, x in (("L", 1), ("R", -1))}
    tip = mx(f.g["tongue"])
    tip = tip[np.argsort(-f.X[tip][:, 2])[:40]]
    low = np.array([not n.startswith(("left_eye", "right_eye")) for n in f.en])
    for name, mix in (("smile", {"HAPPY": 0.30, "SMILE_WIDE": 0.20}), ("open_mouth", {"STRETCH_FACE": 0.75}), ("tongue", {"STRETCH_FACE": 1.0})):  # Google's own TONGUE_CENTER was made for the older model: here it pushes the tongue through the chin
        k = sum(f.ex[n] * w for n, w in mix.items()) * low
        if name == "smile":  # the lips stay closed, the corners go up and out
            wants = [(corner[S], (f.X[corner[S]][:, 0].mean() + x * 3.2, f.X[corner[S]][:, 1].mean() + 2.8, None), 1.0) for S, x in (("L", 1), ("R", -1))]
            U0 = f.X + f.shift(k)
            for a in (0, 5, 10, 15):  # along the lips: upper and lower edge meet halfway
                u_, l_ = mx(up_ & (np.abs(side - a) < 2.5)), mx(lo_ & (np.abs(side - a) < 2.5))
                rest = f.X[u_][:, 1].mean() - f.X[l_][:, 1].mean()
                m_ = (U0[u_][:, 1].mean() + U0[l_][:, 1].mean()) / 2
                wants += [(u_, (None, m_ + rest / 2, None), 1.0), (l_, (None, m_ - rest / 2, None), 1.0)]
            k = f.mouth(k, wants)
        roots = []
        if name == "tongue":  # as far out and down as the controls carry it without tearing the shape
            U0 = f.X + f.shift(k)
            lip0, t0 = U0[lo_ & (side < 3)], mx(f.g["tongue"])
            z0 = f.X[t0][:, 2]
            root = t0[z0 < np.quantile(z0, 0.35)]
            under = t0[(z0 > np.quantile(z0, 0.55)) & (z0 < np.quantile(z0, 0.8)) & (f.X[t0][:, 1] < np.median(f.X[t0][:, 1]))]
            top, front = lip0[:, 1].max(), lip0[:, 2].max()
            for q in np.array_split(root[np.argsort(f.X[root][:, 2])], 4):  # the root stays in the mouth
                k_want = U0[q].mean(0)
                roots.append((q, tuple(k_want), 1.0))
            k = f.mouth(k, roots + [(tip, (0.0, top - 6, front + 15), 0.7), (under, (0.0, top + 2.0, None), 1.0)], weight=0.05, parts=("tongue",))
        out[name] = f.shift(k)
        if name == "tongue":  # the controls also make it broader than the mouth: brought back to its own width
            t0 = f.g["tongue"]
            out[name][t0, 0] = (f.X + out[name])[t0, 0] * 0.68 - f.X[t0, 0]
        V = f.X + out[name]
        t = V[f.g["tongue"]]
        lip = V[f.g["lower_lip"] & (np.abs(f.X[:, 0]) < 3)]
        cor = np.flatnonzero(f.g["upper_lip"] | f.g["lower_lip"])
        cor = cor[f.X[cor][:, 0].argmax()]
        rep[name] = dict(lips_apart_mm=round(f.lips(V), 1), corner_moves_mm=(V[cor] - f.X[cor]).round(1).tolist(), tongue_past_lower_lip_mm=round(float(t[:, 2].max() - lip[:, 2].max()), 1), tongue_width_mm=round(float(np.ptp(t[:, 0])), 1), tongue_below_lip_top_mm=round(float(lip[:, 1].max() - t[t[:, 2].argmax()][1]), 1))
        print(name, rep[name], flush=True)
    np.savez_compressed(D / "set.npz", **{k: v.astype(np.float32) for k, v in out.items()})
    (D / "measure.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
