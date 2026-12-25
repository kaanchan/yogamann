"""The solved movement as data: skinning, camera, per-vertex attributes, the simple skeleton.
figure.npz / seq.npz come from the pose job (yogamann#54); they are only read."""
import json
import os
from pathlib import Path
import numpy as np

HOME = Path(os.environ.get("STYLES_HOME", Path.home() / "work/apmb-styles"))
NAMES = ["hips", "spine_1", "spine_2", "spine_3", "neck", "head",
         "right_shoulder", "right_arm", "right_elbow", "right_hand",
         "left_shoulder", "left_arm", "left_elbow", "left_hand",
         "right_leg", "right_knee", "right_foot", "right_toe_base",
         "left_leg", "left_knee", "left_foot", "left_toe_base"]
# parts: 0 trunk, 1 head, 2/3 upper arm R/L, 4/5 forearm, 6/7 hand, 8/9 thigh, 10/11 lower leg, 12/13 foot
PART = {"hips": 0, "spine_1": 0, "spine_2": 0, "spine_3": 0, "neck": 1, "head": 1}
for s, side in enumerate(("right", "left")):
    PART.update({f"{side}_shoulder": 0, f"{side}_arm": 2 + s, f"{side}_elbow": 4 + s, f"{side}_hand": 6 + s,
                 f"{side}_hand_middle_1": 6 + s,  # only in the pose job's 24-joint files
                 f"{side}_leg": 8 + s, f"{side}_knee": 10 + s, f"{side}_foot": 12 + s, f"{side}_toe_base": 12 + s})
J_ = NAMES.index
BASE = list(NAMES)


def use_joints(J):
    """the joint list of a pose file: 22 joints; 24 with a knuckle joint after each hand; 32 = those 24 and helper
    joints at the end, each of which counts as part of the joint it sits on."""
    count = min(len(J), 24)
    names = list(BASE)
    if count == 24:
        for side in ("right", "left"):
            names.insert(names.index(f"{side}_hand") + 1, f"{side}_hand_middle_1")
    assert len(names) == count, f"pose file has {len(J)} joints; scene.py knows 22, 24 or more with helpers last"
    for i in range(count, len(J)):
        near = names[int(np.linalg.norm(J[:count] - J[i], axis=1).argmin())]
        PART[f"{near}~{i}"] = PART[near]
        names.append(f"{near}~{i}")
    NAMES[:] = names  # in place: J_ and the importers see it


class Scene:
    def __init__(self, yaw=8.0, pitch=0.0, src=None):
        src = Path(src or HOME / "in")
        f, d = np.load(src / "figure.npz"), np.load(src / "seq.npz")
        self.info = json.loads((src / "seq.json").read_text())
        self.V, self.F, self.W, self.I, self.M = f["V"], f["F"].astype(np.int32), f["W4"], f["I4"], f["M"]
        self.J, self.eyes = f["J"].astype(float), f["eyes"].astype(float)
        self.A = d["A"]
        assert self.A.shape[1] == len(self.J), "figure.npz and seq.npz are not a pair: copy both again"
        use_joints(self.J)
        self.steps = {k["step"]: (k["start"], min(k["end"], len(self.A) - 1)) for k in self.info["keys"] if k["step"]}
        # weights per part, then the part of each point and each triangle
        P = np.zeros((len(self.V), 14))
        for k in range(4):
            np.add.at(P, (np.arange(len(P)), np.array([PART[n] for n in NAMES])[self.I[:, k]]), self.W[:, k])
        self.P = P
        self.vpart = P.argmax(1)
        self.fpart = P[self.F].sum(1).argmax(1)
        self.knot = (self.M[:, 2] == np.float32(0.05)) & (self.M[:, 0] == -1)
        self._camera(yaw, pitch)

    def skin(self, t):
        m = np.einsum("nk,nkij->nij", self.W, self.A[t][self.I])
        return np.einsum("nij,nj->ni", m, np.c_[self.V, np.ones(len(self.V))])

    def joints(self, t):
        A = self.A[t]
        return np.einsum("kij,kj->ki", A[:, :, :3], self.J) + A[:, :, 3]

    def _camera(self, yaw, pitch):
        P = self.joints(self.steps[1][0] + 27)
        f = sum(P[J_(f"{s}_toe_base")] - P[J_(f"{s}_foot")] for s in ("left", "right"))
        f[1] = 0
        f /= np.linalg.norm(f)  # the way she faces: to the right of the picture
        up = np.array([0.0, 1.0, 0.0])
        toward = np.cross(f, up)
        a, p = np.radians(yaw), np.radians(pitch)
        right = f * np.cos(a) - toward * np.sin(a)
        toward = toward * np.cos(a) + f * np.sin(a)
        self.R = np.stack([right, up * np.cos(p) - toward * np.sin(p), toward * np.cos(p) + up * np.sin(p)])
        lo, hi = np.full(3, 9.0), np.full(3, -9.0)
        for t in range(0, len(self.A), 9):
            X = self.cam(self.skin(t)[::5])
            lo, hi = np.minimum(lo, X.min(0)), np.maximum(hi, X.max(0))
        self.lo, self.hi = lo, hi
        wm, hm = (hi - lo)[:2] * [1.10, 1.14]
        wm = max(wm, hm * 4 / 3)
        self.width, self.cx, self.cy = wm, (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
        self.z0, self.zr = lo[2] - 0.5, hi[2] - lo[2] + 1.0

    def cam(self, X):
        return X @ self.R.T

    def px(self, C, w, h):
        """camera space -> pixel coordinates."""
        s = w / self.width
        return np.c_[w / 2 + (C[:, 0] - self.cx) * s, h / 2 - (C[:, 1] - self.cy) * s]

    # ---- per-vertex data for the shaders ----
    def cloth(self, kind):
        """signed distance to the hem of top, leggings, hair; "book" = sleeveless top and shorts, short hair."""
        M, V = self.M, self.V
        hair = M[:, 2].copy()
        J = self.J
        if kind != "book":  # close the pin holes on top of the shoulders, which show when the arms are up
            sh = (np.abs(V[:, 0]) > 0.09) & (V[:, 1] > J[J_("spine_2")][1]) & (self.P[:, [0, 2, 3]].sum(1) > 0.6)
            return np.where(sh, np.maximum(M[:, 0], 0.02), M[:, 0]), M[:, 1], hair
        d_arm = np.full(len(V), 1.0)  # armholes: what lies within a capsule round each upper arm and forearm
        for s in ("right", "left"):
            a, e, hand = J[J_(f"{s}_arm")], J[J_(f"{s}_elbow")], J[J_(f"{s}_hand")]
            for p, q, r in ((a + (e - a) * 0.22, e, 0.047), (e, hand, 0.062)):
                u = np.clip((V - p) @ (q - p) / ((q - p) @ (q - p)), 0, 1)
                d_arm = np.minimum(d_arm, np.linalg.norm(V - p - u[:, None] * (q - p), axis=1) - r)
        neck = J[J_("neck")]
        d_neck = (neck[1] - 0.035) - V[:, 1] + 0.9 * (neck[2] - V[:, 2]) + 0.35 * np.abs(V[:, 0])
        hip = J[J_("left_leg")][1]
        d_top = np.minimum(np.minimum(d_neck, d_arm), V[:, 1] - (hip + 0.02))
        d_top = np.where(self.P[:, 4:8].sum(1) > 0.3, -1.0, d_top)
        d_short = np.minimum(hip + 0.10 - V[:, 1], V[:, 1] - (hip - 0.17))
        d_short = np.where(self.P[:, 2:8].sum(1) > 0.35, -1.0, d_short)
        # a slightly uneven hairline, fixed on the head
        hair = np.where(self.knot, -1.0, hair + 0.0028 * np.sin(V[:, 0] * 520 + V[:, 2] * 210) + 0.0012 * np.sin(V[:, 1] * 900))
        return d_top, d_short, hair

    def level(self):
        """metres along the bone of each point's part (for contour lines)."""
        out = self.V[:, 1].astype(float).copy()
        ends = {2: ("right_arm", "right_elbow"), 4: ("right_elbow", "right_hand"), 8: ("right_leg", "right_knee"),
                10: ("right_knee", "right_foot"), 12: ("right_foot", "right_toe_base")}
        ends[6] = ends[4]
        for p, (a, b) in list(ends.items()):
            ends[p + 1] = (a.replace("right", "left"), b.replace("right", "left"))
        for p, (a, b) in ends.items():
            a, b = self.J[J_(a)], self.J[J_(b)]
            m = self.vpart == p
            out[m] = (self.V[m] - a) @ ((b - a) / np.linalg.norm(b - a))
        return out

    def face_lines(self):
        """eyes, brows, mouth and nose wing as fixed points of the head's own surface."""
        head = np.where((self.vpart == 1) & (self.M[:, 5] < 0.5) & ~self.knot)[0]
        V = self.V[head]
        ex, ey, ez = np.abs(self.eyes[:, 0]).mean(), self.eyes[:, 1].mean(), self.eyes[:, 2].mean()
        V_f = V[:, 2] > ez - 0.02

        def snap(x, y):
            d = np.hypot(V[:, 0] - x, V[:, 1] - y) + np.where(V_f, 0, 9)
            near = np.where(d < d.min() + 0.004)[0]
            return head[near[V[near, 2].argmax()]]

        lines = []
        for sx in (-1, 1):
            u = np.linspace(-1, 1, 7)
            lines.append([snap(sx * (ex + 0.014 * a), ey - 0.003 - 0.003 * (1 - a * a)) for a in u])  # closed lid
            lines.append([snap(sx * (ex + 0.020 * a), ey + 0.019 + 0.004 * (1 - a * a)) for a in u])  # brow
        lines.append([snap(x, ey - 0.066 - 0.002 * np.cos(x * 120)) for x in np.linspace(-0.022, 0.022, 9)])
        lines.append([snap(x, ey - 0.044 + 0.003 * abs(x) / 0.014) for x in np.linspace(-0.014, 0.014, 5)])
        return lines

    def strands(self):
        """short hair strokes of the book figure: fixed chains of scalp points, combed forward and down."""
        hair = self.cloth("book")[2]
        idx = np.where((hair > 0.006) & (self.vpart == 1) & ~self.knot)[0]
        V = self.V[idx]
        seeds = []
        for i in np.random.default_rng(11).permutation(len(idx)):
            if all(np.linalg.norm(V[i] - V[j]) > 0.022 for j in seeds):
                seeds.append(i)
        out = []
        for i in seeds:
            chain = [idx[i]]
            for k in (1, 2, 3):
                want = V[i] + k * np.array([0.0, -0.005, 0.0065])
                chain.append(idx[np.linalg.norm(V - want, axis=1).argmin()])
            out.append(chain)
        return out

    def bones(self, t):
        """-> (points in camera space, triangles): balls at joints, rods, rib rings, pelvis, skull."""
        P = self.joints(t)
        V, F = [], []

        def add(v, f):
            n = sum(len(a) for a in V)
            V.append(v)
            F.append(np.asarray(f) + n)

        def ball(c, r, R=None, nu=10, nv=7):
            u, v = np.meshgrid(np.linspace(0, 2 * np.pi, nu, endpoint=False), np.linspace(0, np.pi, nv))
            p = np.stack([np.sin(v) * np.cos(u), np.cos(v), np.sin(v) * np.sin(u)], -1).reshape(-1, 3) * r
            add(c + (p if R is None else p @ R.T), grid(nv, nu))

        def grid(nv, nu):
            f = []
            for i in range(nv - 1):
                for j in range(nu):
                    a, b = i * nu + j, i * nu + (j + 1) % nu
                    f += [(a, b, a + nu), (b, b + nu, a + nu)]
            return f

        def rod(a, b, r):
            d = b - a
            x = np.cross(d, [0.3, 0.9, 0.31])
            x /= np.linalg.norm(x) + 1e-9
            y = np.cross(d, x)
            y /= np.linalg.norm(y) + 1e-9
            u = np.linspace(0, 2 * np.pi, 8, endpoint=False)
            rows = []
            for k, w in ((0, 1.5), (0.14, 1.0), (0.86, 0.85), (1, 1.3)):
                rows.append(a + d * k + r * w * (np.cos(u)[:, None] * x + np.sin(u)[:, None] * y))
            add(np.concatenate(rows), grid(4, 8))

        def rot(j):
            return self.A[t][J_(j)][:, :3]

        def ring(j, centre, rx, rz, r, tilt=0.0):
            R = rot(j)
            u = np.linspace(0, 2 * np.pi, 21)
            p = np.stack([rx * np.cos(u), tilt * np.sin(u), rz * np.sin(u)], 1) @ R.T + centre
            for a, b in zip(p[:-1], p[1:]):
                rod(a, b, r)

        for s in ("right", "left"):
            for a, b, r in (("arm", "elbow", 0.015), ("elbow", "hand", 0.012), ("leg", "knee", 0.023),
                            ("knee", "foot", 0.018), ("foot", "toe_base", 0.012)):
                rod(P[J_(f"{s}_{a}")], P[J_(f"{s}_{b}")], r)
            for n, r in (("arm", 0.027), ("elbow", 0.022), ("hand", 0.018), ("leg", 0.034), ("knee", 0.033),
                         ("foot", 0.025), ("toe_base", 0.014)):
                ball(P[J_(f"{s}_{n}")], r)
            h, e = P[J_(f"{s}_hand")], P[J_(f"{s}_elbow")]
            ax = (h - e) / np.linalg.norm(h - e)
            ball(h + ax * 0.045, 0.022)
            rod(P[J_("neck")], P[J_(f"{s}_arm")], 0.009)
        spine = ["hips", "spine_1", "spine_2", "spine_3", "neck", "head"]
        for a, b in zip(spine[:-1], spine[1:]):
            for k in (0.0, 0.33, 0.66):
                ball(P[J_(a)] * (1 - k) + P[J_(b)] * k, 0.019, nu=8, nv=5)
            rod(P[J_(a)], P[J_(b)], 0.008)
        s2, s3 = P[J_("spine_2")], P[J_("spine_3")]
        up = rot("spine_3")[:, 1]
        fwd = rot("spine_3")[:, 2]
        for k, rx, rz in ((-0.02, 0.105, 0.075), (0.035, 0.115, 0.085), (0.09, 0.11, 0.082), (0.14, 0.09, 0.07)):
            ring("spine_3", s2 + (s3 - s2) * 0.3 + up * k + fwd * 0.02, rx, rz, 0.0045, tilt=-0.045)
        front = [s2 + (s3 - s2) * 0.3 + up * (k - 0.045) + fwd * (0.02 + rz) for k, rz in ((0.02, 0.083), (0.15, 0.068))]
        rod(front[0], front[1], 0.008)
        ring("hips", P[J_("hips")], 0.105, 0.055, 0.016, tilt=0.03)
        ball(P[J_("head")] + rot("head") @ np.array([0, 0.075, 0.012]), 1.0, rot("head") @ np.diag([0.062, 0.075, 0.072]),
             nu=16, nv=11)
        return self.cam(np.concatenate(V)), np.concatenate(F).astype(np.int32)
