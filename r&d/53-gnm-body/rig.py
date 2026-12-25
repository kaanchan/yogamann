"""Anatomical joint angles for Google's GNM Body model.

GNM takes one rotation per joint, relative to an A-pose, in bone-aligned axes. That is
hard to read and hard to limit. Here a pose is a dict of named angles in degrees, all 0
for a person standing straight with the arms hanging down, palms to the thighs. The same
angles are used to set poses (poses.py), to fit pictures (fit.py) and to describe a pose
(describe.py).

Axes: X = the model's left, Y = up, Z = front. For each joint j:
    canonical orientation  C_j = C_parent * Q_j        (Q_j from the named angles)
    model orientation      G_j = C_j * Z_j             (Z_j: A-pose -> standing straight)
    GNM local rotation     R_j = Z_parent^T * Q_j * Z_j
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import torch

os.environ.setdefault("GNM_CACHE_DIR", "D:/gnm-test/models")

# name: (lowest, highest) in degrees. Generous, because yogis go past textbook ranges.
_SPINE = {
    "spine_flex": (-100, 95),  # + forward bend, shared by three spine joints
    "spine_side": (-45, 45),  # + bends to the left
    "spine_twist": (-60, 60),  # + turns the chest to the left
    "neck_flex": (-70, 55),
    "neck_side": (-45, 45),
    "neck_twist": (-80, 80),
}
_SIDE = {
    "hip_flex": (-45, 150),
    "hip_abd": (-35, 80),
    "hip_rot": (-45, 110),  # + turns the knee outward; 90 with the thigh forward = shin flat, lotus goes past it
    "knee_flex": (-5, 160),
    "knee_rot": (-25, 25),
    "ankle_point": (-35, 65),  # + points the toes
    "ankle_inv": (-25, 50),  # + turns the sole inward
    "toe_flex": (-70, 30),  # - bends the toes up
    "clav_up": (-10, 40),
    "clav_fwd": (-25, 30),
    "arm_flex": (-90, 190),  # + lifts the arm to the front
    "arm_abd": (-50, 185),  # + lifts the arm to the side
    "arm_rot": (-90, 100),  # + turns the upper arm outward
    "elbow_flex": (-8, 155),
    "wrist_pron": (-90, 90),  # + palm turns back / down
    "wrist_flex": (-90, 85),  # + toward the palm, - hand bent back
    "wrist_dev": (-35, 35),
    "finger_flex": (-10, 90),
    "thumb_out": (0, 60),  # + brings the thumb beside the palm, for a hand flat on the floor
}
ROOT = ("root_pitch", "root_yaw", "root_roll")  # whole body; + pitch = face down
LIMITS = dict(_SPINE)
for _s in ("L", "R"):
    LIMITS.update({f"{_s}_{k}": v for k, v in _SIDE.items()})
NAMES = list(LIMITS) + list(ROOT)
INDEX = {n: i for i, n in enumerate(NAMES)}


@lru_cache(maxsize=1)
def load_model():
    from gnm.shape import gnm_numpy as g

    return g.GNM.from_remote(version=g.GNMMajorVersion.V4, variant=g.GNMVariant.BODY)


def _unit(v):
    return v / np.linalg.norm(v)


def _frame(primary, secondary):
    """Columns: primary, the part of secondary at right angles to it, their cross product."""
    a = _unit(primary)
    b = _unit(secondary - a * (a @ secondary))
    return np.stack([a, b, np.cross(a, b)], 1)


def _align(src1, src2, dst1, dst2):
    return _frame(np.array(dst1, float), np.array(dst2, float)) @ _frame(src1, src2).T


DOWN, FRONT, LEFT = (0, -1, 0), (0, 0, 1), (1, 0, 0)

# Points of the 133-point COCO-WholeBody set that lie on the head or a foot, as places on
# the template mesh (metres, found by looking for the vertex): index -> (joint, finder).
COCO_JOINTS = {
    5: "left_arm", 6: "right_arm", 7: "left_elbow", 8: "right_elbow", 9: "left_hand", 10: "right_hand",
    11: "left_leg", 12: "right_leg", 13: "left_knee", 14: "right_knee", 15: "left_foot", 16: "right_foot",
}  # fmt: skip


class Rig:
    """Differentiable forward kinematics: named angles -> joints and a few surface points."""

    def __init__(self):
        m = self.model = load_model()
        self.names = [str(n) for n in m.joint_names]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parents = [int(p) for p in m.joint_parent_indices]
        J = np.asarray(m.template_joint_positions, float)
        self.J0 = torch.tensor(J)
        self.n_skel = m.skeletal_pca_mapping.shape[0]
        # (component, joint, xyz): how correlated proportions move the joints
        pca = np.einsum("zk,kjx->zjx", m.skeletal_pca_mapping, m.joint_identity_basis[: self.n_skel])
        self.skel = torch.tensor(np.asarray(pca, float))
        self.Z = torch.tensor(self._rest_offsets(J))
        self.surface = self._surface_points(J)

    def _rest_offsets(self, J):
        i = self.idx
        Z = np.tile(np.eye(3), (len(J), 1, 1))
        for side, sx in (("left", 1.0), ("right", -1.0)):
            arm, elb, hand = (i[f"{side}_{n}"] for n in ("arm", "elbow", "hand"))
            up, fore = J[elb] - J[arm], J[hand] - J[elb]
            hinge = np.cross(up, fore)  # the slight bend of the A-pose shows the hinge
            Z[arm] = _align(up, hinge, DOWN, (-1, 0, 0))
            Z[elb] = _align(fore, hinge, DOWN, (-1, 0, 0))
            mid, index, pinky = (J[i[f"{side}_hand_{f}_1"]] for f in ("middle", "index", "pinky"))
            Z[hand] = _align(mid - J[hand], index - pinky, DOWN, FRONT)
            for n, j in i.items():
                if n.startswith(f"{side}_hand_"):
                    Z[j] = Z[hand]
            leg, knee, foot, toe = (i[f"{side}_{n}"] for n in ("leg", "knee", "foot", "toe_base"))
            Z[leg] = _align(J[knee] - J[leg], np.array(FRONT, float), DOWN, FRONT)
            Z[knee] = _align(J[foot] - J[knee], np.array(FRONT, float), DOWN, FRONT)
            flat = J[toe] - J[foot]
            flat[1] = 0
            Z[foot] = Z[toe] = _align(np.array([0, 1.0, 0]), flat, (0, 1, 0), FRONT)
        return Z

    def _surface_points(self, J):
        """COCO index -> (joint, vertex). Chosen on the template by position."""
        V = np.asarray(self.model.template_vertex_positions, float)
        i = self.idx
        skin = np.asarray(self.model.vertex_groups)[list(self.model.vertex_group_names).index("skin")] > 0.5

        def pick(mask, score):
            c = np.flatnonzero(mask & skin)
            return int(c[np.argmax(score[c])])

        head = V[:, 1] > J[i["head"]][1]
        feet = V[:, 1] < 0.12
        pts = {0: ("head", pick(head & (abs(V[:, 0]) < 0.01) & (V[:, 1] < 1.62), V[:, 2]))}
        eye_y = J[i["left_eye"]][1]
        for side, sx, eye, ear, big, small, heel in (("left", 1, 1, 3, 17, 18, 19), ("right", -1, 2, 4, 20, 21, 22)):
            e = J[i[f"{side}_eye"]]
            pts[eye] = ("head", pick(head, -np.linalg.norm(V - (e + [0, 0, 0.015]), axis=1)))
            pts[ear] = ("head", pick(head & (abs(V[:, 1] - eye_y + 0.02) < 0.03), sx * V[:, 0]))
            own = feet & (sx * V[:, 0] > 0)
            toes = own & (V[:, 2] > V[own, 2].max() - 0.05)
            pts[big] = (f"{side}_toe_base", pick(toes, V[:, 2]))
            pts[small] = (f"{side}_toe_base", pick(own & (V[:, 2] > 0.05), sx * V[:, 0]))
            pts[heel] = (f"{side}_foot", pick(own, -V[:, 2]))
        return pts

    # ---- angles -> rotations -------------------------------------------------
    def local_canonical(self, a: torch.Tensor):
        """a: (..., len(NAMES)) degrees -> {joint: Q (..., 3, 3)}; other joints stay at rest."""
        r = a * (np.pi / 180.0)

        def g(n):
            return r[..., INDEX[n]]

        Q = {"hips": rot(1, g("root_yaw")) @ rot(0, g("root_pitch")) @ rot(2, g("root_roll"))}
        for n, share in (("spine_1", 0.35), ("spine_2", 0.35), ("spine_3", 0.30)):
            Q[n] = (rot(1, g("spine_twist") * share) @ rot(0, g("spine_flex") * share)
                    @ rot(2, -g("spine_side") * share))  # fmt: skip
        for n in ("neck", "head"):
            Q[n] = rot(1, g("neck_twist") * 0.5) @ rot(0, g("neck_flex") * 0.5) @ rot(2, -g("neck_side") * 0.5)
        for s, side, x in (("L", "left", 1.0), ("R", "right", -1.0)):
            def h(n):
                return g(f"{s}_{n}")

            Q[f"{side}_leg"] = rot(0, -h("hip_flex")) @ rot(2, x * h("hip_abd")) @ rot(1, x * h("hip_rot"))
            Q[f"{side}_knee"] = rot(0, h("knee_flex")) @ rot(1, x * h("knee_rot"))
            Q[f"{side}_foot"] = rot(0, h("ankle_point")) @ rot(2, x * h("ankle_inv"))
            Q[f"{side}_toe_base"] = rot(0, h("toe_flex"))
            Q[f"{side}_shoulder"] = rot(2, x * h("clav_up")) @ rot(1, -x * h("clav_fwd"))
            Q[f"{side}_arm"] = rot(0, -h("arm_flex")) @ rot(2, x * h("arm_abd")) @ rot(1, x * h("arm_rot"))
            Q[f"{side}_elbow"] = rot(0, -h("elbow_flex"))
            Q[f"{side}_hand"] = (rot(1, -x * h("wrist_pron")) @ rot(2, -x * h("wrist_flex"))
                                 @ rot(0, -h("wrist_dev")))  # fmt: skip
            Q[f"{side}_hand_thumb_1"] = rot(1, x * h("thumb_out"))
            for f in ("index", "middle", "ring", "pinky"):
                for k in (1, 2, 3):
                    Q[f"{side}_hand_{f}_{k}"] = rot(2, -x * h("finger_flex"))
        return Q

    def gnm_rotations(self, a: torch.Tensor, extra: dict | None = None) -> torch.Tensor:
        """GNM local rotations as matrices in template axes, (..., 64, 3, 3). extra: {joint index: own turn}."""
        Q = self.local_canonical(a)
        Q |= {self.names[j]: q for j, q in (extra or {}).items()}
        out = []
        eye = torch.eye(3, dtype=a.dtype).expand(*a.shape[:-1], 3, 3)
        for j, n in enumerate(self.names):
            p = self.parents[j]
            Zp = self.Z[p] if p >= 0 else torch.eye(3, dtype=a.dtype)
            out.append(Zp.T @ Q[n] @ self.Z[j] if n in Q else eye if n.endswith("_eye") else Zp.T @ self.Z[j] + 0 * eye)
        return torch.stack(out, -3)

    def forward(self, a: torch.Tensor, proportions: torch.Tensor | None = None, extra: dict | None = None):
        """-> (joints (..., 64, 3), COCO points {index: (..., 3)}, bone orientations)."""
        J = self.J0
        if proportions is not None:
            k = proportions.shape[-1]
            J = J + torch.einsum("...z,zjx->...jx", proportions, self.skel[:k])
        R = self.gnm_rotations(a, extra)
        G, P = [], []
        for j, p in enumerate(self.parents):
            if p < 0:
                G.append(R[..., j, :, :])
                P.append(J[..., j, :].expand(*a.shape[:-1], 3))
            else:
                G.append(G[p] @ R[..., j, :, :])
                P.append(P[p] + (G[p] @ (J[..., j, :] - J[..., p, :])[..., None])[..., 0])
        pts = {c: P[self.idx[n]] for c, n in COCO_JOINTS.items()}
        V = self.model.template_vertex_positions
        for c, (n, v) in self.surface.items():
            j = self.idx[n]
            off = torch.tensor(np.asarray(V[v], float)) - self.J0[j]
            pts[c] = P[j] + (G[j] @ off)
        return torch.stack(P, -2), pts, torch.stack(G, -3)

    # ---- full mesh -----------------------------------------------------------
    def mesh(self, angles: dict | torch.Tensor, proportions=None, identity=None, ground=True, extra=None, expression=None):
        """Named angles -> (vertices (V, 3), joints (64, 3)) from GNM itself."""
        from scipy.spatial.transform import Rotation

        a = angles if isinstance(angles, torch.Tensor) else to_vector(angles)
        m = self.model
        ident = np.zeros(m.identity_dim, np.float32) if identity is None else np.array(identity, np.float32)
        if proportions is not None:
            z = np.zeros(self.n_skel, np.float32)
            p = np.asarray(torch.as_tensor(proportions).detach(), np.float32)
            z[: len(p)] = p
            ident[: self.n_skel] += z @ m.skeletal_pca_mapping
        R = self.gnm_rotations(a.detach(), extra).numpy()
        axis_angle = Rotation.from_matrix(R).as_rotvec().astype(np.float32)
        bone = m.world_aligned_to_bone_aligned_rotations(axis_angle)
        V = np.asarray(m(identity=ident, expression=expression, rotations=np.asarray(bone, np.float32)))
        joints = self.forward(a.detach(), None if proportions is None else torch.as_tensor(proportions).double(), extra)[0]
        joints = joints.numpy()
        if ground:
            y = V[:, 1].min()
            V, joints = V - [0, y, 0], joints - [0, y, 0]
        return V, joints


def rot(axis: int, t: torch.Tensor) -> torch.Tensor:
    c, s, o, i = torch.cos(t), torch.sin(t), torch.zeros_like(t), torch.ones_like(t)
    rows = {
        0: (i, o, o, o, c, -s, o, s, c),
        1: (c, o, s, o, i, o, -s, o, c),
        2: (c, -s, o, s, c, o, o, o, i),
    }[axis]
    return torch.stack(rows, -1).reshape(*t.shape, 3, 3)


def to_vector(angles: dict) -> torch.Tensor:
    """Dict of degrees -> vector. 'arm_abd' without L_/R_ sets both sides."""
    a = torch.zeros(len(NAMES), dtype=torch.float64)
    both = {k: v for k, v in angles.items() if k in _SIDE}
    for k, v in both.items():
        a[INDEX[f"L_{k}"]] = a[INDEX[f"R_{k}"]] = float(v)
    for k, v in angles.items():
        if k not in both:
            a[INDEX[k]] = float(v)  # KeyError for a wrong name
    return a


def to_dict(a) -> dict:
    return {n: float(a[i]) for i, n in enumerate(NAMES)}
