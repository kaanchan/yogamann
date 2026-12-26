"""One body from chest to arm: the skin round a raised arm.

Plain weighting turns the skin of the shoulder in a narrow ring, so a raised arm looks pulled out of its socket. Here the
turn of the skin is spread evenly from the chest over the shoulder cap and the armpit to the middle of the upper arm, and
the points are then fitted to those turns (Poisson editing), with the chest and the lower upper arm held as they are.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation


class Shoulder:
    def __init__(self, rest, F, J0, names, reach=0.21, down=0.18):
        """rest: points of the rest pose, F: triangles, J0: rest places of the joints"""
        n, at = len(rest), {str(k): i for i, k in enumerate(names)}
        W = np.zeros(0)
        i, j, w = [], [], []
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):  # cotangent weights
            p, q, r = (rest[F[:, k]] for k in (a, b, c))
            u, v = p - r, q - r
            W = np.clip((u * v).sum(1) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-12), 0.05, 5) / 2
            i += [F[:, a], F[:, b]]
            j += [F[:, b], F[:, a]]
            w += [W, W]
        A = coo_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), shape=(n, n)).tocsr()
        L = (diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()
        self.side, self.arms = [], []
        self.near = (A > 0).astype(float).tocsr()
        self.near = (diags(1 / np.maximum(1, np.asarray(self.near.sum(1)).ravel())) @ self.near).tocsr()
        for s in ("left", "right"):
            o, e = J0[at[f"{s}_arm"]], J0[at[f"{s}_elbow"]]
            d = (e - o) / np.linalg.norm(e - o)
            along = (rest - o) @ d
            x = np.sign(o[0])
            free = (np.linalg.norm(rest - o, axis=1) < reach) & (along < down) & (rest[:, 0] * x > 0.035)
            ring = np.asarray((A[free].sum(0) > 0)).ravel() & ~free
            ring2 = np.asarray((A[ring].sum(0) > 0)).ravel() & ~free
            f, k = np.flatnonzero(free), np.flatnonzero(ring | ring2)
            q = np.r_[f, k]
            S = L[q][:, q].tocsr()
            m = len(f)
            B = (S @ S).tocsr()  # smooth turns, also at the edge
            C = A[q][:, q].tocoo()
            keep = C.row < m
            q2 = (rest - o) - along[:, None] * d
            g = along / np.linalg.norm(e - o)
            arm = np.flatnonzero((g > -0.1) & (g < 0.95) & (np.linalg.norm(q2, axis=1) < 0.08) & (rest[:, 0] * x > 0.115))
            self.arms.append((arm, g[arm], np.linalg.norm(q2[arm], axis=1)))
            self.side.append(dict(f=f, q=q, m=m, turn=splu(B[:m, :m].tocsc()), Bk=B[:m, m:], pos=splu(S[:m, :m].tocsc()), Sk=S[:m, m:], C=(C.row[keep], C.col[keep], C.data[keep]), E=rest[q[C.row[keep]]] - rest[q[C.col[keep]]]))

    def __call__(self, V, R):
        """V: posed points, R: blended turn of every point -> V with the shoulders made whole"""
        V = V.copy()
        for s in self.side:
            q, m = s["q"], s["m"]
            U, _, Vt = np.linalg.svd(R[q])
            Q = Rotation.from_matrix(U @ Vt * np.sign(np.linalg.det(U @ Vt))[:, None, None]).as_quat()
            Q *= np.where((Q @ Q[m:][np.argmax(np.abs(Q[m:] @ Q[m:].mean(0)))]) < 0, -1, 1)[:, None]
            K = Q[m:]
            X = s["turn"].solve(-(s["Bk"] @ K))
            T = Rotation.from_quat(np.r_[X, K] / np.linalg.norm(np.r_[X, K], axis=1, keepdims=True)).as_matrix()
            i, j, w = s["C"]
            g = np.einsum("nij,nj->ni", (T[i] + T[j]) / 2, s["E"]) * w[:, None]
            b = np.zeros((m, 3))
            np.add.at(b, i, g)
            V[s["f"]] = s["pos"].solve(b - s["Sk"] @ V[q[m:]])
        D = np.zeros_like(V)
        for arm, g, r0 in self.arms:
            D[arm] = girth(V[arm], g, r0)
        for _ in range(25):  # runs out softly into the chest, no edge
            D = 0.4 * D + 0.6 * (self.near @ D)
        return V + D


def girth(X, g, r0, most=1.45):
    """-> how far the points move. An arm keeps its thickness. Spreading a half turn over the upper arm wrings it like a cloth: it lost a third of its cross
    section with the arm overhead (parvatasana, druta utkatasana). g: place along the bone, r0: distance from the bone at rest."""
    at = np.linspace(0.12, 0.88, 9)
    mid, wide = [], []
    for c in at:
        w = np.exp(-(((g - c) / 0.06) ** 2))
        m = (X * w[:, None]).sum(0) / w.sum()
        mid.append(m)
        wide.append(w)
    fit = np.polynomial.polynomial.polyfit(at, np.array(mid), 3)  # the middle line of the arm as it is now
    line = np.polynomial.polynomial.polyval(np.clip(g, 0.12, 0.88), fit).T
    way = np.polynomial.polynomial.polyval(np.clip(g, 0.12, 0.88), np.polynomial.polynomial.polyder(fit)).T
    way /= np.linalg.norm(way, axis=1, keepdims=True)
    out = X - line
    out -= (out * way).sum(1)[:, None] * way
    r = np.linalg.norm(out, axis=1)
    k = [np.sqrt((w * r0**2).sum() / (w * r**2).sum()) for w in wide]
    k = np.interp(g, at, np.clip(k, 1, most))
    u = np.clip(np.minimum((g + 0.05) / 0.25, (0.95 - g) / 0.25), 0, 1)  # nothing at the joints themselves
    return out * ((k - 1) * u * u * (3 - 2 * u))[:, None]
