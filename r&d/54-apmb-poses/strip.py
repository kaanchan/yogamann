"""Quick look without Blender: small shaded pictures of poses, drawn by code (for contact sheets and reviews)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from anim import key_path, main_panel, vec
from body import T
from fit import mesh


def shade(sol, a, root, yaw=0.6, pitch=0.25, n=230):
    V, F = mesh(sol, a, root)
    F = F[::1]
    q = V - (V.min(0) + V.max(0)) / 2
    x = np.cos(yaw) * q[:, 0] - np.sin(yaw) * q[:, 2]
    z1 = np.sin(yaw) * q[:, 0] + np.cos(yaw) * q[:, 2]
    y, z = np.cos(pitch) * q[:, 1] - np.sin(pitch) * z1, np.sin(pitch) * q[:, 1] + np.cos(pitch) * z1
    s = n * 0.9 / max(np.ptp(x), np.ptp(y))
    P = np.stack([(x - (x.min() + x.max()) / 2) * s + n / 2, n / 2 - (y - (y.min() + y.max()) / 2) * s, z * s], 1)
    a_, b_, c_ = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    N = np.cross(b_ - a_, c_ - a_)
    N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-9
    front = N[:, 2] * -1 > 0 if np.median(N[:, 2]) and False else np.abs(N[:, 2]) >= 0
    light = np.clip(np.abs(N[:, 2]) * 0.6 + 0.25 + 0.2 * np.abs(N[:, 1]), 0, 1)
    im = np.full((n, n, 3), 255, np.uint8)
    for i in np.argsort(P[F][:, :, 2].mean(1)):
        if front[i]:
            g = light[i]
            cv2.fillConvexPoly(im, np.round(P[F[i]][:, :2]).astype(np.int32), (int(150 * g), int(190 * g), int(235 * g)))
    return im


def text(im, s, color=(0, 0, 200)):
    cv2.putText(im, s, (3, 12), 0, 0.4, color, 1, cv2.LINE_AA)
    return im


if __name__ == "__main__":  # strip.py out.jpg ORDER ...: book picture, key poses of the movement (last = final)
    from solve import Solver

    root, sol = Path(__file__).resolve().parent.parent, Solver()
    rows = []
    for o in map(int, sys.argv[2:]):
        rec = json.loads((root / f"work/{o:03d}.json").read_text())
        k = main_panel(rec)
        f = rec["panels"][k]["pic"]
        d = cv2.imread(str(root / f"panels/{k}.png"))
        s = 230 / max(d.shape[:2])
        d = cv2.resize(d, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        c = np.full((230, 230, 3), 255, np.uint8)
        c[: d.shape[0], : d.shape[1]] = d
        ims = [text(c, f"{k} {f['joints']}")]
        for p in key_path(rec, k)[-6:]:
            ims.append(text(shade(sol, p["a"], p["root"], yaw=f["cam"][0], pitch=max(0.1, f["cam"][1])), f"step {p['i']} {p['breath']}" if p["i"] != -1 else "final"))
        ims += [np.full_like(c, 255)] * (7 - len(ims))
        rows.append(np.hstack(ims))
    half = (len(rows) + 1) // 2
    if len(rows) > 6:
        rows += [np.full_like(rows[0], 255)] * (2 * half - len(rows))
        rows = [np.hstack([rows[i], rows[i + half]]) for i in range(half)]
    cv2.imwrite(sys.argv[1], np.vstack(rows))
