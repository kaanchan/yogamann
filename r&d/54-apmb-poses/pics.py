"""Book pictures -> panels, and 2D joints on each panel from the repo's detector (RTMW, 133 points).

    python pics.py book.epub practices.json out/      -> out/NNN-k.png, out/panels.json

A picture can hold several drawings (stages, variations). Drawings are the big connected groups of ink.
The detector gets the whole panel as its box, at 0/90/180/270 degrees; the turn with the best mean
confidence of the 12 main joints is kept, because it knows upright people best.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

BODY = range(5, 17)
UP = 3  # enlargement of the small e-book pictures

# drawings that touch each other: (practice, panel found) -> parts as shares of its box (x0, y0, x1, y1)
CUTS = {(21, 1): [(0, 0, 0.44, 1), (0.44, 0, 1, 1)], (79, 0): [(0, 0, 0.53, 1), (0.45, 0, 1, 0.75)],
        (110, 0): [(0, 0, 0.55, 0.68), (0.44, 0.3, 1, 1)], (134, 0): [(0, 0, 0.52, 1), (0.48, 0, 1, 1)],
        (135, 0): [(0, 0, 0.5, 1), (0.46, 0, 1, 1)], (155, 0): [(0, 0, 0.52, 0.74), (0.48, 0.28, 1, 1)]}  # fmt: skip
UPPER = {13, 14, 15, 34, 39, 195, 232, 233}  # the drawing ends at the waist: only the upper joints count


def panels(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Boxes (x, y, w, h) of the drawings, in reading order; captions and marks are dropped."""
    ink = (gray < 215).astype(np.uint8)  # pale ghost lines count too
    n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(ink, np.ones((13, 13), np.uint8)))
    boxes = [tuple(int(v) for v in st[i][:4]) for i in range(1, n)]
    big = max((w * h for _, _, w, h in boxes), default=0)
    keep = [b for b in boxes if b[2] * b[3] > 0.25 * big and b[2] > 40 and b[3] > 25]
    keep = [b for b in keep if not any(o != b and o[0] <= b[0] + 3 and o[1] <= b[1] + 3 and o[0] + o[2] >= b[0] + b[2] - 3
                                       and o[1] + o[3] >= b[1] + b[3] - 3 for o in keep)]  # fmt: skip
    # drawings whose boxes overlap a lot belong together (an arrow or a ghost limb around the body)
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(keep):
            for b in keep[i + 1:]:
                w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                if w > 0 and h > 0 and w * h > 0.12 * min(a[2] * a[3], b[2] * b[3]):
                    x, y = min(a[0], b[0]), min(a[1], b[1])
                    keep = [c for c in keep if c not in (a, b)] + [
                        (x, y, max(a[0] + a[2], b[0] + b[2]) - x, max(a[1] + a[3], b[1] + b[3]) - y)]  # fmt: skip
                    merged = True
                    break
            if merged:
                break
    return sorted(keep, key=lambda b: (b[1] + b[3] > keep[0][1] + keep[0][3] * 1.8, b[0]))


def turn_back(p: np.ndarray, turns: int, w: int, h: int) -> np.ndarray:
    """Points found on np.rot90(img, turns) -> points on img (w, h = size of img)."""
    x, y = p[:, 0], p[:, 1]
    if turns == 1:
        return np.stack([w - 1 - y, x], 1)
    if turns == 2:
        return np.stack([w - 1 - x, h - 1 - y], 1)
    if turns == 3:
        return np.stack([y, h - 1 - x], 1)
    return p


def detect(pose, bgr: np.ndarray, turns=range(4)):
    """-> (points (133, 2) in pixels of bgr, scores (133,), turns)."""
    h, w = bgr.shape[:2]
    best = None
    for t in turns:
        im = np.ascontiguousarray(np.rot90(bgr, t))
        k, s = pose(im, bboxes=[[0, 0, im.shape[1], im.shape[0]]])
        k, s = np.asarray(k[0], float), np.asarray(s[0], float)
        m = float(np.mean(np.clip(s[list(BODY)], 0, 10)))
        if best is None or m > best[3]:
            best = (turn_back(k, t, w, h), s, t, m)
    return best


MIRROR = list(range(133))
for _a, _b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)] + [(91 + i, 112 + i) for i in range(21)]:
    MIRROR[_a], MIRROR[_b] = _b, _a


def without_stripe(gray, k):
    """Paint the black stripe of the mat white: the detector takes it for an arm or a leg."""
    dark = cv2.morphologyEx((gray < 90).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(dark)
    hips, size, out = (k[11] + k[12]) / 2, max(gray.shape), gray.copy()
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs) > 150 and np.hypot(xs - hips[0], ys - hips[1]).min() > 0.06 * size:
            line = cv2.fitLine(np.stack([xs, ys], 1).astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            off = np.abs((xs - line[2]) * line[1] - (ys - line[3]) * line[0])
            if off.max() * 6 < np.hypot(np.ptp(xs), np.ptp(ys)):  # long and narrow: a stripe, not clothes
                out[cv2.dilate((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = 255
    return out


def detect_twice(pose, gray):
    """The drawing and its mirror image, both without the stripe. Points on which the two disagree lose their weight."""
    bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    k0, _, t, _ = detect(pose, bgr)
    bgr = cv2.cvtColor(without_stripe(gray, k0), cv2.COLOR_GRAY2BGR)
    k, s, t, m = detect(pose, bgr, [t])
    q, r, _, m2 = detect(pose, bgr[:, ::-1].copy(), [(4 - t) % 4])
    q = q[MIRROR]
    q[:, 0] = bgr.shape[1] - 1 - q[:, 0]
    r = r[MIRROR]
    size = np.ptp(k[5:17], axis=0).max() + 1e-6
    same, cross = np.linalg.norm(k - q, axis=1) / size, np.linalg.norm(k - q[MIRROR], axis=1) / size
    if np.mean(cross[5:17]) < np.mean(same[5:17]):  # seen from the side the two sides may change names as a whole
        q, r, same = q[MIRROR], r[MIRROR], cross
    better = (r > s)[:, None]
    agree = np.exp(-((same / 0.07) ** 2))
    return np.where(same[:, None] < 0.07, (k + q) / 2, np.where(better, q, k)), np.maximum(s, r) * np.maximum(agree, 0.35), t, max(m, m2)


def load_pose(models: Path):
    from rtmlib import RTMPose

    f = next(models.glob("rtmw*.onnx"))
    return RTMPose(str(f), model_input_size=(192, 256), to_openpose=False, backend="onnxruntime", device="cpu")


if __name__ == "__main__":
    z, L, out = zipfile.ZipFile(sys.argv[1]), json.load(open(sys.argv[2], encoding="utf-8")), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    pose, res = load_pose(Path("models")), {}
    for p in L:
        n = found = 0
        for f in p["pics"]:
            g = cv2.imdecode(np.frombuffer(z.read(f), np.uint8), cv2.IMREAD_GRAYSCALE)
            boxes = []
            for x, y, w, h in panels(g):
                parts = CUTS.get((p["order"], found), [(0, 0, 1, 1)])
                found += 1
                boxes += [(x + int(a * w), y + int(b * h), int((c - a) * w), int((d - b) * h)) for a, b, c, d in parts]
            for x, y, w, h in boxes:
                m = 12
                pad = cv2.copyMakeBorder(g, m, m, m, m, cv2.BORDER_CONSTANT, value=255)[y : y + h + 2 * m, x : x + w + 2 * m]
                big = cv2.resize(pad, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
                key = f"{p['order']:03d}-{n}"
                n += 1
                cv2.imwrite(str(out / f"{key}.png"), big)
                k, s, t, m2 = detect_twice(pose, big)
                if p["order"] in UPPER:
                    s[11:23] = 0
                res[key] = dict(upper=p["order"] in UPPER, legs=round(float(np.mean(s[11:17])), 2), order=p["order"], pic=f, size=[big.shape[1], big.shape[0]], turns=t, conf=round(m2, 2),
                                pts=np.round(k, 1).tolist(), score=np.round(s, 2).tolist())  # fmt: skip
        print(p["order"], p["id"], n, flush=True)
    json.dump(res, open(out / "panels.json", "w"))
