"""
eval_pose.py - score how well each render matches the pose in its source photo (#16).

For every *.metrics.json in the output folder, detect the pose in the source photo
and in the render, and compare the two with OKS (pose_oks.py). The score goes into
the metrics file (key "pose_match", shown by make_gallery.py) and eval-report.json.

    python src/eval_pose.py                     # scores output/
    python src/eval_pose.py --out-dir output/run1

Runs on the CPU, about 7 s per render. It is a measurement of one round trip, not a
training signal.

A wooden mannequin has no face, so the detector often reads its left side as its
right. Head, arms and legs are therefore each scored with the better of the two side
assignments ("oks"); "oks_strict" keeps the detector's own sides. The score cannot
tell a mannequin seen from the front from one seen from the back.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from pose_oks import oks

ROOT = Path(__file__).resolve().parent.parent
MIN_CONF = 0.3  # same visibility threshold as dwpose_onnx.py

PARTS = {"head": range(0, 5), "arms": range(5, 11), "legs": range(11, 17)}
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]  # left <-> right


def detect_pose(model, path: Path):
    """Return (keypoints as fractions of the image, confidence), or None if nobody is found."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    k = 512 / min(img.size)
    img = img.resize((round(img.width * k), round(img.height * k)))
    bgr = np.ascontiguousarray(np.array(img)[:, :, ::-1])
    boxes = model.det_model(bgr)
    # Without a box the pose model scores the whole picture and invents a figure.
    if len(boxes) == 0:
        return None
    points, conf = model.pose_model(bgr, bboxes=boxes)
    points, conf = points[:, :17], conf[:, :17]
    best = conf.mean(axis=1).argmax()
    return points[best] / img.size, conf[best]


def load_detector():
    """Return detect(path), backed by the DWPose models on the CPU."""
    import onnxruntime
    from rtmlib import Wholebody

    onnxruntime.set_default_logger_severity(3)
    model = Wholebody(backend="onnxruntime", device="cpu", to_openpose=False)
    return lambda path: detect_pose(model, path)


def compare(photo_points, photo_conf, render, size) -> dict:
    """Score a detected render pose against the photo's pose, in render pixels."""
    points, conf = render
    gt, pred = photo_points * size, points * size
    visible = photo_conf > MIN_CONF
    if not visible.any():
        return {"oks": None, "reason": "no pose found in the source photo"}
    extent = np.ptp(gt[visible], axis=0)
    scale = max(float(np.sqrt(extent[0] * extent[1])), 1.0)

    best, parts, swapped = pred.copy(), {}, []
    for name, joints in PARTS.items():
        mask = visible & np.isin(np.arange(17), joints)
        if not mask.any():
            continue
        as_read = oks(pred, gt, scale, mask)
        mirrored = oks(pred[MIRROR], gt, scale, mask)
        if mirrored > as_read:
            best[joints] = pred[MIRROR][joints]
            swapped.append(name)
        parts[name] = round(max(as_read, mirrored), 3)
    return {
        "oks": round(oks(best, gt, scale, visible), 3),
        "oks_strict": round(oks(pred, gt, scale, visible), 3),
        "parts": parts,
        "sides_swapped": swapped,
        "joints_seen": int((conf > MIN_CONF).sum()),
    }


def _score(render: Path, input_photo: str, detect) -> dict:
    photo = ROOT / input_photo  # an absolute input_photo stays as it is
    if not photo.is_file():
        return {"oks": None, "reason": f"source photo not found: {input_photo}"}
    if not render.is_file():
        return {"oks": None, "reason": "render file not found"}
    source = detect(photo)
    if source is None:
        return {"oks": None, "reason": "no pose found in the source photo"}
    found = detect(render)
    if found is None:
        return {"oks": None, "reason": "no figure found in the render"}
    return compare(*source, found, Image.open(render).size)


def evaluate_folder(out_dir: Path, detect) -> dict[str, dict]:
    report = {}
    for path in sorted(out_dir.glob("*.metrics.json")):
        render = path.with_name(path.name.removesuffix(".metrics.json") + ".png")
        try:
            metrics = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            metrics = None
        if isinstance(metrics, dict):
            try:
                result = _score(render, metrics.get("input_photo") or "", detect)
            except OSError as e:
                result = {"oks": None, "reason": f"picture could not be read: {e}"}
            metrics["pose_match"] = result
            path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        else:
            result = {"oks": None, "reason": f"damaged metrics file: {path.name}"}
        report[render.name] = result
        print(f"{render.name}: {result['oks'] if result['oks'] is not None else result['reason']}", flush=True)
    (out_dir / "eval-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Score renders against the pose of their source photo")
    cli.add_argument("--out-dir", default="output", help="folder containing *.metrics.json files")
    args = cli.parse_args()

    folder = Path(args.out_dir).resolve()
    if not any(folder.glob("*.metrics.json")):
        sys.exit(f"No *.metrics.json files in {folder}. Generate a render first.")
    evaluate_folder(folder, load_detector())
    print(f"[OK] report written: {folder / 'eval-report.json'}")
