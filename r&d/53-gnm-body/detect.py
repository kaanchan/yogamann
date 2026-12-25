"""133 body, foot and hand points per picture, with the DWPose models this repo already uses.

Runs in an environment that has rtmlib and onnxruntime (CPU):
    D:/worktrees/yogamann-venv24/Scripts/python.exe detect.py out.json name=picture [name=picture ...]
Every picture is read four times, turned by 0, 90, 180 and 270 degrees: for bodies that are not upright a turned
reading is often the better one, and the detector's own confidence does not tell which. fit.py decides.
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
from PIL import Image, ImageOps
from rtmlib import Wholebody

onnxruntime.set_default_logger_severity(3)
BIG = 1000  # longest side given to the detector


def read(model, img: Image.Image):
    bgr = np.ascontiguousarray(np.array(img)[:, :, ::-1])
    boxes = model.det_model(bgr)
    found = len(boxes) > 0
    if not found:
        boxes = np.array([[0, 0, img.width, img.height]], float)  # use the whole picture, and say so
    points, conf = model.pose_model(bgr, bboxes=boxes)
    best = conf[:, :17].mean(1).argmax()
    return points[best], conf[best], found, np.asarray(boxes)[best][:4].tolist(), len(boxes)


def back(p, turn, w, h):
    """Points found in a picture turned by `turn` degrees -> places in the upright picture (w x h)."""
    x, y = p[:, 0], p[:, 1]
    return np.stack({0: (x, y), 90: (w - y, x), 180: (w - x, h - y), 270: (y, h - x)}[turn], 1)


def main(out, items):
    model = Wholebody(backend="onnxruntime", device="cpu", to_openpose=False)
    result = {}
    for item in items:
        name, path = item.split("=", 1)
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        k = min(1.0, BIG / max(img.size))
        img = img.resize((round(img.width * k), round(img.height * k)))
        readings = []
        for turn in (0, 90, 180, 270):
            pts, conf, found, _, people = read(model, img.rotate(turn, expand=True))
            readings.append({"turn": turn, "points": np.round(back(pts, turn, *img.size), 2).tolist(),
                             "conf": np.round(conf, 3).tolist(), "person_found": found, "people": people})  # fmt: skip
        result[name] = {"size": img.size, "readings": readings}
        img.save(Path(out).with_name(f"photo_{name}.png"))
        print(name, img.size, "mean conf per turn", [round(float(np.mean(r["conf"][:17])), 2) for r in readings],
              "people", [r["people"] for r in readings])  # fmt: skip
    Path(out).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
