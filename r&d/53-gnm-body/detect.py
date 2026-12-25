"""133 body, foot and hand points per picture, with the DWPose models this repo already uses.

Runs in an environment that has rtmlib and onnxruntime (CPU):
    D:/worktrees/yogamann-venv24/Scripts/python.exe detect.py out.json name=picture [name=picture@180 ...]
@180 reads the picture upside down as well and keeps the surer reading (for headstands).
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


def main(out, items):
    model = Wholebody(backend="onnxruntime", device="cpu", to_openpose=False)
    result = {}
    for item in items:
        name, path = item.split("=", 1)
        turn = path.endswith("@180")
        img = ImageOps.exif_transpose(Image.open(path.removesuffix("@180"))).convert("RGB")
        k = min(1.0, BIG / max(img.size))
        img = img.resize((round(img.width * k), round(img.height * k)))
        pts, conf, found, box, people = read(model, img)
        turned = False
        if turn:
            p2, c2, f2, b2, n2 = read(model, img.rotate(180))
            if c2[:17].mean() > conf[:17].mean():
                pts, conf, found, people, turned = np.array(img.size) - p2, c2, f2, n2, True
        result[name] = {"size": img.size, "points": np.round(pts, 2).tolist(), "conf": np.round(conf, 3).tolist(),
                        "person_found": found, "people": people, "read_upside_down": turned}  # fmt: skip
        img.save(Path(out).with_name(f"photo_{name}.png"))
        print(name, img.size, "found" if found else "NO PERSON BOX", people, "mean conf", round(float(conf[:17].mean()), 2),
              "weak:", [i for i in range(23) if conf[i] < 0.3])  # fmt: skip
    Path(out).write_text(json.dumps(result), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
