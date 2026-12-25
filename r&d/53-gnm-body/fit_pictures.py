"""Meshes and renders of the fits: laid over the picture, from the front-left and from the side."""
import json
import sys

import numpy as np
import torch
from PIL import Image

from fit import N_PROP  # noqa: F401  (same proportions vector)
from rig import Rig, to_vector
from studio import WORK, backdrop, render_msi, save_mesh, sheet

SIDE = 80  # degrees the camera walks around the body for the side view


def overlay(photo, render, out, strength=0.72):
    p, r = Image.open(photo).convert("RGBA"), Image.open(render).convert("RGBA").resize(Image.open(photo).size)
    r.putalpha(r.getchannel("A").point(lambda v: int(v * strength)))
    p.alpha_composite(r)
    p.convert("RGB").save(out)


if __name__ == "__main__":
    rig, only = Rig(), sys.argv[1:]
    fits = json.loads((WORK / "fits.json").read_text())
    jobs, names = [], [n for n in fits if not only or n in only]
    for n in names:
        f = fits[n]
        a, prop = to_vector(f["angles"]), torch.tensor(f["prop"])
        V, _ = rig.mesh(a, prop, ground=False)
        cam_mesh = save_mesh(f"fit_{n}_cam", V + np.array(f["t"]), rig.model)
        plain = save_mesh(f"fit_{n}", V - [0, V[:, 1].min(), 0], rig.model)
        jobs += [{"mesh": cam_mesh, "out": str(WORK / f"fit_{n}_cam.png"), "camera": f["camera"]},
                 {"mesh": plain, "out": str(WORK / f"fit_{n}_front.png"), "yaw": 0, "pitch": 5},
                 {"mesh": plain, "out": str(WORK / f"fit_{n}_side.png"), "yaw": SIDE, "pitch": 5}]  # fmt: skip
    render_msi(jobs, "fits", size=(640, 640), samples=24)
    cells = []
    for n in names:
        overlay(WORK / f"photo_{n}.png", WORK / f"fit_{n}_cam.png", WORK / f"fit_{n}_overlay.png")
        for v in ("front", "side"):
            backdrop(WORK / f"fit_{n}_{v}.png")
        cells += [(str(WORK / f"photo_{n}.png"), n), (str(WORK / f"fit_{n}_overlay.png"), "overlay"),
                  (str(WORK / f"fit_{n}_front.png"), "camera side"), (str(WORK / f"fit_{n}_side.png"), "from the side")]  # fmt: skip
    for k in range(0, len(cells), 16):
        sheet(cells[k:k + 16], WORK / f"fits_{k // 16}.jpg", 440, 4)
