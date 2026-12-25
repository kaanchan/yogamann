"""A glide through poses by blending the named joint angles (runs on the MSI, where frames can stay).

    . /srv/apps/graphics/env.sh; GNM_WORK=../work GNM_CACHE_DIR=../models ../venv/bin/python glide.py
Writes meshes and job_glide.json; then render.py with that file; then film() here (argument: film).
"""
import glob
import json
import subprocess
import sys

import numpy as np

from studio import WORK, backdrop

ROUTE = ["Tadasana", "Ananda Tandava (dancing Shiva, two arms)", "Natarajasana", "Tadasana"]
STEPS, HOLD = 22, 6  # frames per glide, and standing still in each pose
YAW = {"Tadasana": 0, "Natarajasana": 55}  # turn the dancer so that the raised leg can be seen


def meshes():
    from rig import INDEX, Rig, to_vector

    rig = Rig()
    data = json.loads((WORK / "poses.json").read_text())
    keys = []
    for n in ROUTE:
        a = to_vector(data[n]["angles"])
        a[INDEX["root_yaw"]] += YAW.get(n, 0)
        keys.append(a)
    path = []
    for a, b in zip(keys, keys[1:]):
        path += [a] * HOLD + [a + (b - a) * (0.5 - 0.5 * np.cos(np.pi * k / STEPS)) for k in range(1, STEPS)]
    from studio import save_mesh

    jobs = []
    for i, a in enumerate(path):
        V, J = rig.mesh(a)
        hips = J[rig.idx["hips"]]
        V = V - [hips[0], 0, hips[2]]
        jobs.append({"mesh": save_mesh(f"glide_{i:03d}", V, rig.model), "out": str(WORK / f"glide_{i:03d}.png"),
                     "yaw": 0, "pitch": 5, "focus": [0, 0.98, 0], "radius": 1.12})  # fmt: skip
    (WORK / "job_glide.json").write_text(json.dumps({"engine": "CYCLES", "device": "GPU", "samples": 16, "size": [560, 560], "jobs": jobs}))
    print(len(jobs), "frames")


def film():
    files = sorted(glob.glob(str(WORK / "glide_*.png")))
    for f in files:
        backdrop(f)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "15", "-i", str(WORK / "glide_%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(WORK / "glide.mp4")], check=True)  # fmt: skip
    print(len(files), "frames in glide.mp4")


if __name__ == "__main__":
    film() if "film" in sys.argv else meshes()
