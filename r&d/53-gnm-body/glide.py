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

    from refine import Softener, finish

    rig = Rig()
    soft = Softener(rig)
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
    place, before = np.zeros(3), None
    lo, hi = np.full(3, 9.0), np.full(3, -9.0)
    for i, a in enumerate(path):
        V, J = rig.mesh(a, ground=False)
        V = finish(rig, soft, a)
        # stands on the right foot up to the middle of the second glide, then on the left; that foot stays put
        foot = rig.idx["right_foot" if i < 1.5 * (HOLD + STEPS - 1) + HOLD / 2 else "left_foot"]
        place = -J[rig.idx["hips"]] if before is None else place + before[foot] - J[foot]
        before = J
        V = V + [place[0], 0, place[2]]
        jobs.append({"mesh": save_mesh(f"glide_{i:03d}", V, rig.model), "out": str(WORK / f"glide_{i:03d}.png"),
                     "yaw": 0, "pitch": 5})
        lo, hi = np.minimum(lo, V.min(0)), np.maximum(hi, V.max(0))
    # one still camera that sees the whole way, also where the dancer steps toward it
    for j in jobs:
        j.update(focus=((lo + hi) / 2).tolist(), radius=float(np.linalg.norm(hi - lo) / 2))
    print("room", lo.round(2), hi.round(2))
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
