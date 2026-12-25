"""Turntable videos, the .glb export (opened again as a check) and laptop against MSI on the same three poses."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from studio import BLENDER, MSI_BLENDER, WORK, backdrop, render, render_msi

THREE = ["virabhadrasana-2", "padmasana", "natarajasana"]
CHECK = """
import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=sys.argv[-1])
o = [o for o in bpy.data.objects if o.type == "MESH"][0]
zs = [(o.matrix_world @ v.co).z for v in o.data.vertices]
print("GLBCHECK", len(o.data.vertices), len(o.data.polygons), round(min(zs), 3), round(max(zs), 3))
"""


def turntables(frames=60):
    """Frames and film are made on the MSI; only the finished films come here."""
    for key in THREE:
        t = render_msi([{"mesh": str(WORK / f"pose_{key}.npz"), "out": f"turn_{key}_", "turntable": frames}],
                       f"turn_{key}", size=(560, 560), samples=16, fetch=False)  # fmt: skip
        film = (". /srv/apps/graphics/env.sh; cd /srv/apps/gnm/code && export GNM_WORK=../work && nice -n 10 ../venv/bin/python -c "
                f"\"import glob; from studio import backdrop; f = sorted(glob.glob('../work/turn_{key}_*.png')); "
                f"assert len(f) == {frames}, len(f); [backdrop(x) for x in f]\" && nice -n 10 ffmpeg -y -loglevel error -framerate 15 "
                f"-i ../work/turn_{key}_%03d.png -c:v libx264 -pix_fmt yuv420p -crf 20 -movflags +faststart ../work/turn_{key}.mp4")
        subprocess.run(["ssh", "msi", film], check=True)
        subprocess.run(["scp", "-q", f"msi:/srv/apps/gnm/work/turn_{key}.mp4", str(WORK)], check=True)
        print(key, t, flush=True)


def glb(key="natarajasana"):
    out = WORK / f"gnm_{key}.glb"
    render_msi([{"mesh": str(WORK / f"pose_{key}.npz"), "glb": str(out)}], "glb")
    script = WORK / "glbcheck.py"
    script.write_text(CHECK)
    subprocess.run(["scp", "-q", str(script), "msi:/srv/apps/gnm/work/"], check=True)
    cmd = f". /srv/apps/graphics/env.sh; cd /srv/apps/gnm/work; {MSI_BLENDER} -b -P glbcheck.py -- /srv/apps/gnm/work/{out.name}"
    p = subprocess.run(["ssh", "msi", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = next(x for x in p.stdout.splitlines() if x.startswith("GLBCHECK"))
    V = np.load(WORK / f"pose_{key}.npz")["vertices"]
    print(line, "| source height", round(float(np.ptp(V[:, 1])), 3), "m,", len(V), "vertices; file", round(out.stat().st_size / 1e6, 1), "MB")
    (WORK / "glb.txt").write_text(line)


def compare(where=("msi", "laptop")):
    """One machine at a time if wished (compare-msi, compare-laptop); the page needs both."""
    store = WORK / "compare.json"
    result = json.loads(store.read_text()) if store.exists() else {}
    for where, f in ((w, {"msi": render_msi, "laptop": render}[w]) for w in where):
        jobs = [{"mesh": str(WORK / f"pose_{k}.npz"), "out": str(WORK / f"cmp_{where}_{k}.png"), "yaw": 25} for k in THREE]
        t0 = time.time()
        times = f(jobs, f"cmp_{where}", size=(1000, 1000), samples=128)
        result[where] = {"per_picture_s": {Path(o).stem.split("_")[-1]: s for o, s in times.items()}, "total_s": round(time.time() - t0, 1)}
        report = (WORK / f"job_cmp_{where}.report.txt")
        result[where]["report"] = report.read_text().splitlines()[:2] if report.exists() else []
        store.write_text(json.dumps(result, indent=1))
        [shutil.copy(WORK / f"cmp_{where}_{k}.png", WORK / f"raw_{where}_{k}.png") for k in THREE]
        [backdrop(WORK / f"cmp_{where}_{k}.png") for k in THREE]
    from PIL import Image

    if not {"msi", "laptop"} <= set(result):
        return
    for k in THREE:
        a, b = (np.asarray(Image.open(WORK / f"raw_{w}_{k}.png").convert("RGBA"), float) for w in ("msi", "laptop"))
        result.setdefault("difference_of_255", {})[k] = round(float(np.abs(a - b).mean()), 2)
    store.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    assert Path(BLENDER).exists()
    for w in sys.argv[1:]:
        {"turntables": turntables, "glb": glb, "compare": compare, "compare-msi": lambda: compare(["msi"]),
         "compare-laptop": lambda: compare(["laptop"])}[w]()
