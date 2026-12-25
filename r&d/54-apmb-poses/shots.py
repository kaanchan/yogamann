"""Render queue on the MSI: stills first, then the movement clips. Resumable: finished files are skipped.

    python shots.py stills | clips [ORDER ...]

Blender runs in short batches, each under the shared lock of the graphics card. A clip gets its breath mark
(a ring that grows on the in-breath and shrinks on the out-breath) and is packed as H.264 at 24 frames a second.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BLENDER = next(Path("/srv/apps/graphics/src/blender").glob("*/blender"))
LOCK = "/srv/apps/gpu.lock"
SIZE = {"stills": 640, "clips": 432}
COLOR = {"in": (190, 120, 30), "out": (60, 130, 230), "hold": (120, 120, 120), "normal": (90, 160, 90)}  # BGR
WORD = {"in": "in", "out": "out", "hold": "hold", "normal": "normal"}


def blender(jobs, kind, samples):
    spec = ROOT / f"jobs-{kind}.json"
    spec.write_text(json.dumps(dict(size=[SIZE[kind]] * 2, samples=samples, body=str(ROOT / "body.npz"), jobs=jobs)))
    p = subprocess.run(["nice", "-n", "10", "flock", LOCK, "timeout", "900", str(BLENDER), "-b", "--factory-startup", "-P", str(ROOT / "code/render.py"), "--", str(spec)],
                       capture_output=True, text=True)  # fmt: skip
    for line in (p.stdout + p.stderr).splitlines():
        if line.startswith(("TIME", "DEVICE")) or "Error" in line and "HIP" not in line:
            print(line, flush=True)


def breath_mark(im, k, marks):
    m = next(((s, e, b) for s, e, b in marks if s <= k < e), None)
    if not m or not m[2]:
        return
    s, e, b = m
    t = (k - s) / max(1, e - s)
    r = {"in": 5 + 9 * t, "out": 14 - 9 * t, "hold": 14, "normal": 9 + 2 * np.sin(6.28 * t)}[b]
    cv2.circle(im, (24, 24), 16, (225, 225, 225), 1, cv2.LINE_AA)
    cv2.circle(im, (24, 24), int(round(r)), COLOR[b], -1, cv2.LINE_AA)
    cv2.putText(im, WORD[b], (46, 30), 0, 0.5, (90, 90, 90), 1, cv2.LINE_AA)


def pack(o, frames: Path, marks):
    fs = sorted(frames.glob(f"{o:03d}_*.png"))
    out = ROOT / f"clips/{o:03d}.mp4"
    tmp = out.with_suffix(".part.mp4")
    n = SIZE["clips"]
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{n}x{n}", "-r", "24", "-i", "-",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "27", "-preset", "slow", "-threads", "2", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)  # fmt: skip
    for k, f in enumerate(fs):
        im = cv2.imread(str(f))
        breath_mark(im, k, marks)
        ff.stdin.write(im.tobytes())
    ff.stdin.close()
    if ff.wait() == 0:
        tmp.rename(out)


if __name__ == "__main__":
    kind, only = sys.argv[1], [int(x) for x in sys.argv[2:]]
    (ROOT / kind).mkdir(exist_ok=True)
    frames = ROOT / "frames"
    ext, src = (".png", "still") if kind == "stills" else (".mp4", "move")
    todo = [int(f.name[:3]) for f in sorted((ROOT / "seq").glob(f"???-{src}.npz"))]
    todo = [o for o in todo if (not only or o in only) and not (ROOT / kind / f"{o:03d}{ext}").exists()]
    if kind == "clips" and (ROOT / "clips.todo").exists() and not only:
        want = set(json.loads((ROOT / "clips.todo").read_text()))
        todo = [o for o in todo if o in want]
    step = 24 if kind == "stills" else 3
    for i in range(0, len(todo), step):
        if shutil.disk_usage("/").free < 60e9:
            sys.exit("less than 60 GB free: stopped")
        part, t = todo[i : i + step], time.time()
        shutil.rmtree(frames, ignore_errors=True) if kind == "clips" else None
        frames.mkdir(exist_ok=True)
        base = (ROOT / "stills") if kind == "stills" else frames
        blender([dict(seq=str(ROOT / f"seq/{o:03d}-{src}.npz"), out=str(base / f"{o:03d}_")) for o in part], kind, 24 if kind == "stills" else 8)
        for o in part:
            if kind == "stills":
                f = base / f"{o:03d}_0000.png"
                if f.exists():
                    f.rename(base / f"{o:03d}.png")
            else:
                rec = json.loads((ROOT / f"seq/{o:03d}.json").read_text())
                if len(list(frames.glob(f"{o:03d}_*.png"))) == rec["frames"]:
                    pack(o, frames, rec["marks"])
                else:
                    print(o, "FAILED: frames missing", flush=True)
        print(kind, part, round(time.time() - t, 1), "s", flush=True)
