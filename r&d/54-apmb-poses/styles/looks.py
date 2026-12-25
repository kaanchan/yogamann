#!/usr/bin/env python3
"""One solved 3D figure, many looks, by script (yogamann#54). No picture model.

    looks.py --look book --step 2                 one step of the twelve, 1600x1200
    looks.py --look book,paper --step 1-12        several looks and steps
    looks.py --look book --film                   the whole movement, 1280x960 (resumable)
    looks.py --control                            depth / outline / skeleton helper pictures
Runs on the machine with Blender; python needs numpy, scipy, Pillow. Home: $STYLES_HOME (~/work/apmb-styles)
with in/figure.npz, in/seq.npz, in/seq.json; pictures go to out/.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

import comp
from scene import HOME, J_, Scene

LOOKS = ["book", "paper", "painted", "contour", "clay", "xray"]
PASSES = {"book": ["id", "z"], "paper": ["id", "z"], "contour": ["id", "z", "lvl"], "painted": ["painted"],
          "clay": ["clay"], "xray": ["id", "z", "bones"], "control": ["id", "z"]}
HERE = Path(__file__).resolve().parent


def make_scene(look):
    if look in ("book", "control"):
        sc = Scene(yaw=10, pitch=15)
    else:
        sc = Scene(yaw=8, pitch=0)
    # the mat: as long as the whole movement, centred on it
    f = sc.R.T @ np.array([1.0, 0, 0])
    f[1] = 0
    f /= np.linalg.norm(f)
    side = np.cross(f, [0, 1.0, 0])
    s, t = [], []
    for i in range(0, len(sc.A), 30):
        X = sc.skin(i)[::7]
        s += [(X @ f).min(), (X @ f).max()]
        t += [np.median(X @ side)]
    sc.along = (min(s) - 0.25, max(s) - 0.05)
    sc.across = side * np.median(t)
    return sc


def stage(sc, look, frames, names, work):
    """write the arrays Blender reads; -> job dictionary."""
    work.mkdir(parents=True, exist_ok=True)
    kind = "book" if look in ("book", "control") else "own"
    top, leg, hair = sc.cloth(kind)
    for name, arr in (("a_top", top), ("a_leg", leg), ("a_hair", hair), ("a_lvl", sc.level()), ("a_rest", sc.V),
                      ("a_part", sc.fpart)):
        arr.astype(np.float32).tofile(work / name)
    F = sc.F
    if look == "book":  # the book's figure has short hair: no knot
        F = F[~sc.knot[F].any(1)]
        sc.fpart[~sc.knot[sc.F].any(1)].astype(np.float32).tofile(work / "a_part")
    F.astype(np.int32).tofile(work / "faces")
    job = dict(nv=len(sc.V), faces=str(work / "faces"), frames=[], passes=PASSES[look])
    for k in ("a_top", "a_leg", "a_hair", "a_lvl", "a_rest", "a_part"):
        job[k] = str(work / k)
    for t, name in zip(frames, names):
        C = sc.cam(sc.skin(t))
        BV, BF = sc.bones(t)
        C.astype(np.float32).tofile(work / f"{name}.v")
        BV.astype(np.float32).tofile(work / f"{name}.b")
        job["bone_nv"] = len(BV)
        BF.tofile(work / "bfaces")
        job["frames"].append(dict(v=str(work / f"{name}.v"), b=str(work / f"{name}.b"), out=str(work / name)))
    job.update(bone_faces=str(work / "bfaces"), width_m=float(sc.width), cx=float(sc.cx), cy=float(sc.cy),
               z0=float(sc.z0), zr=float(sc.zr))
    return job


def blender(job, w, h, ss, work):
    job.update(w=w, h=h, ss=ss)
    (work / "job.json").write_text(json.dumps(job))
    cmd = ["flock", "/srv/apps/gpu.lock", "nice", "-n", "10", "/usr/bin/blender", "-b", "--factory-startup",
           "--python-exit-code", "1", "--python", str(HERE / "bl.py"), "--", str(work / "job.json")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"looks.py: Blender failed ({r.returncode}), job {work / 'job.json'}\n{r.stdout[-3000:]}{r.stderr[-2000:]}")


_SC = {}


def finish(args):
    look, t, base, size, k, out = args
    sc = _SC[look]
    X = sc.skin(t)
    C, J = sc.cam(X), sc.joints(t)
    if look == "control":
        comp.control(sc, base, C, X, J, size)
        return
    if look == "book":
        img = comp.book(sc, base, C, X, k)
    elif look in ("painted", "clay"):
        img = comp.lit(sc, base, C, X, k, look)
    else:
        img = getattr(comp, look)(sc, base, C, X, k, J)
    img = img.resize(size, Image.LANCZOS)
    tmp = out + ".part"
    img.save(tmp, format="PNG", compress_level=6)
    os.replace(tmp, out)


def run(look, frames, names, outs, size, ss, pool=2):
    sc = _SC.setdefault(look, make_scene(look))
    work = HOME / "work" / look
    w, h = size
    render = (1365, 1024) if look == "control" else (w, h)
    T = {}
    t0 = time.time()
    job = stage(sc, look, frames, names, work)
    T["prepare"] = time.time() - t0
    t0 = time.time()
    blender(job, render[0], render[1], ss, work)
    T["blender"] = time.time() - t0
    t0 = time.time()
    k = render[0] * ss / 3200
    args = [(look, t, str(work / n), size, k, o) for t, n, o in zip(frames, names, outs)]
    if pool > 1 and len(args) > 1:
        with mp.get_context("fork").Pool(pool) as p:
            p.map(finish, args)
    else:
        list(map(finish, args))
    T["compose"] = time.time() - t0
    print(f"{look}: {len(frames)} pictures {w}x{h}, " + ", ".join(f"{a} {b:.1f}s" for a, b in T.items()), flush=True)
    with open(HOME / "logs/times.jsonl", "a") as f:
        f.write(json.dumps(dict(look=look, n=len(frames), w=w, h=h, pool=pool, **T)) + "\n")
    return work


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--look", default="book")
    ap.add_argument("--step", default="2")
    ap.add_argument("--size", default="1600x1200")
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--every", type=int, default=1, help="film: take every n-th of the 30 frames a second")
    a = ap.parse_args()
    out = HOME / "out"
    size = tuple(int(x) for x in a.size.split("x"))
    looks = LOOKS if a.look == "all" else a.look.replace("ink", "book").split(",")
    (HOME / "logs").mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    if a.control:
        d = HOME / "control"
        d.mkdir(exist_ok=True)
        sc = _SC.setdefault("control", make_scene("control"))
        mid = [sum(sc.steps[i]) // 2 for i in range(1, 13)]
        frames = mid + list(range(600, 624))
        names = [f"step{i:02d}" for i in range(1, 13)] + [f"seq{t:04d}" for t in range(600, 624)]
        work = run("control", frames, names, [""] * len(frames), (1365, 1024), 2)
        for n in names:
            for p in ("depth", "outline", "skeleton"):
                (work / f"{n}.{p}.png").replace(d / f"{n}.{p}.png")
        (d / "frames.json").write_text(json.dumps(dict(zip(names, frames))))
        return
    if a.film:
        look = looks[0]
        d = out / f"film-{look}"
        d.mkdir(exist_ok=True)
        # frames are kept for resuming only as long as the pose files are the same
        stamp = hashlib.sha256(b"".join((HOME / "in" / n).read_bytes() for n in ("figure.npz", "seq.npz", "seq.json"))
                               + f"{a.every} ss1.5".encode()).hexdigest()
        if not (d / "inputs.sha").exists() or (d / "inputs.sha").read_text() != stamp:
            for old in d.glob("*.png"):
                old.unlink()
            (d / "inputs.sha").write_text(stamp)
        sc = _SC.setdefault(look, make_scene(look))
        todo = [(i, t) for i, t in enumerate(range(0, len(sc.A), a.every)) if not (d / f"{i:05d}.png").exists()]
        for s in range(0, len(todo), 320):  # few long turns: the graphics card is shared and queued for
            chunk = todo[s:s + 320]
            names = [f"f{i:05d}" for i, _ in chunk]
            work = run(look, [t for _, t in chunk], names, [str(d / f"{i:05d}.png") for i, _ in chunk], (1280, 960),
                       1 if look in ("painted", "clay") else 1.5)  # 2 would pass 90 minutes
            for f in work.glob("f*"):
                f.unlink()
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(30 / a.every), "-i", str(d / "%05d.png"),
                        "-c:v", "libx264", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags",
                        "+faststart", str(out / f"film-{look}.mp4")], check=True)
        print("film", out / f"film-{look}.mp4")
        return
    lo, _, hi = a.step.partition("-")
    steps = [int(x) for x in lo.split(",")] if not hi else list(range(int(lo), int(hi) + 1))
    for look in looks:
        sc = _SC.setdefault(look, make_scene(look))
        names = [f"{look}-{i:02d}" for i in steps]
        run(look, [sum(sc.steps[i]) // 2 for i in steps], names,
            [str(out / f"{n}{'' if size[0] == 1600 else '-' + str(size[0])}.png") for n in names], size,
            1 if look in ("painted", "clay") else 2)


if __name__ == "__main__":
    main()
