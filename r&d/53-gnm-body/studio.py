"""Save posed meshes and render them with render.py in Blender (through the hub's GPU queue)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("GNM_WORK", "D:/gnm-test/work"))
PAGE = Path("D:/projects-data/yogamann/gnm")
BLENDER = "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe"
QUEUE = str(Path.home()) + "/Projects/GitHub/repos/kaanchan/mooladhara/scripts/gpu-queue.py"


def visible_quads(model) -> np.ndarray:
    """All faces but teeth, gums and tongue, which are never seen here."""
    names = [str(n) for n in model.vertex_group_names]
    inside = np.zeros(model.num_vertices, bool)
    for n in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue"):
        inside |= np.asarray(model.vertex_groups[names.index(n)]) > 0.5
    q = np.asarray(model.quads)
    return q[~inside[q].any(1)]


def save_mesh(name: str, vertices, model) -> str:
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / f"{name}.npz"
    np.savez_compressed(path, vertices=np.asarray(vertices, np.float32), quads=visible_quads(model))
    return str(path)


MSI = "/srv/apps/gnm"  # a new folder; the home folder there is a locked vault, env.sh keeps caches out of it
MSI_BLENDER = "$(ls -d /srv/apps/graphics/src/blender/*/blender | tail -1)"


def backdrop(png):
    """Lay a cut-out picture on a plain light studio backdrop."""
    from PIL import Image

    im = Image.open(png).convert("RGBA")
    ramp = np.linspace(0, 1, im.height)[:, None, None]
    top, low = np.array([238, 236, 231.0]), np.array([214, 210, 202.0])
    bg = np.broadcast_to(top * (1 - ramp) + low * ramp, (im.height, im.width, 3)).astype(np.uint8)
    out = Image.fromarray(bg).convert("RGBA")
    out.alpha_composite(im)
    out.convert("RGB").save(png)


def render_msi(jobs, name="jobs", size=(640, 640), samples=48, engine="CYCLES", device="GPU",
               blender=MSI_BLENDER, fetch=True, subdivide=0) -> dict:
    """The same as render(), on the Ubuntu laptop. Files go to /srv/apps/gnm/work and back."""
    remote, moved, back = f"{MSI}/work", [], {}
    for j in jobs:
        r = dict(j, mesh=f"{remote}/{Path(j['mesh']).name}")
        for k in ("out", "glb"):
            if k in j:
                r[k] = f"{remote}/{Path(j[k]).name}"
                back[r[k]] = j[k]
        moved.append(r)
    spec = WORK / f"job_{name}.json"  # own prefix: a job file once overwrote fits.json
    spec.write_text(json.dumps({"engine": engine, "device": device, "samples": samples, "size": size, "subdivide": subdivide, "jobs": moved}))
    files = sorted({j["mesh"] for j in jobs}) + [str(spec), str(HERE / "render.py")]
    subprocess.run(["ssh", "msi", f"mkdir -p {remote}"], check=True)
    subprocess.run(["scp", "-q", *files, f"msi:{remote}/"], check=True)
    run = (f". /srv/apps/graphics/env.sh; cd {remote}; "
           "[ $(df --output=avail -BG /srv | tail -1 | tr -dc 0-9) -ge 60 ] || { echo LOW DISK; exit 9; }; "
           f"flock -w 1800 /srv/apps/gpu.lock {blender} -b --factory-startup -P render.py -- {remote}/job_{name}.json "
           f"> job_{name}.log 2>&1; tail -5 job_{name}.log >&2; cat job_{name}.report.txt")  # fmt: skip
    p = subprocess.run(["ssh", "msi", run], capture_output=True, text=True, encoding="utf-8", errors="replace")
    spec.with_suffix(".report.txt").write_text(p.stdout, encoding="utf-8")
    times = {}
    for line in p.stdout.splitlines():
        if line.startswith("TIME "):
            out, sec = line[5:].rsplit(" ", 1)
            times[back[out]] = float(sec)
        else:
            print("MSI", line)
    if len(times) != len(jobs):
        raise RuntimeError(f"MSI made {len(times)} of {len(jobs)}\n{p.stdout[-500:]}\n{p.stderr[-1500:]}")
    if not fetch:
        return times
    for folder in {str(Path(o).parent) for o in back.values()}:
        names = [r + ("*.png" if Path(o).suffix == "" else "") for r, o in back.items() if str(Path(o).parent) == folder]
        Path(folder).mkdir(parents=True, exist_ok=True)
        subprocess.run(["scp", "-q", *[f"msi:{n}" for n in names], folder], check=True)
    return times


def render(jobs: list[dict], name="jobs", size=(640, 640), samples=48, engine="CYCLES", device="GPU") -> dict:
    """Run the jobs in one Blender process; returns {output: seconds}."""
    spec = WORK / f"job_{name}.json"  # own prefix: a job file once overwrote fits.json
    spec.write_text(json.dumps({"engine": engine, "device": device, "samples": samples, "size": size, "jobs": jobs}))
    cmd = [BLENDER, "-b", "--factory-startup", "-P", str(HERE / "render.py"), "--", str(spec)]
    if device == "GPU" or engine != "CYCLES":
        cmd = [sys.executable, QUEUE, "run", "--by", "yogamann", "--task", "gnm-render", "--vram-mb", "3000", "--", *cmd]
    spec.with_suffix(".report.txt").unlink(missing_ok=True)
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (WORK / f"{name}.log").write_text(p.stdout + p.stderr, encoding="utf-8")
    report = spec.with_suffix(".report.txt")
    report = report.read_text(encoding="utf-8") if report.exists() else ""
    times = {}
    for line in report.splitlines():
        if line.startswith("TIME "):
            out, sec = line[5:].rsplit(" ", 1)
            times[out] = float(sec)
        elif line.startswith(("DEVICE", "BLENDER")):
            print(line)
    if len(times) != len(jobs) or "Traceback" in p.stdout + p.stderr:
        raise RuntimeError(f"Blender made {len(times)} of {len(jobs)} pictures; see {WORK / (name + '.log')}\n"
                           + (p.stdout + p.stderr)[-1500:])  # fmt: skip
    return times


def sheet(files_and_labels, out, cell=320, cols=6):
    from PIL import Image, ImageDraw

    rows = (len(files_and_labels) + cols - 1) // cols
    s = Image.new("RGB", (cols * cell, rows * (cell + 16)), "white")
    d = ImageDraw.Draw(s)
    for i, (f, label) in enumerate(files_and_labels):
        im = Image.open(f).convert("RGB")
        im.thumbnail((cell, cell))
        x, y = i % cols * cell, i // cols * (cell + 16)
        s.paste(im, (x, y + 16))
        d.text((x + 3, y + 2), label, fill="black")
    s.save(out, quality=88)
