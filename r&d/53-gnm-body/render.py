"""Blender script: studio renders of posed GNM meshes. Works in Blender 4.2 to 5.3.

    blender -b --factory-startup -P render.py -- jobs.json

jobs.json: {"engine": "CYCLES"|"EEVEE", "device": "GPU"|"CPU", "samples": 64, "size": [w, h], "jobs": [
  {"mesh": "x.npz", "out": "x.png", "yaw": 35, "pitch": 8}            one still
  {..., "focus": [x, y, z], "radius": 0.2}                            a close-up around a point (model axes)
  {"mesh": "x.npz", "out": "dir/f_", "turntable": 72}                 frames f_000.png ...
  {"mesh": "x.npz", "out": "x.png", "camera": {"f":..,"cx":..,"cy":..,"w":..,"h":..}}  photo camera, no floor
  {"mesh": "x.npz", "glb": "x.glb"}                                   export only
]}
x.npz: vertices (V, 3) in metres, Y up, +Z front; quads (Q, 4).
Writes jobs.report.txt with one line "TIME <out> <seconds>" per job.
"""
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

SPEC = Path(sys.argv[sys.argv.index("--") + 1])
cfg = json.loads(SPEC.read_text(encoding="utf-8"))
REPORT = SPEC.with_suffix(".report.txt")  # a file, because a job queue may swallow our output
REPORT.write_text(f"BLENDER {bpy.app.version_string}\n", encoding="utf-8")


def report(*words):
    print(*words)
    with REPORT.open("a", encoding="utf-8") as f:
        print(*words, file=f)


scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


def setup_engine():
    r = scene.render
    if cfg.get("engine", "CYCLES") == "CYCLES":
        r.engine = "CYCLES"
        c = scene.cycles
        c.samples, c.use_denoising = cfg.get("samples", 64), True
        c.device = "CPU"
        if cfg.get("device", "GPU") == "GPU":
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for kind in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = kind
                except TypeError:
                    continue
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == kind]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == kind
                    c.device = "GPU"
                    report("DEVICE", kind, [d.name for d in gpus])
                    break
        if c.device == "CPU":
            report("DEVICE CPU")
    else:
        engines = [e.identifier for e in r.bl_rna.properties["engine"].enum_items]
        r.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
        report("DEVICE EEVEE")
    r.resolution_x, r.resolution_y = cfg.get("size", [800, 800])
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"


def material(name, color, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def light(loc, target, size, watts):
    d = bpy.data.lights.new("area", "AREA")
    d.size, d.energy = size, watts
    o = bpy.data.objects.new("area", d)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(o)


def load(path):
    d = np.load(path)
    v = d["vertices"][:, [0, 2, 1]] * [1, -1, 1]  # Y up, Z front -> Blender Z up, -Y front
    me = bpy.data.meshes.new("body")
    me.from_pydata(v.tolist(), [], d["quads"].tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    o = bpy.data.objects.new("body", me)
    me.materials.append(CLAY)
    if cfg.get("subdivide"):  # rounder outlines; the model's own points stay where they are up to a millimetre or so
        mod = o.modifiers.new("round", "SUBSURF")
        mod.levels = mod.render_levels = cfg["subdivide"]
    scene.collection.objects.link(o)
    return o, v


setup_engine()
CLAY = material("clay", (0.45, 0.27, 0.17), 0.6)
bpy.ops.mesh.primitive_plane_add(size=60)
floor = bpy.context.object
floor.is_shadow_catcher = True  # stills are cut out with their shadow; studio.py adds the backdrop
scene.render.film_transparent = True
floor.data.materials.append(material("floor", (0.62, 0.62, 0.60), 0.9))
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.80, 0.82, 0.85, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.35
scene.world = world
light((-2.6, -3.0, 3.4), (0, 0, 0.7), 2.0, 170)
light((3.2, -2.2, 1.8), (0, 0, 0.7), 2.5, 45)
light((0.5, 3.2, 3.0), (0, 0, 0.8), 1.5, 120)
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
scene.camera = cam


def place_studio_camera(v, yaw, pitch, fixed=None, focus=None):
    lo, hi = (v.min(0), v.max(0)) if fixed is None else fixed
    mid = Vector(((lo + hi) / 2).tolist())
    cam.data.lens, cam.data.sensor_width = 70, 36
    y, p = math.radians(yaw), math.radians(pitch)
    away = Vector((math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)))
    cam.rotation_euler = (-away).to_track_quat("-Z", "Y").to_euler()
    R = np.array(cam.rotation_euler.to_matrix())
    q = (v - np.array(mid)) @ R  # camera axes
    w, h = scene.render.resolution_x, scene.render.resolution_y
    tx = 36 / 70 / 2 * min(1, w / h)
    ty = 36 / 70 / 2 * min(1, h / w)
    if focus is not None:
        mid = Vector((focus[0], -focus[2], focus[1]))
        dist = focus[3] / min(tx, ty)
    elif fixed is None:
        cx, cy = (q[:, 0].min() + q[:, 0].max()) / 2, (q[:, 1].min() + q[:, 1].max()) / 2
        q = q - [cx, cy, 0]
        mid = mid + Vector((R @ np.array([cx, cy, 0])).tolist())
        dist = max((abs(q[:, 0]) / tx + q[:, 2]).max(), (abs(q[:, 1]) / ty + q[:, 2]).max()) * 1.10
    else:
        rad = np.linalg.norm(v[:, :2] - np.array(mid)[:2], axis=1).max()
        dist = max(rad / tx, (hi[2] - lo[2]) / 2 / ty) * 1.12 + rad * 0.5
    cam.location = mid + away * dist


for job in cfg["jobs"]:
    t = time.time()
    body, v = load(job["mesh"])
    if "glb" in job:
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        bpy.ops.export_scene.gltf(filepath=job["glb"], export_format="GLB", use_selection=True)
        report("TIME", job["glb"], round(time.time() - t, 2))
    elif "camera" in job:  # the fitted photo camera: at the origin, looking along model -Z
        c = job["camera"]
        scene.render.resolution_x, scene.render.resolution_y = c["w"], c["h"]
        floor.hide_render = True
        cam.location = (0, 0, 0)
        cam.matrix_world = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        side = max(c["w"], c["h"])
        cam.data.sensor_fit, cam.data.sensor_width = "AUTO", 36
        cam.data.lens = c["f"] / side * 36
        cam.data.shift_x, cam.data.shift_y = (c["w"] / 2 - c["cx"]) / side, (c["cy"] - c["h"] / 2) / side
        cam.data.clip_end = 1000
        scene.render.filepath = job["out"]
        bpy.ops.render.render(write_still=True)
        cam.data.shift_x = cam.data.shift_y = 0
        floor.hide_render = False
        scene.render.resolution_x, scene.render.resolution_y = cfg.get("size", [800, 800])
        report("TIME", job["out"], round(time.time() - t, 2))
    elif "turntable" in job:
        n = job["turntable"]
        for k in range(n):
            place_studio_camera(v, 360 * k / n, job.get("pitch", 8), (v.min(0), v.max(0)))
            scene.render.filepath = f"{job['out']}{k:03d}.png"
            bpy.ops.render.render(write_still=True)
        report("TIME", job["out"], round(time.time() - t, 2))
    else:
        place_studio_camera(v, job.get("yaw", 35), job.get("pitch", 8),
                            focus=[*job["focus"], job["radius"]] if "focus" in job else None)
        scene.render.filepath = job["out"]
        bpy.ops.render.render(write_still=True)
        report("TIME", job["out"], round(time.time() - t, 2))
    bpy.data.objects.remove(body)
