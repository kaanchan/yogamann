"""Blender script: stills and frame sequences of posed bodies, seen by the camera that was fitted on the book picture.

    blender -b --factory-startup -P render.py -- jobs.json

jobs.json: {"size": [w, h], "samples": 32, "body": "body.npz", "jobs": [{"seq": "x.npz", "out": "dir/f_"}, ...]}
body.npz: V0 (N, 3), W (N, K), F (Q, 4), dark (N,) metres inside the edge of the shorts (> 0 = shorts); x.npz: A (T, K, 3, 4) joint transforms,
view (yaw, pitch, dist) and box of all frames. One picture per frame: out + 0000.png. Prints TIME lines.
"""
import json
import math
import os
import sys
import time

sys.path[:0] = [p for p in os.environ.get("BLPY", "").split(":") if p]
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

cfg = json.load(open(sys.argv[sys.argv.index("--") + 1], encoding="utf-8"))
scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
r = scene.render
r.resolution_x, r.resolution_y = cfg["size"]
r.image_settings.file_format = "PNG"
r.image_settings.compression = 15
r.use_persistent_data = True
if cfg.get("engine", "CYCLES") == "CYCLES":
    r.engine = "CYCLES"
    c = scene.cycles
    c.samples, c.use_denoising, c.max_bounces = cfg.get("samples", 24), True, 3
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            c.device = "GPU"
            if kind == "OPTIX":
                c.denoiser = "OPTIX"
            print("DEVICE", kind)
            break
else:
    names = [e.identifier for e in r.bl_rna.properties["engine"].enum_items]
    r.engine = next((n for n in names if "EEVEE" in n), names[0])
    scene.eevee.taa_render_samples = cfg.get("samples", 16)
    print("DEVICE", r.engine)
scene.view_settings.view_transform = "Standard"


def material(name, color, rough=0.7):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    return m


def up(v):  # our Y up, Z front -> Blender Z up, -Y front
    return np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1)


B = np.load(cfg["body"])
V0 = np.concatenate([B["V0"], np.ones((len(B["V0"]), 1))], 1).astype(np.float32)
W = B["W"].astype(np.float32)
me = bpy.data.meshes.new("body")
me.from_pydata(up(B["V0"]).tolist(), [], B["F"].tolist())
skin = material("skin", (0.62, 0.40, 0.27))
at = me.attributes.new("shorts", "FLOAT", "POINT")  # > 0 inside the shorts, in metres from their edge
at.data.foreach_set("value", B["dark"].astype(np.float32))
nt = skin.node_tree
n_at, n_gt, n_mix = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeMath"), nt.nodes.new("ShaderNodeMixRGB")
n_at.attribute_name, n_gt.operation, n_gt.inputs[1].default_value = "shorts", "GREATER_THAN", 0.0
n_mix.inputs[1].default_value, n_mix.inputs[2].default_value = (0.62, 0.40, 0.27, 1), (0.035, 0.04, 0.06, 1)
nt.links.new(n_at.outputs["Fac"], n_gt.inputs[0])
nt.links.new(n_gt.outputs[0], n_mix.inputs[0])
nt.links.new(n_mix.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
me.materials.append(skin)
me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
body = bpy.data.objects.new("body", me)
scene.collection.objects.link(body)

bpy.ops.mesh.primitive_plane_add(size=600, location=(0, 0, -0.012))
bpy.context.object.data.materials.append(material("floor", (0.86, 0.85, 0.82), 1.0))
bpy.ops.mesh.primitive_cube_add(size=1)
mat = bpy.context.object
mat.data.materials.append(material("mat", (0.33, 0.47, 0.50), 0.95))
world = bpy.data.worlds.new("w")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (0.95, 0.96, 1.0, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 1.0
scene.world = world
for loc, size, watt in (((-2.6, -3.2, 4.0), 2.5, 150), ((3.4, 1.5, 3.2), 2.5, 60)):
    d = bpy.data.lights.new("area", "AREA")
    d.size, d.energy = size, watt
    o = bpy.data.objects.new("area", d)
    o.location = loc
    o.rotation_euler = (Vector((0, 0, 0.5)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(o)
    o.parent = None
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
scene.collection.objects.link(cam)
scene.camera = cam


def verts(A):
    M = np.einsum("nk,kij->nij", W, A.astype(np.float32))
    return up(np.einsum("nij,nj->ni", M, V0))


for job in cfg["jobs"]:
    t0 = time.time()
    d = np.load(job["seq"])
    A, (yaw, pitch, dist), (lo, hi) = d["A"], d["view"], up(d["box"])
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    mid = (lo + hi) / 2
    # long side of the mat along the longer side of the body
    ex, ey = (hi - lo)[:2]
    mat.scale = (max(ex + 0.35, 0.75), max(ey + 0.35, 0.75), 0.012)
    mat.location = (mid[0], mid[1], -0.006)
    away = Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
    cam.rotation_euler = (-away).to_track_quat("-Z", "Y").to_euler()
    R = np.array(cam.rotation_euler.to_matrix())
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) if len(A) > 1 else verts(A[0])
    q = (box - mid) @ R
    w, h = cfg["size"]
    cam.data.sensor_fit, cam.data.sensor_width = "HORIZONTAL", 36
    c2 = (q.min(0) + q.max(0)) / 2
    q = q - [c2[0], c2[1], 0]
    centre = mid + R @ np.array([c2[0], c2[1], 0])
    span = max(np.abs(q[:, 0]).max(), np.abs(q[:, 1]).max() * w / h) * 1.14
    dist = max(float(dist), 3.0)
    cam.data.lens = 36 * dist / (2 * span)
    cam.location = Vector(centre.tolist()) + away * dist
    for i in range(len(A)):
        me.vertices.foreach_set("co", verts(A[i]).astype(np.float32).ravel())
        me.update()
        r.filepath = f"{job['out']}{i:04d}.png"
        bpy.ops.render.render(write_still=True)
    print("TIME", job["out"], len(A), round(time.time() - t0, 2), flush=True)
