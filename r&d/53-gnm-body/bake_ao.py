"""Blender script: how much open sky each skin point sees (soft shadow in folds), for the 3D viewer.

    blender -b --factory-startup -P bake_ao.py -- list.json      {"meshes": [paths of .npz]} -> <name>.ao.npy beside each
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

scene = bpy.context.scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "OPTIX"
scene.cycles.device, scene.cycles.samples = "GPU", 96
scene.world = bpy.data.worlds.new("w")
scene.world.light_settings.distance = 0.6
bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -0.002))
for path in json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())["meshes"]:
    d = np.load(path)
    v = d["vertices"][:, [0, 2, 1]] * [1, -1, 1]
    me = bpy.data.meshes.new("b")
    me.from_pydata(v.tolist(), [], d["quads"].tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    col = me.color_attributes.new("ao", "FLOAT_COLOR", "POINT")
    me.color_attributes.active_color = col
    o = bpy.data.objects.new("b", me)
    me.materials.append(bpy.data.materials.new("m"))
    scene.collection.objects.link(o)
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.bake(type="AO", target="VERTEX_COLORS")
    a = np.empty(len(v) * 4, np.float32)
    me.color_attributes["ao"].data.foreach_get("color", a)
    np.save(Path(path).with_suffix(".ao.npy"), a[::4])
    print("AO", path, float(a[::4].mean()))
    bpy.data.objects.remove(o)
