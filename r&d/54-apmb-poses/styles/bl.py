"""Blender side: renders raw passes of the skinned figure. No numpy here (Blender's Python has none).
    blender -b --factory-startup --python bl.py -- JOB.json
The job's vertices are already in camera space (x right, y up, z to the viewer), so the camera just looks down -Z."""
import json
import sys
from array import array
import bpy
from mathutils import Vector

job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
S = bpy.context.scene
bpy.ops.wm.read_factory_settings(use_empty=True)
S = bpy.context.scene


def raw(path, code):
    a = array(code)
    with open(path, "rb") as f:
        a.frombytes(f.read())
    return a


def mesh_obj(name, nv, faces):
    me = bpy.data.meshes.new(name)
    F = raw(faces, "i")
    me.from_pydata([(0, 0, 0)] * nv, [], [F[i:i + 3] for i in range(0, len(F), 3)])
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    S.collection.objects.link(ob)
    return ob


def lin(h):
    """sRGB hex -> linear."""
    return [((c / 255 + 0.055) / 1.055) ** 2.4 if c > 10 else c / 255 / 12.92 for c in bytes.fromhex(h)] + [1]


body = mesh_obj("body", job["nv"], job["faces"])
bones = mesh_obj("bones", job["bone_nv"], job["bone_faces"])
me = body.data
for name, path, dom in (("top", "a_top", "POINT"), ("leg", "a_leg", "POINT"), ("hair", "a_hair", "POINT"),
                        ("lvl", "a_lvl", "POINT"), ("rest", "a_rest", "POINT"), ("part", "a_part", "FACE")):
    kind = "FLOAT_VECTOR" if name == "rest" else "FLOAT"
    a = me.attributes.new(name, kind, dom)
    a.data.foreach_set("vector" if name == "rest" else "value", raw(job[path], "f"))


class Mat:
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new("ShaderNodeOutputMaterial")

    def node(self, kind, **inputs):
        n = self.t.nodes.new(kind)
        for k, v in inputs.items():
            sock = n.inputs[int(k[1:])]
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, sock)
            else:
                sock.default_value = v
        return n

    def math(self, op, a, b=0.0):
        n = self.node("ShaderNodeMath", i0=a, i1=b)
        n.operation = op
        return n.outputs[0]

    def attr(self, name, out="Fac"):
        n = self.t.nodes.new("ShaderNodeAttribute")
        n.attribute_name = name
        return n.outputs[out]

    def mats(self):
        """-> three 0/1 sockets (leggings, top, hair), thresholded per pixel so the hems are clean."""
        return [self.math("GREATER_THAN", self.attr(n), 0.0) for n in ("leg", "top", "hair")]

    def emit(self, value):
        e = self.node("ShaderNodeEmission", i0=value)
        self.t.links.new(e.outputs[0], self.out.inputs[0])
        return self.m


def id_mat():
    m = Mat("id")
    leg, top, hair = m.mats()
    code = m.math("MULTIPLY", leg, 2.0)
    for on, val in ((top, 1.0), (hair, 3.0)):
        keep = m.math("SUBTRACT", 1.0, on)
        code = m.math("ADD", m.math("MULTIPLY", code, keep), m.math("MULTIPLY", on, val))
    code = m.math("ADD", m.math("ADD", code, m.math("MULTIPLY", m.attr("part"), 8.0)), 1.0)
    return m.emit(m.math("DIVIDE", code, 255.0))


def z_mat():
    m = Mat("z")
    g = m.node("ShaderNodeNewGeometry")
    x = m.node("ShaderNodeSeparateXYZ", i0=g.outputs["Position"])
    return m.emit(m.math("DIVIDE", m.math("SUBTRACT", x.outputs[2], job["z0"]), job["zr"]))


def lvl_mat():
    m = Mat("lvl")
    return m.emit(m.math("DIVIDE", m.math("ADD", m.attr("lvl"), 1.0), 4.0))


def mix(m, fac, a, b):
    n = m.node("ShaderNodeMix")
    n.data_type = "RGBA"
    m.t.links.new(fac, n.inputs["Factor"])
    for k, v in ((6, a), (7, b)):
        if isinstance(v, bpy.types.NodeSocket):
            m.t.links.new(v, n.inputs[k])
        else:
            n.inputs[k].default_value = v
    return n.outputs[2]


def lit_mat(name, skin, top, leg, hair, rough, grain=0.0, bump=0.0):
    m = Mat(name)
    on_leg, on_top, on_hair = m.mats()
    col = mix(m, on_leg, lin(skin), lin(leg))
    col = mix(m, on_top, col, lin(top))
    col = mix(m, on_hair, col, lin(hair))
    b = m.node("ShaderNodeBsdfPrincipled")
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = 0.25
    if grain or bump:  # noise fixed to the rest body: it travels with the skin, so it cannot flicker in a film
        mp = m.node("ShaderNodeMapping", i0=m.attr("rest", "Vector"))
        mp.inputs["Scale"].default_value = (1.0, 0.35, 1.0)
        no = m.node("ShaderNodeTexNoise")
        m.t.links.new(mp.outputs[0], no.inputs["Vector"])
        no.inputs["Scale"].default_value = 45.0 if grain else 18.0
        no.inputs["Detail"].default_value = 4.0
    if grain:
        hsv = m.node("ShaderNodeHueSaturation")
        m.t.links.new(col, hsv.inputs["Color"])
        v = m.math("ADD", m.math("MULTIPLY", m.math("SUBTRACT", no.outputs[0], 0.5), grain), 1.0)
        m.t.links.new(v, hsv.inputs["Value"])
        col = hsv.outputs[0]
    if bump:
        bp = m.node("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.01
        m.t.links.new(no.outputs[0], bp.inputs["Height"])
        m.t.links.new(bp.outputs[0], b.inputs["Normal"])
    m.t.links.new(col, b.inputs["Base Color"])
    m.t.links.new(b.outputs[0], m.out.inputs[0])
    return m.m


def bone_mat():
    m = Mat("bone")
    b = m.node("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = lin("F3D9A4")
    b.inputs["Roughness"].default_value = 0.6
    b.inputs["Emission Color"].default_value = lin("F2B44A")
    b.inputs["Emission Strength"].default_value = 0.18
    m.t.links.new(b.outputs[0], m.out.inputs[0])
    return m.m


MATS = {
    "id": lambda: id_mat(), "z": lambda: z_mat(), "lvl": lambda: lvl_mat(), "bones": lambda: bone_mat(),
    "clay": lambda: lit_mat("clay", "C47B5A", "D9CDBC", "8E8478", "6B5A50", 0.85, bump=0.25),
    "painted": lambda: lit_mat("painted", "A8724E", "CBD5CC", "17424F", "17120F", 0.62, grain=0.24, bump=0.22),
}

cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
cam.ortho_scale = job["width_m"]
cam.clip_end = 50
co = bpy.data.objects.new("cam", cam)
co.location = (job["cx"], job["cy"], 10)
S.collection.objects.link(co)
S.camera = co
for name, direction, energy, angle, shadow in (("key", (-0.55, 0.75, 0.6), 3.0, 25, True),
                                               ("fill", (0.7, 0.1, 0.55), 0.7, 40, False)):
    l = bpy.data.lights.new(name, "SUN")
    l.energy, l.angle, l.use_shadow = energy, angle * 0.01745, shadow
    o = bpy.data.objects.new(name, l)
    o.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
    S.collection.objects.link(o)
w = bpy.data.worlds.new("w")
S.world = w
w.use_nodes = True
bg = w.node_tree.nodes["Background"]

R = S.render
R.engine = "BLENDER_EEVEE"
R.film_transparent = True
R.resolution_percentage = 100
R.image_settings.file_format = "PNG"
R.image_settings.compression = 15
S.view_settings.view_transform = "Raw"
R.dither_intensity = 0.0
made = {}
for fr in job["frames"]:
    for ob, key in ((body, "v"), (bones, "b")):
        ob.data.vertices.foreach_set("co", raw(fr[key], "f"))
        ob.data.update()
    for p in job["passes"]:
        if p not in made:
            made[p] = MATS[p]()
        data = p in ("id", "z", "lvl")
        body.hide_render, bones.hide_render = p == "bones", p != "bones"
        target = bones if p == "bones" else body
        target.data.materials.clear()
        target.data.materials.append(made[p])
        S.eevee.taa_render_samples = 1 if data else 24
        R.filter_size = 0.01 if data else 1.2
        S.view_settings.view_transform = "Raw" if data else "Standard"
        bg.inputs[0].default_value = (0, 0, 0, 1) if data else (0.75, 0.72, 0.68, 1)
        bg.inputs[1].default_value = 1.0 if data else 0.65
        k = 1 if not data else job["ss"]
        R.resolution_x, R.resolution_y = int(job["w"] * k), int(job["h"] * k)
        R.image_settings.color_mode = "BW" if data else "RGBA"
        R.image_settings.color_depth = "16" if p in ("z", "lvl") else "8"
        R.filepath = f"{fr['out']}.{p}.png"
        bpy.ops.render.render(write_still=True)
