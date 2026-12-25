"""Final pictures of the model alone: body shapes, the 15 poses, close-ups of the faults, volume check."""
import json
import sys

import numpy as np
import torch

from refine import Softener, finish
from rig import Rig, to_vector
from studio import WORK, backdrop, render_msi, save_mesh, visible_quads

# title, identity settings {region: {mode: value}} and proportions (GNM's correlated bone-length modes)
SHAPES = [
    ("neutral", {}, []),
    ("body mode 0 at +2.5", {"body": {0: 2.5}}, []),
    ("body mode 0 at -2.5", {"body": {0: -2.5}}, []),
    ("body mode 1 at +2.5", {"body": {1: 2.5}}, []),
    ("length mode 0 at +2.5", {}, [2.5]),
    ("length mode 0 at -2.5", {}, [-2.5]),
    ("random person A", 11, None),
    ("random person B", 5, None),
]
CLOSE = {  # pose: [(caption, joint in the middle, radius m, yaw, pitch)]
    "Paschimottanasana": [("Hip folded far", "left_leg", 0.24, 75, 10)],
    "Padmasana": [("Lotus: shin on thigh", "right_foot", 0.24, 15, 35)],
    "Dhanurasana": [("Hand on ankle", "left_foot", 0.17, 75, 10)],
    "Bakasana": [("Wrist bent back", "left_hand", 0.17, 70, 10)],
    "Vrikshasana": [("Arm overhead", "left_arm", 0.2, 10, 5)],
    "Virabhadrasana 2": [("Bent knee", "right_knee", 0.17, 0, 10)],
}


def identity(rig, spec, prop):
    from gnm.shape import gnm_utils

    idx = gnm_utils.region_to_component_indices_map(gnm_utils.BasisType.IDENTITY, rig.model)
    z = np.zeros(rig.model.identity_dim, np.float32)
    if isinstance(spec, int):
        rng = np.random.default_rng(spec)
        prop = rng.normal(size=rig.n_skel)
        for region in ("body", "face", "hand"):
            z[idx[region]] = rng.normal(size=len(idx[region]))
    else:
        for region, modes in spec.items():
            for k, v in modes.items():
                z[idx[region][k]] = v
    return z, torch.tensor(np.asarray(prop, float)) if len(prop) else None


def volume(V, triangles):
    a, b, c = (V[triangles[:, k]] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


if __name__ == "__main__":
    rig, what = Rig(), sys.argv[1:] or ["shapes", "poses", "close"]
    only = [w for w in what if w not in ("shapes", "poses", "close", "meshes")]  # further words: beginnings of pose names
    poses = json.loads((WORK / "poses.json").read_text())
    out, facts = [], {}
    skin = visible_quads(rig.model)
    tri = np.concatenate([skin[:, [0, 1, 2]], skin[:, [0, 2, 3]]])
    if "shapes" in what:
        for pose in ("Tadasana", "Virabhadrasana 2"):
            meshes = []
            for k, (title, spec, prop) in enumerate(SHAPES):
                z, p = identity(rig, spec, prop)
                V, _ = rig.mesh(to_vector(poses[pose]["angles"]), p, z)
                if pose == "Tadasana":
                    facts[title] = {"height_m": round(float(V[:, 1].max()), 2), "volume_l": round(1000 * volume(V, tri), 1)}
                meshes.append(V)
            step = 0.72 if pose == "Tadasana" else 1.0
            pick = meshes if pose == "Tadasana" else [meshes[i] for i in (1, 2, 7)]
            step = step if pose == "Tadasana" else 2.1
            row = np.concatenate([V + [(i - (len(pick) - 1) / 2) * step, 0, 0] for i, V in enumerate(pick)])
            key = poses[pose]["key"]
            np.savez_compressed(WORK / f"shapes_{key}.npz", vertices=row.astype(np.float32),
                                quads=np.concatenate([skin + i * len(pick[0]) for i in range(len(pick))]))  # fmt: skip
            out.append({"mesh": str(WORK / f"shapes_{key}.npz"), "out": str(WORK / f"shapes_{key}.png"), "yaw": 0, "pitch": 6})
        (WORK / "shapes.json").write_text(json.dumps(facts, indent=1))
        print(facts)
        render_msi(out, "shapes", size=(1600, 640), samples=64)
        [backdrop(j["out"]) for j in out]
    jobs, vol = [], {}
    rest, soft = volume(rig.mesh({})[0], tri), Softener(rig)
    for name, p in poses.items():
        V, J = rig.mesh(to_vector(p["angles"]))
        done = finish(rig, soft, to_vector(p["angles"]), p["look"][:2], p["look"][2])
        mesh, raw = save_mesh(f"pose_{p['key']}", done, rig.model), save_mesh(f"raw_{p['key']}", V, rig.model)
        vol[name] = [round(100 * (volume(x, tri) / rest - 1), 1) for x in (V, done)]
        if only and not name.startswith(tuple(only)):
            continue
        if "poses" in what:
            y = p["yaw"]
            jobs += [{"mesh": mesh, "out": str(WORK / f"final_{p['key']}_{v}.png"), "yaw": w}
                     for v, w in (("a", y), ("b", y + 90 if y < 50 else y - 75))]  # fmt: skip
        if "close" in what:
            for k, (_, joint, rad, yaw, pitch) in enumerate(CLOSE.get(name, [])):
                for kind, m in (("raw", raw), ("new", mesh)):
                    jobs.append({"mesh": m, "out": str(WORK / f"close_{p['key']}_{k}_{kind}.png"), "yaw": yaw, "pitch": pitch,
                                 "focus": J[rig.idx[joint]].tolist(), "radius": rad})  # fmt: skip
    (WORK / "volume.json").write_text(json.dumps(vol, indent=1))
    print("volume change %", vol)
    if jobs:
        render_msi(jobs, "gallery", size=(800, 800), samples=40, subdivide=1)
        [backdrop(j["out"]) for j in jobs]
