"""Data and page for the 3D viewer: D:/projects-data/yogamann/gnm/3d/. One mesh layout, one small file per pose.

    python export3d.py bake     soft shadows on the MSI (needs pose_*.npz from gallery.py)
    python export3d.py          writes 3d/
Files are .js with base64 inside, so that the page also works when opened straight from the disk.
"""
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from poses import POSES
from rig import Rig, to_vector
from studio import MSI_BLENDER, PAGE, WORK, visible_quads

HERE = Path(__file__).resolve().parent
OUT = PAGE / "3d"
COVERED = {("Padmasana", "left foot"), ("Padmasana", "right foot")}  # judged by eye: arm and hand lie over them
EASY = {n: p["level"] for n, p in POSES.items()}


def layout(model):
    """Used vertices, quads renumbered to them, and a colour code per vertex (skin 0, white 1, iris 2, pupil 3)."""
    names = [str(n) for n in model.vertex_group_names]

    def group(n):
        return np.asarray(model.vertex_groups[names.index(n)]) > 0.5

    q = visible_quads(model)
    q = q[~group("eye_exteriors")[q].any(1)]  # the clear cornea would hide the iris
    code = np.zeros(model.num_vertices, np.uint8)
    for k, n in ((1, "scleras"), (2, "irises"), (3, "pupils")):
        code[group(n)] = k
    used = np.unique(q)
    new = np.full(model.num_vertices, -1)
    new[used] = np.arange(len(used))
    return used, new[q].astype(np.uint16), code[used]


def visible(tree, V, tri, focus, d, reach=2.5, gap=0.11):
    """Is the way from the focus out to the camera free? Moeller-Trumbore against all triangles."""
    a, e1, e2 = tree
    o = focus + d * gap
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    ok = abs(det) > 1e-12
    f = np.where(ok, 1 / np.where(ok, det, 1), 0)
    s = o - a
    u = f * (s * h).sum(1)
    q = np.cross(s, e1)
    v, t = f * (q @ d), f * (e2 * q).sum(1)
    return not bool((ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < reach)).any())


def close_ups(rig, V, tri, angles, joints):
    """Where to look and from which side, so that nothing stands in front of the face, hands or feet."""
    P, _, G = (x.numpy() if hasattr(x, "numpy") else x for x in rig.forward(angles))
    shift = joints[0] - P[0]
    at = {n: P[i] + shift for n, i in rig.idx.items()}
    head = rig.idx["head"]
    body = (at["hips"] + at["neck"]) / 2
    wish = {"face": (at["head"] + G[head] @ [0, 0.05, 0.05], G[head] @ [0.25, 0.0, 1.0], 0.17)}
    for s in ("left", "right"):
        mid = (at[f"{s}_hand"] + at[f"{s}_hand_middle_2"]) / 2
        wish[f"{s} hand"] = (mid, mid - body + [0, 0.15, 0.1], 0.15)
        foot = (at[f"{s}_foot"] + at[f"{s}_toe_base"]) / 2
        wish[f"{s} foot"] = (foot, G[rig.idx[f"{s}_foot"]] @ [0.3 if s == "left" else -0.3, 0.7, 0.9], 0.18)
    a, b, c = (V[tri[:, k]] for k in range(3))
    tree = (a, b - a, c - a)
    ring = [np.array([np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p)]) for p in np.radians([5, 25, 50, 75]) for y in np.radians(range(0, 360, 24))]

    def share(focus, d, r, gap):
        """How much of the disc that the camera looks at is free: nine lines of sight."""
        x = np.cross([0, 1, 0], d)
        x /= np.linalg.norm(x)
        y = np.cross(d, x)
        spots = [focus] + [focus + r * 0.4 * (np.cos(t) * x + np.sin(t) * y) for t in np.arange(8) * np.pi / 4]
        return sum(visible(tree, V, tri, s, d, gap=gap) for s in spots) / 9

    out = {}
    for n, (focus, d, r) in wish.items():
        true = np.array(d, float)  # where the part itself looks; the camera has to stay above the floor
        d = np.array([d[0], max(d[1], 0.02), d[2]], float)
        d /= np.linalg.norm(d)
        near = [d, *sorted(ring, key=lambda c: -c @ d)]
        near = [c for c in near if (c @ true > 0 if n == "face" else c @ d > -0.2)]  # never the back of the head
        free = []
        for c in near:  # from the wished side outward; the first good one is taken
            free.append(share(focus, c, r, 0.06 if "foot" in n else 0.11))
            if free[-1] > 0.85:
                break
        if not free:
            continue
        k = max(range(len(free)), key=lambda i: free[i] + 0.25 * near[i] @ d)
        best = near[k]
        if free[k] < 0.5:
            print("   hidden:", n, round(free[k], 2))
            continue  # the viewer shows no button for it
        out[n] = {"at": np.round(focus, 3).tolist(), "yaw": round(float(np.degrees(np.arctan2(best[0], best[2]))), 1),
                  "pitch": round(float(np.degrees(np.arcsin(best[1]))), 1), "r": r}  # fmt: skip
    return out


def soft_shadow(ao, quads, code, eyes="open", rounds=6):
    """Skin that runs into skin is black at single points, which looks like stitches: spread it over the neighbours.
    Eyes lie in a hollow and would turn grey: open ones keep most of their light."""
    q = quads.astype(int)
    a, b = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]).T
    count = np.bincount(a, minlength=len(ao)) + np.bincount(b, minlength=len(ao))
    for _ in range(rounds):
        around = np.bincount(a, ao[b], len(ao)) + np.bincount(b, ao[a], len(ao))
        ao = 0.4 * ao + 0.6 * around / np.maximum(count, 1)
    return np.where(code > 0, np.maximum(ao, 0.75) if eyes == "open" else 0.05, ao)


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def bake(keys):
    subprocess.run(["scp", "-q", *[str(WORK / f"pose_{k}.npz") for k in keys], str(HERE / "bake_ao.py"), "msi:/srv/apps/gnm/work/"], check=True)
    cmd = (". /srv/apps/graphics/env.sh; cd /srv/apps/gnm/work; echo '" + json.dumps({"meshes": [f"pose_{k}.npz" for k in keys]}) + "' > ao.json; "
           f"nice -n 10 flock -w 1800 /srv/apps/gpu.lock {MSI_BLENDER} -b --factory-startup -P bake_ao.py -- ao.json 2>&1 | grep -E '^AO|Error|error' ")
    print(subprocess.run(["ssh", "msi", cmd], capture_output=True, text=True).stdout)
    subprocess.run(["scp", "-q", *[f"msi:/srv/apps/gnm/work/pose_{k}.ao.npy" for k in keys], str(WORK)], check=True)


def main():
    poses = json.loads((WORK / "poses.json").read_text())
    if "bake" in sys.argv:
        bake([p["key"] for p in poses.values()])
        return
    rig = Rig()
    used, quads, code = layout(rig.model)
    tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(int)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "mesh.js").write_text(f'GNM.mesh({{n:{len(used)},quads:"{b64(quads)}",code:"{b64(code)}"}});')
    index = []
    for n, p in poses.items():
        V = np.load(WORK / f"pose_{p['key']}.npz")["vertices"][used].astype(float)
        ao = soft_shadow(np.clip(np.load(WORK / f"pose_{p['key']}.ao.npy")[used], 0, 1), quads, code, p["look"][2])
        a = to_vector(p["angles"])
        # refine.press moves only what touches the floor, so the skeleton is placed by the highest point
        raw, joints = rig.mesh(a, ground=False)
        joints = joints + [0, V[:, 1].max() - raw[used][:, 1].max(), 0]
        lo, hi = V.min(0), V.max(0)
        step = (hi - lo) / 65535
        P = np.round((V - lo) / step).astype(np.uint16)
        views = {k: v for k, v in close_ups(rig, V, tri, a, joints).items() if (n, k) not in COVERED}
        info = {"lo": lo.round(6).tolist(), "step": step.tolist(), "views": views}
        (OUT / f"{p['key']}.js").write_text(f'GNM.pose("{p["key"]}",{json.dumps(info)},"{b64(P)}","{b64((ao * 255).astype(np.uint8))}");')
        index.append({"key": p["key"], "name": n, "level": EASY[n], "yaw": p["yaw"]})
        print(n, {k: (v["yaw"], v["pitch"]) for k, v in info["views"].items()})
    page = (HERE / "viewer.html").read_text(encoding="utf-8").replace("@@INDEX@@", json.dumps(index, ensure_ascii=False))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(OUT, round(sum(f.stat().st_size for f in OUT.iterdir()) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
