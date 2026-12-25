# GNM Body on yoga poses ([#53](https://github.com/kaanchan/yogamann/issues/53))

Test of Google's [GNM Body preview](https://github.com/google/GNM/blob/main/gnm/shape/README_BODY.md), commit
`69a73d4e70c0daacdb2af9e71cc8e52260868781` (21 Dec 2026), model file `v4_0/gnm_body.npz` (79 MB, sha256 `262c7a3f...`).
Result page: `D:/projects-data/yogamann/gnm/index.html`.

## What it is, checked in the code

- Shape numbers and 64 joint rotations in, a mesh of 37,105 vertices out. **It does not read a body from a photo.**
  The only picture models in the repository are `GMR` and `LANDMARKS`, both for the head
  (`gnm/prediction/models/catalog.py`, model cards `glr_head_v4_0.md`, `gmr_head_v4_0.md`). The photo step here is ours.
- TensorFlow, a listed dependency, is not needed for the body with NumPy or PyTorch (installed with `--no-deps`).

## Findings so far

- Joint rotations are relative to an A-pose, in bone-aligned axes. `rig.py` puts named angles on top (0 = standing
  straight, arms down). Our own joint calculation agrees with GNM's to under 0.001 mm.
- 15 of 15 yoga poses can be set and are recognisable, 9 of them hard (lotus, headstand, crow, dancer, ...).
- Written angles alone are not enough where the body touches itself or the floor. `poses.py` moves them until hands,
  feet and floor meet; without that, hands cross and lotus feet go through the thigh.
- The lotus needs the hip turned 110 degrees in this angle order; an 85 degree limit made it impossible.
- Faults: sharp creases at hip, knee and elbow in deep bends; flesh does not press or bulge where parts touch;
  nothing stops one limb from passing through another.

## Files

| File | What |
|---|---|
| `rig.py` | named joint angles, limits, forward kinematics (PyTorch), full mesh from GNM |
| `poses.py` | the 15 poses, contacts, draft renders |
| `axes_check.py` | one picture per angle, to see its direction |
| `detect.py` | 133 2D points per picture with this repo's DWPose models |
| `render.py`, `studio.py` | Blender script; run it here or on the MSI machine |

Run with `D:/gnm-test/venv/Scripts/python.exe` (Python 3.12, CPU PyTorch). Pictures, meshes and weights stay out of git.
