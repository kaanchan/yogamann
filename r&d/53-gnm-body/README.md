# GNM Body on yoga poses ([#53](https://github.com/kaanchan/yogamann/issues/53))

Test of Google's [GNM Body preview](https://github.com/google/GNM/blob/main/gnm/shape/README_BODY.md), commit
`69a73d4e70c0daacdb2af9e71cc8e52260868781` (21 Dec 2026), model file `v4_0/gnm_body.npz` (79 MB, sha256 `262c7a3f...`).
Result page: `D:/projects-data/yogamann/gnm/index.html`.

## What it is, checked in the code

- Shape numbers and 64 joint rotations in, a mesh of 37,105 vertices out. This is a whole-body model. **It does not read a body from a photo:**
  the only picture models in the repository are `GMR` and `LANDMARKS`, both for the head
  (`gnm/prediction/models/catalog.py`, model cards `glr_head_v4_0.md`, `gmr_head_v4_0.md`). The photo step here is ours.
- TensorFlow, a listed dependency, is not needed for the body with NumPy or PyTorch (installed with `--no-deps`).

## Findings

- Joint rotations are relative to an A-pose, in bone-aligned axes. `rig.py` puts named angles on top (0 = standing
  straight, arms down). Our own joint calculation agrees with GNM's to under 0.001 mm.
- 15 of 15 yoga poses can be set and are recognisable, 9 of them hard (lotus, headstand, crow, dancer, ...).
- Written angles alone are not enough where the body touches itself or the floor. `poses.py` moves them until hands,
  feet and floor meet.
- The lotus needs the hip turned 110 degrees in this angle order; an 85 degree limit made it impossible.
- Raw faults: sharp creases at hip, knee and elbow in deep bends, no pressed flesh, limbs can pass through each other.
  `refine.py` makes joints rounder but does not bring volume back (forward bend -7.2% raw, -11.0% finished).
- Google's mesh has no separate toes, and one toe joint per foot. `refine.toes()` shapes five simple toes.
- Photo fits: body error 0.36 to 1.02% of height on the five photos, measured against the detector's points. Four match
  from the camera, two (photo2, photo5) also look believable from the side.
- Depth, 30 views of known poses: mean joint error 8.4 cm = 4.9% of height, median 2.8%, 8 views over 6%.
- Describer: 5 of 8 named pictures named rightly, no wrong name. Its rules were written knowing these pictures.

## Files

| File | What |
|---|---|
| `rig.py` | named joint angles, limits, forward kinematics (PyTorch), full mesh from GNM |
| `poses.py`, `refine.py` | the 15 poses with contacts; rounder joints, hand shapes, closed eyes, toes, floor |
| `gallery.py`, `extras.py`, `glide.py` | final pictures; films, `.glb`, laptop against MSI; pose-to-pose film |
| `detect.py`, `fit.py`, `fit_pictures.py` | 2D points with this repo's DWPose; fit and self-test; overlays |
| `describe.py`, `labels.json` | words and a name from the angles; labels written before it first ran |
| `page.py`, `page.html`, `verdict.json` | result page; numbers are read from result files, judgements are in the json |
| `export3d.py`, `viewer.html`, `bake_ao.py` | 3D viewer: plain WebGL 2, no library, 5 MB for 15 poses |
| `shots.mjs` | browser check with headless Chrome, no package needed |
| `render.py`, `studio.py`, `msi_fits.sh`, `axes_check.py` | Blender script and helpers; fits on the MSI; one picture per angle |

Order: `poses.py`, `gallery.py`, `export3d.py bake`, `export3d.py`, `extras.py turntables glb`, `glide.py` (MSI), `detect.py`,
`fit.py photos`, `fit.py selftest`, `describe.py`, `fit_pictures.py`, `page.py`.
Run with `D:/gnm-test/venv/Scripts/python.exe` (Python 3.12, CPU PyTorch; `GNM_CACHE_DIR=D:/gnm-test/models`).
Tests: `python -m pytest "r&d/53-gnm-body/tests" -q`. Pictures, meshes and weights stay out of git.
