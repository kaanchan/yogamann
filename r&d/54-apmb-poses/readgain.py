"""Does a model reader help? Text-only score (pose from the instruction, picture gives only the camera) per reader.

    python readgain.py read-haiku.json out.json     -> {order: [joints of the best key pose per drawing]}
"""
import json
import sys
from pathlib import Path

import torch

import reader
from fit import PANELS, ROOT, solve_states, usable
from solve import Solver, fit_camera, joint_match, picture_points
from solve import SWAP

torch.set_num_threads(1)
sol, out = Solver(), {}
P = json.load(open(PANELS / "panels.json"))
f = Path(sys.argv[2])
out = json.loads(f.read_text()) if f.exists() else {}
for o, items in json.loads(Path(sys.argv[1]).read_text()).items():
    if o in out:
        continue
    st, dropped = reader.states(items)
    if not st:
        out[o] = dict(joints=[0], dropped=dropped)
        continue
    for k in st:
        k["from"] = "model"
    solve_states(sol, st)
    res = []
    for key, panel in P.items():
        if panel["order"] == int(o) and usable(panel):
            kp, w, *_ = picture_points(panel)
            _, k, sw, cam = fit_camera(sol, torch.stack([s["av"] for s in st]), torch.stack([s["rv"] for s in st]), kp, w)[0]
            q = sol.project(sol.b.coco(*sol.b.fk(st[k]["av"][None], st[k]["rv"][None])), cam[None])[0].numpy()
            res.append(round(joint_match(q, *((kp[SWAP], w[SWAP]) if sw else (kp, w)))[0], 3))
    out[o] = dict(joints=res, dropped=dropped)
    f.write_text(json.dumps(out))
    print(o, out[o], flush=True)
