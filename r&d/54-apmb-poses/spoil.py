"""Known-wrong stills to test the judges: a good pose with one clear fault (knee, arm, trunk or head moved by 45-70 degrees).

    python spoil.py ORDER ...      -> seq/9NN-still.npz are written to spoil/, rendered by shots-like job file spoil/jobs.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from anim import transforms, vec, view
from body import HI, INDEX, LO, T
from solve import Solver

FAULT = {"legs": ("knee_flex", 65), "arms": ("arm_abd", 60), "trunk": ("spine_flex", 50), "head": ("neck_flex", 55)}

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    out, sol, jobs, key = root / "spoil", Solver(), [], {}
    out.mkdir(exist_ok=True)
    for n, o in enumerate(map(int, sys.argv[1:])):
        s = json.loads((root / f"seq/{o:03d}.json").read_text())
        f = json.loads((root / f"work/{o:03d}.json").read_text())["panels"][s["panel"]]["pic"]
        part = list(FAULT)[n % 4]
        name, by = FAULT[part]
        name = name if name.startswith(("spine", "neck")) else "LR"[n // 4 % 2] + "_" + name
        a, i = vec(f["a"]), INDEX[name]
        a[i] = a[i] + by if a[i] + by < HI[i] else max(a[i] - by, LO[i])
        r = torch.tensor(f["root"], dtype=T)[None]
        S = sol.b.skin(*sol.b.fk(a[None], r))[0].numpy()
        r[0, 1] -= float(S[:, 1].min())
        np.savez(out / f"{o:03d}.npz", A=transforms(sol, a[None], r), view=view(f["cam"]), box=np.stack([S.min(0), S.max(0)]))
        jobs.append(dict(seq=str(out / f"{o:03d}.npz"), out=str(out / f"{o:03d}_")))
        key[o] = dict(part=part, angle=name)
    (out / "jobs.json").write_text(json.dumps(dict(size=[640, 640], samples=24, body=str(root / "body.npz"), jobs=jobs)))
    (out / "key.json").write_text(json.dumps(key))
