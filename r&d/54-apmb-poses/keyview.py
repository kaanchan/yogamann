"""Look at the key poses of practices and the final fit from a fixed side: python keyview.py out.jpg yaw ORDER ..."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from anim import main_panel, vec
from solve import Solver
from strip import shade, text

root, sol, rows, yaw = Path(__file__).resolve().parent.parent, Solver(), [], float(sys.argv[2])
OUT = __import__("os").environ.get("OUT", "work")
for o in map(int, sys.argv[3:]):
    d = json.loads((root / OUT / f"{o:03d}.json").read_text())
    ims = []
    for k in d["keys"][-4:]:
        c = k["check"]
        ims.append(text(shade(sol, vec(k["a"]), torch.tensor(k["root"]), yaw=yaw, pitch=0.5, n=300), f"{o} {k['src']} {c['contact_mm']} {c['contact']}"[:55]))
    p = d["panels"][main_panel(d)]["pic"]
    ims.append(text(shade(sol, vec(p["a"]), torch.tensor(p["root"]), yaw=yaw, pitch=0.5, n=300), f"final from {p['key']} {p['template']} {p['cost']}"))
    rows.append(np.hstack([np.full_like(ims[0], 255)] * (5 - len(ims)) + ims))
cv2.imwrite(sys.argv[1], np.vstack(rows))
