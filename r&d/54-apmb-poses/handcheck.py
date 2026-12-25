"""How the full hand lies on the floor at the steps: depth by finger, from flow/seq.npz."""
import json, sys
import numpy as np, torch
from body import Body
from flow import ready
from solve import Solver
from fit import mesh, _FULL
from collections import defaultdict
sol = ready(Solver(Body(fingers=True))); d = np.load(sys.argv[1]); a, r = torch.tensor(d["a"]), torch.tensor(d["root"])
keys = json.load(open(sys.argv[1].replace(".npz", ".json")))["keys"]
W = np.asarray(sol.b.rig.model.skinning_weights, float); W = W if W.shape[0] == 37105 else W.T
own = W.argmax(1); nm = sol.b.rig.names
for k in keys:
    if k["step"] in (3, 4, 5, 6, 7):
        i = (k["start"] + k["end"]) // 2
        V, _ = mesh(sol, a[i], r[i]); out = {}
        for j, n in enumerate(nm):
            if n.startswith("right_hand") or n in ("right_foot", "right_toe_base", "left_foot", "left_toe_base"):
                y = V[own == j, 1]
                if len(y): out[n.replace("right_", "R").replace("left_", "L")] = round(float(y.min()) * 100, 1)
        print(k["step"], out, "wrist", [round(float(a[i][sol.b.rig and __import__("body").INDEX[f"R_{q}"]])) for q in ("wrist_flex", "wrist_dev", "wrist_pron", "ankle_point", "toe_flex")])
