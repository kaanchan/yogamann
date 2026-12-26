"""The balance check of kaanchan/mooladhara#1574 on the poses of still.py (its code is only read, never changed).

    weigh.py table STILL_DIR NAME ...    cm from the centre of gravity to the edge of the support (+ inside, - outside)
    weigh.py numbers OUT.npz             the same weights as a table for the solver: centre = sum(w P + G v) over the joints
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path("C:/Users/kaanchan/Projects/GitHub/repos/kaanchan/mooladhara/.claude/worktrees/1574-physics/r&d/1574-pose-physics/body.py")
spec = importlib.util.spec_from_file_location("pose_weight", CODE)
pw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pw)


def main(what, *a):
    b = pw.Body()
    if what == "numbers":
        m = b.mass / b.mass.sum()
        w = np.einsum("s,sk->k", m, b._cw)
        v = np.einsum("s,sk,sj->kj", m, b._cw, b._cp) - w[:, None] * b.J
        np.savez(a[0], w=w, v=v, names=np.array(b.names))
        return
    src = Path(a[0])
    out = json.loads((src / "_balance.json").read_text()) if (src / "_balance.json").exists() else {}
    mine = [str(n) for n in np.load(src / "_mesh.npz")["names"]]
    q = [mine.index(n) for n in b.names]
    for n in a[1:] or sorted(p.stem for p in src.glob("*.npz") if p.stem[0] != "_"):
        d = np.load(src / f"{n}.npz")
        V = d["V"].astype(float)
        h, c = pw.hull(V[V[:, 1] < pw.BAND][:, [0, 2]]), b.com(d["G"].astype(float)[q], d["P"].astype(float)[q])
        out[n] = round(pw.inside(h, c[[0, 2]]) * 100, 1)
        print(f"{n:24}{out[n]:6.1f} cm")
    (src / "_balance.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
