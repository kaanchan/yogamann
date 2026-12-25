"""Contact sheet of the start families, from the front and from the side: python bases.py out.jpg [name ...]"""
import sys

import cv2
import numpy as np

import rules
from body import names_to_vec
from solve import Solver, physical
from strip import shade, text

sol, rows = Solver(), []
for n in sys.argv[2:] or rules.BASE:
    s = rules.State(n)
    a, r, _ = sol.run(names_to_vec(s.a)[None], [[(c, 1.0) for c in s.c]], steps=220, upright=True)
    c = sol.check(a, r, s.c)[0]
    rows.append(np.hstack([text(shade(sol, a[0], r[0], yaw=y, pitch=0.3, n=300), f"{n} {c['contact_mm']}mm {c['contact']} {','.join(physical(c))}"[:58]) for y in (0.2, 1.5)]))
rows += [np.full_like(rows[0], 255)] * (-len(rows) % 4)
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(rows[i : i + 4]) for i in range(0, len(rows), 4)]))
