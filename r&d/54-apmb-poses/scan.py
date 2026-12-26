"""Where the joined palms of step 1 stand so that the body stays upright: tries places, prints the bend of the trunk."""
import torch
import surya as SEQ
from body import INDEX, names_to_vec
from body import Body
from flow import errors, pin_table, pins_of, ready, solve
from solve import Solver
sol = ready(Solver(Body(fingers=True))); k = SEQ.keys()[0]; pl = [(y, z) for y in (1.18, 1.24, 1.30) for z in (0.0, 0.03, 0.06)]
rows = []
for SEQ.PY, SEQ.PZ in pl: rows.append(pins_of(sol, k, 1.14))
a0 = names_to_vec(k[2])[None].repeat(len(pl), 1); r = torch.zeros(len(pl), 3)
G, P = sol.b.fk(a0, r); r = (torch.stack([torch.tensor(rows[0][n][0]) for n in ("L_ball", "R_ball", "L_heel", "R_heel")]) - torch.stack([sol.b.site(G, P, n)[0] for n in ("L_ball", "R_ball", "L_heel", "R_heel")])).mean(0)[None].repeat(len(pl), 1)
p = pin_table(rows); a, r = solve(sol, a0, r, p, 500, track=torch.full((len(pl),), 8.0), balance=torch.ones(len(pl)), sym=torch.ones(len(pl), dtype=bool))
G, P = sol.b.fk(a, r); S = sol.b.skin(G, P)
for q, e, v, s in zip(pl, errors(sol, a, r, p), a, S):
    print(q, e["pin_cm"], e["at"], {n: round(float(v[INDEX[n]])) for n in ("root_pitch", "L_hip_flex", "spine_flex", "neck_flex", "L_arm_flex", "L_arm_abd", "L_arm_rot", "L_elbow_flex", "L_wrist_flex", "L_wrist_dev", "L_wrist_pron")}, "ov", e["overlap_cm"], "chest", round(float(sol.b.site(G, P, "chest")[pl.index(q)][2]), 3))
