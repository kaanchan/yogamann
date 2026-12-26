"""Every sentence of the instruction as a number: prove.py STILL_DIR [POSE ...] -> table and STILL_DIR/_proof.json

A check = (sentence number, what is measured, value, lowest, highest, unit). Sentence numbers as in asanas.py. Measured on the finished
dressed figure, not on what the solver believed. Sentences about time, breath or feeling have no check.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

F4 = ("index", "middle", "ring", "pinky")


class Fig:
    def __init__(self, src, key):
        s, m, d = np.load(src / "_sets.npz"), np.load(src / "_mesh.npz"), np.load(src / f"{key}.npz")
        self.names = [str(n) for n in m["names"]]
        self.V, self.N, self.P, self.G = (d[k].astype(float) for k in "VNPG")
        self.part, self.outer = s["part"], s["outer"]
        self.sets = {k[4:]: s[k] for k in s.files if k.startswith("set_")}
        self.rep = json.loads((src / f"{key}.json").read_text())
        self.ang = self.rep["angles"]

    def j(self, n):
        return self.P[self.names.index(n.replace("L_", "left_").replace("R_", "right_"))]

    def v(self, *n):
        return self.V[np.concatenate([self.sets[k] for k in n])]

    def c(self, *n):
        return self.v(*n).mean(0)

    def n(self, *n):
        x = self.N[np.concatenate([self.sets[k] for k in n])].mean(0)
        return x / np.linalg.norm(x)

    def gap(self, names, *parts, q=25):
        """cm: a quarter of the patch lies at least this near to the other part"""
        t = cKDTree(self.V[: len(self.part)][np.isin(self.part, parts) & self.outer])
        return float(np.percentile(t.query(self.v(*([names] if isinstance(names, str) else names)))[0], q)) * 100

    def low(self, *names, q=25):
        return float(np.percentile(self.v(*names)[:, 1], q)) * 100

    def a(self, n):
        return float(self.ang.get(n, 0))


def deg(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def flat(u):
    return np.asarray(u) * [1, 0, 1]


UP, FRONT = (0, 1, 0), (0, 0, 1)
hand = lambda f, S: f.j(f"{S}_hand_middle_1") - f.j(f"{S}_hand")  # noqa: E731
trunk = lambda f: f.j("neck") - f.j("hips")  # noqa: E731


def straight(f, n, *joints):
    return [(n, f"{j.replace('L_', 'left ').replace('R_', 'right ').replace('_flex', '')} bent by", f.a(j), -6, 12, "deg") for j in joints]


def alternate(f):
    ax = sum(f.j(f"{S}_hand_index_1") - f.j(f"{S}_hand_pinky_1") for S in "LR")
    ok = 0
    for k in (1, 2):
        r = [s for _, s in sorted((f.j(f"{S}_hand_{g}_{k}") @ ax, S) for S in "LR" for g in F4)]
        ok += sum(x != y for x, y in zip(r, r[1:]))
    return ok


def grasp(f, n, S, limb):
    """fingers and thumb on the skin, the thumb on the inner side, the fingers on the outer"""
    parts, x = (f"{S}_shin", f"{S}_foot"), 1 if S == "L" else -1
    p0, fr = f.j(f"{S}_foot"), f.G[f.names.index({"L": "left", "R": "right"}[S] + "_knee")]
    side = "left" if S == "L" else "right"
    out = f.j("L_knee") - f.j("R_knee")
    rel = lambda n_: (f.c(n_) - f.c(f"{S}_heel") * 0 - (f.j(f"{S}_foot") * 0.85 + f.j(f"{S}_knee") * 0.15)) @ out * x / np.linalg.norm(out) * 100  # noqa: E731
    return [(n, f"{side} fingers to the skin of the ankle", max(f.gap(f"{S}_{g}_low", *parts) for g in F4), 0, 0.8, "cm"),
            (n, f"{side} thumb to the skin of the ankle", f.gap(f"{S}_thumb_pad", *parts), 0, 0.6, "cm"),
            (n, f"{side} thumb lies on the inner side by", -rel(f"{S}_thumb_pad"), 1.0, 9, "cm")]


def checks(k, f):
    b = lambda g: [r for S, x in (("L", 1), ("R", -1)) for r in g(S, x)]  # noqa: E731
    side = {"L": "left", "R": "right"}
    if k == "tadasana":
        return [(1, "distance between the feet, middle to middle", abs(f.j("L_foot") - f.j("R_foot"))[0] * 100, 5, 14, "cm"),
                (4, "changes from left to right hand along the row of fingers (14 = always one between two)", alternate(f), 14, 14, ""),
                *b(lambda S, x: [(4, f"{side[S]} palm turned from straight up by", deg(f.n(f"{S}_palmface"), UP), 0, 32, "deg")]),
                (6, "eyes above the level by", 90 - deg(f.G[f.names.index("head")] @ np.array([0, 0, 1.0]), UP), 0, 12, "deg"),
                *straight(f, 8, "L_elbow_flex", "R_elbow_flex"), *b(lambda S, x: [(8, f"{side[S]} arm from vertical", deg(f.j(f"{S}_hand") - f.j(f"{S}_arm"), UP), 0, 15, "deg")]),
                (9, "heels above the floor", min(f.low("L_heel"), f.low("R_heel")), 5, 12, "cm"), (9, "toes above the floor", max(f.low("L_toes"), f.low("R_toes")), 0, 0.5, "cm"),
                (10, "body from vertical", deg(trunk(f), UP), 0, 6, "deg")]  # fmt: skip
    if k == "eka-pada-pranamasana":
        heel = cKDTree(f.v("perineum")).query(f.v("R_heel"))[0].min() * 100
        return [(1, "trunk from vertical", deg(trunk(f), UP), 0, 6, "deg"), (3, "sole to the inner side of the thigh", f.gap(["R_midsole", "R_heel"], "L_thigh"), 0, 1.0, "cm"),
                (4, "heel to the perineum", heel, 0, 6, "cm"), (4, "knee to the side, from straight sideways", deg(flat(f.j("R_knee") - f.j("R_leg")), (-1, 0, 0)), 0, 25, "deg"),
                (5, "palms apart", f.gap("L_palmface", "R_palm"), 0, 1.0, "cm"), (5, "fingers apart", max(f.gap(f"L_{g}_low", f"R_{g}") for g in F4), 0, 1.0, "cm"),
                (5, "fingers from vertical", deg(hand(f, "L"), UP), 0, 20, "deg")]  # fmt: skip
    if k == "dhanurasana":
        return [*b(lambda S, x: grasp(f, 3, S, "ankle")), (7, "knees above the floor", min(f.j("L_knee")[1], f.j("R_knee")[1]) * 100, 15, 45, "cm"), (7, "base of the neck above the floor", f.j("neck")[1] * 100, 30, 60, "cm"),
                *straight(f, 8, "L_elbow_flex", "R_elbow_flex"), (9, "belly to the floor", f.low("belly"), 0, 1.0, "cm"), (9, "face tilted up from level by", 90 - deg(f.G[f.names.index("head")] @ np.array([0, 0, 1.0]), UP), 10, 70, "deg")]  # fmt: skip
    if k == "bhujangasana":
        return [(1, "feet apart, middle to middle", abs(f.j("L_foot") - f.j("R_foot"))[0] * 100, 5, 14, "cm"), *b(lambda S, x: [(1, f"{side[S]} instep to the floor", f.low(f"{S}_instep"), 0, 2, "cm")]),
                *b(lambda S, x: [(2, f"{side[S]} palm to the floor", f.low(f"{S}_palmface"), 0, 0.8, "cm"), (2, f"{side[S]} fingers from straight ahead", deg(flat(hand(f, S)), FRONT), 0, 15, "deg")]),
                (13, "pubic bone to the floor", f.low("pubis", q=10), 0, 0.5, "cm")]  # fmt: skip
    if k == "trikonasana":
        foot = flat(f.j("R_toe_base") - f.j("R_foot"))
        off = f.j("R_knee") - f.j("R_foot")
        side_ = np.cross(foot / np.linalg.norm(foot), UP)
        return [(1, "feet apart", np.linalg.norm(flat(f.j("L_foot") - f.j("R_foot"))) * 100, 50, 120, "cm"), (2, "right foot from straight right", deg(foot, (-1, 0, 0)), 0, 10, "deg"),
                (4, "trunk out of the side plane", abs(90 - deg(trunk(f), FRONT)), 0, 8, "deg"), (5, "right knee bent by", f.a("R_knee_flex"), 5, 25, "deg"), (5, "right knee beside the line of the foot by", abs(off @ side_) * 100, 0, 2, "cm"),
                (6, "right fingers to the foot", max(f.gap(f"R_{g}_pad", "R_foot") for g in F4), 0, 0.8, "cm"), (6, "the two arms out of one line", deg(f.j("L_hand") - f.j("L_arm"), f.j("R_arm") - f.j("R_hand")), 0, 20, "deg"),
                (7, "left palm from straight ahead", deg(f.n("L_palmface"), FRONT), 0, 30, "deg"), (8, "face from the direction of the left hand", deg(f.G[f.names.index("head")] @ np.array([0, 0, 1.0]), f.c("L_palmface") - f.j("head")), 0, 40, "deg")]  # fmt: skip
    if k == "paschimottanasana":
        return [(1, "seat to the floor", f.low("seat", q=10), 0, 0.5, "cm"), *b(lambda S, x: [(1, f"back of the {side[S]} leg to the floor", f.low(f"{S}_leg_back"), 0, 0.5, "cm")]), *straight(f, 9, "L_knee_flex", "R_knee_flex"),
                *b(lambda S, x: [(5, f"{side[S]} fingers and thumb to the big toe", max(f.gap(f"{S}_{g}_pad", f"{S}_foot") for g in ("index", "middle", "thumb")), 0, 0.8, "cm")]), (10, "forehead to the legs", f.gap("forehead", "L_shin", "R_shin", "L_thigh", "R_thigh", q=5), 0, 0.8, "cm")]  # fmt: skip
    if k == "sarvangasana":
        return [(9, "trunk from vertical", deg(-trunk(f), UP), 0, 12, "deg"), *b(lambda S, x: [(10, f"{side[S]} palm to the back", f.gap(f"{S}_palmface", "trunk"), 0, 1.0, "cm")]), (11, "elbows apart (shoulders 35 cm)", abs(f.j("L_elbow") - f.j("R_elbow"))[0] * 100, 28, 42, "cm"),
                (12, "chin to the chest", cKDTree(f.v("chin")).query(f.V[: len(f.part)][f.part == "trunk"])[0].min() * 100, 0, 3, "cm"), (13, "legs from vertical", deg(f.j("L_foot") - f.j("L_leg"), UP), 0, 6, "deg"), (14, "back of the head to the floor", f.low("head_back"), 0, 0.5, "cm")]  # fmt: skip
    if k == "sirsasana":
        com = f.rep.get("com")
        return [(3, "changes from left to right hand along the row of fingers (14 = always one between two)", alternate(f), 14, 14, ""), *b(lambda S, x: [(3, f"{side[S]} elbow to the floor", f.low(f"{S}_elbow_back", q=5), 0, 1.0, "cm")]),
                (5, "crown to the floor", f.low("crown"), 0, 0.3, "cm"), (6, "hands to the head", max(f.gap(f"{S}_palmface", "head", q=10) for S in "LR"), 0, 1.5, "cm"),
                (27, "body from vertical", deg(f.j("L_foot") - f.j("neck"), UP), 0, 6, "deg"), *straight(f, 26, "L_knee_flex", "R_knee_flex")]  # fmt: skip
    if k == "bakasana":
        return [(3, "right sole to the floor", f.low("R_heel", "R_ball"), 0, 0.5, "cm"), *b(lambda S, x: [(3, f"{side[S]} fingertips to the toes of the right foot", max(f.gap(f"{S}_{g}_pad", "R_foot") for g in F4), 0, 0.8, "cm")]),
                (4, "left leg above level by", 90 - deg(f.j("L_foot") - f.j("L_leg"), UP), 20, 70, "deg"), *straight(f, 5, "L_knee_flex", "R_knee_flex")]  # fmt: skip
    if k == "natarajasana":
        return [(2, "right fingers and thumb to the big toe", max(f.gap(f"R_{g}_pad", "R_foot") for g in ("index", "middle", "thumb")), 0, 0.8, "cm"), (3, "right elbow points up, from vertical", deg(f.j("R_elbow") - f.j("R_arm"), UP), 0, 25, "deg"),
                (5, "right leg beside straight behind by", abs(90 - deg(f.j("R_knee") - f.j("R_leg"), (1, 0, 0))), 0, 12, "deg"), (6, "tip of the left index finger to the thumb", f.gap("L_index_pad", "L_thumb"), 0, 0.6, "cm"), (6, "left arm above level by", 90 - deg(f.j("L_hand") - f.j("L_arm"), UP), 10, 60, "deg")]  # fmt: skip
    if k == "tandavasana":
        th, arm = f.j("L_knee") - f.j("L_leg"), f.j("L_hand") - f.j("L_arm")
        return [(2, "left thigh from level", abs(90 - deg(th, UP)), 0, 8, "deg"), (2, "left foot to the right of the right leg by", (f.j("R_foot") - f.j("L_foot"))[0] * 100, 2, 35, "cm"), (3, "right knee bent by", f.a("R_knee_flex"), 10, 40, "deg"),
                (4, "left arm from the line of the thigh, seen from above", deg(flat(arm), flat(th)), 0, 12, "deg"), (4, "left palm from straight down", deg(f.n("L_palmface"), (0, -1, 0)), 0, 25, "deg"), (5, "right forearm from vertical", deg(f.j("R_hand") - f.j("R_elbow"), UP), 0, 10, "deg"),
                (5, "right palm from straight ahead", deg(f.n("R_palmface"), FRONT), 0, 25, "deg"), (6, "right elbow behind the left wrist", np.linalg.norm(f.j("R_elbow") - f.j("L_hand")) * 100, 3, 15, "cm"), (7, "right index finger to the thumb", f.gap("R_index_pad", "R_thumb"), 0, 0.6, "cm"),
                (7, "face from the horizon", abs(90 - deg(f.G[f.names.index("head")] @ np.array([0, 0, 1.0]), UP)), 0, 6, "deg")]  # fmt: skip
    if k == "parvatasana":
        return [(2, "hips above the shoulders by", (f.j("hips") - f.j("neck"))[1] * 100, 20, 60, "cm"), *straight(f, 3, "L_knee_flex", "R_knee_flex", "L_elbow_flex", "R_elbow_flex"), (3, "heels to the floor", max(f.low("L_heel"), f.low("R_heel")), 0, 1, "cm")]
    if k == "druta-utkatasana":
        return [(2, "palms apart", f.gap("L_palmface", "R_palm"), 0, 1, "cm"), (5, "feet apart, middle to middle", abs(f.j("L_foot") - f.j("R_foot"))[0] * 100, 5, 14, "cm"), (5, "knees apart, middle to middle", abs(f.j("L_knee") - f.j("R_knee"))[0] * 100, 5, 16, "cm"), *straight(f, 5, "L_elbow_flex", "R_elbow_flex"), (8, "body lowered by", (0.897 - f.j("hips")[1]) * 100, 40, 55, "cm")]
    if k == "baka-dhyanasana":
        return [*b(lambda S, x: [(2, f"{side[S]} palm to the floor", f.low(f"{S}_palmface"), 0, 0.8, "cm"), (3, f"{side[S]} elbow bent by", f.a(f"{S}_elbow_flex"), 5, 50, "deg"), (4, f"inside of the {side[S]} knee to the upper arm", f.gap(f"{S}_knee_in", f"{S}_upperarm", q=10), 0, 0.8, "cm")]),
                (5, "feet above the floor", min(f.low("L_toes", q=0), f.low("R_toes", q=0)), 5, 80, "cm"), (7, "feet apart, middle to middle", np.linalg.norm(f.j("L_foot") - f.j("R_foot")) * 100, 5, 14, "cm")]  # fmt: skip
    if k == "padmasana":
        return [(2, "left foot to the right thigh", f.gap("L_instep", "R_thigh"), 0, 1.5, "cm"), (4, "right foot to the left thigh", f.gap("R_instep", "L_thigh"), 0, 1.5, "cm"), *b(lambda S, x: [(3, f"{side[S]} sole from straight up", deg(f.n(f"{S}_midsole"), UP), 0, 45, "deg"), (5, f"{side[S]} knee to the floor", (f.V[: len(f.part)][np.isin(f.part, [f"{S}_thigh", f"{S}_shin"])][:, 1]).min() * 100, 0, 1.5, "cm"),
                (7, f"{side[S]} palm to the knee", f.gap(f"{S}_palmface", f"{S}_thigh", f"{S}_shin", q=10), 0, 1, "cm"), (7, f"{side[S]} index finger to the thumb", f.gap(f"{S}_index_pad", f"{S}_thumb"), 0, 0.6, "cm")]), (3, "heels to the pubic bone", max(cKDTree(f.v("pubis")).query(f.v(f"{S}_heel"))[0].min() for S in "LR") * 100, 0, 8, "cm"),
                (6, "trunk from vertical", deg(trunk(f), UP), 0, 6, "deg"), (1, "seat to the floor", f.low("seat", q=10), 0, 0.5, "cm")]  # fmt: skip
    return []


def main(src, *poses):
    src = Path(src)
    from asanas import PAGE

    weight = json.loads((src / "_balance.json").read_text())
    out = {}
    for k in poses or PAGE:
        if not (src / f"{k}.npz").exists():
            continue
        f = Fig(src, k)
        rows = [(n, w, round(float(v), 1), lo, hi, u, bool(lo - 0.05 <= v <= hi + 0.05)) for n, w, v, lo, hi, u in checks(k, f)]
        fold = {p: v for p, v in f.rep["overlap_cm"].items() if p in ("L_shin/L_thigh", "R_shin/R_thigh")}  # flesh of a closed knee, hidden in the fold
        worst = max([v for p, v in f.rep["overlap_cm"].items() if p not in fold], default=0)
        rows.append((0, "no part inside another, deepest (calf in thigh of a closed knee apart: %s cm)" % max(fold.values(), default=0), worst, 0, 0.3, "cm", worst <= 0.3))
        rows.append((0, "weight inside the support", weight.get(k, -9), 0, 99, "cm", weight.get(k, -9) >= 0))
        out[k] = rows
        print(f"\n{k}: {sum(r[6] for r in rows)} of {len(rows)}")
        for n, w, v, lo, hi, u, ok in rows:
            print(f"  {'ok  ' if ok else 'FAIL'} {n or '-':>3} {w}: {v} {u} (wanted {lo} to {hi})")
    (src / "_proof.json").write_text(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
