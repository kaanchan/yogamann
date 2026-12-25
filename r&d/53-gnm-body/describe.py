"""Plain words for a fitted pose, by rules only: which joints bend and how far, the spine, the arms,
what carries the body, how equal the two sides are, and a guess at the name ("unknown" is allowed).

    python describe.py            describes work/fits.json, compares with labels.json -> work/described.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from rig import INDEX, Rig, to_vector

SIDES = ("left", "right")


def _angle(u, v):
    return float(np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))


def features(rig: Rig, a: torch.Tensor, prop=None) -> dict:
    """Measured on the posed skeleton in degrees and in shares of the leg length. Up is up in the picture."""
    P, pts, G = rig.forward(a, prop)
    P, G = P.numpy(), G.numpy()
    p = {n: P[i] for n, i in rig.idx.items()}
    up = np.array([0, 1.0, 0])
    pelvis = G[rig.idx["hips"]]
    chest = G[rig.idx["spine_3"]]
    trunk = p["neck"] - p["hips"]
    leg = np.linalg.norm(p["left_knee"] - p["left_leg"]) + np.linalg.norm(p["left_foot"] - p["left_knee"])
    f = {"trunk_tilt": _angle(trunk, up), "chest_faces_up": float(chest[1, 2]), "spine": float(a[INDEX["spine_flex"]]),
         "side": float(a[INDEX["spine_side"]]), "twist": float(a[INDEX["spine_twist"]]), "neck": float(a[INDEX["neck_flex"]])}
    for s in SIDES:
        thigh, shin = p[f"{s}_knee"] - p[f"{s}_leg"], p[f"{s}_foot"] - p[f"{s}_knee"]
        upper, fore = p[f"{s}_elbow"] - p[f"{s}_arm"], p[f"{s}_hand"] - p[f"{s}_elbow"]
        in_pelvis, in_chest = pelvis.T @ thigh, chest.T @ upper
        out = 1 if s == "left" else -1
        f[f"{s}_knee"] = _angle(thigh, shin)
        f[f"{s}_hip"] = float(np.degrees(np.arctan2(in_pelvis[2], -in_pelvis[1])))  # + to the front, - to the back
        f[f"{s}_thigh_out"] = float(np.degrees(np.arcsin(np.clip(out * in_pelvis[0] / np.linalg.norm(thigh), -1, 1))))
        f[f"{s}_leg_up"] = _angle(p[f"{s}_foot"] - p[f"{s}_leg"], -up)  # 0 hangs down, 90 level, 180 up
        f[f"{s}_elbow"] = _angle(upper, fore)
        f[f"{s}_arm"] = _angle(upper, p["hips"] - p["neck"])  # 0 along the trunk, 180 past the head
        f[f"{s}_arm_front"] = float(in_chest[2] / np.linalg.norm(upper))
        f[f"{s}_arm_side"] = float(out * in_chest[0] / np.linalg.norm(upper))
        f[f"{s}_hand_to_foot"] = float(min(np.linalg.norm(p[f"{s}_hand"] - p[f"{t}_foot"]) for t in SIDES) / leg)
    thick = {"foot": 0.08, "knee": 0.06, "hand": 0.03, "elbow": 0.04}
    low = {f"{s}_{k}": p[f"{s}_{k}"][1] - t for k, t in thick.items() for s in SIDES}
    low |= {f"{s}_toes": p[f"{s}_toe_base"][1] - 0.02 for s in SIDES}
    low |= {"pelvis": min(p["left_leg"][1], p["right_leg"][1]) - 0.10, "head": p["head"][1] - 0.17 if trunk[1] < 0 else p["head"][1] - 0.09}
    floor = min(low.values())
    f["support"] = sorted(k for k, y in low.items() if y - floor < 0.09)
    f["pelvis_height"] = float((low["pelvis"] + 0.10 - floor) / leg)
    f["feet_apart"] = float(np.linalg.norm((p["left_foot"] - p["right_foot"])[[0, 2]]) / leg)
    for s in SIDES:
        f[f"{s}_foot_height"] = float((low[f"{s}_foot"] - floor) / leg)
    return f


# name: conditions on features. a_ and b_ are the two sides, tried both ways round.
RULES = {
    "Tadasana": dict(trunk_tilt=(0, 15), a_knee=(0, 20), b_knee=(0, 20), a_hip=(-15, 20), b_hip=(-15, 20), feet_apart=(0, .45), a_arm=(0, 40), b_arm=(0, 40), pelvis_height=(.8, 1.2)),
    "Vrikshasana": dict(trunk_tilt=(0, 20), a_knee=(0, 20), b_knee=(100, 170), a_hip=(-15, 20), b_thigh_out=(20, 90), b_foot_height=(.25, 1), pelvis_height=(.8, 1.2)),
    "Trikonasana": dict(trunk_tilt=(50, 110), a_knee=(0, 25), b_knee=(0, 25), feet_apart=(.6, 2), a_foot_height=(0, .15), b_foot_height=(0, .15), a_arm=(60, 130), b_arm=(60, 130), pelvis_height=(.6, 1.1)),
    "Virabhadrasana 2": dict(trunk_tilt=(0, 20), a_knee=(50, 110), b_knee=(0, 30), feet_apart=(.9, 2.5), a_arm=(65, 115), b_arm=(65, 115), a_arm_side=(.7, 1), b_arm_side=(.7, 1), pelvis_height=(.4, .85)),
    "High lunge": dict(trunk_tilt=(0, 25), a_knee=(45, 115), b_knee=(0, 40), a_hip=(50, 130), b_hip=(-60, 20), feet_apart=(.8, 2.5), a_arm=(140, 180), b_arm=(140, 180), pelvis_height=(.35, .85)),
    "Skandasana": dict(trunk_tilt=(0, 40), a_knee=(100, 170), b_knee=(0, 30), b_thigh_out=(20, 90), feet_apart=(.7, 2), pelvis_height=(.1, .6), a_foot_height=(0, .15), b_foot_height=(0, .2)),
    "Utkatasana": dict(trunk_tilt=(10, 60), a_knee=(50, 115), b_knee=(50, 115), a_hip=(50, 130), b_hip=(50, 130), a_arm=(130, 180), b_arm=(130, 180), pelvis_height=(.4, .85)),
    "Adho Mukha Svanasana": dict(trunk_tilt=(95, 160), a_knee=(0, 30), b_knee=(0, 30), a_hip=(60, 130), b_hip=(60, 130), a_arm=(130, 180), b_arm=(130, 180), pelvis_height=(.6, 1.1)),
    "Padmasana": dict(trunk_tilt=(0, 25), a_knee=(110, 170), b_knee=(110, 170), a_hip=(55, 130), b_hip=(55, 130), pelvis_height=(0, .25), a_foot_height=(.02, .4), b_foot_height=(.02, .4), feet_apart=(0, .6)),
    "Dandasana": dict(trunk_tilt=(0, 35), a_knee=(0, 30), b_knee=(0, 30), a_hip=(60, 115), b_hip=(60, 115), pelvis_height=(0, .4)),
    "Paschimottanasana": dict(trunk_tilt=(45, 120), a_knee=(0, 30), b_knee=(0, 30), a_hip=(80, 160), b_hip=(80, 160), pelvis_height=(0, .3), a_hand_to_foot=(0, .4), b_hand_to_foot=(0, .4)),
    "Bhujangasana": dict(trunk_tilt=(0, 60), a_knee=(0, 30), b_knee=(0, 30), a_hip=(-60, 15), b_hip=(-60, 15), spine=(-110, -25), pelvis_height=(0, .35), a_leg_up=(60, 110), b_leg_up=(60, 110)),
    "Dhanurasana": dict(a_knee=(60, 140), b_knee=(60, 140), a_hip=(-70, 5), b_hip=(-70, 5), spine=(-110, -30), a_hand_to_foot=(0, .35), b_hand_to_foot=(0, .35), pelvis_height=(0, .4)),
    "Sarvangasana": dict(trunk_tilt=(130, 180), a_knee=(0, 25), b_knee=(0, 25), a_leg_up=(150, 180), b_leg_up=(150, 180), neck=(30, 60)),
    "Shirshasana": dict(trunk_tilt=(140, 180), a_knee=(0, 25), b_knee=(0, 25), a_leg_up=(150, 180), b_leg_up=(150, 180), neck=(-60, 28), a_elbow=(70, 150), b_elbow=(70, 150)),
    "Bakasana": dict(trunk_tilt=(60, 140), a_knee=(90, 170), b_knee=(90, 170), a_hip=(80, 160), b_hip=(80, 160), pelvis_height=(.5, 1.2), a_foot_height=(.15, 1), b_foot_height=(.15, 1)),
    "Astavakrasana": dict(trunk_tilt=(55, 125), a_knee=(0, 45), b_knee=(0, 45), a_hip=(50, 150), b_hip=(50, 150), a_leg_up=(60, 120), b_leg_up=(60, 120), a_elbow=(50, 130), b_elbow=(50, 130), a_foot_height=(.12, 1), b_foot_height=(.12, 1)),
    "Natarajasana": dict(trunk_tilt=(0, 50), a_knee=(0, 25), b_knee=(50, 150), b_hip=(-80, -10), b_foot_height=(.7, 2), b_hand_to_foot=(0, .35), pelvis_height=(.8, 1.2)),
    "Eka Pada Rajakapotasana": dict(trunk_tilt=(0, 40), a_knee=(90, 170), b_knee=(60, 160), a_hip=(45, 140), b_hip=(-80, 15), pelvis_height=(0, .4), b_foot_height=(.25, 1.2)),
    "Ardha Chandrasana": dict(trunk_tilt=(60, 120), a_knee=(0, 50), b_knee=(0, 30), a_leg_up=(0, 30), b_leg_up=(70, 130), b_thigh_out=(20, 100), pelvis_height=(.7, 1.2)),
}  # fmt: skip


def name_pose(f: dict) -> tuple[str, list]:
    """Best rule set, or "unknown" when any named pose misses more than a little."""
    ranks = []
    for name, rules in RULES.items():
        best = 0.0
        for a, b in (SIDES, SIDES[::-1]):
            score = []
            for k, (lo, hi) in rules.items():
                v = f[k.replace("a_", a + "_", 1) if k.startswith("a_") else k.replace("b_", b + "_", 1) if k.startswith("b_") else k]
                miss = max(lo - v, v - hi, 0)
                score.append(max(0.0, 1 - miss / (25 if hi > 5 else 0.3)))
            best = max(best, 0.5 * float(np.mean(score)) + 0.5 * min(score))
        ranks.append((round(best, 2), name))
    ranks.sort(reverse=True)
    return (ranks[0][1] if ranks[0][0] >= 0.75 else "unknown"), ranks[:3]


def bend_word(deg):
    return "straight" if deg < 25 else "bent" if deg < 100 else "deep"


def spine_word(deg):
    return "forward" if deg > 20 else "back" if deg < -20 else "neutral"


def support_right(want, got):
    """"legs" is the short word for feet and knees; an extra contact is not counted as a fault (the page says so)."""
    return set(want) <= set(got) | ({"legs"} if {"feet", "knees"} <= set(got) or "legs" in got else set())


def support_groups(s):
    g = {k for n in s for k, m in (("feet", ("foot", "toes")), ("hands", ("hand",)), ("knees", ("knee",)), ("pelvis", ("pelvis",)),
                                   ("head", ("head",)), ("elbows", ("elbow",))) if n.endswith(m)}  # fmt: skip
    if {"feet", "knees"} <= g and "pelvis" not in g:
        g = g - {"feet", "knees"} | {"legs"}
    return sorted(g)


def sentences(f: dict) -> list[str]:
    out = []
    t = f["trunk_tilt"]
    lean = "upright" if t < 20 else f"leaning {t:.0f}° from upright" if t < 65 else "about level" if t < 115 else "head down"
    if 65 <= t < 115:
        lean += ", chest " + ("up" if f["chest_faces_up"] > 0.5 else "down" if f["chest_faces_up"] < -0.5 else "to the side")
    out.append(f"Trunk {lean}; the body rests on: {', '.join(support_groups(f['support']))}.")
    for s in SIDES:
        k, h = f[f"{s}_knee"], f[f"{s}_hip"]
        knee = {"straight": "straight", "bent": f"bent {k:.0f}°", "deep": f"deeply bent {k:.0f}°"}[bend_word(k)]
        thigh = "in line with the trunk" if abs(h) < 15 else f"{abs(h):.0f}° to the {'front' if h > 0 else 'back'}"
        wide = f", {f[f'{s}_thigh_out']:.0f}° out to the side" if f[f"{s}_thigh_out"] > 20 else ""
        out.append(f"{s.capitalize()} leg: knee {knee}, thigh {thigh}{wide}.")
    sp = {"forward": f"rounds forward {f['spine']:.0f}°", "back": f"arches back {-f['spine']:.0f}°", "neutral": "about straight"}[spine_word(f["spine"])]
    extra = [f"turns {abs(f['twist']):.0f}° to the {'left' if f['twist'] > 0 else 'right'}"] if abs(f["twist"]) > 15 else []
    extra += [f"bends {abs(f['side']):.0f}° to the {'left' if f['side'] > 0 else 'right'}"] if abs(f["side"]) > 15 else []
    out.append("Spine " + " and ".join([sp, *extra]) + ".")
    for s in SIDES:
        e = f[f"{s}_arm"]
        where = "along the body" if e < 30 else "past the head" if e > 145 else (
            f"{e:.0f}° away from the body, to the " + ("front" if f[f"{s}_arm_front"] > 0.5 else "back" if f[f"{s}_arm_front"] < -0.5 else "side"))
        el = f[f"{s}_elbow"]
        out.append(f"{s.capitalize()} arm {where}, elbow {'straight' if el < 25 else f'bent {el:.0f}°'}.")
    feet = [s for s in SIDES if {f"{s}_foot", f"{s}_toes"} & set(f["support"])]
    if support_groups(f["support"]) == ["feet"]:
        out.append(f"Balances on the {feet[0]} leg." if len(feet) == 1 else "Stands on both feet.")
    d = {k: abs(f[f"left_{k}"] - f[f"right_{k}"]) for k in ("knee", "hip", "arm", "elbow")}
    k = max(d, key=d.get)
    out.append("Both sides are about equal." if d[k] < 20 else f"The sides differ, most at the {k} ({d[k]:.0f}°).")
    return out


def describe(rig, angles, prop=None) -> dict:
    a = angles if isinstance(angles, torch.Tensor) else to_vector(angles)
    f = features(rig, a, None if prop is None else torch.as_tensor(prop, dtype=torch.float64))
    name, ranks = name_pose(f)
    return {"name": name, "ranks": ranks, "text": sentences(f), "features": f}


def check(d: dict, label: dict) -> dict:
    f, want = d["features"], label["facts"]
    got = {"left_knee": bend_word(f["left_knee"]), "right_knee": bend_word(f["right_knee"]), "spine": spine_word(f["spine"]),
           "support": support_groups(f["support"])}  # fmt: skip
    ok = {k: support_right(want[k], got[k]) if k == "support" else got[k] == want[k] for k in want}
    return {"facts_right": ok, "facts_seen": got, "name_right": d["name"] == label["name"]}


if __name__ == "__main__":
    from studio import WORK

    rig = Rig()
    labels = json.loads((Path(__file__).parent / "labels.json").read_text(encoding="utf-8"))
    out = {}
    for n, r in json.loads((WORK / "poses.json").read_text()).items():
        d = describe(rig, r["angles"])
        print(f"{n:45s} -> {d['name']:25s} {d['ranks'][:2]}")
    for n, r in json.loads((WORK / "fits.json").read_text()).items():
        if n not in labels:
            continue
        d = describe(rig, r["angles"], r["prop"])
        d["check"] = check(d, labels[n])
        out[n] = d
        print(f"\n{n}: {d['name']} (label: {labels[n]['name']}) {d['ranks']} {d['check']['facts_right']}\n  " + "\n  ".join(d["text"]))
    (WORK / "described.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
