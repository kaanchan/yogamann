"""Yoga poses as named joint angles, plus contacts ("hand holds foot", "hips on the floor").

settle() moves the written angles as little as it can until the contacts hold, inside the
joint limits. Contact names are GNM joints; "a|b|0.3" is the place 30 % of the way from a to b.
"""
from __future__ import annotations

import torch

from fit import overlap
from rig import _SPINE, INDEX, LIMITS, NAMES, ROOT, Rig, to_dict, to_vector

LH, RH = "left_hand_middle_1", "right_hand_middle_1"
# floor: joint -> height of the joint above the floor when that part rests on it (metres)
HANDS = {f"{s}_hand{j}": h for s in ("left", "right")
         for j, h in (("", 0.035), ("_middle_1", 0.022), ("_index_1", 0.022), ("_pinky_1", 0.018))}  # flat palms
FEET = {"left_foot": 0.08, "left_toe_base": 0.016, "right_foot": 0.08, "right_toe_base": 0.016}

POSES = {
    "Tadasana": dict(level="easy", yaw=30, a=dict(arm_abd=9, L_wrist_pron=10, R_wrist_pron=10), floor=FEET),
    "Vrikshasana": dict(
        level="easy", yaw=15,
        a=dict(L_hip_flex=42, L_hip_abd=48, L_hip_rot=75, L_knee_flex=135, L_ankle_point=30, arm_abd=168, clav_up=22,
               elbow_flex=12, arm_rot=20),
        floor={k: v for k, v in FEET.items() if k.startswith("right")},
        near=[("left_foot", "right_leg|right_knee|0.55", (0.085, 0, 0.0)),
              (LH, RH, (0.047, 0, 0)), ("left_hand_middle_3", "right_hand_middle_3", (0.029, 0, 0)), ("left_hand", "right_hand", (0.06, 0, 0))]),
    "Trikonasana": dict(
        level="easy", yaw=5,
        a=dict(root_roll=48, spine_side=-18, R_hip_abd=78, R_hip_rot=80, L_hip_abd=-18, L_hip_rot=12, arm_abd=88,
               neck_twist=60),
        floor=FEET, near=[(RH, "right_foot", (-0.02, 0.10, 0.09))]),
    "Virabhadrasana 2": dict(
        level="easy", yaw=10,
        a=dict(R_hip_abd=78, R_hip_rot=84, R_knee_flex=80, L_hip_abd=48, L_hip_rot=15, arm_abd=90, neck_twist=-75),
        floor=FEET),
    "Utkatasana": dict(
        level="easy", yaw=60,
        a=dict(root_pitch=35, hip_flex=95, knee_flex=85, ankle_point=-25, arm_flex=165, arm_abd=8, clav_up=15, spine_flex=-5),
        floor=FEET, near=[(LH, RH, (0.34, 0, 0))]),
    "Adho Mukha Svanasana": dict(
        level="medium", yaw=75,
        a=dict(root_pitch=130, hip_flex=95, ankle_point=-22, arm_flex=172, wrist_flex=-45, wrist_pron=80, thumb_out=45, clav_up=20,
               hip_abd=5),
        floor={**FEET, **HANDS}, near=[(LH, RH, (0.38, 0, 0))]),
    "Padmasana": dict(
        level="hard", yaw=15,
        a=dict(hip_flex=84, hip_abd=32, hip_rot=106, knee_flex=140, ankle_point=40, ankle_inv=30, arm_abd=22, arm_flex=22,
               elbow_flex=35, wrist_pron=-60),
        floor={"left_leg": 0.10, "right_leg": 0.10, "right_knee": 0.06, "left_knee": 0.09},
        near=[("right_foot", "left_leg|left_knee|0.35", (-0.07, 0.085, 0.05)), ("left_foot", "right_leg|right_knee|0.35", (0.07, 0.11, 0.08)),
              (LH, "left_knee", (0, 0.08, 0)), (RH, "right_knee", (0, 0.08, 0))]),
    "Paschimottanasana": dict(
        level="hard", yaw=75,
        a=dict(root_pitch=38, hip_flex=128, spine_flex=70, neck_flex=15, arm_flex=150, elbow_flex=20, ankle_point=-5),
        floor={"left_leg": 0.10, "right_leg": 0.10, "left_foot": 0.05, "right_foot": 0.05},
        near=[(LH, "left_toe_base", (0.03, 0.02, 0.03)), (RH, "right_toe_base", (-0.03, 0.02, 0.03))]),
    "Bhujangasana": dict(
        level="hard", yaw=70,
        a=dict(root_pitch=70, hip_flex=-20, spine_flex=-68, neck_flex=-25, ankle_point=62, elbow_flex=18, arm_flex=8, arm_abd=14,
               wrist_flex=-80, wrist_pron=80, thumb_out=45),
        floor={"left_knee": 0.06, "right_knee": 0.06, "left_foot": 0.05, "right_foot": 0.05, "left_leg": 0.10, "right_leg": 0.10,
               **HANDS}, near=[(LH, RH, (0.46, 0, 0))]),
    "Dhanurasana": dict(
        level="hard", yaw=75,
        a=dict(root_pitch=85, hip_flex=-32, spine_flex=-62, neck_flex=-30, knee_flex=95, arm_flex=-75, ankle_point=20,
               hip_abd=8, arm_abd=10),
        near=[(LH, "left_foot", (0.045, 0.03, 0.0)), (RH, "right_foot", (-0.045, 0.03, 0.0))]),
    "Sarvangasana": dict(
        level="hard", yaw=70,
        a=dict(root_pitch=183, spine_flex=36, neck_flex=54, ankle_point=40, arm_flex=-40, elbow_flex=105, wrist_pron=-40),
        floor={"left_elbow": 0.04, "right_elbow": 0.04, "head": 0.07, "neck": 0.065},
        near=[(LH, "spine_1|spine_2|0.5", (0.085, 0.0, 0.135)), (RH, "spine_1|spine_2|0.5", (-0.085, 0.0, 0.135))]),
    "Shirshasana": dict(
        level="hard", yaw=60,
        a=dict(root_pitch=180, spine_flex=14, arm_flex=140, elbow_flex=115, arm_rot=15, clav_up=20, ankle_point=40, wrist_pron=0),
        floor={"left_elbow": 0.04, "right_elbow": 0.04, "left_hand": 0.035, "right_hand": 0.035, "head": 0.175},
        near=[(LH, RH, (0.05, 0, 0)), (LH, "head", (0.02, -0.12, 0.13))]),
    "Bakasana": dict(
        level="hard", yaw=55,
        a=dict(root_pitch=95, hip_flex=130, hip_abd=32, hip_rot=20, knee_flex=145, spine_flex=38, neck_flex=-45, arm_flex=75,
               elbow_flex=40, wrist_flex=-80, wrist_pron=80, thumb_out=45, ankle_point=40),
        floor=HANDS,
        near=[("left_knee", "left_arm|left_elbow|0.75", (0.0, 0.07, -0.06)), ("right_knee", "right_arm|right_elbow|0.75", (0.0, 0.07, -0.06)),
              ("left_foot", "right_foot", (0.21, 0, 0))]),
    "Natarajasana": dict(
        level="hard", yaw=80,
        a=dict(root_pitch=38, L_hip_flex=38, R_hip_flex=-42, R_knee_flex=100, spine_flex=-45, neck_flex=-10, L_arm_flex=140,
               R_arm_flex=-75, R_ankle_point=30),
        floor={k: v for k, v in FEET.items() if k.startswith("left")}, near=[(RH, "right_foot", (-0.045, 0.03, 0.0))]),
    "Ananda Tandava (dancing Shiva, two arms)": dict(
        level="hard", yaw=0,
        a=dict(R_hip_flex=40, R_hip_abd=40, R_hip_rot=68, R_knee_flex=66, R_ankle_point=-15, L_hip_flex=104, L_hip_abd=-22, L_hip_rot=45,
               L_knee_flex=55, L_ankle_point=30, R_arm_flex=35, R_arm_abd=25, R_elbow_flex=115, R_wrist_pron=70, R_wrist_flex=-25,
               L_arm_flex=80, L_arm_abd=-25, L_elbow_flex=15, L_wrist_flex=45, L_wrist_pron=60),
        floor={k: v for k, v in FEET.items() if k.startswith("right")}),
}  # fmt: skip


# Hand shapes (left, right) and eyes, see refine.HANDS
LOOKS = {
    "Tadasana": ("relaxed", "relaxed", "open"), "Vrikshasana": ("straight", "straight", "open"),
    "Trikonasana": ("straight", "relaxed", "open"), "Virabhadrasana 2": ("straight", "straight", "open"),
    "Utkatasana": ("straight", "straight", "open"), "Adho Mukha Svanasana": ("flat", "flat", "open"),
    "Padmasana": ("chin", "chin", "closed"), "Paschimottanasana": ("grip", "grip", "closed"),
    "Bhujangasana": ("flat", "flat", "open"), "Dhanurasana": ("grip", "grip", "open"),
    "Sarvangasana": ("straight", "straight", "closed"), "Shirshasana": ("clasp", "clasp", "closed"),
    "Bakasana": ("flat", "flat", "open"), "Natarajasana": ("chin", "grip", "open"),
    "Ananda Tandava (dancing Shiva, two arms)": ("drop", "straight", "open"),
}  # fmt: skip


def settle(rig: Rig, pose: dict, steps=350):
    """-> (angles vector, largest contact error in metres)."""
    a0 = to_vector(pose["a"])
    lo = torch.tensor([LIMITS.get(n, (-400, 400))[0] for n in NAMES], dtype=torch.float64)
    hi = torch.tensor([LIMITS.get(n, (-400, 400))[1] for n in NAMES], dtype=torch.float64)
    # The written tilt of the whole body and the trunk is part of the pose: let limbs do the reaching.
    stiff = torch.tensor([60.0 if n in ROOT else 6.0 if n in _SPINE else 1.0 for n in NAMES], dtype=torch.float64)
    a, y = a0.clone().requires_grad_(), torch.zeros(1, dtype=torch.float64, requires_grad=True)

    def errors(angles):
        P = rig.forward(angles)[0]

        def at(name):
            if "|" not in name:
                return P[rig.idx[name]]
            p, q, t = name.split("|")
            return P[rig.idx[p]] * (1 - float(t)) + P[rig.idx[q]] * float(t)

        e = [(at(n)[1] - y[0] - h).abs()[None] for n, h in pose.get("floor", {}).items()]
        e += [(at(p) - at(q) - torch.tensor(off, dtype=torch.float64)).norm()[None] for p, q, off in pose.get("near", [])]
        return torch.cat(e)

    if pose.get("floor"):
        with torch.no_grad():
            P = rig.forward(a)[0]
            y += min(P[rig.idx[n], 1] - h for n, h in pose["floor"].items())
    opt = torch.optim.Adam([{"params": [a], "lr": 1.0}, {"params": [y], "lr": 0.01}])
    for k in range(steps):
        opt.zero_grad()
        P, _, G = rig.forward(a)
        loss = 0.02 * overlap(rig, P, G) + (errors(a) ** 2).sum() * 400 + (stiff * ((a - a0) / 25) ** 2).sum() * 0.02
        loss.backward()
        opt.step()
        with torch.no_grad():
            a.clamp_(lo, hi)
        if k == steps * 2 // 3:
            opt.param_groups[0]["lr"] = 0.3
    return a.detach(), float(errors(a.detach()).max().detach())


if __name__ == "__main__":
    import json
    import sys

    from refine import Softener, finish
    from studio import WORK, backdrop, render_msi, save_mesh, sheet

    rig, only = Rig(), sys.argv[1:]
    soft = Softener(rig)
    store = WORK / "poses.json"
    done = json.loads(store.read_text()) if store.exists() else {}
    jobs = []
    for name, p in POSES.items():
        if only and not any(name.lower().startswith(o.lower()) for o in only):
            continue
        a, err = settle(rig, p)
        key = name.split(" (")[0].replace(" ", "-").lower()
        done[name] = {"key": key, "level": p["level"], "contact_error_mm": round(err * 1000), "angles": to_dict(a), "yaw": p["yaw"], "look": LOOKS[name]}
        print(f"{name}: worst contact {err * 1000:.0f} mm; largest change "
              + ", ".join(f"{NAMES[i]} {float(a[i] - to_vector(p['a'])[i]):+.0f}" for i in (a - to_vector(p["a"])).abs().argsort(descending=True)[:4].tolist()))
        mesh = save_mesh(f"pose_{key}", finish(rig, soft, a, LOOKS[name][:2], LOOKS[name][2]), rig.model)
        for v, yaw in (("a", p["yaw"]), ("b", p["yaw"] + 90 if p["yaw"] < 50 else p["yaw"] - 75)):
            jobs.append({"mesh": mesh, "out": str(WORK / f"pose_{key}_{v}.png"), "yaw": yaw})
    store.write_text(json.dumps(done, indent=1))
    render_msi(jobs, "poses_draft", size=(640, 640), samples=16, subdivide=1)
    for j in jobs:
        backdrop(j["out"])
    for k in range(0, len(jobs), 12):
        sheet([(j["out"], j["out"].split("pose_")[-1]) for j in jobs[k:k + 12]], WORK / f"poses_{k // 12}.jpg", 480, 4)
