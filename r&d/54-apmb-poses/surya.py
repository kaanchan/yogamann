"""Surya Namaskara as one movement: key poses in named angles, places on the mat, timing. Read by flow.py.

World: Y up, the body faces +Z, the balls of the feet stand at z = 0. FEET_BACK is the way the feet go back;
flow.py finds it, because steps 5 to 8 keep hands and feet in place. No book text here, only what was read from it.
"""
FX, HX, HZ = 0.065, 0.225, 0.03  # half distance of the feet, of the hands; hands beside the balls of the feet
PY, PZ = 1.23, 0.175  # middle of the hands in front of the chest
DOWN = dict(wrist_pron=85, wrist_flex=-80)  # palm down on the floor, fingers to the front



def keys():
    """[(name, step number or 0, angles, hands, left foot, right foot, extra)]
    hands: floor | pray | air; foot: front | back (toes turned under) | flatback | (z share, height) in the air."""
    pray = dict(ankle_point=2, root_pitch=2, hip_flex=0, arm_flex=32, arm_abd=8, arm_rot=-38, elbow_flex=122, wrist_flex=-55, neck_flex=2)
    up = dict(root_pitch=-4, hip_flex=-13, spine_flex=-38, neck_flex=-28, arm_flex=172, arm_abd=2, clav_up=22, knee_flex=0, ankle_point=-4)
    hinge = dict(root_pitch=52, hip_flex=60, spine_flex=12, neck_flex=-5, arm_flex=160, arm_abd=2, clav_up=12, ankle_point=8, knee_flex=0)
    fold = dict(root_pitch=118, hip_flex=122, spine_flex=66, neck_flex=22, arm_flex=108, elbow_flex=12, ankle_point=5, knee_flex=0, **DOWN)
    lunge = dict(root_pitch=8, spine_flex=-50, neck_flex=-64, arm_flex=22, elbow_flex=3, L_hip_flex=122, L_knee_flex=112, L_ankle_point=-22,
                 R_hip_flex=-22, R_knee_flex=28, R_ankle_point=-15, R_toe_flex=-60, **DOWN)
    hill = dict(root_pitch=128, hip_flex=92, spine_flex=2, neck_flex=14, arm_flex=172, elbow_flex=0, knee_flex=0, ankle_point=-28, wrist_pron=70, wrist_flex=-45)
    eight = dict(root_pitch=108, spine_flex=-28, neck_flex=-45, hip_flex=52, knee_flex=48, ankle_point=-20, toe_flex=-62, arm_flex=-28, arm_abd=12, elbow_flex=125, **DOWN)
    cobra = dict(root_pitch=78, spine_flex=-62, neck_flex=-52, hip_flex=-12, knee_flex=6, ankle_point=-25, toe_flex=-62, arm_flex=48, elbow_flex=22, arm_abd=4, **DOWN)
    swing = lambda s, o: dict(root_pitch=92, spine_flex=28, neck_flex=-12, arm_flex=88, elbow_flex=5, **DOWN,  # noqa: E731
                              **{f"{s}_hip_flex": 112, f"{s}_knee_flex": 88, f"{s}_ankle_point": 25}, **o)
    front = lambda s: {f"{s}_hip_flex": 118, f"{s}_knee_flex": 52, f"{s}_ankle_point": -18}  # noqa: E731
    behind = lambda s: {f"{s}_hip_flex": 48, f"{s}_knee_flex": 18, f"{s}_ankle_point": -18, f"{s}_toe_flex": -45}  # noqa: E731
    S = lambda n, *r: (n, *r)  # noqa: E731
    return [
        S("prayer", 1, pray, "pray", "front", "front"),
        S("arms rise", 0, dict(arm_flex=112, arm_abd=4, arm_rot=-5, elbow_flex=62, neck_flex=-8, spine_flex=-8, clav_up=10), "air", "front", "front"),
        S("raised arms", 2, up, "air", "front", "front"),
        S("hip hinge", 0, hinge, "air", "front", "front"),
        S("hand to foot", 3, fold, "floor", "front", "front"),
        S("right leg travels", 0, swing("R", front("L")), "floor", "front", (0.5, 0.10)),
        S("rider", 4, lunge, "floor", "front", "back"),
        S("left leg travels", 0, swing("L", behind("R")), "floor", (0.5, 0.10), "back"),
        S("mountain", 5, hill, "floor", "flatback", "flatback"),
        S("knees go down", 0, dict(root_pitch=100, spine_flex=5, neck_flex=-25, hip_flex=82, knee_flex=75, ankle_point=-15, toe_flex=-55, arm_flex=78, elbow_flex=45, arm_abd=8, **DOWN), "floor", "back", "back"),
        S("eight points", 6, eight, "floor", "back", "back"),
        S("chest slides forward", 0, dict(root_pitch=94, spine_flex=-30, neck_flex=-46, hip_flex=18, knee_flex=22, ankle_point=-22, toe_flex=-62, arm_flex=-5, arm_abd=8, elbow_flex=105, **DOWN), "floor", "back", "back"),
        S("cobra", 7, cobra, "floor", "back", "back"),
        S("hips lift", 0, dict(root_pitch=100, spine_flex=0, neck_flex=-12, hip_flex=48, knee_flex=28, ankle_point=-18, toe_flex=-55, arm_flex=98, elbow_flex=8, **DOWN), "floor", "back", "back"),
        S("mountain", 8, hill, "floor", "flatback", "flatback"),
        S("left leg returns", 0, swing("L", behind("R")), "floor", (0.5, 0.10), "back"),
        S("rider", 9, lunge, "floor", "front", "back"),
        S("right leg returns", 0, swing("R", front("L")), "floor", "front", (0.5, 0.10)),
        S("hand to foot", 10, fold, "floor", "front", "front"),
        S("hip hinge", 0, hinge, "air", "front", "front"),
        S("raised arms", 11, up, "air", "front", "front"),
        S("arms come down", 0, dict(arm_flex=112, arm_abd=4, arm_rot=-5, elbow_flex=62, neck_flex=-8, spine_flex=-8, clav_up=10), "air", "front", "front"),
        S("prayer", 12, pray, "pray", "front", "front"),
    ]


# extra places on the floor at a step: name -> (sites, height)
STIFF = {"prayer": 8.0, "arms rise": 3.0, "raised arms": 1.5, "rider": 1.5}  # these follow the wanted angles more closely
NEAR = {"hand to foot": {"forehead": ([None, 0.50, 0.13], 0.25)}}  # wished, not forced
FLOOR = {"rider": ["R_knee"], "eight points": ["L_knee", "R_knee", "chest", "chin"], "cobra": ["L_thigh_low", "R_thigh_low", "L_thigh_high", "R_thigh_high"]}
STRAIGHT = {"raised arms": ["L_knee_flex", "R_knee_flex"], "hand to foot": ["L_knee_flex", "R_knee_flex"], "rider": ["L_elbow_flex", "R_elbow_flex"],
            "mountain": ["L_knee_flex", "R_knee_flex", "L_elbow_flex", "R_elbow_flex"]}
BREATH = {1: "normal", 2: "in", 3: "out", 4: "in", 5: "out", 6: "hold", 7: "in", 8: "out", 9: "in", 10: "out", 11: "in", 12: "out"}
MOVE = {2: 3.2, 3: 4.4, 4: 3.4, 5: 3.4, 6: 3.4, 7: 3.2, 8: 3.2, 9: 3.4, 10: 3.4, 11: 4.6, 12: 3.2}  # seconds to come into the step
HOLD = 1.8  # seconds in the step
