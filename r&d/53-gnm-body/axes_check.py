"""Contact sheet: one picture per named angle, to see that its direction is what the name says."""
from rig import LIMITS, Rig
from studio import WORK, render, save_mesh, sheet

SHOW = {"spine_flex": 60, "spine_side": 40, "spine_twist": 50, "neck_flex": 40, "neck_side": 35, "neck_twist": 60}
SHOW |= {n: v for n, v in {
    "L_hip_flex": 80, "L_hip_abd": 45, "L_hip_rot": 60, "L_knee_flex": 80, "L_ankle_point": 45, "L_ankle_inv": 35,
    "L_toe_flex": -50, "L_clav_up": 35, "L_arm_flex": 80, "L_arm_abd": 80, "L_arm_rot": 70, "L_elbow_flex": 80,
    "L_wrist_pron": 80, "L_wrist_flex": 60, "L_wrist_dev": 30, "L_finger_flex": 60, "R_hip_abd": 45, "R_arm_abd": 80}.items()}  # fmt: skip

if __name__ == "__main__":
    r = Rig()
    poses = {"zero": {}} | {n: {n: v} for n, v in SHOW.items()}
    poses["L_hip_rot"]["L_knee_flex"] = 90  # rotation is only visible with a bent joint
    poses["L_arm_rot"]["L_elbow_flex"] = 90
    assert all(k in LIMITS for p in poses.values() for k in p)
    jobs = [{"mesh": save_mesh(f"axis_{n}", r.mesh(p)[0], r.model), "out": str(WORK / f"axis_{n}.png"), "yaw": 30}
            for n, p in poses.items()]  # fmt: skip
    print(render(jobs, "axes", size=(400, 400), samples=16))
    sheet([(j["out"], f"{n} {poses[n]}") for j, n in zip(jobs, poses)], WORK / "axes.jpg", 300, 9)
