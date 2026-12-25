"""Joint angles of the movement against ordinary human limits: angles.py flow/seq.npz -> table per step and worst frame."""
import json, sys
import numpy as np
from body import INDEX
# name: (low, high) in degrees; a practised adult, active or under body weight (AAOS norms, a little wider)
MAN = {"spine_flex": (-60, 80), "neck_flex": (-60, 50), "neck_side": (-35, 35), "neck_twist": (-70, 70), "spine_side": (-30, 30), "spine_twist": (-40, 40),
       "hip_flex": (-35, 142), "hip_abd": (-20, 45), "hip_rot": (-35, 45), "knee_flex": (-3, 150), "knee_rot": (-10, 15), "ankle_point": (-32, 50), "ankle_inv": (-15, 30),
       "toe_flex": (-80, 30), "clav_up": (-5, 35), "clav_fwd": (-20, 25), "arm_flex": (-50, 182), "arm_abd": (-30, 180), "arm_rot": (-70, 90), "elbow_flex": (-3, 148),
       "wrist_pron": (-85, 88), "wrist_flex": (-88, 80), "wrist_dev": (-22, 30), "finger_flex": (-65, 20)}  # fmt: skip
if __name__ == "__main__":
    d = np.load(sys.argv[1]); a = d["a"]; keys = [k for k in json.load(open(sys.argv[1].replace(".npz", ".json")))["keys"] if k["step"]]
    mid = [min(len(a) - 1, (k["start"] + k["end"]) // 2) for k in keys]
    print("angle".ljust(15), *[f"{k['step']:>5}" for k in keys], "   min  max   limits")
    for n, i in INDEX.items():
        lo, hi = MAN.get(n.split("_", 1)[1] if n[:2] in ("L_", "R_") else n, (-999, 999))
        v = a[:, i]
        if np.abs(v).max() < 1.5: continue
        print(n.ljust(15), *[f"{a[m, i]:5.0f}" for m in mid], f"{v.min():6.0f}{v.max():5.0f}   {lo if lo > -999 else ''} {hi if hi < 999 else ''}", "OUT " + str(int(((v < lo - .5) | (v > hi + .5)).sum())) if (v.min() < lo - .5 or v.max() > hi + .5) else "")
