"""The poses of the book for still.py: wanted angles, contacts and what must be true, each built from the book's instruction.

Beside each feature stands the number of the sentence it comes from (counted from 1 in practices.json; no book text here)
or P for the picture. World: Y up, X = the figure's left; standing figures face +Z.
"""
import torch

X, Y, Z = torch.eye(3)
F4 = ("index", "middle", "ring", "pinky")


def both(f):
    return f("L", 1.0) + f("R", -1.0)


def even(s, w=1.0, but=()):
    """the same left and right"""
    from still import AT

    key = tuple(but)
    if key not in _EVEN:
        l = [n for n in AT if n.startswith("L_") and not any(b in n for b in but)]  # noqa: E741
        _EVEN[key] = torch.tensor([AT[n] for n in l]), torch.tensor([AT["R" + n[1:]] for n in l]), torch.tensor([AT[n] for n in ("root_yaw", "root_roll", "spine_side", "spine_twist", "neck_side", "neck_twist")])
    i, j, m = _EVEN[key]
    return ((s.a[i] - s.a[j]).square().sum() + s.a[m].square().sum()) * 4e-3 * w


_EVEN = {}
FREE = False  # True: without the correction of the weight
BOOK = False  # True: the measured directions of the picture lead (still.picture); what was only read off the picture by eye steps back
eye = lambda w: w * 0.15 if BOOK else w  # noqa: E731  weight of a demand that no sentence makes
hand = lambda s, S: s.j(f"{S}_hand_middle_1") - s.j(f"{S}_hand")  # noqa: E731
OPEN = [f"L_{f}_{k}" for f in F4 for k in (1, 2, 3)] + [f"R_{f}_{k}" for f in F4 for k in (1, 2, 3)]


def flat_foot(s, S, x, z=0.0, yaw=0.0, w=1.0):
    """the whole sole on the floor, at a place"""
    d = s.j(f"{S}_toe_base") - s.j(f"{S}_foot")
    t = torch.tensor([float(torch.sin(torch.tensor(yaw * 3.14159 / 180))), 0, float(torch.cos(torch.tensor(yaw * 3.14159 / 180)))])
    return s.floor(f"{S}_heel", w=w, share=0.6) + s.floor(f"{S}_ball", w=w, share=0.6) + s.floor(f"{S}_toes", w=w * 0.4, share=0.5) + s.at(s.j(f"{S}_foot"), [x, None, z], w=w) + s.along(d * torch.tensor([1.0, 0, 1.0]), t, w=w)


def prayer(s, y, z, tilt=0.12, at=True):
    """palms and fingers of both hands flat against each other in the middle plane, fingers up"""
    def one(S, x):
        flat = lambda n, share: (lambda d: d.square().mean() * 1500 + d.mean() * 6)(torch.relu(x * s.v(n)[:, 0] - 0.001).sort().values[: int(len(s.v(n)) * share)])  # noqa: E731
        return s.plane(S, x) + flat(f"{S}_palmface", 0.8) * 3 + sum(flat(f"{S}_{f}_low", 0.9) for f in F4) * 2 + flat(f"{S}_thumb_pad", 0.5) * 0.4 + s.along(hand(s, S), [0, 1.0, tilt], w=2) + s.along(s.n(f"{S}_palmface"), [-x, 0, 0], w=2)

    L = both(one) + even(s, 1.0, but=("hip", "knee", "ankle", "toe"))
    c = (s.c("L_palmface") + s.c("R_palmface")) / 2
    for a in (*(f"{f}_tip" for f in F4), "palmface", "thumb_pad"):
        L = L + (s.c(f"L_{a}") - s.c(f"R_{a}"))[1:].square().sum() * 900
    return L + s.at(c, [None, y, z], w=1.5) * at


def prayer_guide(s, y, z):
    return both(lambda S, x: s.at(s.c(f"{S}_palmface"), [x * 0.012, y, z], w=4) + s.along(hand(s, S), [0, 1.0, 0.12], w=5) + s.along(s.n(f"{S}_palmface"), [-x, 0, 0], w=5)
                + s.at(s.j(f"{S}_elbow"), [x * (0.24 if BOOK else 0.27), y - (0.22 if BOOK else 0.06), None], w=2))  # fmt: skip


STRAIGHT = {f"{S}_{f}_{k}": 3.0 for S in "LR" for f in F4 for k in ("1", "2", "3", "spread")}


# ------------------------------------------------------------------------------------------------------------------
def tadasana():
    def body(s):
        L = both(lambda S, x: s.at(s.j(f"{S}_hand"), [x * 0.115, None, s.j("neck")[2] + 0.02], w=3) + torch.relu(x * 0.15 - x * s.j(f"{S}_elbow")[0]) * 40 + torch.relu(0.075 - x * s.j(f"{S}_hand")[0]) * 150 + s.along(s.j(f"{S}_hand") - s.j(f"{S}_arm"), [0, 1.0, 0], w=6))  # the forearms do not cross
        d = s.j("L_hand") - s.j("R_hand")  # laced fingers alternate: one hand stands half a finger further to the front
        L = L + d[1].square() * 1500 + (d[2] - 0.012).square() * 1500 + s.ang("root_yaw") ** 2 * 5e-2 + s.along(s.g("spine_3")[:, 2], [0, 0, 1.0], w=10) + s.at(s.j("neck"), [0, None, None], w=2) + (s.j("L_hand_middle_1") - s.j("R_hand_middle_1"))[1].square() * 900
        return L + s.along(s.j("neck") - s.j("hips"), [0, 1.0, 0], w=8) + s.along(s.g("head")[:, 2], [0, 0.08, 1.0], w=4) + s.ang("root_yaw") ** 2 * 4e-3 + s.ang("root_roll") ** 2 * 1e-2

    def guide(s, u):
        return body(s) + feet(s) + both(lambda S, x: s.along(s.n(f"{S}_palmface"), [0, 1.0, 0], w=20) + s.along(hand(s, S), [-x, 0, 0], w=15)) + lace(s, [0.0, None, None])

    def feet(s):
        L = both(lambda S, x: s.floor(f"{S}_toes", w=1.5, share=0.8) + s.floor(f"{S}_ball", w=1.5, share=0.5) + s.at(s.j(f"{S}_toe_base"), [x * 0.052, None, 0.0], w=1.5)
                 + s.along((s.j(f"{S}_toe_base") - s.j(f"{S}_foot")) * torch.tensor([1.0, 0, 1.0]), [x * 0.05, 0, 1.0], w=1))  # fmt: skip
        return L + both(lambda S, x: (s.c(f"{S}_heel")[1] - 0.085).square() * 600)

    def cost(s, u):
        L = body(s) + feet(s)  # 1 feet together; 9 on the toes, heels high; 10 the whole body stretched; 6 the eyes on a point a little above the head
        # 4 fingers interlocked, palms up; 8 arms stretched
        L = L + lace(s, [0.0, None, None])
        for S, x in (("L", 1.0), ("R", -1.0)):
            L = L + s.along(s.n(f"{S}_palmface"), [0, 1.0, 0], w=20, cos=0.94) + s.ang(f"{S}_elbow_flex") ** 2 * 1.5e-3 + s.ang(f"{S}_knee_flex") ** 2 * 3e-3
        return L + even(s, 4, but=("thumb", "index", "middle", "ring", "pinky"))

    return dict(angles=dict(arm_flex=168, arm_abd=20, arm_rot=-60, clav_up=34, wrist_pron=75, wrist_flex=-88, ankle_point=28, toe_flex=-30, spine_flex=-3, neck_flex=-4), hands="lace", steps=700,
                limits=dict(wrist_flex=(-96, 80), clav_up=(-8, 42)), balance=True, cost=cost, guide=guide,
                contacts=[([f"{S}_toes"], "floor") for S in "LR"] + [([f"{S}_{f}_low"], [f"{'R' if S == 'L' else 'L'}_{g}" for g in (*F4, "palm")]) for S in "LR" for f in F4])  # fmt: skip


def lace(s, at, w=1.0, k=0.95, back=0.8):
    """fingers interlocked: a finger of one hand between two of the other, crossing at their first joints"""
    m = {(S, f): (s.j(f"{S}_hand_{f}_1") * (1 - k) + s.j(f"{S}_hand_{f}_2") * k) for S in "LR" for f in F4}
    L = 0
    for i in range(4):
        L = L + ((m["L", F4[i]] - m["R", F4[i]]).norm() - 0.016).square() * 900
        if i < 3:
            L = L + (m["R", F4[i]] - (m["L", F4[i]] + m["L", F4[i + 1]]) / 2).square().sum() * 900
            L = L + (m["L", F4[i + 1]] - (m["R", F4[i]] + m["R", F4[i + 1]]) / 2).square().sum() * 900
    for f in F4:  # the ends of the fingers rest on the back of the other hand
        for S, o in (("L", "R"), ("R", "L")):
            L = L + s.touch(f"{S}_{f}_pad", [f"{o}_palm"], w=back, share=0.6) + torch.relu((s.c(f"{S}_{f}_pad") - s.c(f"{o}_backhand")) @ s.n(f"{o}_palmface") + 0.006) * 40  # through to the back
    ax = sum(s.j(f"{S}_hand_index_1") - s.j(f"{S}_hand_pinky_1") for S in "LR").detach()
    ax = ax / ax.norm()
    for joint, gap in (("1", 0.008), ("2", 0.013), ("3", 0.012)):  # along the whole row left and right alternate: at the knuckles, the middle joints and the end joints
        row = torch.stack([s.j(f"{S}_hand_{f}_{joint}") @ ax for f in F4 for S in "LR"])
        L = L + torch.relu(gap - (row[:-1] - row[1:])).square().sum() * 12000 + torch.relu(gap - (row[:-1] - row[1:])).sum() * 12
    for S, o in (("L", "R"), ("R", "L")):  # the thumbs lie on the other hand, they do not stick out
        L = L + s.touch(f"{S}_thumb_pad", [f"{o}_thumb", f"{o}_index", f"{o}_palm"], w=1.2, share=0.6)
    for f in F4:  # the fingers fold down on the other hand, none stands out straight
        L = L + both(lambda S, x: (torch.relu(38 - s.ang(f"{S}_{f}_2")).square() + torch.relu(22 - s.ang(f"{S}_{f}_3")).square()) * 4e-3)
    c = sum(m.values()) / 8
    return (L + s.at(c, at, w=1)) * w


def eka_pada_pranamasana():
    def body(s):
        L = flat_foot(s, "L", -0.055, w=1.5)  # 1
        L = L + s.along(s.j("neck") - s.j("hips"), [0, 1.0, 0], w=10) + s.along(s.g("head")[:, 2], [0, 0, 1.0], w=4) + s.along(s.g("head")[:, 1], [0, 1.0, 0], w=4)  # 1 upright, 2
        L = L + s.ang("root_yaw") ** 2 * 3e-2 + (s.j("L_leg")[1] - s.j("R_leg")[1]).square() * 6000 + s.along(s.g("spine_3")[:, 2], [0, 0, 1.0], w=10) * 1.0 + s.ang("L_knee_flex") ** 2 * 6e-3 + (s.j("L_arm")[1] - s.j("R_arm")[1]).square() * 600
        L = L + s.along(s.j("R_knee") - s.j("R_leg"), [-0.88, -0.42, 0.20], w=eye(14))  # 4 the knee out to the side
        return L + s.along(s.j("R_toe_base") - s.j("R_foot"), [0.08, -1.0, 0.0], w=10) + s.along(s.n("R_midsole"), [1.0, 0, 0], w=3)

    def guide(s, u):
        c = s.j("spine_3")
        return body(s) + prayer_guide(s, s.j("L_arm")[1] - 0.03 if BOOK else c[1] + 0.05, c[2] + 0.19) + s.at(s.j("R_foot"), [s.j("L_leg")[0] - 0.125, s.j("L_leg")[1] - 0.18, s.j("L_leg")[2] + 0.02], w=14)

    def cost(s, u):
        # 3 the right sole on the inside of the left thigh; 4 the heel near the perineum
        L = body(s) + s.touch(["R_midsole", "R_heel"], ["L_thigh"], w=5, share=0.75) + s.touch("R_ball", ["L_thigh", "L_shin"], w=1.2, share=0.5)
        L = L + s.at(s.c("R_heel"), s.c("perineum"), w=14, tol=0.08) + s.at(s.c("R_midsole"), [None, None, (s.j("L_leg")[2] * 0.6 + s.j("L_knee")[2] * 0.4) + 0.01], w=2)
        c = s.j("spine_3")  # 5 hands in prayer position in front of the chest
        return L + prayer(s, s.j("L_arm")[1] - 0.03 if BOOK else c[1] + 0.05, c[2] + 0.18) + both(lambda S, x: s.at(s.j(f"{S}_elbow"), [x * 0.27, None, None], w=0 if BOOK else 0.5)) + even(s, 0.3, but=("hip", "knee", "ankle", "toe"))

    return dict(angles=dict(R_hip_flex=25, R_hip_abd=62, R_hip_rot=78, R_knee_flex=147, R_ankle_point=25, R_ankle_inv=20, arm_flex=46, arm_abd=26, arm_rot=-62, elbow_flex=102, wrist_flex=-72, wrist_pron=50), hands="straight", steps=700,
                limits=dict(wrist_flex=(-96, 80), R_hip_rot=(-35, 88), R_ankle_inv=(-25, 40), R_hip_abd=(-20, 68), R_knee_rot=(-15, 20), knee_flex=(-3, 149)), starts=[{}, dict(R_hip_flex=60, R_hip_abd=50, R_hip_rot=60), dict(R_hip_flex=5, R_hip_abd=66, R_hip_rot=30)], stiff=STRAIGHT, apart=True, balance=True, cost=cost, guide=guide,  # a leg turned out this far is the practised hip of this pose
                contacts=[(["R_midsole", "R_heel"], ["L_thigh"]), (["L_palmface"], ["R_palm"]), (["L_heel", "L_ball"], "floor")] + [([f"L_{f}_low"], [f"R_{f}"]) for f in F4])  # fmt: skip


def dhanurasana():
    def guide(s, u):
        L = body(s)
        for S, x in (("L", 1.0), ("R", -1.0)):
            f, p = s.g(f"{S}_knee"), s.j(f"{S}_foot") + (s.j(f"{S}_knee") - s.j(f"{S}_foot")) * 0.15
            r, t = f[:, 0] * x * 0.45 - f[:, 2] * 0.89, f[:, 0] * x * 0.89 + f[:, 2] * 0.45  # from behind and outside
            L = L + s.at(s.c(f"{S}_palmface"), p + r * 0.065, w=12) + s.along(s.n(f"{S}_palmface"), -r, w=15) + s.along(hand(s, S), t, w=15) + s.at(s.c(f"{S}_thumb_pad"), p - f[:, 0] * x * 0.06, w=10)
        return L

    def body(s):
        L = s.floor("belly", w=1.5, share=0.5)  # 9: the belly carries the body
        L = L + both(lambda S, x: s.ang(f"{S}_elbow_flex") ** 2 * 2e-3)  # 3 hands round the ankles, 8 arms straight
        L = L + both(lambda S, x: s.at(s.j(f"{S}_knee"), [x * 0.13, None if BOOK else 0.27, None], w=0.7))  # 7 thighs lifted; P
        L = L + s.at(s.j("L_foot") - s.j("R_foot"), [0.20, None, None], w=0.5)
        L = L + s.along(s.g("head")[:, 2], [0, 0.55, 0.85], w=eye(3)) + torch.relu(0.36 - s.j("neck")[1]) * 10  # 7 chest and head lifted, 9 the head tilted back
        return L + even(s)

    def cost(s, u):
        return body(s) + both(lambda S, x: s.grasp(S, f"{S}_ankle", low=0.065, w=2.5, palm=(0.45, -0.89), pads=(0.75, 0.66), thumb=(-1.0, 0.0)) + sum((torch.relu(35 - s.ang(f"{S}_{f}_1")) ** 2 + torch.relu(35 - s.ang(f"{S}_{f}_2")) ** 2) * 3e-3 for f in F4))  # 3; KA: the thumb round the inside of the ankle, the fingers round the outside

    return dict(angles=dict(root_pitch=84, spine_flex=-58, neck_flex=-56, hip_flex=-34, hip_abd=10, knee_flex=84, ankle_point=32, arm_flex=-66, arm_abd=14, clav_fwd=-16), hands="grip", steps=700, stiff=dict(ankle_point=3),
                starts=[dict(arm_rot=q, wrist_pron=p) for q in (-55, 0, 60) for p in (-70, 0, 70)], guide_steps=200, limits=dict(arm_flex=(-80, 180), clav_fwd=(-25, 25), elbow_flex=(0, 25)), sink=0.012, balance=True, cost=cost, guide=guide,  # the legs pull the arms back: past the active 50 degrees
                contacts=[(["belly"], "floor")] + [([f"{S}_{p}"], [f"{S}_shin", f"{S}_foot"]) for S in "LR" for p in ("palmface", *(f"{f}_low" for f in F4), "thumb_pad")])  # fmt: skip


def grounded_hand(s, S, w=1.0):
    """the palm and all fingers flat on the floor"""
    return s.floor(f"{S}_palmface", w=w, share=0.5) + sum(s.floor(f"{S}_{f}_pad", w=w * 0.6, share=0.6) for f in F4) + s.floor(f"{S}_thumb_pad", w=w * 0.3, share=0.3)


def mudra(s, S, w=1.0):
    """the tip of the index finger and the thumb together, the other three fingers straight"""
    from still import AT

    L = s.at(s.c(f"{S}_index_pad"), s.c(f"{S}_thumb_pad"), w=2.5, tol=0.004)
    return (L + sum(s.a[AT[f"{S}_{f}_{k}"]] ** 2 for f in F4[1:] for k in "123") * 1e-3) * w


def upright(s, w=8.0):
    return s.along(s.j("neck") - s.j("hips"), [0, 1.0, 0], w=w)


def gaze(s, d, w=3.0):
    return s.along(s.g("head")[:, 2], d, w=w)


def limb(s, a, b, d, w=3.0):
    return s.along(s.j(b) - s.j(a), d, w=w)


def straight(s, *n, w=1.0):
    return sum(s.ang(k) ** 2 for k in n) * 4e-3 * w


KNEES, ELBOWS = ("L_knee_flex", "R_knee_flex"), ("L_elbow_flex", "R_elbow_flex")


def sarvangasana():
    def body(s):
        L = s.along(s.j("hips") - s.j("neck"), [0, 1.0, -0.04], w=10) + both(lambda S, x: limb(s, f"{S}_leg", f"{S}_foot", [0, 1.0, 0], w=8))  # 9, 13: trunk and legs one vertical line
        L = L + straight(s, *KNEES) + s.at(s.j("L_foot") - s.j("R_foot"), [0.095, None, 0.0], w=2)  # 13 the legs together
        L = L + s.floor("shoulders_back", w=1.5, share=0.3) + s.floor("head_back", w=1.5, share=0.4) + both(lambda S, x: s.floor(f"{S}_elbow_back", w=1.5, share=0.3))  # 14 shoulders, nape, back of the head
        L = L + gaze(s, [0, 1.0, 0.05], w=3) + both(lambda S, x: s.at(s.j(f"{S}_elbow"), [x * 0.185, None, None], w=2))  # 11 elbows as wide as the shoulders
        return L + even(s)

    def guide(s, u):
        b = s.c("ribs_back")
        return body(s) + both(lambda S, x: s.at(s.c(f"{S}_palmface"), [x * 0.085, b[1] - 0.0, b[2] + 0.02], w=4) + s.along(s.n(f"{S}_palmface"), [0, 0.0, -1.0], w=3) + s.along(hand(s, S), [-x * 0.35, 1.0, 0], w=2))

    def cost(s, u):
        L = body(s) + s.at(s.c("chin"), s.c("chest"), w=0.7, tol=0.06)  # 12 the chest against the chin
        # 10 the hands behind the ribs, a little away from the spine
        b = s.c("ribs_back")
        return L + both(lambda S, x: s.touch(f"{S}_palmface", ["trunk"], w=3, share=0.8) + sum(s.touch(f"{S}_{f}_low", ["trunk"], w=1.0, share=0.85) for f in F4) + s.touch(f"{S}_thumb_pad", ["trunk"], w=0.6, share=0.6)
                        + s.at(s.c(f"{S}_palmface"), [x * 0.085, b[1], None], w=1.5, tol=0.015) + s.along(hand(s, S), [-x * 0.35, 1.0, 0], w=1))  # fmt: skip

    return dict(angles=dict(root_pitch=-180, spine_flex=18, neck_flex=66, hip_flex=2, ankle_point=25, arm_flex=-62, arm_abd=8, elbow_flex=112, wrist_flex=-35, wrist_pron=20), hands="flat", steps=700, sink=0.012,
                limits=dict(neck_flex=(-60, 82), arm_flex=(-85, 180), clav_fwd=(-28, 25)), balance=True, cost=cost, guide=guide,  # the weight of the body bends the neck; the arms lie behind the back under load
                contacts=[([f"{S}_{p}"], ["trunk"]) for S in "LR" for p in ("palmface", *(f"{f}_low" for f in F4), "thumb_pad")] + [(["shoulders_back"], "floor"), (["head_back"], "floor"), (["L_elbow_back"], "floor"), (["R_elbow_back"], "floor")])  # fmt: skip


def bhujangasana():
    def body(s):
        L = s.floor("pubis", w=8, share=0.5) + both(lambda S, x: s.floor(f"{S}_instep", w=1.2, share=0.3) + s.floor(f"{S}_kneecap", w=1.5, share=0.3))  # 13 pubic bone down, 1 soles up
        L = L + straight(s, *KNEES, w=2) + both(lambda S, x: s.at(s.j(f"{S}_foot"), [x * 0.055, None, None], w=2) + s.at(s.j(f"{S}_toe_base"), [x * 0.05, None, None], w=1))  # 1 legs straight, feet together
        L = L + gaze(s, [0, 0.62, 0.78], w=eye(3)) + s.along(s.j("neck") - s.j("spine_1"), [0, 0.93, 0.36], w=eye(6)) + s.floor("belly", w=0.4, share=0.15, y=0.02)  # 7, 8, 13
        return L + even(s) + straight(s, *ELBOWS, w=eye(0.5))

    def hands(s):
        return both(lambda S, x: s.at(s.j(f"{S}_hand_middle_1"), [x * 0.21, None, s.j("neck")[2] + (0.26 if BOOK else 0.13)], w=2, tol=0.05 if BOOK else 0.02) + s.along(hand(s, S) * torch.tensor([1.0, 0, 1.0]), [0, 0, 1.0], w=3) + s.along(s.n(f"{S}_palmface"), [0, -1.0, 0], w=3))  # 2

    def guide(s, u):
        return body(s) + hands(s) + both(lambda S, x: s.at(s.c(f"{S}_palmface"), [None, 0.01, None], w=4))

    def cost(s, u):
        return body(s) + hands(s) * 0.6 + both(lambda S, x: grounded_hand(s, S, 1.5) + torch.relu(x * s.j(f"{S}_elbow")[0] - 0.24) * 20)  # 2 palms flat, 3 elbows close

    return dict(angles=dict(root_pitch=76, spine_flex=-58, neck_flex=-52, hip_flex=-20, ankle_point=48, arm_flex=45, arm_abd=8, elbow_flex=12, wrist_flex=-80, wrist_pron=85), hands="flat", steps=600, sink=0.01, cost=cost, guide=guide,
                limits=dict(ankle_point=(-32, 62), clav_up=(-10, 38), spine_flex=(-68, 80)), contacts=[([f"{S}_{p}"], "floor") for S in "LR" for p in ("palmface", *(f"{f}_pad" for f in F4), "instep")] + [(["pubis"], "floor")])  # fmt: skip


def paschimottanasana():
    def body(s):
        L = s.floor("seat", w=2.5, share=0.3) + both(lambda S, x: s.floor(f"{S}_leg_back", w=3, share=0.45) + s.at(s.j(f"{S}_knee"), [x * 0.075, None, None], w=3) + s.at(s.j(f"{S}_foot"), [x * 0.055, None, None], w=2)) + straight(s, *KNEES, w=2)  # 1, 9 legs straight on the floor
        L = L + both(lambda S, x: limb(s, f"{S}_foot", f"{S}_toe_base", [0, 0.97, 0.25], w=2) + limb(s, f"{S}_leg", f"{S}_foot", [0, 0, 1.0], w=5))
        return L + even(s) + both(lambda S, x: s.at(s.j(f"{S}_elbow"), [x * 0.24, 0.07, None], w=1.0))  # P: elbows down beside the shins

    def guide(s, u):
        return body(s) + both(lambda S, x: s.at(s.c(f"{S}_palmface"), s.j(f"{S}_toe_base") + torch.tensor([x * 0.05, 0.03, -0.0]), w=3) + s.along(s.n(f"{S}_palmface"), [-x, 0, 0], w=3)) + s.at(s.c("forehead"), (s.j("L_knee") + s.j("R_knee")) / 2 + torch.tensor([0, 0.09, 0.03]), w=4)

    def cost(s, u):
        L = body(s) + s.touch("forehead", ["L_shin", "R_shin", "L_thigh", "R_thigh"], w=1.5, share=0.3) + s.at(s.c("forehead"), [0, None, s.j("L_knee")[2] + 0.02], w=1.0, tol=0.05)  # 10
        for S, x in (("L", 1.0), ("R", -1.0)):  # 5 the big toes held with fingers and thumbs
            t = s.c(f"{S}_bigtoe")
            L = L + s.at(s.c(f"{S}_index_pad", f"{S}_middle_pad"), t, w=2, tol=0.015) + s.touch([f"{S}_index_low", f"{S}_middle_low"], [f"{S}_foot"], w=1.5, share=0.6) + s.touch([f"{S}_ring_low", f"{S}_pinky_low"], [f"{S}_foot"], w=0.6, share=0.4)
            L = L + s.touch(f"{S}_thumb_pad", [f"{S}_foot"], w=1.5, share=0.7) + s.at(s.c(f"{S}_thumb_pad"), t, w=1, tol=0.03) + torch.relu((s.c(f"{S}_thumb_pad") - t) @ s.n(f"{S}_bigtoe") + 0.01) * 20
        return L

    return dict(angles=dict(root_pitch=36, hip_flex=126, spine_flex=66, neck_flex=22, ankle_point=2, arm_flex=120, arm_abd=30, elbow_flex=60, wrist_pron=10, clav_fwd=15), hands="grip", steps=700, sink=0.015, cost=cost, guide=guide,
                contacts=[(["forehead"], ["L_shin", "R_shin", "L_thigh", "R_thigh"]), (["seat"], "floor"), (["L_leg_back"], "floor"), (["R_leg_back"], "floor")] + [([f"{S}_{p}"], [f"{S}_foot"]) for S in "LR" for p in ("index_pad", "middle_pad", "thumb_pad")])  # fmt: skip


def trikonasana():
    def body(s):
        L = flat_foot(s, "L", 0.42 if BOOK else 0.54, 0.0, yaw=35 if BOOK else 8, w=4) + flat_foot(s, "R", -0.42 if BOOK else -0.54, 0.0, yaw=-82 if BOOK else -86, w=4)  # 1 feet wide apart, 2 the right foot turned to the right
        L = L + s.along(s.j("neck") - s.j("hips"), [-1.0, 0.12, 0.0], w=eye(5)) + s.at(s.j("hips"), [0.12, None, None], w=eye(3), tol=0.03) + s.along(s.g("spine_3")[:, 2], [0, 0.05, 1.0], w=15) + s.along(s.g("hips")[:, 2], [0, 0, 1.0], w=20)  # 4 to the right, never forward
        L = L + straight(s, "L_knee_flex", *ELBOWS) + torch.relu((s.ang("R_knee_flex") - 18).abs() - 4) ** 2 * 25e-2 + s.ang("spine_flex") ** 2 * 1e-2  # 5
        L = L + (s.j("R_knee")[2] - s.j("R_foot")[2]).square() * 12000 + s.along(s.n("R_kneecap") * torch.tensor([1.0, 0, 1.0]), [-1.0, 0, 0], w=8)  # 2, 5: the knee bends the way the foot points
        up = s.j("L_hand") - s.j("R_hand")
        L = L + s.along(up, [0, 1.0, 0], w=8) + limb(s, "L_arm", "L_hand", [0, 1.0, 0], w=4) + s.along(s.n("L_palmface"), [0, 0, 1.0], w=3) + s.along(hand(s, "L"), [0, 1.0, 0], w=2)  # 3, 6 the arms one line; 7 the left palm to the front
        return L + gaze(s, [0.0, 0.9, 0.42], w=3)  # 8 looks up at the left hand

    def guide(s, u):
        return body(s) + s.at(s.c("R_middle_pad"), s.c("R_instep") + torch.tensor([0, 0.01, 0.0]), w=3) + limb(s, "R_arm", "R_hand", [0, -1.0, 0], w=2)

    def cost(s, u):
        return body(s) + sum(s.touch(f"R_{f}_pad", ["R_foot"], w=8.0, share=0.7) for f in F4) + s.at(s.c("R_middle_pad"), s.c("R_instep"), w=1.0, tol=0.03)  # 6 the right hand on the right foot

    return dict(angles=dict(root_roll=40, spine_side=-36, neck_twist=50, L_hip_abd=-14, L_ankle_inv=-26, R_ankle_point=25, R_hip_abd=86, R_arm_rot=-30, R_hip_rot=80, R_knee_flex=14, arm_abd=90, wrist_pron=0), hands="straight", steps=700, balance=True, cost=cost, guide=guide,
                start_x=0.12, guide_balance=False,  # one foot off the floor would make the other the only support and pull the body there
                
                limits=dict(L_ankle_inv=(-34, 30), ankle_point=(-32, 50), R_hip_abd=(-20, 92), R_hip_rot=(-35, 88), neck_twist=(-80, 80), spine_side=(-38, 38), L_hip_abd=(-35, 45)), stiff={k: v for k, v in STRAIGHT.items() if k[0] == "L"},
                contacts=[([f"R_{f}_pad"], ["R_foot"]) for f in F4] + [([f"{S}_heel", f"{S}_ball"], "floor") for S in "LR"])  # fmt: skip


def padmasana():
    def body(s):
        L = s.floor("seat", w=8, share=0.3) + upright(s, 10) + gaze(s, [0, -0.03, 1.0], w=4) + s.along(s.g("head")[:, 1], [0, 1.0, 0], w=4)  # 6
        L = L + both(lambda S, x: s.at(s.j(f"{S}_knee"), [x * 0.29, 0.068, 0.33], w=4) + (s.j(f"{S}_arm")[1] - s.j("neck")[1] + 0.03).square() * 300)  # 5 knees down, 8 shoulders low
        return L + s.ang("root_yaw") ** 2 * 2e-2 + s.ang("root_roll") ** 2 * 2e-2 + s.ang("spine_flex") ** 2 * 3e-3 + s.ang("root_pitch") ** 2 * 5e-3

    def guide(s, u):
        L = body(s) + s.at(s.j("L_foot"), [-0.05, 0.165, 0.14], w=7) + s.at(s.j("R_foot"), [0.05, 0.22, 0.14], w=7)
        L = L + s.at(s.j("L_toe_base"), [-0.17, None, 0.13], w=1, tol=0.02) + s.at(s.j("R_toe_base"), [0.17, None, 0.13], w=1, tol=0.02) + s.along(s.n("L_midsole"), [0, 0.8, -0.6], w=5) + s.along(s.n("R_midsole"), [0, 0.8, -0.6], w=5)
        return L + both(lambda S, x: s.at(s.c(f"{S}_palmface"), s.j(f"{S}_knee") + torch.tensor([0, 0.085, -0.03]), w=3) + s.along(s.n(f"{S}_palmface"), [0, -1.0, 0], w=3))

    def cost(s, u):
        L = body(s) + s.touch("L_instep", ["R_thigh"], w=3, share=0.4) + s.touch("R_instep", ["L_thigh"], w=7, share=0.4)  # 2, 4 each foot on the opposite thigh
        L = L + s.along(s.n("L_midsole"), [0, 0.8, -0.6], w=4) + s.along(s.n("R_midsole"), [0, 0.8, -0.6], w=4)  # 3 the soles up, the heels near the pubic bone
        L = L + s.at(s.c("L_heel"), [-0.01, None, 0.13], w=8, tol=0.02) + s.at(s.c("R_heel"), [0.02, None, 0.13], w=8, tol=0.02)
        for S, x in (("L", 1.0), ("R", -1.0)):  # 7 the hands on the knees in chin or jnana mudra
            L = L + s.at(s.c(f"{S}_palmface"), [s.j(f"{S}_knee")[0], None, s.j(f"{S}_knee")[2] - 0.03], w=1.0, tol=0.015) + s.touch([f"{S}_palmface"], [f"{S}_thigh", f"{S}_shin"], w=1.5, share=0.4) + s.touch([f"{S}_{f}_low" for f in F4[1:]], [f"{S}_thigh", f"{S}_shin"], w=0.8, share=0.4) + mudra(s, S)
        return L + even(s, 0.4, but=("hip", "knee", "ankle", "toe"))

    return dict(angles=dict(root_pitch=0, hip_flex=82, hip_abd=44, hip_rot=98, knee_flex=148, knee_rot=20, ankle_point=40, ankle_inv=35, spine_flex=2, arm_flex=26, arm_abd=18, elbow_flex=35, wrist_pron=60), hands="chin", steps=900, guide_steps=450, guide_balance=False,  sink=0.018, balance=True, cost=cost, guide=guide,
                limits=dict(hip_rot=(-35, 118), hip_abd=(-20, 62), knee_flex=(-3, 156), knee_rot=(0, 32), ankle_inv=(5, 48), ankle_point=(-32, 66), toe_flex=(-6, 6)),  # the lotus needs hips opened further than an ordinary person's
                contacts=[(["L_instep"], ["R_thigh"]), (["R_instep"], ["L_thigh", "L_shin"]), (["seat"], "floor")] + [([f"{S}_palmface"], [f"{S}_thigh", f"{S}_shin"]) for S in "LR"] + [([f"{S}_index_pad"], [f"{S}_thumb"]) for S in "LR"])  # fmt: skip


def sirsasana():
    def body(s):
        L = s.along(s.j("hips") - s.j("neck"), [0, 1.0, 0], w=10) + both(lambda S, x: limb(s, f"{S}_leg", f"{S}_foot", [0, 1.0, 0], w=8)) + straight(s, *KNEES)  # 27 one straight line
        L = L + s.at(s.j("L_foot") - s.j("R_foot"), [0.095, None, 0.0], w=2) + s.floor("crown", w=2, share=0.4) + s.along(s.g("head")[:, 1], [0, -1.0, 0], w=5)  # 5 the crown on the floor
        L = L + both(lambda S, x: s.floor(f"{S}_elbow_back", w=1.5, share=0.3) + s.at(s.j(f"{S}_elbow"), [x * 0.185, 0.045, None], w=2) + s.at(s.j(f"{S}_hand"), [None, 0.045, None], w=1.5))  # 3 forearms down, 4 the triangle
        return L + even(s, 0.6, but=("thumb", *F4))

    def guide(s, u):
        h = s.c("head_back")
        return body(s) + both(lambda S, x: s.at(s.j(f"{S}_hand"), [x * 0.085, 0.045, h[2] - 0.03], w=4) + s.at(s.j(f"{S}_hand_middle_1"), [x * 0.035, 0.05, h[2] + 0.035], w=4) + s.along(s.n(f"{S}_palmface"), [-x * 0.6, 0, -0.8], w=4))

    def cost(s, u):
        w, c = s.com(), s.c("crown")
        L = body(s) + (0 if FREE else ((w - c)[[0, 2]].square().sum() * 9000))  # KA: the weight stands over the crown; the text puts it on head and arms
        L = L + lace(s, [0.0, None, None], k=0.6) + both(lambda S, x: s.touch(f"{S}_palmface", ["head"], w=1.5, share=0.5))  # 3, 6 fingers interlocked, the hands wrapped round the head
        return L + both(lambda S, x: s.floor(f"{S}_pinky_low", w=0.5, share=0.2))

    return dict(angles=dict(root_pitch=180, arm_flex=150, arm_abd=10, elbow_flex=105, clav_up=36, wrist_flex=20, wrist_pron=0, ankle_point=22, neck_flex=0), hands="clasp", steps=800, sink=0.006, balance=True, cost=cost, guide=guide, limits=dict(clav_up=(-8, 42)),
                contacts=[(["crown"], "floor"), (["L_elbow_back"], "floor"), (["R_elbow_back"], "floor")] + [([f"{S}_palmface"], ["head"]) for S in "LR"] + [([f"{S}_{f}_low"], [f"{'R' if S == 'L' else 'L'}_{g}" for g in (*F4, "palm")]) for S in "LR" for f in F4])  # fmt: skip


def baka_dhyanasana():
    def body(s):
        L = both(lambda S, x: s.at(s.j(f"{S}_hand_middle_1"), [x * 0.17, None, 0.05], w=2) + s.along(hand(s, S) * torch.tensor([1.0, 0, 1.0]), [0, 0, 1.0], w=3) + s.along(s.n(f"{S}_palmface"), [0, -1.0, 0], w=3))  # 2 hands flat, fingers to the front
        L = L + s.at(s.j("L_foot") - s.j("R_foot"), [0.075, 0.0, 0.0], w=2) + both(lambda S, x: limb(s, f"{S}_knee", f"{S}_foot", [-x * 0.40, -0.10, -0.90], w=eye(8)) + torch.relu(0.26 - s.c(f"{S}_toes")[1]) * 60 + torch.relu(0.40 - s.j(f"{S}_knee")[1]) * 40) + torch.relu(0.54 - s.j("hips")[1]) * eye(40)  # 5 feet off the floor, 7 together
        L = L + both(lambda S, x: (s.ang(f"{S}_elbow_flex") - (45 if BOOK else 28)) ** 2 * 3e-3)  # 3 the elbows slightly bent
        return L + gaze(s, [0, -0.25, 0.97], w=eye(3)) + s.along(s.j("neck") - s.j("hips"), [0, -0.14, 1.0], w=eye(14)) + even(s)  # 8; P: the trunk nearly level

    def guide(s, u):
        return body(s) + both(lambda S, x: s.at(s.c(f"{S}_palmface"), [None, 0.01, None], w=4) + s.at(s.j(f"{S}_knee"), s.j(f"{S}_arm") * (0.8 if BOOK else 0.55) + s.j(f"{S}_elbow") * (0.2 if BOOK else 0.45) + torch.tensor([x * 0.09, 0.02, -0.02]), w=4) + s.at(s.j(f"{S}_foot"), [x * 0.04, None, None], w=1.5))

    def cost(s, u):
        L = body(s) + both(lambda S, x: grounded_hand(s, S, 1.5))
        # 4, 6 the inside of the knees on the outside of the upper arms, near the armpits
        return L + both(lambda S, x: s.touch(f"{S}_knee_in", [f"{S}_upperarm"], w=2.5, share=0.35) + s.at(s.c(f"{S}_knee_in"), s.j(f"{S}_arm") * (0.8 if BOOK else 0.65) + s.j(f"{S}_elbow") * (0.2 if BOOK else 0.35), w=2, tol=0.055))

    return dict(angles=dict(root_pitch=92, spine_flex=35, neck_flex=-52, hip_flex=128, hip_abd=32, hip_rot=20, knee_flex=132, ankle_point=25, arm_flex=88, arm_abd=8, elbow_flex=28, wrist_flex=-80, wrist_pron=80, clav_fwd=15), hands="flat", steps=800, balance=True, cost=cost, guide=guide, **(dict(starts=[dict(spine_flex=12, root_pitch=104, hip_flex=146, arm_flex=62, elbow_flex=45, neck_flex=-50)], limits=dict(hip_flex=(-38, 150)), stiff=dict(spine_flex=4, hip_flex=2)) if BOOK else {}),
                contacts=[([f"{S}_{p}"], "floor") for S in "LR" for p in ("palmface", *(f"{f}_pad" for f in F4))] + [([f"{S}_knee_in"], [f"{S}_upperarm"]) for S in "LR"])  # fmt: skip


def bakasana():
    def body(s):
        L = flat_foot(s, "R", -0.03, 0.0, w=1.5) + straight(s, *KNEES, w=2)  # 3 the weight on the right foot; 5 both legs straight
        L = L + limb(s, "L_leg", "L_foot", [0, 0.68, -0.73], w=eye(6)) + s.along(s.j("neck") - s.j("hips"), [0, -0.70, 0.72], w=eye(5))  # 4 the left leg up behind; P
        L = L + s.ang("root_yaw") ** 2 * 2e-2 + s.ang("root_roll") ** 2 * 1e-2 + straight(s, *ELBOWS, w=eye(1.0)) + s.along(s.g("head")[:, 1], [0, -0.95, 0.1], w=eye(2))  # 4 the forehead towards the knee
        return L + s.ang("neck_twist") ** 2 * 1e-2 + s.ang("neck_side") ** 2 * 1e-2

    def guide(s, u):
        t = s.j("R_toe_base")
        return body(s) + both(lambda S, x: s.at(s.c(f"{S}_middle_pad"), t + torch.tensor([x * 0.045, 0.02, 0.05]), w=3) + s.along(s.n(f"{S}_palmface"), [-x, 0, -0.4], w=2) + s.along(hand(s, S), [0, -1.0, 0], w=2))

    def cost(s, u):  # 3 the toes of the right foot touched with both hands
        t = s.j("R_toe_base") + torch.tensor([0, 0, 0.035])
        L = body(s)
        for S, x in (("L", 1.0), ("R", -1.0)):  # the hand over its side of the toes: the fingers round the edge of the foot, the thumb on top
            L = L + s.at(s.c(f"{S}_middle_pad"), t + torch.tensor([x * 0.05, 0.0, 0.0]), w=1.5, tol=0.008) + sum(s.touch(f"{S}_{f}_low", ["R_foot"], w=0.8, share=0.4) + s.touch(f"{S}_{f}_pad", ["R_foot"], w=1.0, share=0.7) for f in F4)
            L = L + s.touch(f"{S}_thumb_pad", ["R_foot"], w=1.5, share=0.7) + s.at(s.c(f"{S}_thumb_pad"), t + torch.tensor([x * 0.015, 0.03, -0.01]), w=0.8, tol=0.02) + s.along(s.n(f"{S}_palmface"), [-x, -0.5, -0.2], w=1.5) + s.along(hand(s, S), [0, -1.0, 0.1], w=1)
        return L

    return dict(angles=dict(root_pitch=112, spine_flex=28, neck_flex=16, R_hip_flex=112, L_hip_flex=-20, arm_flex=95, clav_fwd=12, L_ankle_point=35), hands="grip", steps=700, balance=True, cost=cost, guide=guide,
                contacts=[([f"{S}_{f}_pad"], ["R_foot"]) for S in "LR" for f in F4] + [(["R_heel", "R_ball"], "floor")])  # fmt: skip


def natarajasana():
    def body(s):
        L = flat_foot(s, "L", 0.03, 0.0, w=1.5) + straight(s, "L_knee_flex", "L_elbow_flex", w=2)  # 1
        L = L + s.along(s.j("neck") - s.j("hips"), [0, 0.86, 0.50], w=eye(5)) + s.ang("root_yaw") ** 2 * 2e-2 + s.ang("root_roll") ** 2 * 1e-2 + s.ang("spine_twist") ** 2 * 3e-3  # 5 the hip does not turn
        L = L + limb(s, "R_leg", "R_knee", [-0.05, 0.12, -1.0], w=eye(4)) + limb(s, "R_knee", "R_foot", [0.05, 0.92, 0.35], w=eye(4))  # 3, 5 the leg raised straight behind; P
        L = L + limb(s, "L_arm", "L_hand", [0.0, 0.52, 0.85], w=eye(5)) + s.along(s.n("L_palmface"), [0, -0.85, 0.52], w=2)  # 6 the left arm up and forward
        return L + gaze(s, [0.05, 0.25, 0.97], w=eye(3)) + limb(s, "R_arm", "R_elbow", [-0.12, 1.0, 0.0], w=4)  # 7; 3 the elbow points up

    def guide(s, u):
        t = s.c("R_bigtoe")
        return body(s) + s.at(s.c("R_index_pad"), t, w=4) + s.along(s.n("R_palmface"), s.n("R_bigtoe") * -1.0, w=1)

    def cost(s, u):
        t = s.c("R_bigtoe")  # 2 the right big toe held
        L = body(s) + mudra(s, "L") + s.at(s.c("R_index_pad", "R_middle_pad"), t, w=2, tol=0.012) + s.touch(["R_index_pad", "R_middle_pad"], ["R_foot"], w=2, share=0.7) + s.touch(["R_index_low", "R_middle_low"], ["R_foot"], w=0.8, share=0.4)
        return L + s.touch("R_thumb_pad", ["R_foot"], w=2, share=0.7) + s.at(s.c("R_thumb_pad"), t, w=1, tol=0.03) + torch.relu((s.c("R_thumb_pad") - t) @ s.n("R_bigtoe") + 0.01) * 20

    return dict(angles=dict(root_pitch=38, spine_flex=-52, neck_flex=-20, L_hip_flex=38, R_hip_flex=-36, R_knee_flex=88, R_ankle_point=30, L_arm_flex=125, R_arm_flex=165, R_arm_rot=20, R_elbow_flex=105, L_wrist_pron=30), hands=("chin", "grip"), steps=900, balance=True, cost=cost, guide=guide,
                limits=dict(R_hip_flex=(-55, 148), R_knee_flex=(-3, 150), R_arm_flex=(-50, 190), spine_flex=(-68, 80)),  # the full bow needs a very supple hip and back
                contacts=[(["R_index_pad"], ["R_foot"]), (["R_middle_pad"], ["R_foot"]), (["R_thumb_pad"], ["R_foot"]), (["L_index_pad"], ["L_thumb"]), (["L_heel", "L_ball"], "floor")])  # fmt: skip


def tandavasana():
    def body(s):
        L = flat_foot(s, "R", -0.02, 0.0, yaw=-60 if BOOK else 0, w=1.5) + ((s.ang("R_knee_flex") - 34) ** 2 * 3e-2 if BOOK else (s.ang("R_knee_flex") - 24) ** 2 * 4e-3) + upright(s, eye(6))  # 3 the right knee slightly bent
        L = L + limb(s, "L_leg", "L_knee", [-0.62, 0.0, 0.78], w=6 if not BOOK else 2) + limb(s, "L_knee", "L_foot", [-0.40, -0.91, 0.10], w=eye(5)) + s.along(s.j("L_toe_base") - s.j("L_foot"), [-0.45, -0.75, 0.5], w=eye(2))  # 2 thigh level across the body
        L = L + limb(s, "L_arm", "L_hand", [-0.62, -0.05, 0.78], w=6 if not BOOK else 2) + s.along(s.n("L_palmface"), [0, -1.0, 0], w=4) + ((s.ang("L_elbow_flex") - 22) ** 2 * eye(1e-2) + s.along(hand(s, "L"), [-0.55, -0.62, 0.56], w=4))  # 4 the left arm in line with the thigh, palm down
        L = L + limb(s, "R_elbow", "R_hand", [0, 1.0, 0], w=6) + s.along(s.n("R_palmface"), [0, 0, 1.0], w=4) + s.along(hand(s, "R"), [0, 1.0, 0], w=3)  # 5 forearm vertical, palm to the front
        L = L + s.at(s.j("R_elbow"), s.j("L_hand") + torch.tensor([-0.03, 0.075, -0.085]), w=2, tol=0.015)  # 6 the elbow just behind the left wrist
        if BOOK:  # 4 the arm over the thigh, seen from above
            flat = torch.tensor([1.0, 0, 1.0])
            L = L + s.along((s.j("L_hand") - s.j("L_arm")) * flat, ((s.j("L_knee") - s.j("L_leg")) * flat).detach(), w=20, cos=0.99)
        return L + gaze(s, [0, 0, 1.0], w=30 if BOOK else 4) + s.along(s.g("head")[:, 1], [0, 1.0, 0], w=4) + s.along(s.g("hips")[:, 2], [-0.2, 0, 1.0], w=eye(2))

    def cost(s, u):
        return body(s) + mudra(s, "R")  # 7

    return dict(angles=dict(root_yaw=-10, R_knee_flex=24, R_hip_flex=14, L_hip_flex=92, L_hip_abd=-14, L_knee_flex=88, L_ankle_point=20, L_arm_flex=85, L_arm_abd=-28, L_elbow_flex=22, L_hip_rot=15, L_wrist_pron=60, R_arm_flex=55, R_arm_abd=20, R_elbow_flex=120), hands=("relaxed", "chin"), steps=700, balance=True, cost=cost, guide=lambda s, u: body(s),
                limits=dict(L_hip_abd=(-32, 45), L_arm_abd=(-45, 180)), contacts=[(["R_heel", "R_ball"], "floor"), (["R_index_pad"], ["R_thumb"])])  # fmt: skip


def parvatasana():
    def body(s):
        L = both(lambda S, x: s.floor(f"{S}_ball", w=1.5, share=0.6) + s.floor(f"{S}_toes", w=1.5, share=0.6) + s.floor(f"{S}_heel", w=1.5, share=0.5) + s.at(s.j(f"{S}_toe_base"), [x * 0.055, None, 0.0], w=2) + limb(s, f"{S}_foot", f"{S}_toe_base", [0, -0.3, 1.0], w=2))  # 1, 3 the heels to the floor
        L = L + both(lambda S, x: s.at(s.j(f"{S}_hand_middle_1"), [x * 0.2, None, 1.17], w=2, tol=0.1 if BOOK else 0.0) + s.along(hand(s, S) * torch.tensor([1.0, 0, 1.0]), [0, 0, 1.0], w=3) + s.along(s.n(f"{S}_palmface"), [0, -1.0, 0], w=3))
        L = L + straight(s, *KNEES, *ELBOWS, w=2) + s.along(s.j("hips") - s.j("neck"), [0, 0.80, -0.60], w=eye(4))  # 2 back and legs two sides of a triangle, 3 straight
        return L + s.along(s.g("head")[:, 1], [0, -0.85, 0.5], w=eye(2)) + even(s)  # 2 the head between the arms

    return dict(angles=dict(root_pitch=128, hip_flex=92, neck_flex=8, arm_flex=172, arm_abd=8, clav_up=34, ankle_point=-28, wrist_pron=75, wrist_flex=-50), hands="flat", steps=600, balance=True, starts=[dict(arm_rot=q, wrist_pron=p) for q in (-55, 0, 60) for p in (-70, 0, 70)], guide_steps=150,  guide=lambda s, u: body(s), cost=lambda s, u: body(s) + both(lambda S, x: grounded_hand(s, S, 4)), stiff=STRAIGHT,
                limits=dict(ankle_point=(-38, 50), **{f"{f}_{k}": (-20, 8) for f in F4 for k in "123"}, **{f"{f}_spread": (-4, 4) for f in F4}), contacts=[([f"{S}_{p}"], "floor") for S in "LR" for p in ("palmface", *(f"{f}_pad" for f in F4), "heel", "ball")])  # fmt: skip


def druta_utkatasana():
    def body(s):
        L = both(lambda S, x: flat_foot(s, S, x * 0.055, 0.0, w=1.5) + s.at(s.j(f"{S}_knee"), [x * 0.06, None, None], w=2) + limb(s, f"{S}_arm", f"{S}_hand", [0, 1.0, 0.03], w=6))  # 5 feet and knees together, arms straight; 3 above the head
        L = L + (s.j("hips")[1] - 0.42).square() * 3000 + s.along(s.j("neck") - s.j("hips"), [0, 0.95, 0.30], w=5) + gaze(s, [0, 0, 1.0], w=4) + straight(s, *ELBOWS)  # 8 lowered by about half a metre
        return L + even(s)

    def guide(s, u):
        return body(s) + both(lambda S, x: s.at(s.c(f"{S}_palmface"), [x * 0.012, None, None], w=4) + s.along(s.n(f"{S}_palmface"), [-x, 0, 0], w=5) + s.along(hand(s, S), [0, 1.0, 0], w=5))

    return dict(angles=dict(root_pitch=22, hip_flex=112, knee_flex=118, ankle_point=-30, arm_flex=165, arm_abd=0, clav_up=34, spine_flex=4), hands="straight", stiff=STRAIGHT, apart=True, steps=700, balance=True, guide=guide, cost=lambda s, u: body(s) + prayer(s, 0, 0, tilt=0.0, at=False),
                limits=dict(clav_up=(-8, 42), ankle_point=(-38, 50)), contacts=[(["L_palmface"], ["R_palm"])] + [([f"L_{f}_low"], [f"R_{f}"]) for f in F4] + [([f"{S}_heel", f"{S}_ball"], "floor") for S in "LR"])  # fmt: skip


POSES = {f.__name__.replace("_", "-"): f for f in (tadasana, eka_pada_pranamasana, dhanurasana, padmasana, bhujangasana, trikonasana, paschimottanasana, sarvangasana, sirsasana,
                                                   baka_dhyanasana, bakasana, natarajasana, tandavasana, parvatasana, druta_utkatasana)}  # fmt: skip

ALIAS = {"vrikshasana": "eka-pada-pranamasana", "shirshasana": "sirsasana", "adho-mukha-svanasana": "parvatasana", "utkatasana": "druta-utkatasana", "ananda-tandava": "tandavasana", "virabhadrasana-2": "trial:virabhadrasana-2"}
PAGE = {
    "tadasana": dict(order=70, page=142, yaw=-70, panel="070-0.png", shows=(1, 3, 4, 6, 8, 9, 10), seen=["The feet are together, the arms stand close beside the ears."]),
    "eka-pada-pranamasana": dict(order=142, page=286, yaw=0, pitch=5, panel="142-0.png", shows=(1, 3, 4, 5), seen=["The right foot lies high on the thigh with the toes pointing down.", "The fingertips stand below the throat."]),
    "dhanurasana": dict(order=105, page=209, yaw=65, panel="105-0.png", shows=(3, 7, 8, 9), seen=["The knees and feet are a little apart."]),
    "padmasana": dict(order=47, page=98, yaw=0, pitch=10, panel="047-0.png", shows=(2, 3, 4, 5, 6, 7, 8, 9), seen=["The right foot lies uppermost.", "The palms rest on the knees, thumb and first finger make a ring."]),
    "bhujangasana": dict(order=99, page=198, yaw=-65, panel="099-0.png", shows=(1, 2, 3, 7, 8, 9, 11), seen=["The arms are straight."]),
    "trikonasana": dict(mat="x", order=79, page=155, field="rest", range=(1, 8), yaw=8, panel="079-0.png", crop=(0, 0, 0.53, 1), shows=(1, 2, 4, 5, 6, 7, 8), seen=["Variation 1.", "The trunk is nearly level, the arms stand upright."]),
    "paschimottanasana": dict(order=112, page=223, yaw=70, panel="112-0.png", shows=(1, 4, 5, 9, 10), seen=["The elbows rest beside the shins.", "The hands hold the front of the feet."]),
    "sarvangasana": dict(order=130, page=259, yaw=75, panel="130-0.png", shows=(8, 9, 10, 11, 12, 13), seen=[]),
    "sirsasana": dict(order=137, page=275, yaw=75, panel="137-5.png", crop=(0.05, 0, 1, 1), range=(3, 28), shows=(3, 4, 5, 6, 26, 27), seen=["Stage 6."]),
    "baka-dhyanasana": dict(order=157, page=310, yaw=65, panel="157-0.png", shows=(2, 3, 4, 5, 6, 7), seen=["The trunk is nearly level."]),
    "bakasana": dict(order=149, page=296, yaw=-80, panel="149-0.png", shows=(3, 4, 5), seen=["The leg behind and the trunk make one slanting line."]),
    "natarajasana": dict(order=147, page=293, yaw=-80, panel="147-0.png", shows=(1, 2, 3, 5, 6, 7), seen=["The raised thigh is level, the foot stands behind the head."]),
    "tandavasana": dict(order=145, page=290, yaw=0, pitch=5, panel="145-0.png", shows=(1, 2, 3, 4, 5, 6, 7), seen=[]),
    "parvatasana": dict(order=86, page=169, yaw=-75, panel="086-0.png", shows=(2, 3), seen=["Position 5 of the sun salutation."]),
    "druta-utkatasana": dict(order=76, page=151, yaw=70, panel="076-0.png", shows=(2, 3, 4, 5, 8), seen=["Shown is stage 2, half a metre down; the drawing shows the end of the movement."]),
}
_OK = ["Good", "Needs work, see below"]
QUESTIONS = {  # pose: question, why, options, recommendation; only what neither the book nor KA's notes have settled
    "tadasana": ("Do raised arms and shoulders now look like one body?", "The collarbone and shoulder blade now rise with the arm, in every pose with raised arms. Turn the figure to the side and to the back.", _OK, "Good"),
}
