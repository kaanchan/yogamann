"""Instruction sentences -> pose states, by patterns only (no model).

read(practice, library) walks through the sentences of one practice and keeps a running state: wanted angles,
contacts, and the family (stand, sit, supine, prone, kneel, fours, squat, lotus, side, inverted). Every
sentence that changes the state gives a key pose: {"i": sentence number, "a", "c", "breath", "end"}.
Sentences that name body parts but match no pattern are counted as unread, so the gap can be measured.
"""
from __future__ import annotations

import copy
import re

SIT_FLOOR = [["seat", "floor"]]
FEET = [[f"{s}_{p}", "floor"] for s in "LR" for p in ("heel", "ball")]
PALMS = [["L_palm", "floor"], ["R_palm", "floor"]]
HANDS_KNEES = [["L_palm", "L_thigh_low", 0.05], ["R_palm", "R_thigh_low", 0.05]]
ALL = dict(arm_abd=8)  # arms by the sides
CROSS = dict(hip_flex=80, hip_abd=50, hip_rot=68, knee_flex=132, ankle_point=25, ankle_inv=20)
KNEES_DOWN = [["L_knee_out", "floor"], ["R_knee_out", "floor"]]
ON_KNEES = dict(arm_flex=28, arm_abd=18, elbow_flex=25)

BASE = {
    "stand": dict(a=dict(arm_abd=8), c=FEET, fam="stand"),
    "sit": dict(a=dict(hip_flex=88, ankle_point=5, arm_abd=10, arm_flex=-8, wrist_flex=-60), c=SIT_FLOOR + [["L_heel", "floor"], ["R_heel", "floor"]], fam="sit"),
    "sit_lean": dict(a=dict(root_pitch=-12, hip_flex=78, ankle_point=5, arm_abd=12, arm_flex=-38, wrist_flex=-75, wrist_pron=70),
                     c=SIT_FLOOR + [["L_heel", "floor"], ["R_heel", "floor"]] + PALMS, fam="sit"),
    "supine": dict(a=dict(root_pitch=-90, arm_abd=14, ankle_point=15), c=[["sacrum", "floor"], ["back", "floor"], ["head_back", "floor"], ["L_heel", "floor"], ["R_heel", "floor"]], fam="supine"),
    "prone": dict(a=dict(root_pitch=90, ankle_point=60, arm_abd=10), c=[["belly", "floor"], ["chest", "floor"], ["L_knee", "floor"], ["R_knee", "floor"], ["L_instep", "floor"], ["R_instep", "floor"], ["forehead", "floor"]], fam="prone"),
    "vajra": dict(a=dict(hip_flex=86, knee_flex=158, ankle_point=62, arm_flex=22, arm_abd=8, elbow_flex=35),
                  c=[["L_knee", "floor"], ["R_knee", "floor"], ["L_instep", "floor"], ["R_instep", "floor"], ["seat", "L_heel", 0.09], ["seat", "R_heel", 0.09], ["L_palm", "L_thigh_top", 0.05], ["R_palm", "R_thigh_top", 0.05]], fam="vajra"),
    "kneel": dict(a=dict(knee_flex=90, ankle_point=60, arm_abd=8), c=[["L_knee", "floor"], ["R_knee", "floor"], ["L_instep", "floor"], ["R_instep", "floor"]], fam="kneel"),
    "fours": dict(a=dict(root_pitch=90, hip_flex=90, knee_flex=90, ankle_point=60, arm_flex=90, wrist_flex=-85, wrist_pron=80, neck_flex=-15),
                  c=[["L_knee", "floor"], ["R_knee", "floor"], ["L_instep", "floor"], ["R_instep", "floor"]] + PALMS + [["L_palm", "xz:L_shoulder", 0.08], ["R_palm", "xz:R_shoulder", 0.08]], fam="fours"),
    "squat": dict(a=dict(root_pitch=22, hip_flex=128, hip_abd=22, hip_rot=22, knee_flex=140, ankle_point=-28, arm_flex=55, elbow_flex=20), c=FEET, fam="squat"),
    "cross": dict(a=dict(CROSS, **ON_KNEES), c=SIT_FLOOR + KNEES_DOWN + [["L_ankle", "R_calf", 0.09], ["R_ankle", "L_calf", 0.09]] + HANDS_KNEES, fam="cross"),
    "lotus": dict(a=dict(CROSS, hip_rot=78, knee_flex=148, ankle_inv=35, ankle_point=35, **ON_KNEES),
                  c=SIT_FLOOR + KNEES_DOWN + [["R_ankle_top", "L_thigh_high", 0.05], ["L_ankle_top", "R_thigh_high", 0.08], ["R_heel", "belly", 0.12], ["L_heel", "belly", 0.15]] + HANDS_KNEES, fam="cross"),
    "side": dict(a=dict(root_roll=90, R_arm_abd=170, L_arm_abd=5), c=[["R_hip_side", "floor"], ["R_shoulder", "floor"], ["R_ankle", "floor"]], fam="side"),
    "headstand": dict(a=dict(root_pitch=180, arm_flex=140, elbow_flex=110, arm_rot=10, clav_up=15, ankle_point=40, neck_flex=5),
                      c=[["crown", "floor"], ["L_elbow", "floor"], ["R_elbow", "floor"], ["L_wrist", "floor"], ["R_wrist", "floor"], ["L_palm", "R_palm", 0.08], ["L_palm", "head_back", 0.1]], fam="inverted"),
    "shoulderstand": dict(a=dict(root_pitch=-180, spine_flex=35, neck_flex=55, ankle_point=35, arm_flex=-40, elbow_flex=100, wrist_pron=-40),
                          c=[["head_back", "floor"], ["L_shoulder", "floor"], ["R_shoulder", "floor"], ["L_elbow", "floor"], ["R_elbow", "floor"], ["L_palm", "waist_back", 0.12], ["R_palm", "waist_back", 0.12]], fam="inverted"),
    "plough": dict(a=dict(root_pitch=-160, hip_flex=95, spine_flex=45, neck_flex=55, ankle_point=-5, arm_flex=-70, wrist_pron=70),
                   c=[["head_back", "floor"], ["L_shoulder", "floor"], ["R_shoulder", "floor"], ["L_toes", "floor"], ["R_toes", "floor"], ["L_palm", "floor"], ["R_palm", "floor"]], fam="inverted"),
    "lunge": dict(a=dict(root_pitch=10, R_hip_flex=110, R_knee_flex=100, R_ankle_point=-15, L_hip_flex=-25, L_knee_flex=35, L_ankle_point=0, L_toe_flex=-50, arm_abd=8),
                  c=[["R_heel", "floor"], ["R_ball", "floor"], ["L_knee", "floor"], ["L_toes", "floor"]], fam="lunge"),
    "plank": dict(a=dict(root_pitch=68, arm_flex=75, wrist_flex=-75, wrist_pron=80, ankle_point=-20, toe_flex=-50, neck_flex=-25), c=PALMS + [["L_toes", "floor"], ["R_toes", "floor"], ["L_palm", "xz:L_shoulder", 0.08], ["R_palm", "xz:R_shoulder", 0.08]], fam="plank"),
}  # fmt: skip

NAMED = {  # postures the book names inside other instructions
    r"(half|ardha) (lotus|padmasana)": None, r"padmasana": "lotus", r"vajrasana": "vajra", r"shavasana": "supine",
    r"cross-legged pose|meditat\w+ (asana|posture|pose)|siddha|sukhasana": "cross",
}  # fmt: skip
STOP = re.compile(
    r"^(slowly |then |gently |to |after |and |exhale and |while |exhaling,? |exhale while )*(return|release|repeat|come back|lower the (raised )?(leg|body|arm|trunk|head|knee|buttock|foot|feet)"
    r"|let go|bring the .* back to the starting|this is one round|practi[sc]e|rest |change sides|uncross|unlock|reverse|relax the (posture|pose)|straighten the (body|legs and return))", re.I)  # fmt: skip
PART = re.compile(r"\b(arm|hand|palm|finger|elbow|leg|knee|foot|feet|toe|heel|ankle|thigh|trunk|torso|back|spine|head|chin|neck|forehead|shoulder|buttock|body|chest)s?\b", re.I)
IN, OUT, HOLD = re.compile(r"\binhal|breath(e|ing) in\b", re.I), re.compile(r"\bexhal|breath(e|ing) out\b", re.I), re.compile(r"(hold|retain)\w* the breath|breath .*(held|retained)", re.I)


def other(s):
    return "L" if s == "R" else "R"


class State:
    def __init__(self, base="stand"):
        self.load(BASE[base])

    def load(self, p):
        self.a, self.c, self.fam = dict(p["a"]), copy.deepcopy(p["c"]), p.get("fam", "stand")
        for k in list(self.a):  # keep left and right apart from here on
            if not k.startswith(("L_", "R_", "spine", "neck", "root")):
                v = self.a.pop(k)
                self.a.setdefault("L_" + k, v)
                self.a.setdefault("R_" + k, v)

    def set(self, sides="LR", **kw):
        for k, v in kw.items():
            if k.startswith(("spine", "neck", "root")):
                self.a[k] = v
            else:
                for s in sides:
                    self.a[f"{s}_{k}"] = v

    def drop(self, *parts, sides="LR"):
        """Forget contacts whose first place belongs to one of these parts."""
        names = {f"{s}_{p}" for s in sides for p in parts} | set(parts)
        self.c = [c for c in self.c if c[0] not in names]

    def hands(self, *cs, sides="LR"):
        self.drop("palm", "wrist", "elbow", "elbow_in", "back_hand", "forearm", sides=sides)
        self.c += [list(c) for c in cs]

    def feet(self, *cs, sides="LR"):
        self.drop("sole", "heel", "ball", "toes", "ankle", "ankle_top", "instep", "knee", "knee_out", "knee_in", "calf", sides=sides)
        self.c += [list(c) for c in cs]

    def head(self, *cs):
        self.drop("crown", "forehead", "chin", "nose", "head_back")
        self.c += [list(c) for c in cs]


RULES = []


def rule(pat, fam=None):
    def wrap(f):
        RULES.append((re.compile(pat, re.I), fam.split() if fam else None, f))
        return f
    return wrap


def side(m, k="s", default="R"):
    g = m.groupdict().get(k)
    return default if not g else "L" if g.lower().startswith("l") else "R"


S = r"(?P<s>right|left|one|other)"
LIMBS = r"(both |the |your )*"


def fix_side(m):
    g = (m.groupdict().get("s") or "").lower()
    return {"one": "R", "other": "L"}.get(g) or side(m)


# ---- trunk ----------------------------------------------------------------
@rule(r"bend(ing)? (\w+ )?(slowly )?forward|(bend|incline)\w* the (trunk|body|torso)( \w+)? forward|lean forward from the hips|(bend forward)|bend the torso")
def forward(s, m, t):
    if s.fam in ("stand", "inverted"):
        flat = re.search(r"right angle|horizontal|parallel", t, re.I)
        s.set(root_pitch=85 if flat else 112, hip_flex=88 if flat else 112, spine_flex=5 if flat else 35, neck_flex=0 if flat else 15)
        if not flat:
            s.set(arm_flex=max(s.a.get("L_arm_flex", 0), 95) if s.a.get("L_arm_flex", 0) > -20 else s.a["L_arm_flex"])
    elif s.fam == "sit":
        s.set(root_pitch=32, hip_flex=122, spine_flex=55, neck_flex=15)
    elif s.fam in ("cross", "vajra"):
        s.set(root_pitch=60, spine_flex=45, neck_flex=15)
        s.set(hip_flex=140)
        s.drop("seat") if s.fam == "vajra" else None
    elif s.fam == "kneel":
        s.set(root_pitch=70, hip_flex=80) if "floor" not in t else None
    elif s.fam == "lunge":
        s.set(root_pitch=40)


@rule(r"(lean|bend|arch|stretch)\w*[^.]{0,40}\bback(ward|wards)?\b(?! (of|and forth|foot|into|to|as|muscle|straight))|arch(ing)? the (back|head|spine)|hips forward")
def backward(s, m, t):
    if re.search(r"(raise|bend|bring|lift|head|knee)[^.]*(leg|knee|foot|hand)s? back|lean back slightly|back(ward)? (from|slightly)|bend the (hands|head)", m[0], re.I):
        return False
    if s.fam in ("sit", "cross") and re.search("lean", m[0], re.I):
        s.set(root_pitch=-35)
        return
    if s.fam in ("vajra", "cross") and not re.search(r"arch|head|slight", m[0], re.I):  # lie back over folded legs
        s.set(root_pitch=-72, hip_flex=8 if s.fam == "vajra" else 25, spine_flex=-35, neck_flex=-30, arm_flex=-20)
        s.drop("L_heel", "R_heel")
        s.c = [c for c in s.c if c[0] != "seat"] + [["seat", "floor"]]
        s.hands()
        return
    n = -30 if re.search("slight", t) else -55
    s.set(spine_flex=n, neck_flex=-40)
    if s.fam == "kneel":
        s.set(hip_flex=-15)
    if s.fam == "stand":
        s.set(root_pitch=-8, hip_flex=-18)


@rule(r"(twist|turn)(ing)? (the |upper )*(trunk|body|torso|head and trunk|upper torso)?[^.]{0,25}to(wards)? the (?P<s>right|left)")
def twist(s, m, t):
    k = -1 if side(m) == "R" else 1
    s.set(spine_twist=45 * k, neck_twist=40 * k)


@rule(r"bend(ing)? (\w+ )?to the (?P<s>right|left)( side)?|inclining the body to the (?P<s2>right|left)|bend .*sideways to the")
def bend_side(s, m, t):
    k = -1 if (m["s"] or m["s2"] or "right").lower() == "right" else 1
    s.set(spine_side=35 * k, root_roll=-12 * k if s.fam == "stand" else s.a.get("root_roll", 0))


@rule(r"look (over|to) the (?P<s>right|left)|turn the head to the (?P<s2>right|left)")
def look(s, m, t):
    s.set(neck_twist=-60 if (m["s"] or m["s2"]).lower() == "right" else 60)


@rule(r"(head|neck)[^.]{0,30}\b(back|backward|backwards)\b|look(ing)? up|gaze upward|tilt the head back|chin .*upward")
def head_back(s, m, t):
    if re.search("back of the", m[0], re.I):
        return False
    s.set(neck_flex=-45)
    s.head()


@rule(r"chin (to|against|towards|in|press\w*)[^.]{0,20}chest|(move|bend|drop|bending|lower) the head (slightly )?(forward|down)|jalandhara")
def head_down(s, m, t):
    s.set(neck_flex=48)


@rule(r"(?P<p>crown|top) of the head[^.]{0,40}(floor|ground|blanket)|(place|bring|lower|rest)\w* the (crown|top) of the head")
def crown(s, m, t):
    s.head(["crown", "floor"])
    if s.fam in ("vajra", "fours", "kneel"):
        s.set(root_pitch=125, hip_flex=100, spine_flex=30, neck_flex=20)
        s.drop("seat")
    elif s.fam in ("supine", "sit", "cross"):
        s.set(root_pitch=-60, spine_flex=-60, neck_flex=-60)
        s.drop("back", "head_back", "sacrum")
    elif s.fam == "stand":
        s.set(root_pitch=135, hip_flex=110, neck_flex=0)


@rule(r"(?P<p>forehead|chin|nose)[^.]{0,60}(?P<q>floor|ground|knee|shin)")
def face(s, m, t):
    p, q = m["p"].lower(), m["q"].lower()
    if re.search("raise|lift", m[0], re.I):
        return False
    if q in ("floor", "ground"):
        s.head([p, "floor"])
        if s.fam in ("vajra", "cross"):
            s.set(root_pitch=75, spine_flex=50, hip_flex=145)
    else:
        near = "R_knee" if "right" in t.lower() else "L_knee" if "left" in t.lower() else "R_knee"
        s.head([p, near, 0.12])


@rule(r"raise[^.]{0,30}\b(head|chest|trunk|torso)\b[^.]{0,60}|lift\w* the (thighs, )?(chest|trunk)[^.]{0,30}")
def raise_trunk(s, m, t):
    x = m[0].lower()
    if s.fam == "prone":
        s.set(spine_flex=-50, neck_flex=-30)
        s.head()
        s.drop("chest", "back")
        if "thigh" in x or "leg" in x:
            s.set(hip_flex=-28)
            s.feet()
    elif s.fam == "supine":
        if "sitting" in t:
            s.load(BASE["sit"])
        else:
            s.set(root_pitch=-65, spine_flex=40, neck_flex=35)
            s.head()
            s.drop("back")
            if "leg" in x:
                s.set(hip_flex=40, spine_flex=20)
                s.feet()
    elif s.fam in ("sit", "side"):
        s.set(spine_flex=0)


@rule(r"(raise|raising|lift)\w*[^.]{0,20}(buttock|hips)")
def raise_seat(s, m, t):
    s.drop("seat", "sacrum")
    if s.fam in ("vajra", "kneel"):
        s.fam = "kneel"
        if any(c[0] == "crown" for c in s.c):
            s.set(root_pitch=130, hip_flex=60, knee_flex=95)
        else:
            s.set(root_pitch=0, hip_flex=0, knee_flex=90)
    elif s.fam == "supine":
        s.set(root_pitch=-125, hip_flex=-20, spine_flex=-30, neck_flex=40)
        s.drop("back")
    elif s.fam in ("sit", "cross") and any(c[0] == "L_palm" and c[1] == "floor" for c in s.c):
        s.set(root_pitch=-70 if s.fam == "sit" else 10, hip_flex=0 if s.fam == "sit" else 95)
    elif s.fam in ("lunge", "fours", "prone"):
        s.set(root_pitch=125, hip_flex=95, knee_flex=0, arm_flex=170, ankle_point=-15)
        s.feet(["L_ball", "floor"], ["R_ball", "floor"])


@rule(r"(raise|lift)\w* the (whole )?body( from| off| upward)?")
def raise_body(s, m, t):
    s.drop("seat", "knee", "knee_out", "sacrum")
    if s.fam == "sit":
        s.set(root_pitch=-65, hip_flex=0, neck_flex=-40)
    if s.fam == "supine":
        s.set(root_pitch=-125, hip_flex=-10, spine_flex=-70, neck_flex=-40)
        s.drop("back", "head_back")


@rule(r"stand (up )?on the knees|kneel on the floor|stand on the knees")
def on_knees(s, m, t):
    s.load(BASE["vajra" if re.search("close together", t) else "kneel"])


# ---- arms -----------------------------------------------------------------
@rule(r"(raise|stretch|extend|straighten|reach|hold|bring|keep)\w*[^.]{0,45}(?P<n>arms?|hands?)[^.]{0,40}(over|above) the head|arms (straight |stretched )?(up |directly |straight )*(above|over) the head|reaching up with the (?P<s>right|left) hand")
def arms_up(s, m, t):
    one = re.search(r"(right|left) (arm|hand)", m[0], re.I)
    ss = ("R" if one[1].lower() == "right" else "L") if one and m.groupdict().get("n", "") != "arms" else "LR"
    s.hands(sides=ss)
    s.set(ss, arm_flex=172, arm_abd=4, elbow_flex=0, clav_up=20)


@rule(r"arms?[^.]{0,45}(sideways|to the sides?|out to the)[^.]{0,30}|(sideways)[^.]{0,20}shoulder level")
def arms_side(s, m, t):
    if re.search(r"by the side|at the side|beside", m[0], re.I) or "elbow" in m[0].lower():
        return False
    one = re.search(r"(right|left) arm", t, re.I)
    ss = ("R" if one[1].lower() == "right" else "L") if one else "LR"
    s.hands(sides=ss)
    s.set(ss, arm_abd=88, arm_flex=0, elbow_flex=0)


@rule(r"arms[^.]{0,50}(in line with|level with|towards) the (toes|feet)")
def arms_to_feet(s, m, t):
    s.hands()
    s.set(arm_flex=62, arm_abd=4, elbow_flex=0)


@rule(r"arms?[^.]{0,50}(in front of|forward)[^.]{0,30}(body|chest|level|nose|horizontal)?|arms straight and horizontal")
def arms_front(s, m, t):
    if re.search("fold|cross|bend|palms together", t, re.I):
        return False
    one = re.search(r"(right|left) arm", t, re.I)
    ss = ("R" if one[1].lower() == "right" else "L") if one else "LR"
    s.hands(sides=ss)
    s.set(ss, arm_flex=88, arm_abd=2, elbow_flex=0)


@rule(r"(arms?|hands)( and hands)?( \w+){0,3} (by|at|beside|close to) (the|each) (sides?|body)")
def arms_down(s, m, t):
    s.hands()
    s.set(arm_flex=0, arm_abd=9, elbow_flex=0, clav_up=0)


@rule(r"(interlock|clasp|hold one wrist|take hold of one wrist|hold of one wrist|clasp the hands|palms together)[^.]{0,60}behind (the|your) (back|body)|arms behind the back and interlock|behind the back")
def behind(s, m, t):
    s.hands(["L_palm", "R_palm", 0.07])
    s.set(arm_flex=-40, arm_abd=8, elbow_flex=15)


@rule(r"(raise|lift|stretch)\w* the arms (up )?(behind|as high)|stretching the arms up as high|raise the arms up behind")
def behind_up(s, m, t):
    if s.a.get("L_arm_flex", 0) < -10:
        s.set(arm_flex=-85, elbow_flex=0)


@rule(r"(behind|back of|under)( the| your)? (head|neck)")
def behind_head(s, m, t):
    if not re.search("finger|hand|palm", t, re.I):
        return False
    s.hands(["L_palm", "head_back", 0.07], ["R_palm", "head_back", 0.07])
    s.set(arm_abd=110, arm_rot=60, elbow_flex=135, arm_flex=20)


@rule(r"(palms|hands)[^.]{0,30} together in front of the chest|prayer position|gesture of prayer|namaskara mudra|palms (of the hands )?together in front")
def prayer(s, m, t):
    s.hands(["L_palm", "R_palm", 0.04], ["L_palm", "chest", 0.17])
    s.set(arm_flex=25, arm_abd=30, elbow_flex=120, arm_rot=-30)


@rule(r"(hands?|palms?|fists?)[^.]{0,30} (on|over)( top of)? (the |both |each )*(?P<s>right|left|bent right|bent left)? ?knees?")
def on_knees_hands(s, m, t):
    one = re.search(r"(right|left) (hand|palm|fist)", t, re.I)
    k = m["s"]
    if one:
        h = "R" if one[1].lower() == "right" else "L"
        kk = ("L" if "left" in k.lower() else "R") if k else h
        s.hands([f"{h}_palm", f"{kk}_thigh_low", 0.05], sides=h)
        s.set(h, arm_flex=45, elbow_flex=25)
    elif k:
        kk = "L" if "left" in k.lower() else "R"
        s.hands(["L_palm", f"{kk}_thigh_low", 0.07], ["R_palm", f"{kk}_thigh_low", 0.07])
        s.set(arm_flex=50, elbow_flex=25)
    else:
        s.hands(*HANDS_KNEES)
        s.set(**ON_KNEES)  # the palm rests just above the knee


@rule(r"(hands|palms)[^.]{0,20} on the thighs")
def on_thighs(s, m, t):
    s.hands(["L_palm", "L_thigh_top", 0.05], ["R_palm", "R_thigh_top", 0.05])
    s.set(arm_flex=20, elbow_flex=40)


@rule(r"(?P<w>palms?|hands?|forearms)( of the hands?)?( \w+){0,3} (on|to|touch)( the)? (floor|ground)(?P<r>[^.]{0,70})|place both palms flat")
def on_floor(s, m, t):
    r = (m.groupdict().get("r") or "").lower() + " " + t.lower()
    one = re.search(r"(right|left) (hand|palm)", m[0], re.I) or (re.search(r"the (right|left) (hand|palm)", t[max(0, m.start() - 12):m.end()], re.I))
    ss = ("R" if one[1].lower() == "right" else "L") if one else "LR"
    if s.fam == "kneel" and not one and re.search("shoulder|lean forward|in front", r):
        s.load(BASE["fours"])
        return
    cs = [[f"{x}_palm", "floor"] for x in ss]
    s.hands(sides=ss)
    s.set(ss, wrist_flex=-80, wrist_pron=60, elbow_flex=5)
    if (m["w"] or "").lower() == "forearms":
        cs += [[f"{x}_elbow", "floor"] for x in ss]
        s.set(ss, arm_flex=60, elbow_flex=80, wrist_flex=0)
    elif "shoulder" in r:
        cs += [[f"{x}_palm", f"xz:{x}_shoulder", 0.12] for x in ss]
        s.set(ss, arm_flex=20 if s.fam == "prone" else 90, elbow_flex=110 if s.fam == "prone" else 0)
    elif re.search("side of the (foot|feet|body, about)|beside the f|front of the f|between the f|of the right foot", r):
        cs += [[f"{x}_palm", f"xz:{x}_sole", 0.22] for x in ss]
        s.set(ss, arm_flex=80)
    elif re.search("behind", r):
        s.set(ss, arm_flex=-40)
    elif re.search("beside the head|side of the head", r):
        cs += [[f"{x}_palm", f"xz:{x}_ear", 0.18] for x in ss]
        s.set(ss, arm_flex=160, elbow_flex=130, wrist_flex=-85)
    elif re.search("thigh|hip|buttock", r):
        cs += [[f"{x}_palm", f"xz:{x}_hip_side", 0.14] for x in ss]
        s.set(ss, arm_flex=0, arm_abd=12)
    elif re.search("knee", r):
        s.set(ss, arm_flex=45)
    else:
        s.set(ss, arm_flex=80 if s.fam in ("stand", "squat", "vajra", "kneel", "fours", "lunge") else 0)
    s.c += cs


@rule(r"(fingers?|hands?)[^.]{0,40} (on|to) the (?P<s>right|left)? ?shoulders?")
def on_shoulder(s, m, t):
    one = re.search(r"(right|left) hand", t, re.I)
    if m["s"]:
        k = side(m)
        h = "R" if one and one[1].lower() == "right" else "L" if one else k
        s.hands([f"{h}_palm", f"{k}_shoulder", 0.07], sides=h)
        s.set(h, elbow_flex=130, arm_flex=60)
    else:
        s.hands(["L_palm", "L_shoulder", 0.08], ["R_palm", "R_shoulder", 0.08])
        s.set(arm_abd=85, elbow_flex=145, arm_rot=30)


GRASP = r"(grasp|hold|clasp|grip|reach|touch|take hold|fold)\w*"


@rule(GRASP + r"[^.]{0,60}?(?P<w>big toes?|toes|foot|feet|heels?|ankles?|insteps|soles?|calves|shins?)\b[^.]{0,40}")
def grasp(s, m, t):
    x = m[0].lower()
    if re.search("knee|floor|ground|with the toes|grasp the floor|heels? (together|touch)", x) and "with the" not in x and "just below" not in x:
        return False
    w = m["w"].lower()
    place = "toes" if "toe" in w else "sole" if "sole" in w else "heel" if "heel" in w else "instep" if w in ("foot", "feet", "insteps") else "shin" if "shin" in w else "calf" if "cal" in w else "ankle"
    hand = re.search(r"(right|left) (hand|arm)", t, re.I)
    foot = re.search(r"(right|left) (big toe|toe|foot|heel|ankle|leg|shin|knee)", x)
    both = re.search("both hands|hands|fingers", t, re.I)
    if hand and not re.search(r"(right|left) hand[^.]*(right|left) hand", t, re.I):
        h = "R" if hand[1].lower() == "right" else "L"
        k = ("R" if foot[1] == "right" else "L") if foot else h
        s.hands([f"{h}_palm", f"{k}_{place}", 0.07], sides=h)
        ss = h
    elif foot and both:
        k = "R" if foot[1] == "right" else "L"
        s.hands(["L_palm", f"{k}_{place}", 0.08], ["R_palm", f"{k}_{place}", 0.08])
        ss = "LR"
    else:
        s.hands(["L_palm", f"L_{place}", 0.07], ["R_palm", f"R_{place}", 0.07])
        ss = "LR"
    back = s.a.get("L_arm_flex", 0) < -30 and s.a.get("R_arm_flex", 0) < -30 or s.fam in ("prone", "kneel") or "behind" in t or (s.fam == "stand" and s.a.get("root_pitch", 0) < 0)
    s.set(ss, arm_flex=-50 if back else 80 if s.fam != "supine" else 40, elbow_flex=5)


@rule(r"(hands?|fingers|arms?)[^.]{0,40} under(neath)? the (?P<s>right|left) (thigh|knee)")
def under_thigh(s, m, t):
    k = side(m)
    s.hands(["L_palm", f"{k}_thigh_back", 0.05], ["R_palm", f"{k}_thigh_back", 0.05])
    s.set(arm_flex=55, elbow_flex=50)


@rule(r"(hands|palms|fists)[^.]{0,30} under(neath)? the (thighs|buttocks)")
def under_seat(s, m, t):
    s.hands(["L_palm", "L_thigh_back" if s.fam == "supine" else "L_thigh_high", 0.09], ["R_palm", "R_thigh_back" if s.fam == "supine" else "R_thigh_high", 0.09])
    s.set(arm_abd=2)


@rule(r"chin[^.]{0,20}palms? of the")
def chin_palms(s, m, t):
    s.hands(["L_palm", "chin", 0.09], ["R_palm", "chin", 0.09], ["L_elbow", "floor"], ["R_elbow", "floor"])
    s.set(arm_flex=80, elbow_flex=130)


@rule(r"cross the arms in front of the chest|cross them on the chest|arms crossed")
def arms_cross(s, m, t):
    s.hands(["L_palm", "R_armpit", 0.1], ["R_palm", "L_armpit", 0.1])
    s.set(arm_flex=30, elbow_flex=120, arm_rot=-50)


@rule(r"(cup|support)\w*[^.]{0,40}(hips|buttocks|back)[^.]{0,30}(hands|palms)|palms[^.]{0,40}behind the (rib|back)|bend the elbows[^.]{0,60}(support|hands)")
def cup_back(s, m, t):
    if s.fam not in ("supine", "inverted"):
        return False
    s.load(BASE["shoulderstand"])


# ---- legs -----------------------------------------------------------------
@rule(r"half lotus|(place|bring|put)\w*[^.]{0,20}(?P<s>right|left|the)( the)? foot[^.]{0,45} on( top of)? (the )?(opposite |right |left |other )?thigh|foot (as high as possible )?on the (?P<q>right|left) thigh")
def half_lotus(s, m, t):
    q = re.search(r"on( top of)? the (right|left) thigh", t, re.I)
    k = other("R" if q[2].lower() == "right" else "L") if q else ("L" if re.search("other", t) and any(c[0] == "R_ankle_top" for c in s.c) else "R")
    o = other(k)
    s.feet(sides=k)
    s.set(k, **dict(CROSS, hip_rot=78, knee_flex=145, ankle_point=35, ankle_inv=30))
    s.c += [[f"{k}_ankle_top", f"{o}_thigh_high", 0.05], [f"{k}_heel", "belly", 0.14]]
    if s.fam in ("sit", "cross"):
        s.c.append([f"{k}_knee_out", "floor"])
    elif s.fam == "stand":
        s.set(k, hip_flex=60, hip_abd=45)


@rule(r"(sole|heel|foot)[^.]{0,60}(perineum|(inside|inner)[^.]{0,20}thigh)")
def heel_in(s, m, t):
    q = re.search(r"(right|left) (foot|heel|leg|knee)", t, re.I)
    z = re.search(r"(left|right) thigh", t, re.I)
    k = ("R" if q[1].lower() == "right" else "L") if q else other("R" if z[1].lower() == "right" else "L") if z else "R"
    s.feet([f"{k}_sole", f"{other(k)}_thigh_in", 0.06], sides=k)
    s.set(k, hip_flex=75 if s.fam != "stand" else 40, hip_abd=48, hip_rot=72, knee_flex=138, ankle_point=20)
    if s.fam != "stand":
        s.c.append([f"{k}_knee_out", "floor"])


@rule(r"(?P<s>right|left)? ?(heel|foot)[^.]{0,40}(touch\w*|around to|to the outside of|against|under)[^.]{0,20} (?P<q>right|left) (buttock|hip)|bend the (?P<s2>right|left) leg[^.]*foot around to the (?P<q2>right|left) buttock")
def heel_to_hip(s, m, t):
    q = "R" if (m["q"] or m["q2"]).lower() == "right" else "L"
    k = side(m) if m["s"] else side(m, "s2") if m["s2"] else other(q)
    s.feet([f"{k}_heel", f"{q}_hip_side", 0.1], [f"{k}_knee_out", "floor"], sides=k)
    if k == q:  # the foot beside its own hip, as in the hurdler's seat
        s.feet([f"{k}_heel", f"{q}_hip_side", 0.12], [f"{k}_knee", "floor"], sides=k)
        s.set(k, hip_flex=70, hip_abd=35, hip_rot=-40, knee_flex=150, ankle_point=45)
    else:
        s.set(k, hip_flex=88, hip_abd=0, hip_rot=60, knee_flex=140, ankle_point=40)


@rule(r"(?P<s>right|left)? ?foot[^.]{0,45}(outside|outer side) (of )?(the )?(?P<q>right|left) (knee|thigh)|foot[^.]{0,20}outside the (?P<q2>right|left) knee", "sit cross")
def foot_across(s, m, t):
    q = "R" if (m["q"] or m["q2"]).lower() == "right" else "L"
    k = other(q)
    s.feet([f"{k}_sole", "floor"], [f"{k}_sole", f"xz:{q}_knee_out", 0.12], sides=k)
    s.set(k, hip_flex=118, hip_abd=-15, hip_rot=10, knee_flex=115, ankle_point=5)


@rule(r"soles of the feet together")
def butterfly(s, m, t):
    s.feet(["L_sole", "R_sole", 0.04], ["L_heel", "floor"], ["R_heel", "floor"])
    s.set(hip_flex=70, hip_abd=55, hip_rot=70, knee_flex=125, ankle_inv=20)


@rule(r"(bend|fold)\w* (the |both |your )*(?P<s>right|left|one|other)? ?(knees?|legs?)")
def bend_knee(s, m, t):
    one = m["s"]
    ss = fix_side(m) if one else "LR"
    if s.fam == "prone":
        s.feet(*[[f"{x}_knee", "floor"] for x in ss], sides=ss)
        s.set(ss, knee_flex=135 if re.search("buttock", t) else 95)
    elif s.fam in ("sit", "supine"):
        if re.search("sole|flat|foot (firmly |flat )?on|feet (flat )?on", t, re.I) or not one:
            s.feet(*[[f"{x}_sole", "floor"] for x in ss], sides=ss)
            s.set(ss, hip_flex=60 if s.fam == "supine" else 120, knee_flex=125, ankle_point=10)
        else:
            s.feet(sides=ss)
            s.set(ss, hip_flex=115, knee_flex=125)
    elif s.fam == "stand" and one:
        s.feet(sides=ss)
        s.set(ss, hip_flex=60, knee_flex=110)
    elif s.fam == "stand":
        s.set(hip_flex=75, knee_flex=95, ankle_point=-25)
    elif s.fam == "inverted":
        s.set(ss, knee_flex=100)


@rule(r"(thighs?|knees?|legs)[^.]{0,25} (to|near|towards) the chest")
def to_chest(s, m, t):
    q = re.search(r"(right|left) (knee|leg|thigh)", t, re.I)
    ss = ("R" if q[1].lower() == "right" else "L") if q else ("R" if any(k in t for k in ("the thigh", "the knee ")) else "LR")
    s.feet(sides=ss)
    s.set(ss, hip_flex=128, knee_flex=130)


@rule(r"(raise|raising|lift)\w*( and stretch)?( up)? (the |both |both the )*(?P<s>right|left)? ?(straight )?legs?(?P<r>[^.]{0,60})|(legs|leg) to the vertical")
def raise_leg(s, m, t):
    one = m.groupdict().get("s")
    ss = side(m) if one else ("R" if re.search(r"\bthe leg\b", m[0]) else "LR")
    s.feet(sides=ss)
    r = t.lower()
    if s.fam == "supine":
        s.set(ss, hip_flex=88, knee_flex=0)
    elif s.fam == "prone":
        s.set(ss, hip_flex=-32, knee_flex=0)
    elif s.fam == "side":
        s.set("L", hip_abd=75)
    elif s.fam == "stand":
        if "back" in r or "behind" in r:
            s.set(ss, hip_flex=-10, knee_flex=0)
            s.set(root_pitch=80)
            s.set(other(ss) if one else "L", hip_flex=80)
        else:
            s.set(ss, hip_flex=95, knee_flex=0)
    elif s.fam in ("sit", "cross"):
        s.set(ss, hip_flex=130, knee_flex=0)


@rule(r"straighten(ing)? (the |both |both the )*(?P<s>right|left)? ?(raised )?(knees?|legs?)")
def straighten(s, m, t):
    ss = side(m) if m["s"] else "LR"
    if s.fam in ("fours", "kneel") and not m["s"]:
        s.fam = "stand"
        s.feet(["L_ball", "floor"], ["R_ball", "floor"])
        s.set(root_pitch=130, hip_flex=95, ankle_point=-15)
    s.set(ss, knee_flex=0)


@rule(r"(stretch|extend|take)\w*[^.]{0,20}the (?P<s>right|left) (leg|foot)[^.]{0,20}\bback")
def leg_back(s, m, t):
    k = side(m)
    s.feet([f"{k}_toes", "floor"], [f"{k}_knee", "floor"], sides=k)
    s.set(k, hip_flex=-20, knee_flex=20, toe_flex=-50, ankle_point=0)
    s.set(other(k), hip_flex=115, knee_flex=115, ankle_point=-15)
    s.set(root_pitch=20)
    s.fam = "lunge"


@rule(r"big step forward|step forward with the (?P<s>right|left) leg")
def step(s, m, t):
    k = "L" if "left foot" in t else "R"
    o = other(k)
    if s.fam == "kneel":
        s.feet([f"{k}_heel", "floor"], [f"{k}_ball", "floor"], [f"{o}_knee", "floor"], [f"{o}_toes", "floor"])
        s.set(k, hip_flex=90, knee_flex=90, ankle_point=0)
        s.set(o, hip_flex=0, knee_flex=90)
        s.fam = "lunge"
    else:
        s.set(k, hip_flex=22)
        s.set(o, hip_flex=-10)


@rule(r"feet[^.]{0,30}(a|one|half a|about) (metre|meter)|(legs|feet)[^.]{0,30}(wide(ly)? |far )?(apart|separated)|separate the (legs|feet|knees)|knees[^.]{0,25}(apart|separated)|two shoulder widths|(60|45|30) cm apart")
def apart(s, m, t):
    x = m[0].lower() + t.lower()
    if re.search("slight|hip width|10 cm|shoulder width|30 cm", x) and "more than" not in x and "two shoulder" not in x:
        v = 9
    else:
        v = 24 if s.fam == "stand" else 38
    if s.fam in ("vajra", "kneel", "fours"):
        v = 32 if "far" in x or "45" in x else 14
    s.set(hip_abd=v)


@rule(r"legs over (the )?(head|body)|(toes|feet)[^.]{0,30}(floor|ground) behind the head|legs further over")
def plough(s, m, t):
    s.load(BASE["plough"])


@rule(r"trunk (is |are )?(vertical|perpendicular)|raise the (trunk|legs|buttocks)[^.]{0,40}vertical|legs? (are|and trunk) .*vertical")
def upside(s, m, t):
    if s.fam == "inverted":
        s.load(BASE["shoulderstand"])


@rule(r"\bsquat\b|squatting position")
def squat(s, m, t):
    s.load(BASE["squat"])
    if re.search("60|45|wide", t):
        s.set(hip_abd=35)


START = [
    (r"^(sit|assume a sitting|remain sitting)[^.]*(base position|legs|floor)", "sit"), (r"^(\w+ in|\w+) the base position|same starting position", "sit"),
    (r"^(lie|roll)[^.]*(back|starting position)", "supine"), (r"^lie[^.]*stomach", "prone"), (r"^lie[^.]*(right|left) side", "side"),
    (r"^(stand|remain standing|assume the standing|relax in the standing)(?!( up)? on the knees)", "stand"),
    (r"marjari", "fours"), (r"santolanasana", "plank"), (r"^kneel", "kneel"), (r"^(assume|perform|practise|sit in|from) (final position of )?sirshasana", "headstand"),
    (r"^(assume|perform) sarvangasana", "shoulderstand"),
    (r"^(sit|assume|remain|adopt|perform|come|practise|sitting)[^.]*(vajrasana)", "vajra"),
    (r"(assume|sit|perform|fold the legs|adopt)[^.]*(?<!ardha )\bpadmasana", "lotus"),
    (r"^(sit|assume|remain)[^.]*(cross-legged|meditat|comfortable|siddh|sukhasana)", "cross"), (r"^sit (quietly|with the (spine|back|head))", "cross"),
]  # fmt: skip
START = [(re.compile(p, re.I), b) for p, b in START]


def read(p: dict, library: dict | None = None) -> dict:
    """-> {"keys": [...], "unread": [sentence numbers], "read": n} for one practice of booklist.py."""
    library = library or {}
    s, keys, unread, hits = State("stand"), [], [], 0
    text = [re.sub(r"^(Stage|Practice|Technique) \d+:\s*", "", t) for t in p["how"]]
    start = p.get("start")
    if start:
        s.load(BASE[start])
    ended = False
    for i, t in enumerate(text):
        before = (dict(s.a), copy.deepcopy(s.c))
        if keys and STOP.search(t):
            ended = ended or len(keys) > 1
            if ended:
                break
            continue
        found = folded = False
        ref = next((k for k in library if re.search(r"\b" + k.replace("-", r"[ -]") + r"\b", t, re.I)
                    and re.search(r"^(assume|sit in|perform|practi[sc]e|come into|come in|from|maintain|in)\b", t, re.I) and k != p["id"]), None)  # fmt: skip
        if ref:
            s.load(library[ref])
            found = True
        else:
            for pat, b in START:
                if pat.search(t) and (i < 3 or re.match(r"(sit|lie|stand|assume|perform|kneel)", t, re.I)) and not re.search("straighten|upright and the", t[:12], re.I):
                    keep_legs = b == "sit" and s.fam == "sit"
                    if not keep_legs:
                        lotus = b == "lotus" and s.fam == "inverted"
                        if lotus:
                            s.feet()
                            s.set(hip_flex=20, hip_abd=45, hip_rot=70, knee_flex=140)
                            s.c += [["R_ankle_top", "L_thigh_high", 0.05], ["L_ankle_top", "R_thigh_high", 0.08], ["R_heel", "belly", 0.12], ["L_heel", "belly", 0.15]]
                        else:
                            s.load(BASE[b])
                    found = True
                    break
        for pat, fam, f in RULES:
            m = pat.search(t)
            if f is bend_knee and folded:  # "bend the leg and place the foot on the thigh" is one action
                continue
            if m and (not fam or s.fam in fam) and f(s, m, t) is not False:
                found = True
                folded = folded or f in (half_lotus, heel_in, butterfly, heel_to_hip, foot_across)
        if found:
            hits += 1
        elif PART.search(t):
            unread.append(i)
        if (s.a, s.c) != before:
            keys.append(dict(i=i, a=dict(s.a), c=copy.deepcopy(s.c), fam=s.fam, breath=breath(t, p["breath"])))
    return dict(keys=keys, unread=unread, read=hits)


VERB = re.compile(r"\b(rais|lower|bend|lift|straighten|twist|return|lean|stretch|turn|com|mov|push|pull|press|arch|swing)\w*", re.I)


def breath(t: str, notes: list[str]) -> str:
    """'in', 'out', 'hold' or '' for one step: from the sentence itself, else from the breathing notes."""
    for pat, v in ((IN, "in"), (OUT, "out"), (HOLD, "hold")):
        if pat.search(t):
            return v
    words = {w.lower()[:4] for w in VERB.findall(t)} | {w.lower()[:4] for w in PART.findall(t)}
    best, val = 1, ""
    for n in notes:
        v = "in" if IN.search(n) else "out" if OUT.search(n) else "hold" if HOLD.search(n) else ""
        k = len(words & ({w.lower()[:4] for w in VERB.findall(n)} | {w.lower()[:4] for w in PART.findall(n)}))
        if v and k > best:
            best, val = k, v
    return val


if __name__ == "__main__":
    import json
    import sys

    L, tot, un, some = json.load(open(sys.argv[1], encoding="utf-8")), 0, 0, 0
    for p in L:
        r = read(p)
        tot, un, some = tot + r["read"], un + len(r["unread"]), some + bool(r["keys"])
        if "-v" in sys.argv:
            print(p["order"], p["id"], "keys", len(r["keys"]), "read", r["read"], "unread", r["unread"], r["keys"][-1]["fam"] if r["keys"] else "-")
    print(f"{len(L)} practices, {some} with key poses, {tot} sentences read, {un} with body words not read")
