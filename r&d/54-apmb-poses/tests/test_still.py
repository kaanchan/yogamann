"""Checks of the finished stills (private files, laptop): pytest tests/test_still.py. Skipped where the files are missing."""
import json
from pathlib import Path

import numpy as np
import pytest

STILL = Path("D:/projects-data/yogamann/apmb-poses/work/still")
FINGERS = ("index", "middle", "ring", "pinky")


def joints(name):
    if not (STILL / f"{name}.npz").exists():
        pytest.skip("no solved pose here")
    names = [str(n) for n in np.load(STILL / "_mesh.npz")["names"]]
    return dict(zip(names, np.load(STILL / f"{name}.npz")["P"].astype(float)))


@pytest.mark.parametrize("pose", ["tadasana", "sirsasana"])
def test_interlocked_fingers_alternate(pose):
    """KA, note f-8fe6ad26b5: two fingers of one hand lay side by side (paired) instead of one finger of the other hand between them."""
    P = joints(pose)
    ax = sum(P[f"{s}_hand_index_1"] - P[f"{s}_hand_pinky_1"] for s in ("left", "right"))
    ax /= np.linalg.norm(ax)
    for what, at in (("knuckles", lambda s, f: P[f"{s}_hand_{f}_1"]), ("middle of the fingers", lambda s, f: P[f"{s}_hand_{f}_2"])):
        row = sorted(((at(s, f) @ ax, s) for s in ("left", "right") for f in FINGERS), reverse=True)
        sides = [s for _, s in row]
        assert all(a != b for a, b in zip(sides, sides[1:])), (what, [(round(z * 1000), s) for z, s in row])


@pytest.mark.parametrize("pose", ["tadasana", "sirsasana"])
def test_no_finger_inside_another(pose):
    """The same note: no finger inside another (over 3 mm)."""
    joints(pose)
    ov = json.loads((STILL / f"{pose}.json").read_text())["overlap_cm"]
    bad = {k: v for k, v in ov.items() if v > 0.3 and all(any(p.endswith(f) for f in (*FINGERS, "thumb")) for p in k.split("/"))}
    assert not bad


def test_tadasana_palms_up():
    """The palms must face up (sentence 4); a solution with every finger in order had them turned."""
    P = joints("tadasana")
    for s, x in (("left", 1), ("right", -1)):
        f, side = P[f"{s}_hand_middle_1"] - P[f"{s}_hand"], P[f"{s}_hand_index_1"] - P[f"{s}_hand_pinky_1"]
        n = np.cross(f, side) * x  # out of the palm (at rest: fingers -y, index side +z, left palm to -x)
        assert n[1] / np.linalg.norm(n) > 0.8, (s, n / np.linalg.norm(n))


@pytest.mark.parametrize("pose", ["tadasana", "sirsasana"])
def test_laced_hands_stay_on_their_side(pose):
    """26 Dec: a solution with every finger in order had the forearms crossed."""
    P = joints(pose)
    assert P["left_hand"][0] > 0.04 and P["right_hand"][0] < -0.04
