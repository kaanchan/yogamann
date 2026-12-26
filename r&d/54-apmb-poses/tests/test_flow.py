"""Named failures of the step-by-step movement (issue 54). Run on the MSI: venv/bin/python -m pytest code/tests/test_flow.py"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import surya as SEQ  # noqa: E402
from body import Body
from flow import ready, row_pins, times  # noqa: E402
from solve import Solver  # noqa: E402


@pytest.fixture(scope="module")
def sol():
    return ready(Solver(Body(fingers=True)))


def rows(sol, fps=10):
    ks = SEQ.keys()
    at, total = times(ks)
    x = np.arange(0, total, 1 / fps)
    return ks, at, x, row_pins(sol, ks, at, 1.18, x)


def test_planted_hands_keep_one_place(sol):
    """The hands slid between steps when they were only held to "the floor"."""
    ks, at, x, r = rows(sol)
    first = next(a[0] for k, a in zip(ks, at) if k[1] == 3)
    last = next(a[1] for k, a in zip(ks, at) if k[1] == 10)
    for n in ("L_knuckles", "L_index_tip", "R_pinky_tip"):
        v = [p[n] for p, t in zip(r, x) if first <= t <= last]
        assert len({tuple(q[0]) for q in v}) == 1 and all(q[1] == 1.0 for q in v)
    heel = [p["L_hand_heel"] for p, t in zip(r, x) if first <= t <= last and "L_hand_heel" in p]
    assert len({tuple(q[0]) for q in heel}) == 1  # the palm may rise from its place in steps 4 and 9, never move away


def test_sides_as_in_the_text():
    """Right leg behind in step 4 and again in step 9 of the first half round; left foot in front."""
    s = {k[1]: k for k in SEQ.keys() if k[1]}
    for n in (4, 9):
        assert s[n][4] == "front" and s[n][5] == "back" and s[n][2]["L_hip_flex"] > 90 > s[n][2]["R_hip_flex"]


def test_thumb_does_not_go_through_the_floor(sol):
    """The rest thumb of the model stood 3 cm out of the plane of the hand and went into the floor."""
    from fit import _FULL

    b = sol.b
    W = np.asarray(b.rig.model.skinning_weights)
    W = W if W.shape[0] == len(_FULL["V"]) else W.T
    tip = torch.tensor(_FULL["V"][W.argmax(1) == b.rig.idx["left_hand_thumb_3"]], dtype=torch.float32)
    k, heel = b.sites["L_hand_heel"]
    out = (tip - b.J0k[k] - heel) @ plane(b)
    assert min(float(out.max()), float(-out.min())) < 0.01, out


def plane(b):
    o = [b.sites[f"L_{n}"][1] for n in ("hand_heel", "index_tip", "pinky_tip")]
    n = torch.linalg.cross(o[1] - o[0], o[2] - o[0])
    return n / n.norm()


def test_end_is_the_beginning():
    """At the repeat nothing may jump: first and last key pose are the same."""
    ks = SEQ.keys()
    assert ks[0][2:] == ks[-1][2:]


def test_texts_of_steps_8_to_12_come_out_of_position_7(tmp_path):
    import json

    from web import texts

    P = [dict(order=81 + i, sub=f"Position {i}: Name{i} (word {i})", how=[f"Do {i}."]) for i in range(1, 8)]
    P[-1]["how"] += [x for i in range(8, 13) for x in (f"Position {i}: Name{i} (word {i})", f"Do {i}.")] + ["Positions 13–24: again.", "Not this."]
    f = tmp_path / "p.json"
    f.write_text(json.dumps(P), encoding="utf8")
    t = texts(f)
    assert t[9] == ["Name9", "word 9", ["Do 9."]] and t[12][2] == ["Do 12."]


def test_chin_is_the_chin(sol):
    """In step 6 nose and forehead lay on the floor, because the place called chin was the lower lip."""
    k, o = sol.b.sites["chin"]
    assert float((o + sol.b.J0k[k])[1]) < 1.505


def test_helper_joint_turns_half_the_way(sol):
    """The shoulder fell in when the arm was lifted over the head."""
    from anim import transforms
    from body import names_to_vec
    from flow import HALF, helpers

    a = names_to_vec(dict(arm_flex=150))[None]
    A = helpers(sol, transforms(sol, a, torch.zeros(1, 3)))[0]
    b = sol.b
    n = [c for c, _ in HALF].index("left_arm")
    R = [A[i][:, :3] for i in (b.pos[b.rig.idx["left_shoulder"]], len(b.keep) + n, b.pos[b.rig.idx["left_arm"]])]
    angle = lambda p, q: np.degrees(np.arccos(np.clip((np.trace(p.T @ q) - 1) / 2, -1, 1)))  # noqa: E731
    assert abs(angle(R[0], R[1]) - angle(R[1], R[2])) < 0.5 and angle(R[0], R[1]) > 40


def test_no_joint_beyond_human_limits():
    """Wanted poses that no body can do pulled the figure into kinks (first version, 26 December)."""
    from angles import MAN

    for name, _s, a, *_ in SEQ.keys():
        for n, v in a.items():
            lo, hi = MAN.get(n.split("_", 1)[1] if n[:2] in ("L_", "R_") else n, (-999, 999))
            assert lo - 1 <= v <= hi + 1, (name, n, v)
