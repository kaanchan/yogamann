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
    for n in ("L_hand_heel", "L_index_tip", "R_pinky_tip"):
        v = [p[n] for p, t in zip(r, x) if first <= t <= last]
        assert len({tuple(q[0]) for q in v}) == 1 and all(q[1] == 1.0 for q in v)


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
