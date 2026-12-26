"""Each test names the failure it guards against. No book text here: the sentences are invented."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import rules  # noqa: E402

try:
    from body import NAMES, Body, names_to_vec
    from solve import Solver, physical, support_gap
    SOL = Solver(Body(n_skin=300))
except Exception as e:  # the GNM model is not on this machine
    SOL, WHY = None, str(e)
needs_body = pytest.mark.skipif(SOL is None, reason="GNM body model not installed")


def keys(*how, breath=()):
    return rules.read(dict(id="x", how=list(how), breath=list(breath)))["keys"]


def test_left_and_right_are_not_mixed_up():
    k = keys("Lie flat on the back.", "Raise the left leg slowly.")[-1]["a"]
    assert k["L_hip_flex"] > 60 and k.get("R_hip_flex", 0) < 10


def test_stage_label_does_not_hide_the_starting_position():
    assert keys("Stage 1: Lie in the starting position.")[0]["fam"] == "supine"


def test_way_back_is_not_read_as_a_pose():
    k = keys("Stand with the feet together.", "Raise the arms over the head.", "Lower the arms.", "Return to the starting position.", "Bend forward.")
    assert len(k) == 1 or k[-1]["a"]["L_arm_flex"] > 150  # the later sentence after the return is not used


def test_breath_comes_from_the_notes():
    k = keys("Stand with the feet together.", "Raise the arms over the head.", breath=["Inhale while raising the arms."])
    assert k[-1]["breath"] == "in"


def test_support_gap_is_zero_inside_and_positive_outside():
    feet = np.array([[x, 0, z] for x in (-0.1, 0.1) for z in (-0.1, 0.1)])
    if SOL is None:
        pytest.skip(WHY)
    assert support_gap(feet, np.array([0, 1, 0]))[0] == 0
    assert support_gap(feet, np.array([0.3, 1, 0]))[0] == pytest.approx(0.2, abs=1e-6)


@needs_body
def test_fast_body_equals_rig():
    from rig import Rig

    r, rng = Rig(), np.random.default_rng(1)
    a = torch.tensor(rng.uniform(-30, 40, len(NAMES)))
    J = r.forward(a)[0]
    P = SOL.b.fk(a.float()[None], torch.zeros(1, 3))[1][0]
    d = [float((P[SOL.b.pos[j]] - (J[j] - J[0]).float()).norm()) for j in SOL.b.keep]
    assert max(d) < 1e-4


@needs_body
def test_empty_first_contact_row_does_not_break_the_batch():
    # bug of 25 Dec 2026: rows were recognised by looking at the first row only (practice 166)
    a0 = names_to_vec({}).repeat(2, 1)
    SOL.run(a0, [[], [(["L_heel", "floor"], 1.0)]], steps=2)


@needs_body
def test_contacts_are_reached_and_limits_kept():
    s = rules.State("fours")
    a, root, _ = SOL.run(names_to_vec(s.a)[None], s.c, steps=150)
    assert physical(SOL.check(a, root, s.c)[0]) == []


@needs_body
def test_check_sees_a_limb_in_the_trunk():
    a = names_to_vec(dict(arm_abd=8, L_arm_flex=20, L_arm_abd=-40, L_elbow_flex=60, L_arm_rot=-60))[None]
    c = SOL.check(a, torch.tensor([[0.0, 1.0, 0.0]]), [])[0]
    assert "limb through body" in physical(c)


@needs_body
def test_camera_side_is_not_mirrored():
    # bug of 25 Dec 2026: the render showed the figure from the other side than the book
    X = torch.tensor([[[0.0, 0, 1.0], [0, 0, -1.0]]])  # front and back point
    q = SOL.project(X, torch.tensor([[-np.pi / 2, 0, 0, 0, 0, 1.7]], dtype=torch.float32))[0]
    assert q[0, 0] > q[1, 0]  # seen from the body's right side (yaw -90) the front is on the right


@needs_body
def test_wide_shoulders_forbid_swapping_sides():
    # bug of 25 Dec 2026: a figure drawn from the front was fitted from the back (practices 8 and 30)
    from solve import swap_cost

    kp, w = np.zeros((25, 2)), np.ones(25)
    assert swap_cost(kp, w) == 0  # side view
    kp[5], kp[6], kp[11], kp[12] = (0.15, 0), (-0.15, 0), (0.1, 0.4), (-0.1, 0.4)
    assert swap_cost(kp, w) > 0.6  # front view


def test_second_leg_is_folded_too():
    # bug of 25 Dec 2026: "bend the other leg and place the foot on the thigh" left that leg stretched to the side
    k = keys("Sit with the legs straight.", "Bend one leg and place the foot on top of the opposite thigh.",
             "Bend the other leg and place the foot on top of the opposite thigh.")[-1]
    assert k["a"]["L_knee_flex"] > 120 and k["a"]["R_knee_flex"] > 120
    assert {"L_ankle_top", "R_ankle_top"} <= {c[0] for c in k["c"]}
