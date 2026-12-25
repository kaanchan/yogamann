"""Needs the GNM environment (see ../README.md); skipped where GNM or its weights are missing.

    D:/gnm-test/venv/Scripts/python.exe -m pytest "r&d/53-gnm-body/tests" -q
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
pytest.importorskip("gnm.shape")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rig as rig_module  # noqa: E402

if not list(Path(os.environ["GNM_CACHE_DIR"]).glob("**/gnm_body.npz")):
    pytest.skip("GNM body weights not on this machine", allow_module_level=True)

import describe  # noqa: E402
import fit  # noqa: E402
import poses  # noqa: E402
from rig import LIMITS, NAMES, to_vector  # noqa: E402


@pytest.fixture(scope="module")
def rig():
    torch.set_num_threads(4)
    return rig_module.Rig()


def test_our_joints_match_gnm(rig):
    """Named failure: a wrong rest offset or axis would put our joints beside GNM's."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(3)
    a = torch.tensor([rng.uniform(*LIMITS.get(n, (-180, 180))) * 0.7 for n in NAMES], dtype=torch.float64)
    m = rig.model
    world = Rotation.from_matrix(rig.gnm_rotations(a).numpy()).as_rotvec().astype("f4")
    T = np.asarray(m.joint_transforms_world(joints=m.template_joint_positions, translation=np.zeros(3, "f4"),
                                            rotations=np.asarray(m.world_aligned_to_bone_aligned_rotations(world), "f4")))  # fmt: skip
    assert np.abs(T[..., :3, 3] - rig.forward(a)[0].numpy()).max() < 1e-5


@pytest.mark.parametrize("angle, joint, axis, sign", [
    ("L_hip_flex", "left_foot", 2, 1), ("L_hip_abd", "left_foot", 0, 1), ("R_hip_abd", "right_foot", 0, -1),
    ("L_knee_flex", "left_foot", 2, -1), ("L_arm_flex", "left_hand", 2, 1), ("R_arm_abd", "right_hand", 0, -1),
    ("L_elbow_flex", "left_hand", 2, 1), ("spine_flex", "head", 2, 1), ("spine_side", "head", 0, 1),
])  # fmt: skip
def test_angle_goes_where_its_name_says(rig, angle, joint, axis, sign):
    j = rig.idx[joint]
    move = rig.forward(to_vector({angle: 40}))[0][j] - rig.forward(to_vector({}))[0][j]
    assert sign * float(move[axis]) > 0.1


def test_standing_straight_is_zero(rig):
    P = rig.forward(to_vector({}))[0]
    for s in ("left", "right"):
        for a, b in (("arm", "hand"), ("leg", "foot")):
            d = P[rig.idx[f"{s}_{b}"]] - P[rig.idx[f"{s}_{a}"]]
            assert abs(float(d[0])) < 1e-6 and abs(float(d[2])) < 1e-6 and d[1] < 0


def test_lotus_feet_lie_on_the_thighs(rig):
    """Named failure: with hip_rot capped at 85 the right foot slid under the left thigh, 133 mm off."""
    a, err = poses.settle(rig, poses.POSES["Padmasana"])
    P = rig.forward(a)[0]
    for s, t in (("left", "right"), ("right", "left")):
        assert P[rig.idx[f"{s}_foot"], 1] > P[rig.idx[f"{t}_leg"], 1]
    assert err < 0.04


def test_overlap_sees_an_arm_through_the_belly(rig):
    """Named failure: the first cobra fits put both forearms through the trunk."""
    clear = to_vector(dict(arm_abd=15))
    through = to_vector(dict(arm_abd=-15, arm_rot=-60, elbow_flex=70))
    got = [float(fit.overlap(rig, *[fit.points3d(rig, v, None)[k] for k in (0, 2)])) for v in (clear, through)]
    assert got[0] == 0 and got[1] > 5


def test_round_trip_known_pose_comes_back(rig):
    """A known body (warrior 2, turned 20 degrees, own proportions, 3 px noise) -> points -> fit -> compare."""
    truth, _ = poses.settle(rig, poses.POSES["Virabhadrasana 2"])
    starts = [poses.settle(rig, poses.POSES[n], steps=5)[0] for n in ("Tadasana", "Trikonasana", "Utkatasana")]
    r = fit.selftest_one(rig, "Virabhadrasana 2", truth, 20, library=starts)
    assert r["share"] < 1.0  # percent of body height, in the picture
    assert r["joint3d_share"] < 6.0  # percent of body height, in space


def test_visible_face_must_look_at_the_camera(rig):
    """Named failure: photo 3 was fitted with 0.64% error by a body seen from behind."""
    truth = to_vector(dict(root_yaw=180, arm_abd=60))  # points of a back view, but the detector reports a face
    cam = fit.camera(800, 800)
    P, X, _ = fit.points3d(rig, truth, None)
    target = fit.project(X, -P.mean(0) + torch.tensor([0, 0, -4.0], dtype=torch.float64), cam)
    conf = torch.ones(len(fit.KEYS), dtype=torch.float64)
    z = {seen: float(fit.points3d(rig, fit.fit(rig, target, conf, cam, [], fine=120, keep=8, face_seen=seen)["angles"], None)[2][rig.idx["head"], 2, 2])
         for seen in (False, True)}  # fmt: skip
    assert z[False] < -0.5 and z[True] > -0.3


def test_photo2_squat_is_kept(rig):
    """Named failure: extra starting shapes pushed the squat out of the search and photo 2 sat on the floor."""
    pts = json.loads((Path(__file__).parent / "photo2_points.json").read_text())
    target, conf = (torch.tensor(pts[k], dtype=torch.float64)[fit.KEYS] for k in ("points", "conf"))
    lib = [to_vector(a) for a in json.loads((Path(__file__).parent / "library.json").read_text()).values()]
    r = fit.fit(rig, target, conf.clamp(0, 1), fit.camera(*pts["size"]), lib, face_seen=True)
    assert describe.describe(rig, r["angles"], r["prop"])["name"] == "Skandasana"


def test_describer_words(rig):
    d = describe.describe(rig, dict(L_knee_flex=90, L_hip_flex=80, spine_flex=-40))
    text = " ".join(d["text"])
    assert "Left leg: knee bent 90°" in text and "Right leg: knee straight" in text and "arches back 40°" in text
    assert "Balances on the right leg." in text


def test_describer_admits_unknown(rig):
    assert describe.describe(rig, dict(L_knee_flex=60, R_hip_flex=60, L_arm_abd=120))["name"] == "unknown"


def test_cobra_is_not_called_tadasana(rig):
    """Named failure: Tadasana had no height rule, so a cobra with straight legs scored 1.0 as Tadasana."""
    a, _ = poses.settle(rig, poses.POSES["Bhujangasana"])
    ranks = dict((n, s) for s, n in [describe.name_pose(describe.features(rig, a))[1][k] for k in range(3)])
    assert ranks["Bhujangasana"] == 1.0 and ranks.get("Tadasana", 0) < 0.75


def test_job_file_does_not_overwrite_results(tmp_path, monkeypatch):
    """Named failure: a render job called "fits" wrote its job list over fits.json."""
    import studio

    monkeypatch.setattr(studio, "WORK", tmp_path)
    (tmp_path / "fits.json").write_text("keep")
    monkeypatch.setattr(studio.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(OSError("stop here")))
    for f in (studio.render, studio.render_msi):
        with pytest.raises(OSError):
            f([], "fits")
    assert (tmp_path / "fits.json").read_text() == "keep"


def test_rounder_keeps_the_knee_full(rig):
    """Named failure: plain blending pulls the skin of a bent knee toward the joint (thin, square knees)."""
    from refine import Rounder

    rounder, j = Rounder(rig), rig.idx["left_knee"]
    V0 = np.asarray(rig.model.template_vertex_positions, float)
    V, J = rig.mesh(to_vector({"L_knee_flex": 120}), ground=False)
    pick, b = rounder.blend[j]
    pick = pick[b > 0.9]
    full = np.linalg.norm(V0[pick] - rig.J0.numpy()[j], axis=1)
    before = np.linalg.norm(V[pick] - J[j], axis=1) / full
    after = np.linalg.norm(rounder(V0, V, rig.J0.numpy(), J)[pick] - J[j], axis=1) / full
    assert before.min() < 0.6 and after.min() > 0.9  # measured: 0.51 and 0.92


def test_softening_leaves_the_rest_shape_alone(rig):
    """Named failure: smoothing that also melts nose, fingers or muscles of an unbent body."""
    from refine import Softener

    V0 = np.asarray(rig.model.template_vertex_positions, float)
    assert np.abs(Softener(rig)(V0, V0) - V0).max() < 1e-6


def test_toes_touch_only_the_front_of_both_feet():
    """Named failure: a shift that reaches the ankle, or a foot without gaps between its toes."""
    from refine import GAPS, toes

    V, d = np.asarray(rig_module.load_model().template_vertex_positions, float), toes()
    moved = np.abs(d).max(1) > 1e-6
    assert (V[moved][:, 1] - V[:, 1].min()).max() < 0.05 and np.linalg.norm(d, axis=1).max() < 0.03
    for side in (1, -1):
        for x0, _, x1, _ in GAPS:  # every one of the four gaps is cut from above
            x = V[:, 0] * side * 1000
            near = (x > x0 - 3) & (x < x1 + 3)
            assert (d[near][:, 1] < -0.0025).sum() >= 2  # shallowest: 3 mm, right little toe


def test_viewer_mesh_is_whole():
    """Named failure: more points than 16 bits can number, or a face that points at a dropped point."""
    from export3d import layout

    used, quads, code = layout(rig_module.load_model())
    assert len(used) == len(code) < 65536 and quads.max() == len(used) - 1 and set(code) == {0, 1, 2, 3}


def test_close_up_camera_avoids_what_stands_in_front():
    """Named failure: the close-up button for the face shows a knee."""
    from export3d import visible

    V = np.array([[-1, -1, 1], [1, -1, 1], [0, 1, 1]], float)  # one triangle in front (+z)
    tree = (V[[0]], V[[1]] - V[[0]], V[[2]] - V[[0]])
    assert not visible(tree, V, None, np.zeros(3), np.array([0, 0, 1.0]))
    assert visible(tree, V, None, np.zeros(3), np.array([0, 0, -1.0]))


def test_close_up_without_free_view_gets_no_button(rig):
    """Named failure: the face button of the seated forward bend showed only arms and legs."""
    from export3d import close_ups

    a = to_vector({})
    V, J = rig.mesh(a)
    q = np.asarray(rig.model.quads)
    tri = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    assert "face" in close_ups(rig, V, tri, a, J)
    c = J[rig.idx["head"]]  # a closed box around the head
    box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * 0.24 + c
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 3, 7], [1, 7, 5]])
    assert "face" not in close_ups(rig, np.r_[V, box], np.r_[tri, f + len(V)], a, J)


def test_legs_on_the_floor_count_beside_the_pelvis():
    """Named failure: the label 'hands and legs' could never be right once the pelvis was on the floor too."""
    want = ["hands", "legs"]
    assert describe.support_right(want, ["feet", "hands", "knees", "pelvis"])
    assert not describe.support_right(want, ["feet", "knees", "pelvis"])


def test_standing_foot_stays_down_in_the_glide(rig):
    """Named failure: hanging toes of the other foot lifted the standing foot by 25 mm near the end."""
    import glide

    start, tandava = to_vector({}), to_vector({"L_hip_flex": 100, "L_knee_flex": 55, "L_ankle_point": 30, "R_knee_flex": 60, "R_hip_flex": 40})
    dancer = to_vector({"root_pitch": 38, "L_hip_flex": 38, "R_hip_flex": -38, "R_knee_flex": 100, "R_ankle_point": 30})
    path = glide.walk([start, tandava, dancer, start])
    assert len(path) == 3 * (glide.HOLD + glide.STEPS - 1)
    toe, ankle = ([rig.idx[f"{s}_{p}"] for s in ("left", "right")] for p in ("toe_base", "foot"))
    for a in path[2 * (glide.HOLD + glide.STEPS - 1) :]:  # last way: stands on the left foot
        y = rig.forward(a)[0][:, 1]
        assert min(y[toe[1]], y[ankle[1]] - 0.064) > min(y[toe[0]], y[ankle[0]] - 0.064) - 0.012
