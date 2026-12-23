"""Each render is scored against its source pose and the gallery shows it (#16).

A fake detector stands in for the pose model, so no model, GPU or download is needed.
"""
import json

import numpy as np
import pytest
from PIL import Image

import eval_pose
from eval_pose import compare, evaluate_folder
from make_gallery import build_gallery

SWAP = eval_pose.MIRROR

# A standing figure as fractions of the image: head, arms down, legs apart.
POSE = np.array([
    [.50, .10], [.52, .09], [.48, .09], [.54, .10], [.46, .10],
    [.60, .25], [.40, .25], [.65, .40], [.35, .40], [.67, .55], [.33, .55],
    [.56, .55], [.44, .55], [.60, .75], [.40, .75], [.62, .95], [.38, .95],
])
CONF = np.full(17, .9)


def _folder(tmp_path, *stems):
    """Source photo plus one render, metrics file and comparison sheet per stem."""
    Image.new("RGB", (300, 400)).save(tmp_path / "photo.png")
    out = tmp_path / "output"
    out.mkdir()
    for stem in stems:
        Image.new("RGB", (64, 64)).save(out / f"{stem}.png")
        Image.new("RGB", (64, 64)).save(out / f"{stem}-comparison_2.png")
        (out / f"{stem}.metrics.json").write_text(
            json.dumps({"input_photo": str(tmp_path / "photo.png"), "seed": 42}))
    return out


def _detector(tmp_path, renders):
    found = {tmp_path / "photo.png": (POSE, CONF)}
    found.update({tmp_path / "output" / f"{stem}.png": hit for stem, hit in renders.items()})
    return lambda path: found[path]


def test_same_pose_scores_one_and_wrong_legs_are_named():
    assert compare(POSE, CONF, (POSE, CONF), (640, 512))["oks"] == pytest.approx(1.0)

    kneeling = POSE.copy()
    kneeling[13:17, 1] = .55
    score = compare(POSE, CONF, (kneeling, CONF), (640, 512))
    assert score["parts"]["arms"] == pytest.approx(1.0)
    assert score["parts"]["legs"] < .5
    assert score["oks"] < .8


def test_arms_read_left_for_right_do_not_sink_a_matching_render():
    # Real case: a faceless mannequin in the right pose scored below a wrong one.
    swapped = POSE.copy()
    swapped[5:11] = POSE[SWAP][5:11]
    score = compare(POSE, CONF, (swapped, CONF), (640, 512))
    assert score["oks"] == pytest.approx(1.0)
    assert score["oks_strict"] < .8
    assert score["sides_swapped"] == ["arms"]


def test_joints_hidden_in_the_photo_are_not_scored():
    moved = POSE.copy()
    moved[15] = [.0, .0]
    hidden = CONF.copy()
    hidden[15] = .1
    assert compare(POSE, hidden, (moved, CONF), (640, 512))["oks"] == pytest.approx(1.0)


def test_folder_run_writes_scores_and_gallery_shows_them(tmp_path):
    out = _folder(tmp_path, "good", "empty")
    report = evaluate_folder(out, _detector(tmp_path, {"good": (POSE, CONF), "empty": None}))

    assert report["good.png"]["oks"] == pytest.approx(1.0)
    # The model invents joints when it finds nobody; that must not become a number.
    assert report["empty.png"] == {"oks": None, "reason": "no figure found in the render"}
    assert json.loads((out / "eval-report.json").read_text()) == report
    metrics = json.loads((out / "good.metrics.json").read_text())
    assert metrics["seed"] == 42 and metrics["pose_match"] == report["good.png"]

    page = build_gallery(out).read_text(encoding="utf-8")
    assert "pose match 100%" in page
    assert "no figure found in the render" in page


def test_gallery_without_scores_shows_none(tmp_path):
    out = _folder(tmp_path, "good")
    assert "pose match" not in build_gallery(out).read_text(encoding="utf-8")


def test_missing_photo_is_reported_and_the_rest_still_scored(tmp_path):
    out = _folder(tmp_path, "good", "orphan")
    (out / "orphan.metrics.json").write_text(json.dumps({"input_photo": "gone.png"}))
    report = evaluate_folder(out, _detector(tmp_path, {"good": (POSE, CONF)}))
    assert report["orphan.png"]["oks"] is None
    assert "gone.png" in report["orphan.png"]["reason"]
    assert report["good.png"]["oks"] == pytest.approx(1.0)
