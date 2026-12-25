"""The simulated camera uses OpenCV's lens model, which differs from the one that is fitted."""

import json

import cv2
import numpy as np
import pytest
from typer.testing import CliRunner

from tennis_motion.calibrate import calibrate, draw_court, read_points
from tennis_motion.cli import app
from tennis_motion.court import LANDMARKS, Calibration, CourtError

SIZE = (1920, 1080)
# Where players stand, including behind the baselines. None of these are landmarks.
FEET = np.array([(x, y) for x in (-5.0, -1.5, 2.0, 5.0) for y in (-13.0, -8.0, -2.0, 4.0, 13.0)])


def camera(court, k1=0.0, at=(0.5, -20.0, 6.0), target=(0.0, 0.0), f=1250.0):
    """Pixels of (N, 2) ground points or (N, 3) points, for a camera that looks at `target`."""
    at = np.array(at)
    z = np.array([*target, 0.0]) - at
    z /= np.linalg.norm(z)
    x = np.cross(z, [0, 0, 1])
    x /= np.linalg.norm(x)
    R = np.array([x, np.cross(z, x), z])
    K = np.array([[f, 0, SIZE[0] / 2], [0, f, SIZE[1] / 2], [0, 0, 1]])
    points = np.zeros((len(court), 3))
    points[:, : court.shape[1]] = court
    px, _ = cv2.projectPoints(points, cv2.Rodrigues(R)[0], -R @ at, K, np.array([k1, 0, 0, 0.0]))
    return px[:, 0]


def clicks(names=None, noise=0.0, seed=0, **kw):
    names = list(names or LANDMARKS)
    px = camera(np.array([LANDMARKS[n] for n in names]), **kw)
    px = px + np.random.default_rng(seed).normal(0, noise, px.shape)
    return {n: tuple(p) for n, p in zip(names, px.tolist(), strict=True)}


CORNERS = ["near_left_doubles", "near_right_doubles", "far_left_doubles", "far_right_doubles"]


def error(c, **kw):
    return np.linalg.norm(c.to_court(camera(FEET, **kw)) - FEET, axis=1)


@pytest.mark.parametrize("names", [CORNERS, None], ids=["4 corners", "all points"])
def test_exact_clicks_recover_positions(names):
    c = calibrate(clicks(names), SIZE)
    assert error(c).max() < 0.001
    np.testing.assert_allclose(c.to_image(FEET), camera(FEET), atol=0.01)


def test_a_camera_at_the_side_works():
    side = {"at": (-16.0, 3.0, 6.0), "f": 900.0}
    assert error(calibrate(clicks(**side), SIZE), **side).max() < 0.001


def test_a_camera_that_sees_only_the_far_half_works():
    half = {"at": (0.5, 2.0, 5.0), "target": (0.0, 12.0), "f": 800.0}
    c = calibrate(clicks([n for n in LANDMARKS if n.startswith("far")], **half), SIZE)
    spot = np.array([[1.0, 9.0]])
    np.testing.assert_allclose(c.to_court(camera(spot, **half)), spot, atol=0.001)


def test_imprecise_clicks_give_small_errors_and_an_honest_estimate():
    cals = [calibrate(clicks(noise=1.5, seed=s), SIZE) for s in range(10)]
    real = np.mean([error(c).mean() for c in cals])
    estimate = np.mean([np.mean(list(c.errors.values())) for c in cals])
    assert real < 0.15
    assert real / 2 < estimate < real * 4


def test_lens_curvature_is_corrected_only_when_it_matters():
    assert calibrate(clicks(), SIZE).lens == 0
    curved = calibrate(clicks(k1=-0.2), SIZE)
    corners = calibrate(clicks(CORNERS, k1=-0.2), SIZE)  # too few points to see the curvature
    assert curved.lens < 0
    assert error(curved, k1=-0.2).max() < 0.15
    assert error(curved, k1=-0.2).mean() < error(corners, k1=-0.2).mean() / 3


def test_four_points_leave_no_error_estimate():
    assert calibrate(clicks(CORNERS), SIZE).errors == {}


def test_sky_and_points_behind_the_camera_are_nan():
    c = calibrate(clicks(), SIZE)
    assert np.isnan(c.to_court(np.array([960.0, 0.0]))).all()
    assert np.isnan(c.to_image(np.array([0.0, -40.0]))).all()


def test_save_and_load(tmp_path):
    c = calibrate(clicks(k1=-0.2), SIZE)
    c.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == c
    (tmp_path / "bad.json").write_text("[]")
    with pytest.raises(CourtError, match="isn't a court calibration"):
        Calibration.load(tmp_path / "bad.json")


def swap(points, a, b):
    """Exchange two words in all names, as someone would who mixes them up."""
    table = {a: b, b: a}
    return {"_".join(table.get(w, w) for w in n.split("_")): p for n, p in points.items()}


@pytest.mark.parametrize(
    ("points", "message"),
    [
        (clicks(CORNERS[:3]), "at least 4"),
        (clicks([n for n in LANDMARKS if n.startswith("near") and "service" not in n]), "one line"),
        (clicks([*CORNERS[:2], "near_baseline_center", "far_left_doubles"]), "one line"),
        ({**clicks(CORNERS), "net": (1, 1)}, "Unknown court point 'net'"),
        ({**clicks(CORNERS), "near_left_doubles": (-5, 10)}, "outside"),
        ({**clicks(CORNERS), "near_service_left": clicks(CORNERS)[CORNERS[0]]}, "same place"),
        (swap(clicks(), "left", "right"), "mixed up"),
        (swap(clicks(CORNERS), "near", "far"), "mixed up"),
        ({**clicks(), "near_service_left": (900.0, 300.0)}, "Check 'near_service_left' first"),
    ],
)
def test_bad_points_give_a_clear_error(points, message):
    with pytest.raises(CourtError, match=message):
        calibrate(points, SIZE)


def test_points_from_another_video_size_are_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps({"size": [1280, 720], "points": clicks()}))
    with pytest.raises(CourtError, match="Mark them again"):
        read_points(path, SIZE)


def test_command_goes_from_video_to_calibration(tmp_path):
    video = tmp_path / "match.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    for _ in range(3):
        w.write(np.full((SIZE[1], SIZE[0], 3), 90, np.uint8))
    w.release()
    run = CliRunner().invoke
    assert run(app, ["calibrate", str(video)]).exit_code == 0
    page = (tmp_path / "match.court.html").read_text(encoding="utf-8")
    assert "__DATA__" not in page
    assert all(n in page for n in LANDMARKS)

    (tmp_path / "p.json").write_text(json.dumps({"size": SIZE, "points": clicks()}))
    out = run(app, ["calibrate", str(video), "--points", str(tmp_path / "p.json")])
    assert out.exit_code == 0, out.output
    assert "left out of the fit: 0.00 m" in out.output
    assert error(Calibration.load(tmp_path / "match.court.json")).max() < 0.001
    assert (tmp_path / "match.court.jpg").exists()


def test_court_lines_are_drawn_where_they_belong():
    c = calibrate(clicks(k1=-0.2), SIZE)
    frame = draw_court(np.zeros((SIZE[1], SIZE[0], 3), np.uint8), c)
    x, y = camera(np.array([(2.0, 6.40)]), k1=-0.2)[0].round().astype(int)
    assert frame[y - 3 : y + 4, x - 3 : x + 4].any()
