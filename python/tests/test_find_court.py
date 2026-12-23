"""The app finds the court lines by itself, also from a low corner."""

import cv2
import numpy as np
import pytest
from court_sim import draw_court_scene
from test_court import SIZE, camera
from test_gui import INFO, client  # noqa: F401
from typer.testing import CliRunner

from tennis_motion.calibrate import calibrate
from tennis_motion.cli import app
from tennis_motion.court import Calibration, CourtError
from tennis_motion.find_court import find_court

WIDE = {"f": 805.0, "k1": -0.02}
NEAR = np.stack(np.meshgrid(np.linspace(-5, 5, 6), np.linspace(-11.5, -0.5, 8)), -1).reshape(-1, 2)
VIEWS = {
    "left corner, 1.5 m": (0, {"at": (-7.0, -15.0, 1.5), **WIDE}),
    "right corner, 2 m, clay": (2, {"at": (7.5, -14.5, 2.0), **WIDE}),
    "behind the middle": (1, {"at": (0.5, -20.0, 6.0)}),
}


def off(c, view):
    """The largest error in metres on the near half, where it is in the picture."""
    px = camera(NEAR, **view)
    px = np.where(((px >= 0) & (px < SIZE)).all(1)[:, None], px, np.nan)
    return np.nanmax(np.linalg.norm(c.to_court(px) - NEAR, axis=1))


@pytest.mark.parametrize("name", VIEWS)
def test_the_court_is_found(name):
    seed, view = VIEWS[name]
    c = calibrate(find_court([draw_court_scene(seed, **view)]), SIZE)
    assert off(c, view) < 0.15


def test_no_court_is_made_up():
    view = VIEWS["left corner, 1.5 m"][1]
    with pytest.raises(CourtError, match="Mark the points yourself"):
        find_court([draw_court_scene(1, court=False, **view)])
    with pytest.raises(CourtError):
        find_court([np.full((720, 1280, 3), 90, np.uint8)])


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path = tmp_path_factory.mktemp("film") / "match.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    frame = draw_court_scene(1, **VIEWS["behind the middle"][1])
    for _ in range(9):
        w.write(frame)
    w.release()
    return path


def test_the_app_proposes_the_court_but_does_not_save_it(client, film):  # noqa: F811
    url = "/api/sessions/" + client.post("/api/sessions", json=INFO).json()["id"]
    assert client.get(url + "/calibration/found").status_code == 400  # no video yet
    client.put(url + "/video?name=match.avi", content=film.read_bytes())
    found = client.get(url + "/calibration/found")
    assert found.status_code == 200, found.text
    assert len(found.json()["points"]) >= 12
    assert found.json()["error"] < 0.15
    assert client.get(url).json()["status"] == "needs court"


def test_the_command_can_find_the_court(film):
    out = CliRunner().invoke(app, ["calibrate", str(film), "--find"])
    assert out.exit_code == 0, out.output
    assert (
        off(Calibration.load(film.with_suffix(".court.json")), VIEWS["behind the middle"][1]) < 0.15
    )
