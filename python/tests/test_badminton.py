"""Badminton: another court with its own lines, and players only."""

import json

import numpy as np
import pytest
from court_sim import draw_court_scene
from test_court import SIZE, camera
from test_gui import INFO, client, wait  # noqa: F401
from test_match import FPS, detections, video  # noqa: F401
from typer.testing import CliRunner

from tennis_motion.calibrate import calibrate
from tennis_motion.cli import app
from tennis_motion.config import court_file, load_court_config
from tennis_motion.court import BADMINTON, Calibration, CourtError
from tennis_motion.find_court import find_court
from tennis_motion.match import analyze_match
from tennis_motion.movement import summarize, to_paths
from tennis_motion.pose import POSE_MODELS, PoseModel
from tennis_motion.schema import Detections
from tennis_motion.tracking import COURT_TRACKERS
from tennis_motion.viewpoint import advice, viewpoint

VIEW = {"at": (-4.0, -9.0, 2.0), "f": 805.0, "k1": -0.02}  # a phone in the corner
YELLOW, WHITE = (40, 200, 225), (225, 230, 228)


def clicks(**view):
    px = camera(np.array([*BADMINTON.landmarks.values()]), **view)
    inside = ((px >= 0) & (px <= SIZE)).all(1)
    names = zip(BADMINTON.landmarks, px.tolist(), inside, strict=True)
    return {n: tuple(p) for n, p, ok in names if ok}


def rally(seconds=2):
    t = np.arange(int(seconds * FPS)) / FPS
    near = np.column_stack([1.8 * np.sin(1.1 * t), -4 + 2 * np.sin(0.9 * t)])
    far = np.column_stack([-1.5 * np.sin(1.3 * t), 4 + 1.8 * np.sin(0.7 * t)])
    return np.array([near, far])


@POSE_MODELS.register("fake_badminton")
class FakeBadminton(PoseModel):
    def __init__(self):
        self.found = iter(detections(rally(), others=[]))

    def detect(self, frames):
        whole = (SIZE[1], SIZE[0])
        return [next(self.found) if f.shape[:2] == whole else Detections.empty() for f in frames]


def test_the_court_has_the_official_size():
    x, y = np.array([*BADMINTON.landmarks.values()]).T
    assert (np.ptp(x), np.ptp(y)) == pytest.approx((6.10, 13.40))
    half = BADMINTON.landmarks
    corner = np.array(half["far_back_right_doubles"])
    assert corner - half["far_long_service_right"] == pytest.approx([0, 0.76])
    assert half["far_short_service_right_singles"] == pytest.approx((2.59, 1.98))


@pytest.mark.parametrize("paint", [WHITE, YELLOW], ids=["white", "yellow"])
def test_the_lines_are_found_from_a_corner(paint):
    picture = draw_court_scene(1, kind=BADMINTON, paint=paint, **VIEW)
    c = calibrate(find_court([picture], BADMINTON), SIZE, BADMINTON)
    spots = np.array([(x, y) for x in (-2.0, 0.0, 2.0) for y in (-4.0, -1.0, 3.0, 6.0)])
    assert np.linalg.norm(c.to_court(camera(spots, **VIEW)) - spots, axis=1).max() < 0.15


def test_the_file_remembers_the_sport(tmp_path):
    c = calibrate(clicks(), SIZE, BADMINTON)
    c.save(tmp_path / "a.json")
    assert Calibration.load(tmp_path / "a.json").court is BADMINTON
    d = json.loads((tmp_path / "a.json").read_text())
    for sport, ok in (("curling", False), (None, True)):
        d.pop("sport", None)
        if sport:
            d["sport"] = sport
        (tmp_path / "b.json").write_text(json.dumps(d))
        if ok:  # from before there was a choice
            assert Calibration.load(tmp_path / "b.json").sport == "tennis"
        else:
            with pytest.raises(CourtError):
                Calibration.load(tmp_path / "b.json")


def test_wrong_points_name_the_right_sport():
    p = clicks()
    names = list(p)
    with pytest.raises(CourtError, match="badminton court"):
        calibrate(dict(zip(names, reversed(p.values()), strict=True)), SIZE, BADMINTON)


def test_players_are_followed_and_the_next_court_is_left_out():
    c, cfg = calibrate(clicks(), SIZE, BADMINTON), load_court_config(court_file("badminton"))
    truth = rally(10)
    beside = [(6.0, -3.0), (6.5, 4.0), (0.0, 10.5)]
    # The next court's players are always found, and this court's players only most of the time.
    found = detections(truth, miss=0.3, others=beside)
    tracks = COURT_TRACKERS.build(cfg.tracker).track(found, c, FPS)
    paths = to_paths(tracks, c, FPS, cfg.positions)
    off = np.linalg.norm(paths.xy - truth, axis=2)
    assert np.isfinite(off).mean() > 0.9
    assert np.nanmax(off) < 1
    for s in summarize(paths, cfg.movement, c.court):
        assert list(s.zones) == ["front third", "middle third", "back third"]
        assert sum(s.zones.values()) == pytest.approx(1)


def test_a_low_camera_gets_advice_without_talking_of_bounces():
    low = {"at": (-4.0, -9.0, 1.5), "f": 805.0}
    c = calibrate(clicks(**low), SIZE, BADMINTON)
    assert viewpoint(c).height == pytest.approx(1.5, abs=0.05)
    assert any("1.5 m high" in t for t in advice(c))
    assert not any("bounce" in t for t in advice(c))
    high = calibrate(clicks(at=(0.0, -11.0, 3.0), f=805.0), SIZE, BADMINTON)
    assert not any("high" in t for t in advice(high))


def test_the_ball_steps_refuse_badminton(video):  # noqa: F811
    calibrate(clicks(), SIZE, BADMINTON).save(video.with_suffix(".court.json"))
    with pytest.raises(ValueError, match="only works in tennis"):
        analyze_match(video, load_court_config(court_file("tennis")))


def test_the_command_picks_the_settings_for_the_sport(video):  # noqa: F811
    points = video.with_name("points.json")
    points.write_text(json.dumps({"size": SIZE, "points": clicks()}))
    run = CliRunner().invoke
    args = ["calibrate", str(video), "--points", str(points), "--sport", "badminton"]
    assert run(app, args).exit_code == 0
    out = run(app, ["court", str(video), "--set", "pose.name=fake_badminton"])
    assert out.exit_code == 0, out.output
    assert "middle third" in out.output
    assert "Ball" not in out.output


def test_from_video_to_results_in_the_app(client, video, tmp_path):  # noqa: F811
    (tmp_path / "configs" / "badminton.yaml").write_text(
        "extends: court.yaml\npose: {name: fake_badminton}\nball: null\n"
    )
    new = client.post("/api/sessions", json={**INFO, "sport": "badminton"}).json()
    assert new["sport"] == "badminton"
    url = "/api/sessions/" + new["id"]
    client.put(url + "/video?name=a.avi", content=video.read_bytes())
    court = client.get("/api/court?sport=badminton").json()
    assert set(court["landmarks"]) == set(BADMINTON.landmarks)
    r = client.post(url + "/calibration", json={"points": clicks(), "save": True})
    assert r.status_code == 200, r.text
    assert client.patch(url, json={"sport": "tennis"}).status_code == 400
    client.post(url + "/analysis")
    assert wait(client, url)["status"] == "ready"
    r = client.get(url + "/results").json()
    assert r["ball"] is None and r["kpis"] is None
    assert r["players"][0]["stats"]["known"] > 0.8

    # A tennis match can't use this court.
    other = "/api/sessions/" + client.post("/api/sessions", json=INFO).json()["id"]
    client.put(other + "/video?name=a.avi", content=video.read_bytes())
    assert client.get(other).json()["same_size"] == []
    copy = client.post(other + "/calibration/copy", json={"from": new["id"]})
    assert copy.status_code == 400
    assert client.get("/api/court?sport=curling").status_code == 404
