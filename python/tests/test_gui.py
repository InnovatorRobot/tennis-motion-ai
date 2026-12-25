import json
import subprocess
import threading
import time

import imageio_ffmpeg
import pytest
import test_match  # registers the made-up pose model
from starlette.testclient import TestClient
from test_court import SIZE, clicks

from tennis_motion.gui import create_app

video = test_match.video
INFO = {"name": "Final / 2026", "players": [{"name": "Alex"}, {"name": "Robin", "hand": "left"}]}


def connect(folder):
    return TestClient(create_app(folder), base_url="http://127.0.0.1")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("TMOTION_HOME", str(tmp_path))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "court.yaml").write_text(
        "pose: {name: fake_rally}\ntracker: {name: both_ends}\nball: {name: moving_spots}\n"
    )
    c = connect(tmp_path / "data")
    yield c
    c.app.state.jobs.stop()


@pytest.fixture
def session(client, video):
    """The address of a session with a video and a calibrated court."""
    url = "/api/sessions/" + client.post("/api/sessions", json=INFO).json()["id"]
    assert client.get(url).json()["status"] == "no video"
    r = client.put(url + "/video?name=Match.AVI", content=video.read_bytes())
    assert r.json()["status"] == "needs court"
    r = client.post(url + "/calibration", json={"points": clicks(), "save": True})
    assert r.status_code == 200, r.text
    return url


def wait(client, url):
    for _ in range(200):
        s = client.get(url).json()
        if s["status"] != "analysing":
            return s
        time.sleep(0.05)
    raise AssertionError("The analysis never ended")


def test_from_video_to_results(client, session):
    s = client.get(session).json()
    assert s["status"] == "needs analysis"
    assert s["video"]["size"] == list(SIZE)
    assert s["calibration"]["error"] < 0.01
    assert client.get(session + "/results").status_code == 404

    assert client.post(session + "/analysis").status_code == 202
    assert wait(client, session)["status"] == "ready"
    r = client.get(session + "/results").json()
    assert len(r["players"]) == 2
    assert len(r["players"][0]["xy"]) == len(r["players"][0]["seen"]) == 20
    assert r["players"][0]["stats"]["known"] > 0.9
    assert [p["player"] for p in r["kpis"]["players"]] == ["Player 1", "Player 2"]
    assert client.get(session + "/files/kpis.json").status_code == 200
    part = client.get(session + "/preview.mp4", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206  # browsers need this to jump in a video
    assert len(r["ball"]["xy"]) == 60
    assert client.get(session + "/files/ball.csv").text.count("unknown") == 60
    got = client.get(session + "/files/positions.csv")
    assert "Final-2026-positions.csv" in got.headers["content-disposition"]


def test_changing_ends_swaps_the_players_without_finding_them_again(client, session):
    client.post(session + "/analysis")
    wait(client, session)
    before = client.get(session + "/results").json()["players"]
    calls = test_match.FakeRally.calls
    assert client.patch(session, json={"change_ends": [0]}).status_code == 200
    client.post(session + "/analysis")
    wait(client, session)
    after = client.get(session + "/results").json()["players"]
    assert after[0]["xy"] == before[1]["xy"]
    assert test_match.FakeRally.calls == calls


def test_changing_ends_does_not_wait_for_another_analysis(client, session, video, monkeypatch):
    client.post(session + "/analysis")
    wait(client, session)
    other = "/api/sessions/" + client.post("/api/sessions", json=INFO).json()["id"]
    client.put(other + "/video?name=b.avi", content=video.read_bytes())
    client.post(other + "/calibration", json={"points": clicks(), "save": True})
    started, go = threading.Event(), threading.Event()

    def slow(self, frames):
        started.set()
        go.wait(20)
        raise ValueError("Enough.")

    monkeypatch.setattr(test_match.FakeRally, "detect", slow)
    client.post(other + "/analysis")
    try:
        assert started.wait(20)
        client.patch(session, json={"change_ends": [1]})
        client.post(session + "/analysis")
        assert wait(client, session)["status"] == "ready"
        assert client.get(other).json()["status"] == "analysing"
    finally:
        go.set()


def test_marking_the_court_again_removes_old_results(client, session):
    client.post(session + "/analysis")
    wait(client, session)
    client.post(session + "/calibration", json={"points": clicks()})  # only a try
    assert client.get(session).json()["status"] == "ready"
    client.post(session + "/calibration", json={"points": clicks(), "save": True})
    assert client.get(session).json()["status"] == "needs analysis"


def test_a_video_that_browsers_can_play_is_not_copied(client, session, tmp_path):
    (folder,) = (tmp_path / "data" / "sessions").iterdir()
    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(folder / "video.avi")]
    options = ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(folder / "video.mp4")]
    subprocess.run([*ffmpeg, *options], check=True)
    (folder / "video.avi").unlink()
    client.post(session + "/analysis")
    assert wait(client, session)["status"] == "ready"
    assert (folder / "preview.mp4").samefile(folder / "video.mp4")


def test_cancel_and_changes_during_an_analysis(client, session, monkeypatch):
    started, go = threading.Event(), threading.Event()
    detect = test_match.FakeRally.detect

    def slow(self, frames):
        started.set()
        go.wait(10)
        return detect(self, frames)

    monkeypatch.setattr(test_match.FakeRally, "detect", slow)
    client.post(session + "/analysis")
    assert started.wait(10)
    assert client.get(session).json()["job"]["step"] == "Finding the ball and the players"
    assert client.delete(session).status_code == 409
    client.delete(session + "/analysis")
    go.set()
    s = wait(client, session)
    assert (s["status"], s["job"]["state"]) == ("needs analysis", "cancelled")


def test_a_failed_analysis_explains_itself(client, session, monkeypatch):
    def fail(self, frames):
        raise ValueError("Something is wrong with this video.")

    monkeypatch.setattr(test_match.FakeRally, "detect", fail)
    client.post(session + "/analysis")
    assert wait(client, session)["job"]["error"] == "Something is wrong with this video."


def test_sessions_survive_a_restart(client, session, tmp_path):
    again = connect(tmp_path / "data")
    s = again.get("/api/sessions").json()
    assert [(x["name"], x["status"]) for x in s] == [("Final / 2026", "needs analysis")]


def test_calibration_of_the_same_camera_can_be_reused(client, session, video):
    new = "/api/sessions/" + client.post("/api/sessions", json=INFO).json()["id"]
    client.put(new + "/video?name=b.avi", content=video.read_bytes())
    other = client.get(new).json()["same_size"][0]["id"]
    assert client.post(new + "/calibration/copy", json={"from": other}).status_code == 200
    assert client.get(new).json()["status"] == "needs analysis"


def test_delete_removes_only_that_session(client, session, tmp_path):
    other = client.post("/api/sessions", json=INFO).json()["id"]
    assert client.delete(session).status_code == 200
    assert [p.name for p in (tmp_path / "data" / "sessions").iterdir()] == [other]


def test_mistakes_get_a_clear_message(client, session):
    few = client.post(session + "/calibration", json={"points": dict([*clicks().items()][:2])})
    assert (few.status_code, "at least 4" in few.json()["error"]) == (400, True)
    assert client.post("/api/sessions", json={**INFO, "name": " "}).status_code == 400
    new = "/api/sessions/" + client.post("/api/sessions", json=INFO).json()["id"]
    text = client.put(new + "/video?name=notes.txt", content=b"hello")
    assert "Choose a video file" in text.json()["error"]
    broken = client.put(new + "/video?name=a.mp4", content=b"hello")
    assert "can't be opened" in broken.json()["error"]
    assert client.get(new).json()["status"] == "no video"
    assert client.get("/api/sessions/ffffffffffff").status_code == 404


def test_other_websites_and_files_are_out_of_reach(client, session):
    assert client.get("/api/sessions", headers={"Host": "evil.example"}).status_code == 400
    evil = {"Origin": "https://evil.example"}
    assert client.post("/api/sessions", json=INFO, headers=evil).status_code == 403
    for path in ("/files/session.json", "/files/..%2Fsession.json"):
        assert client.get(session + path).status_code == 404
    assert client.get("/api/sessions/..%2F..").status_code == 404


def test_pages_are_served(client):
    assert "Tennis Motion AI" in client.get("/").text
    for name in ("app.js", "calibrate.js", "dashboard.js", "util.js", "style.css"):
        assert client.get("/static/" + name).status_code == 200


def test_results_never_contain_invalid_json_numbers(client, session, tmp_path):
    client.post(session + "/analysis")
    wait(client, session)

    def refuse(name):
        raise AssertionError(name)

    json.loads(client.get(session + "/results").text, parse_constant=refuse)
