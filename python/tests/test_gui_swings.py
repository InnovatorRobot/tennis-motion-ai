import json

import pytest
import yaml
from conftest import FakePose
from test_gui import connect, wait

from tennis_motion.metrics import METRICS
from tennis_motion.schema import MOMENTS

INFO = {"player": "Alex", "date": "2026-12-01"}


@pytest.fixture
def client(home):
    c = connect(home / "data")
    yield c
    c.app.state.jobs.stop()


def add(client, path, **info):
    """-> the address of an analysed swing"""
    url = "/api/swings/" + client.post("/api/swings", json={**INFO, **info}).json()["id"]
    r = client.put(f"{url}/video?name={path.name}", content=path.read_bytes())
    assert r.json()["status"] == "needs analysis", r.text
    assert client.post(url + "/analysis").status_code == 202
    return url, wait(client, url)


def test_a_forehand_gets_everything_the_old_app_showed(client, home, trained):
    url, s = add(client, home / "forehand_1_0.avi")
    assert (s["status"], s["found"], s["date"]) == ("ready", "forehand", "2026-12-01")
    assert set(s["values"]) <= set(METRICS)
    answer = client.get(url + "/results")
    assert answer.headers["cache-control"] == "no-cache"  # or browsers show old results
    r = answer.json()
    # Resampled from the start of the video, which leaves out the last instant.
    assert len(r["pixels"]) == len(r["speed"]) == 74
    assert [m["name"] for m in r["moments"]] == list(MOMENTS["forehand"])
    for i in range(4):
        assert client.get(f"{url}/moments/{i}").content[:2] == b"\xff\xd8"  # a jpg
    assert client.get(url + "/moments/4").status_code == 404
    assert client.get(url + "/preview.mp4").status_code == 200

    model = client.get("/api/model").json()
    assert model["about"]["players"] == 6
    usable = {m["key"] for m in model["kinds"]["forehand"] if m["used_for_tips"]}
    assert {t["key"] for t in s["tips"]} <= usable
    listed = client.get("/api/swings").json()[0]
    assert listed["values"] == s["values"]  # the progress page reads only the list


def test_tips_match_the_analyzer(client, home, trained):
    from tennis_motion.analyzer import SwingAnalyzer

    _, s = add(client, home / "forehand_1_0.avi")
    a = SwingAnalyzer.from_bundle().video(home / "forehand_1_0.avi", "right")
    assert s["tips"] == [{"key": f.key, "tip": f.tip} for f in a.findings if f.tip]


def test_a_serve_has_its_own_moments_and_measurements(client, home, trained):
    url, s = add(client, home / "serve_1_0.avi")
    model = client.get("/api/model").json()
    assert (s["found"], s["kind"]) == ("serve", "serve")
    assert set(s["values"]) <= {m["key"] for m in model["kinds"]["serve"]}
    assert "contact_height" in s["values"] and "stance" not in s["values"]
    r = client.get(url + "/results").json()
    assert [m["name"] for m in r["moments"]] == list(MOMENTS["serve"])
    assert r["peak"] == r["moments"][2]["seconds"]


def test_the_racket_arm_is_found_from_all_swings_of_a_player(client, home, trained):
    url, s = add(client, home / "forehand_1_0.avi")
    assert (s["arm"], s["arm_found"]) == ("auto", "right")
    folder = home / "data" / "swings" / s["id"]
    analysis = json.loads((folder / "analysis.json").read_text())
    # Pretend that this swing was hard to read, so that the app has to ask.
    analysis.update(arm_evidence=-9, arm_found="left", arm_sure=False)
    (folder / "analysis.json").write_text(json.dumps(analysis))
    assert not client.get(url).json()["arm_sure"]
    _, other = add(client, home / "forehand_1_1.avi")
    assert other["arm_found"] == "left"  # the evidence of both swings together
    _, stranger = add(client, home / "forehand_1_1.avi", player="Robin")
    assert stranger["arm_found"] == "right"
    # The user's answer wins from then on, also for this player's next swings.
    assert client.patch(url, json={"arm": "right"}).json()["status"] == "needs analysis"
    client.post(url + "/analysis")
    assert wait(client, url)["arm_found"] == "right"
    _, third = add(client, home / "serve_1_0.avi")
    assert (third["arm_found"], third["arm_sure"]) == ("right", True)
    _, m = add(client, home / "forehand_1_1.avi", player="Kim", mirrored=True)
    assert m["arm_found"] == "left"


def test_without_a_trained_model(client, home):
    assert client.get("/api/model").json()["about"] is None
    _, s = add(client, home / "forehand_1_0.avi", stroke="forehand")
    assert s["status"] == "ready"
    assert s["values"] and not s["tips"]
    _, s = add(client, home / "forehand_1_0.avi")
    assert s["status"] == "needs analysis"
    assert "choose the stroke" in s["job"]["error"]


def test_changing_the_arm_needs_a_new_analysis_but_a_new_name_does_not(client, home, monkeypatch):
    calls = []
    detect = FakePose.detect
    monkeypatch.setattr(FakePose, "detect", lambda *a: calls.append(1) or detect(*a))
    url, s = add(client, home / "forehand_1_0.avi", stroke="forehand", arm="right")
    assert client.patch(url, json={"player": "Robin", "date": "2026-11-30"}).json()["found"]
    # The other arm in a mirrored video is the same arm in the picture.
    assert client.patch(url, json={"arm": "left", "mirrored": True}).json()["found"]
    changed = client.patch(url, json={"mirrored": False}).json()
    assert (changed["status"], changed["values"]) == ("needs analysis", {})
    assert client.get(url + "/moments/0").status_code == 404
    client.post(url + "/analysis")
    again = wait(client, url)
    assert again["values"] != s["values"]
    assert calls == [1]  # the skeleton was kept


def test_deleting_a_swing_removes_its_files_and_nothing_else(client, home):
    url, _ = add(client, home / "forehand_1_0.avi", stroke="forehand")
    other, _ = add(client, home / "forehand_2_0.avi", stroke="forehand")
    assert client.delete(url).status_code == 200
    assert client.get(url).status_code == 404
    assert [p.name for p in (home / "data" / "swings").iterdir()] == [other.split("/")[-1]]
    assert (home / "forehand_1_0.avi").exists()


def test_wrong_input(client, home, monkeypatch):
    for bad in ({"date": "soon"}, {"player": " "}, {"stroke": "volley"}, {"arm": "both"}):
        assert client.post("/api/swings", json={**INFO, **bad}).status_code == 400
    url = "/api/swings/" + client.post("/api/swings", json=INFO).json()["id"]
    assert client.post(url + "/analysis").json()["error"] == "Add a video first."
    monkeypatch.setattr("tennis_motion.gui.server.MAX_SECONDS", 1)
    path = home / "forehand_1_0.avi"
    r = client.put(url + "/video?name=a.avi", content=path.read_bytes())
    assert r.status_code == 400 and "longer than" in r.json()["error"]
    assert client.get(url).json()["status"] == "no video"


def test_a_better_model_changes_the_ranges_of_old_swings(client, home, trained):
    _, s = add(client, home / "forehand_1_0.avi")
    file = home / "artifacts" / "default" / "reference.json"
    ref = json.loads(file.read_text())
    for r in ref["forehand"].values():
        r.update(low=1e6, high=2e6, usable=True)
    file.write_text(json.dumps(ref))
    later = client.get("/api/swings/" + s["id"]).json()
    assert later["values"] == s["values"]
    assert later["tips"] != s["tips"]


def test_ranges_from_another_pose_model_give_no_tips(client, home, trained):
    _, s = add(client, home / "forehand_1_0.avi")
    file = home / "artifacts" / "default" / "reference.json"
    ref = json.loads(file.read_text())
    for r in ref["forehand"].values():
        r.update(low=1e6, high=2e6, usable=True)
    file.write_text(json.dumps(ref))
    url = "/api/swings/" + s["id"]
    assert client.get(url).json()["tips"]
    config = home / "artifacts" / "default" / "config.yaml"
    other = yaml.safe_load(config.read_text())
    other["tracker"]["params"] = {"min_iou": 0.3}
    config.write_text(yaml.safe_dump(other))
    assert client.get("/api/model").json()["about"]["pose"] != s["pose"]
    later = client.get(url).json()
    assert later["tips"] == [] and later["values"] == s["values"]
    # Swings from before the pose model was written down are recognized too.
    results = home / "data" / "swings" / s["id"] / "analysis.json"
    old = json.loads(results.read_text())
    del old["pose"]
    results.write_text(json.dumps(old))
    assert client.get(url).json()["pose"] == s["pose"]
