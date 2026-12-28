"""What the user says goes before what the program found, also after a new analysis."""

import csv
import io

import numpy as np
import pytest
from pydantic import ValidationError
from test_court import SIZE, clicks
from test_gui import INFO, client, session, video, wait  # noqa: F401
from test_match import FakeRally

from tennis_motion.calibrate import calibrate
from tennis_motion.corrections import Fix, apply_fixes, fixes_file, load_fixes, save_fixes
from tennis_motion.schema import BallEvent, BallPath

BALL = BallPath(np.tile([800.0, 500.0], (300, 1)), np.ones(300, bool), 30.0)


def hit(seconds, end=0):
    return BallEvent("hit", seconds, end, np.array([700.0, 400.0]))


def bounce(seconds):
    return BallEvent("bounce", seconds, -1, np.array([900.0, 300.0]))


FOUND = [hit(1.0), bounce(1.6), hit(2.0, 1), bounce(2.7), hit(3.1)]


def fixed(*fixes, change_ends=()):
    return apply_fixes(FOUND, [Fix(**f) for f in fixes], BALL, SIZE, list(change_ends))


def test_a_correction_changes_only_the_nearest_event_of_its_kind():
    out = fixed({"kind": "hit", "seconds": 2.05, "player": 0, "stroke": "backhand"})
    assert [(e.kind, e.end, e.stroke, e.corrected) for e in out] == [
        ("hit", 0, None, False),
        ("bounce", -1, None, False),
        ("hit", 0, "backhand", True),
        ("bounce", -1, None, False),
        ("hit", 0, None, False),
    ]
    assert out[2].xy.tolist() == [700, 400]


def test_events_are_added_in_order_and_removed():
    out = fixed(
        {"kind": "bounce", "seconds": 3.6, "x": 0.5, "y": 0.25, "call": "out"},
        {"kind": "hit", "seconds": 0.4, "player": 1},
        {"kind": "bounce", "seconds": 1.6, "remove": True},
        {"kind": "hit", "seconds": 9.0, "remove": True},  # there is nothing to remove
    )
    assert [e.seconds for e in out] == [0.4, 1.0, 2.0, 2.7, 3.1, 3.6]
    assert out[0].xy.tolist() == [800, 500]  # where the ball was then
    assert (out[-1].xy.tolist(), out[-1].call) == ([SIZE[0] / 2, SIZE[1] / 4], "out")


def test_the_last_word_counts():
    same = {"kind": "hit", "seconds": 1.0}
    out = fixed(
        {**same, "player": 0, "stroke": "serve"}, {**same, "player": 1}, {**same, "remove": True}
    )
    assert [e.seconds for e in out] == [1.6, 2.0, 2.7, 3.1]


def test_a_player_stays_the_same_after_a_change_of_ends():
    fix = {"kind": "hit", "seconds": 2.0, "player": 0}
    assert fixed(fix)[2].end == 0
    assert fixed(fix, change_ends=[1.8])[2].end == 1


def test_a_correction_holds_when_the_event_is_not_found_again():
    fix = Fix(kind="hit", seconds=2.0, player=1, stroke="forehand")
    (e,) = apply_fixes([], [fix], BALL, SIZE, [])
    assert (e.seconds, e.end, e.stroke) == (2.0, 1, "forehand")


@pytest.mark.parametrize(
    "bad",
    [
        {"kind": "hit", "seconds": 1},
        {"kind": "bounce", "seconds": 1, "x": 0.5},
        {"kind": "bounce", "seconds": 1, "x": 0.5, "y": 1.5},
        {"kind": "hit", "seconds": float("nan"), "player": 0},
        {"kind": "hit", "seconds": 1, "player": 2},
    ],
)
def test_incomplete_corrections_are_refused(bad):
    with pytest.raises(ValidationError):
        Fix(**bad)


def test_the_file_keeps_the_steps(tmp_path):
    film = tmp_path / "a.mp4"
    steps = [[Fix(kind="hit", seconds=1, player=0)], [Fix(kind="hit", seconds=1, remove=True)]]
    save_fixes(film, steps)
    assert load_fixes(film) == steps
    save_fixes(film, [])
    assert load_fixes(film) == [] and not fixes_file(film).exists()
    fixes_file(film).write_text("{")
    with pytest.raises(ValueError, match="damaged"):
        load_fixes(film)


def test_a_rally_is_corrected_in_the_app(client, session):  # noqa: F811
    url = session + "/corrections"
    first = {"kind": "hit", "seconds": 0.3, "player": 0, "stroke": "serve"}
    assert client.post(url, json={"fixes": [first]}).status_code == 400  # not analysed yet
    client.post(session + "/analysis")
    wait(client, session)
    before = client.get(session + "/results").json()
    assert (before["shots"], before["corrections"]) == ([], 0)
    assert client.delete(url).status_code == 400  # nothing to undo

    spot = calibrate(clicks(), SIZE).to_image(np.array([1.0, 5.0])) / SIZE
    land = {"kind": "bounce", "seconds": 0.8, "x": spot[0], "y": spot[1]}
    client.post(url, json={"fixes": [first, land]})
    back = {"kind": "hit", "seconds": 1.2, "player": 1, "stroke": "backhand"}
    new = client.post(url, json={"fixes": [back]}).json()
    assert [(s["player"], s["stroke"], s["rally"]) for s in new["shots"]] == [
        (0, "serve", 0),
        (1, "backhand", 0),
    ]
    (b,) = new["bounces"]
    assert (b["shot"], b["corrected"]) == (0, True)
    assert (b["x"], b["y"]) == pytest.approx((1, 5), abs=0.15)
    assert new["corrections"] == 2
    assert new["kpis"]["rallies"]["longest"] == 2

    # What the page shows, the files, and the results of the next analysis all agree.
    calls = FakeRally.calls
    for _ in range(2):
        r = client.get(session + "/results").json()
        assert {k: r[k] for k in new} == new
        assert r["players"] == before["players"]
        rows = list(csv.DictReader(io.StringIO(client.get(session + "/files/shots.csv").text)))
        assert [(s["stroke"], s["corrected"]) for s in rows] == [
            ("serve", "yes"),
            ("backhand", "yes"),
        ]
        client.post(session + "/analysis")
        wait(client, session)
    assert FakeRally.calls == calls
    client.post(session + "/calibration", json={"points": clicks(), "save": True})
    client.post(session + "/analysis")
    wait(client, session)
    assert client.get(session + "/results").json()["shots"] == new["shots"]
    assert len(client.get(session + "/files/corrections.json").json()) == 2

    assert len(client.delete(url).json()["shots"]) == 1
    assert client.delete(url).json()["shots"] == []
    assert client.get(session + "/results").json()["kpis"] == before["kpis"]
    assert client.get(session + "/files/corrections.json").status_code == 404


def test_corrections_that_cannot_be_used_change_nothing(client, session, tmp_path):  # noqa: F811
    client.post(session + "/analysis")
    wait(client, session)
    url, fix = session + "/corrections", {"kind": "hit", "seconds": 1, "player": 0}
    late = client.post(url, json={"fixes": [{**fix, "seconds": 99}]})
    assert "after the end" in late.json()["error"]
    assert client.post(url, json={"fixes": []}).status_code == 400
    who = client.post(url, json={"fixes": [{"kind": "hit", "seconds": 1}]})
    assert (who.status_code, "Choose who hit" in who.json()["error"]) == (400, True)

    (folder,) = (tmp_path / "data" / "sessions").iterdir()
    (folder / "video.court.events.npz").unlink()  # as after an update of the program
    assert "Analyse this match again" in client.post(url, json={"fixes": [fix]}).json()["error"]
    assert not (folder / "video.court.fixes.json").exists()


def test_badminton_has_no_shots_to_correct(client, session, tmp_path):  # noqa: F811
    new = client.post("/api/sessions", json={**INFO, "sport": "badminton"}).json()["id"]
    r = client.post(
        f"/api/sessions/{new}/corrections",
        json={"fixes": [{"kind": "hit", "seconds": 1, "player": 0}]},
    )
    assert r.status_code == 400
