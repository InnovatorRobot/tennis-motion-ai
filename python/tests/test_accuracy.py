"""Numbers about the program itself, from rallies that the user checked."""

import json

import numpy as np
import pytest
from test_court import SIZE, clicks
from test_gui import client, session, video, wait  # noqa: F401

from tennis_motion.accuracy import Checked, checked_rallies, compare, interval, table, total
from tennis_motion.calibrate import calibrate
from tennis_motion.corrections import Fix, apply_fixes
from tennis_motion.rally import Bounce, Shot
from tennis_motion.schema import BallEvent, BallPath

ALL = [Checked(0, 100)]


def shot(seconds, player=0, stroke="forehand"):
    return Shot(seconds, player, stroke, None, None, 0)


def bounce(seconds, call="in", shot=0):
    return Bounce(seconds, 0.0, 5.0, 0.1, call, 0, shot)


def test_every_kind_of_mistake_is_counted():
    real = [shot(1), shot(2, 1, "backhand"), shot(3), shot(4, 1, "unknown")]
    found = [shot(1.1), shot(2, 0, "forehand"), shot(4, 1, "forehand"), shot(5), shot(6)]
    landed = [bounce(1.5), bounce(2.5, "out"), bounce(3.5, "unclear"), bounce(4.5)]
    seen = [bounce(1.5), bounce(2.5, "in"), bounce(3.5, "in"), bounce(0.2, shot=None)]
    assert compare((real, landed), (found, seen), ALL) == {
        "hits_found": (3, 4),
        "hits_real": (3, 5),
        "players": (2, 3),
        "strokes": (1, 2),  # nobody knows the fourth
        "landings_found": (3, 4),
        "landings_real": (3, 3),
        "calls": (1, 2),  # too close to tell counts neither way
    }


def test_an_event_is_matched_once_and_with_the_closest():
    counts = compare(([shot(1.0)], []), ([shot(0.85, 1), shot(1.05)], []), ALL)
    assert (counts["hits_found"], counts["hits_real"]) == ((1, 1), (1, 2))
    assert counts["players"] == (1, 1)


def test_only_checked_rallies_count():
    counts = compare(([shot(1), shot(9)], []), ([shot(1)], []), [Checked(0, 5)])
    assert counts["hits_found"] == (1, 1)
    assert "Landings that were found" not in [r["name"] for r in table(counts)]
    assert total([counts, counts])["hits_found"] == (2, 2)


def test_marks_replace_and_remove_each_other():
    def mark(a, b, **more):
        return Fix(kind="rally", seconds=a, until=b, **more)

    assert checked_rallies([mark(5, 8), mark(1, 3), mark(1, 4)]) == [Checked(1, 4), Checked(5, 8)]
    assert checked_rallies([mark(1, 3), mark(5, 8), mark(2, 2, remove=True)]) == [Checked(5, 8)]


def test_the_interval_is_wide_for_few_shots():
    low, high = interval(9, 10)
    assert (low, high) == pytest.approx((0.596, 0.982), abs=0.001)  # known values of Wilson
    assert interval(5, 5)[1] == 1 and interval(0, 5)[0] == pytest.approx(0)


def test_a_better_program_does_not_change_the_truth():
    """What a new version finds, or misses, in a checked rally is its result and not the truth."""
    ball = BallPath(np.zeros((300, 2)), np.ones(300, bool), 30.0)
    fixes = [Fix(kind="rally", seconds=0, until=5), Fix(kind="hit", seconds=1, player=0)]
    later = [BallEvent("hit", s, 0, np.zeros(2)) for s in (2.0, 3.0, 7.0)]
    assert [e.seconds for e in apply_fixes(later, fixes, ball, SIZE, [])] == [1.0, 7.0]


def test_a_checked_rally_in_the_app(client, session):  # noqa: F811
    url = session + "/corrections"
    client.post(session + "/analysis")
    wait(client, session)
    rally = {"kind": "rally", "seconds": 0.3, "until": 1.2}
    assert "no shots" in client.post(url, json={"fixes": [rally]}).json()["error"]
    assert client.get("/api/accuracy").json() == {"matches": 0, "rallies": 0, "table": []}

    x, y = calibrate(clicks(), SIZE).to_image([1.0, 5.0]) / SIZE
    before = client.post(
        url,
        json={
            "fixes": [
                {"kind": "hit", "seconds": 0.3, "player": 0, "stroke": "serve"},
                {"kind": "bounce", "seconds": 0.8, "x": x, "y": y},
                {"kind": "hit", "seconds": 1.2, "player": 1, "stroke": "backhand"},
            ]
        },
    ).json()
    assert (before["checked"], before["accuracy"]) == ([], None)
    after = client.post(url, json={"fixes": [rally]}).json()
    assert (after["shots"], after["kpis"]) == (before["shots"], before["kpis"])
    assert [b["call"] for b in after["bounces"]] == [b["call"] for b in before["bounces"]]
    (c,) = after["checked"]
    assert c["start"] <= 0.3 and c["end"] >= 1.2

    # The fake match has no ball, so the program missed all of it.
    first = after["accuracy"][0]
    assert (first["name"], first["right"], first["of"]) == ("Shots that were found", 0, 2)
    client.post(session + "/analysis")
    wait(client, session)
    assert client.get(session + "/results").json()["accuracy"] == after["accuracy"]
    everything = client.get("/api/accuracy").json()
    assert (everything["matches"], everything["rallies"]) == (1, 1)
    assert everything["table"] == after["accuracy"]
    saved = client.get(session + "/files/accuracy.json")
    assert json.loads(saved.text)["counts"]["hits_found"] == [0, 2]

    undone = client.post(url, json={"fixes": [{**rally, "remove": True}]}).json()
    assert (undone["checked"], undone["shots"]) == ([], before["shots"])
    assert client.get("/api/accuracy").json()["matches"] == 0
    assert client.delete(url).json()["checked"] == after["checked"]


@pytest.mark.parametrize("until", [None, 0.1])
def test_a_rally_needs_an_end(until):
    with pytest.raises(ValueError, match="where the rally ends"):
        Fix(kind="rally", seconds=1, until=until)
