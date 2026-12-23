"""A made-up ball, seen by the simulated camera of test_court."""

import csv

import cv2
import numpy as np
import pytest
import test_match  # registers the made-up pose model
from test_court import SIZE, camera
from typer.testing import CliRunner

from tennis_motion.ball import Distinct, find_path
from tennis_motion.ball.moving_spots import MovingSpots, connected
from tennis_motion.cli import app
from tennis_motion.schema import BallPath

FPS = 30.0
H = SIZE[1]


def flight(start, end, up, seconds):
    """Metres at 30 frames per second, from hit to bounce under gravity."""
    t = np.arange(round(seconds * FPS)) / FPS
    ground = np.array(start[:2]) + np.outer(t / seconds, np.subtract(end, start[:2]))
    return np.column_stack([ground, start[2] + up * t - 4.9 * t**2])


def rally():
    """Pixels: a shot from the near baseline, its bounce, the return and its bounce."""
    parts = [
        flight((1.0, -11.0, 1.0), (-2.5, 8.0), 4.1, 1.0),
        flight((-2.5, 8.0, 0.1), (-3.0, 12.0), 4.0, 0.4),
        flight((-3.0, 12.0, 1.0), (2.0, -7.0), 4.9, 1.15),
        flight((2.0, -7.0, 0.1), (3.0, -11.0), 4.2, 0.4),
    ]
    return camera(np.concatenate(parts))


def spots(ball, seed=0, noise=0.7, miss=0.05):
    """The ball among the moving arms and legs of two players, and stray spots."""
    rng = np.random.default_rng(seed)
    out = []
    for t, xy in enumerate(ball):
        near = camera(np.array([[1 + 0.08 * t, -12.0, 1.0]]))[0]
        far = camera(np.array([[-3 + 0.05 * t, 12.6, 1.0]]))[0]
        limbs = [rng.normal(near, 45, (12, 2)), rng.normal(far, 14, (8, 2))]
        found = [*limbs, rng.uniform(0, SIZE, (8, 2))]
        if rng.random() > miss:
            found.append((xy + rng.normal(0, noise, 2))[None])
        out.append(np.concatenate(found))
    return out


def off(path, ball):
    return np.linalg.norm(path.xy - ball, axis=1)


@pytest.mark.parametrize("seed", range(4))
def test_follows_the_ball_through_hits_and_bounces(seed):
    ball = rally()
    miss = off(find_path(spots(ball, seed), FPS, H), ball)
    known = np.isfinite(miss)
    assert known.mean() > 0.85
    assert (miss[known] < 10).mean() > 0.95


def test_short_gaps_are_filled_and_long_ones_stay_empty():
    ball = rally()
    s = [xy[None] for xy in ball]
    for t in [*range(10, 13), *range(45, 65)]:
        s[t] = np.empty((0, 2))
    path = find_path(s, FPS, H)
    assert not path.seen[10:13].any()
    assert (off(path, ball)[10:13] < 8).all()
    assert np.isnan(path.xy[46:64]).all()
    assert path.seen[70:].mean() > 0.9


def test_two_rallies_with_a_long_break():
    ball = rally()
    s = [xy[None] for xy in ball]
    path = find_path([*s, *[np.empty((0, 2))] * 150, *s], FPS, H)
    n = len(ball)
    assert path.seen[:n].mean() > 0.9
    assert not path.seen[n : n + 150].any()
    assert path.seen[-n:].mean() > 0.9


def test_players_alone_are_no_ball():
    ball = np.full((90, 2), -1000.0)  # never in the picture
    assert find_path(spots(ball, miss=1.0), FPS, H).seen.mean() < 0.15


def test_nothing_to_see():
    for n in (0, 1, 40):
        path = find_path([np.empty((0, 2))] * n, FPS, H)
        assert path.xy.shape == (n, 2)
        assert not path.seen.any()


def draw(ball, repeat=0):
    """Pictures with a yellow ball on a court with lines. Every `repeat`th one is shown twice."""
    rng = np.random.default_rng(0)
    court = np.full((H, SIZE[0], 3), (140, 90, 60), np.uint8)
    cv2.line(court, (0, 700), (SIZE[0], 640), (250, 250, 250), 6)
    grain = rng.integers(0, 5, court.shape, np.uint8)
    for i, xy in enumerate(ball):
        f = cv2.add(court, np.roll(grain, 7 * i, axis=1))
        cv2.circle(f, xy.round().astype(int).tolist(), 5, (90, 250, 225), -1, cv2.LINE_AA)
        yield f
        if repeat and i % repeat == repeat - 1:
            yield f


def test_finds_the_ball_in_pictures_with_repeats():
    ball = rally()[:50]
    frames = Distinct(draw(ball, repeat=5))
    found = MovingSpots().detect(frames, FPS)
    assert len(found) == 50
    assert frames.index == [i for i in range(50) for _ in range(2 if i % 5 == 4 else 1)]
    miss = off(find_path(found, FPS, H), ball)
    assert np.isfinite(miss).mean() > 0.8
    assert np.nanmax(miss) < 5


@pytest.mark.parametrize("n", [0, 1, 5])
def test_very_short_videos(n):
    frames = Distinct(draw(rally()[:n]))
    found = MovingSpots().detect(frames, FPS)
    assert len(found) == n == len(frames.index)


def test_a_still_picture_has_no_repeats_or_ball():
    still = Distinct([np.full((H, SIZE[0], 3), 90, np.uint8)] * 20)
    assert [len(s) for s in MovingSpots().detect(still, FPS)] == [0] * 20
    assert still.index == list(range(20))


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "match.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for f in draw(rally()[:60]):
        w.write(f)
    w.release()
    test_match.COURT.save(path.with_suffix(".court.json"))
    return path


def test_command_exports_the_ball_and_reuses_the_spots(video, monkeypatch):
    args = ["court", str(video), "--set", "pose.name=fake_rally"]
    out = CliRunner().invoke(app, args)
    assert out.exit_code == 0, out.output
    assert "Ball: found in" in out.output
    table = video.with_suffix(".court.ball.csv")
    rows = list(csv.DictReader(table.open()))
    assert len(rows) == 60  # every picture, while the players have 10 positions per second
    known = [i for i, r in enumerate(rows) if r["status"] != "unknown"]
    xy = np.array([(float(rows[i]["x_px"]), float(rows[i]["y_px"])) for i in known])
    assert len(known) > 45
    assert np.linalg.norm(xy - rally()[known], axis=1).max() < 6

    def fail(*_):
        raise AssertionError("The saved spots weren't used")

    first = table.read_text()
    with monkeypatch.context() as m:
        m.setattr(MovingSpots, "detect", fail)
        assert CliRunner().invoke(app, [*args, "--no-map-video"]).exit_code == 0
        assert table.read_text() == first
        other = [*args, "--no-map-video", "--set", "ball.params.contrast=20"]
        assert "weren't used" in str(CliRunner().invoke(app, other).exception)


def test_app_gets_shares_of_the_picture():
    from tennis_motion.gui.sessions import ball_json

    xy = np.array([[960.0, 270.0], [np.nan, np.nan]])
    b = ball_json(BallPath(xy, np.array([True, False]), 50.0), (1920, 1080))
    assert b == {"fps": 50.0, "xy": [[0.5, 0.25], None], "found": 0.5}
    assert ball_json(None, SIZE) is None


def test_connected_pixels_are_the_same_as_in_opencv():
    rng = np.random.default_rng(0)
    for share in [0, 0.02, 0.1, 0.3, 0.5, 0.8, 1] * 20:
        mask = (rng.random(rng.integers(1, 40, 2)) < share).astype(np.uint8)
        _, _, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
        want = sorted(zip(stats[1:, 4].tolist(), centres[1:].round(6).tolist(), strict=True))
        area, xy = connected(mask)
        assert sorted(zip(area.tolist(), xy.round(6).tolist(), strict=True)) == want
