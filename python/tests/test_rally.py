"""Hits, bounces, shots and rallies in made-up rallies, and a camera that moves."""

import csv
from itertools import pairwise

import cv2
import numpy as np
import pytest
from rally_sim import filmed
from test_court import SIZE, clicks
from test_phone import CORNER, WIDE, visible

from tennis_motion.ball import near_play
from tennis_motion.calibrate import calibrate
from tennis_motion.config import PositionConfig, RallyConfig
from tennis_motion.court import HALF_LENGTH, HALF_SINGLES
from tennis_motion.kinematics import LAN, NOSE, RAN
from tennis_motion.match import write_rows
from tennis_motion.movement import to_paths
from tennis_motion.rally import (
    Bounce,
    Shot,
    bounce_place,
    call,
    call_serve,
    find_events,
    find_shots,
    steady_times,
    stroke_of,
)
from tennis_motion.schema import BallEvent, BallPath, PlayerTracks
from tennis_motion.steady import Watch, moves
from tennis_motion.viewpoint import viewpoint

CFG = RallyConfig()
VIEWS = {
    "corner": {"at": (*CORNER, 3.0), **WIDE},
    "low corner": {"at": (*CORNER, 1.5), **WIDE},
    "behind": {"at": (0.5, -28.0, 9.0), "f": 2600.0},
}


def near(event, found, slack=0.12):
    kind, seconds, end, _ = event
    return [
        g for g in found if g.kind == kind and g.end == end and abs(g.seconds - seconds) < slack
    ]


@pytest.mark.parametrize("name", VIEWS)
def test_hits_and_bounces_are_found_and_placed(name):
    view, rng = VIEWS[name], np.random.default_rng(1)
    c = calibrate(visible(**view), SIZE)
    total, hit, extra, off = 0, 0, 0, []
    for _ in range(3):
        ball, tracks, fps, events, _ = filmed(rng, **view)
        last = len(ball.xy) / ball.fps
        found = find_events(ball, tracks, fps, c, CFG)
        inside = [e for e in events if 0.1 < e[1] < last - 0.12]
        for e in inside:
            match = near(e, found)
            total, hit = total + 1, hit + bool(match)
            if match and e[0] == "bounce":
                place, error = bounce_place(match[0].xy, c, viewpoint(c))
                off.append(np.linalg.norm(place - e[3]) / error)
        extra += sum(not any(near(e, [g]) for e in events) for g in found)
    assert hit / total > 0.9
    assert extra <= 0.1 * total
    assert np.median(off) < 1  # the reported error isn't too optimistic


@pytest.mark.parametrize("name", VIEWS)
def test_every_hit_is_near_play(name):
    """Also for a low camera, where the far half is a thin strip."""
    c = calibrate(visible(noise=0, **VIEWS[name]), SIZE)
    for seed in range(4):
        ball, _, _, events, _ = filmed(np.random.default_rng(seed), **VIEWS[name])
        rest = np.full((600, 2), np.nan)
        xy = np.concatenate([rest, ball.xy, rest])
        play = near_play(BallPath(xy, np.isfinite(xy[:, 0]), ball.fps), c)
        assert all(play[600 + int(e[1] * ball.fps)] for e in events)
        assert not play[:400].any() and not play[-400:].any()


def test_a_shoe_is_no_ball_in_play():
    c = calibrate(clicks(), SIZE)
    t = np.arange(1200) / 60
    feet = c.to_image(np.column_stack([4 * np.sin(2 * t), np.full(len(t), -12.0)]))
    over = (t > 10) & (t < 11)  # one real shot
    feet[over] = c.to_image(np.column_stack([0 * t, 24 * (t - 10) - 12])[over])
    play = near_play(BallPath(feet, np.ones(len(t), bool), 60.0), c)
    assert play[600:660].all() and not play[t < 6.5].any() and not play[t > 14.5].any()
    never = BallPath(np.full((90, 2), np.nan), np.zeros(90, bool), 30.0)
    assert near_play(never, c).all()  # nobody knows, so nothing is left out


def test_rallies_shots_and_change_of_ends():
    view = VIEWS["corner"]
    c = calibrate(visible(noise=0, **view), SIZE)
    ball, tracks, fps, _, hits = filmed(np.random.default_rng(3), lost=0, **view)
    paths = to_paths(tracks, c, fps, PositionConfig())
    found = find_events(ball, tracks, fps, c, CFG)
    shots, bounces = find_shots(found, tracks, paths, c, CFG)
    assert {s.rally for s in shots} == {0}
    assert all(a.player != b.player for a, b in pairwise(shots))
    assert all(shots[b.shot].seconds < b.seconds for b in bounces if b.shot is not None)
    right = 0
    for s in shots:
        _, _, side = min(hits[s.player], key=lambda h: abs(h[0] - s.seconds))
        # The ball is to the right of a player who stands left of it and looks away from us.
        to_right = side == (1 if s.player == 0 else -1)
        right += s.stroke == ("forehand" if to_right else "backhand")
    assert right >= len(shots) - 1

    left, _ = find_shots(found, tracks, paths, c, CFG, ("left", "left"))
    swap = {"forehand": "backhand", "backhand": "forehand"}
    assert [swap.get(s.stroke, s.stroke) for s in shots] == [s.stroke for s in left]
    moved, _ = find_shots(found, tracks, paths, c, CFG, change_ends=[0.0])
    assert [1 - s.player for s in shots] == [s.player for s in moved]


def test_a_ball_bounced_on_the_spot_is_no_rally():
    c = calibrate(clicks(), SIZE)
    spot = c.to_image(np.array([1.0, -11.0]))
    events = [BallEvent("bounce", s, -1, spot) for s in (1.0, 1.6, 2.2)]
    tracks = PlayerTracks(np.full((2, 40, 17, 3), np.nan), np.full((2, 40, 5), np.nan))
    paths = to_paths(tracks, c, 10.0, PositionConfig())
    assert find_shots(events, tracks, paths, c, CFG) == ([], [])


def test_a_bounce_on_the_own_side_is_not_where_the_shot_landed():
    c = calibrate(clicks(), SIZE)
    spots = [(0, -11), (0, -8), (0, 8), (0, 12)]
    kinds = [("hit", 0), ("bounce", -1), ("bounce", -1), ("hit", 1)]
    events = [
        BallEvent(k, i + 1.0, end, c.to_image(np.array(xy, float)))
        for i, (xy, (k, end)) in enumerate(zip(spots, kinds, strict=True))
    ]
    tracks = PlayerTracks(np.full((2, 60, 17, 3), np.nan), np.full((2, 60, 5), np.nan))
    paths = to_paths(tracks, c, 10.0, PositionConfig())
    _, bounces = find_shots(events, tracks, paths, c, CFG)
    assert [b.shot for b in bounces] == [None, 0]


def test_calls_admit_doubt():
    assert call(np.array([0.0, 5.0]), 0.1) == "in"
    assert call(np.array([HALF_SINGLES + 1, 5.0]), 0.1) == "out"
    assert call(np.array([0.0, HALF_LENGTH + 0.1]), 0.1) == "unclear"
    assert call(np.array([HALF_SINGLES + 1, 5.0]), 0.6) == "unclear"


@pytest.mark.parametrize(
    ("place", "server", "said"),
    [
        ((-2, 5), (1.0, 0), "in"),
        ((-2, 8), (1.0, 0), "out"),  # long, though it is inside the court
        ((-2, 6.5), (1.0, 0), "unclear"),
        ((2, 5), (1.0, 0), "out"),  # the wrong box
        ((2, 5), (-1.0, 0), "in"),
        ((2, 5), (0.1, 0), "in"),  # unsure where the serve came from
        ((2, 5), (None, 0), "in"),
        ((-5, 5), (1.0, 0), "out"),
        ((0.1, 5), (1.0, 0), "unclear"),
        ((2, -5), (-1.0, 1), "in"),  # from the other end
        ((2, -8), (-1.0, 1), "out"),
        ((-2, -5), (-1.0, 1), "out"),
    ],
)
def test_a_serve_must_land_in_its_box(place, server, said):
    assert call_serve(np.array(place, float), 0.1, server) == said


@pytest.mark.parametrize(("y", "stroke", "said"), [(-12, "serve", "out"), (-6, "overhead", "in")])
def test_only_a_serve_is_judged_by_the_service_box(y, stroke, said):
    c = calibrate(clicks(), SIZE)
    stand, land = (c.to_image(np.array(p, float)) for p in ((1, y), (-2, 9)))
    n = 40
    kp, boxes = np.full((2, n, 17, 3), np.nan), np.full((2, n, 5), np.nan)
    x, foot = stand
    boxes[0] = [x - 20, foot - 180, x + 20, foot, 0.9]
    kp[0] = [x, foot - 140, 0.9]
    kp[0, :, NOSE] = [x, foot - 170, 0.9]
    kp[0, :, [LAN, RAN]] = [x, foot - 3, 0.9]
    tracks = PlayerTracks(kp, boxes)
    paths = to_paths(tracks, c, 10.0, PositionConfig())
    events = [
        BallEvent("hit", 1.0, 0, np.array([x, foot - 230])),
        BallEvent("bounce", 1.6, -1, land),
    ]
    shots, bounces = find_shots(events, tracks, paths, c, CFG)
    assert [s.stroke for s in shots] == [stroke]
    assert [(b.shot, b.call) for b in bounces] == [(0, said)]


def test_high_balls_are_serves_or_overheads():
    kp = np.ones((2, 1, 17, 3))
    kp[..., :2] = [100, 150]
    kp[..., 0, :2] = [100, 110]
    tracks = PlayerTracks(kp, np.tile([80.0, 100, 120, 300, 0.9], (2, 1, 1)))
    high, low = np.array([110.0, 40.0]), np.array([160.0, 190.0])
    assert stroke_of(BallEvent("hit", 0, 0, high), tracks, 10, "right", True) == "serve"
    assert stroke_of(BallEvent("hit", 0, 0, high), tracks, 10, "right", False) == "overhead"
    assert stroke_of(BallEvent("hit", 0, 0, low), tracks, 10, "right", False) == "forehand"
    assert stroke_of(BallEvent("hit", 0, 1, low), tracks, 10, "right", False) == "backhand"


def test_repeated_frames_dont_shake_the_clock():
    real = np.arange(100) / 25  # 25 frames per second, shown at 30
    shown = np.floor(np.arange(120) * 25 / 30).astype(int)
    xy = np.column_stack([real * 300, real * 50])[shown]
    t = steady_times(BallPath(xy, np.ones(120, bool), 30.0))
    speed = np.diff(xy[:, 0]) / np.maximum(np.diff(t), 1e-9)
    moving = np.diff(xy[:, 0]) > 0
    np.testing.assert_allclose(speed[moving][15:-15], 300, rtol=0.1)
    assert np.abs(t - np.arange(120) / 30).max() < 0.05


def test_files_count_from_one(tmp_path):
    write_rows([Shot(1.5, 0, "forehand", None, None, 0)], Shot, tmp_path / "s.csv")
    write_rows([Bounce(2.0, 1.0, 5.0, 0.1, "in", 0, 0)], Bounce, tmp_path / "b.csv")
    s, b = (next(csv.DictReader((tmp_path / n).open())) for n in ("s.csv", "b.csv"))
    assert (s["player"], s["rally"], s["x"]) == ("1", "1", "")
    assert (b["shot"], b["call"]) == ("1", "in")


def picture(shift=0):
    rng = np.random.default_rng(0)
    img = cv2.resize(rng.integers(0, 255, (68, 120, 3), np.uint8), SIZE)
    move = np.float32([[1, 0, shift], [0, 1, 0]])
    return cv2.warpAffine(img, move, SIZE, borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize(("shift", "expected"), [(0, None), (2, None), (15, 3.0)])
def test_a_bumped_camera_is_noticed(shift, expected):
    before, after = picture(), picture(shift)
    after[300:700, 200:500] = 0  # a player walks in, which isn't a camera that moves
    w = Watch([before] * 3 + [after] * 3, 1.0, calibrate(clicks(), SIZE))
    assert sum(1 for _ in w) == 6
    m = moves(np.array(w.shift), np.array(w.metres))
    assert (m and m["seconds"]) == expected
    assert m is None or 0.1 < m["metres"] < 1.5
