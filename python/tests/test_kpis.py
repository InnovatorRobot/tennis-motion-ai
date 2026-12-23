import numpy as np
import pytest

from tennis_motion.config import KpiConfig, MovementConfig
from tennis_motion.kpis import direction, measure
from tennis_motion.movement import summarize
from tennis_motion.rally import Bounce, Shot
from tennis_motion.schema import CourtPaths

CFG = KpiConfig()
FPS = 10.0


def still(near, far, seconds=20):
    n = int(seconds * FPS)
    xy = np.repeat(np.array([near, far], float)[:, None], n, axis=1)
    return CourtPaths(xy, np.ones((2, n), bool), FPS)


def bounce(seconds, x, y, call, rally, shot):
    return Bounce(seconds, x, y, 0.1, call, rally, shot)


def test_a_known_match():
    shots = [
        Shot(1, 0, "serve", 1.0, -12.0, 0),
        Shot(2, 1, "forehand", -3.0, 12.885, 0),
        Shot(3, 0, "backhand", 2.0, -10.885, 0),
        Shot(10, 0, "forehand", 3.0, -13.885, 1),
        Shot(11, 1, "backhand", 3.0, 11.885, 1),
    ]
    bounces = [
        bounce(1.5, 2.0, 5.0, "in", 0, 0),
        bounce(2.5, 3.0, -9.885, "in", 0, 1),
        bounce(3.5, 3.0, 13.0, "out", 0, 2),
        bounce(10.5, 0.0, 7.885, "in", 1, 3),
        bounce(12.0, 0.0, 9.0, "in", 1, None),
    ]
    k = measure(shots, bounces, still((0.5, -12), (3, 12)), CFG)
    r = k.rallies
    assert (r.count, r.shots, r.longest, r.seconds, r.play) == (2, 2.5, 3, 2.25, 4.5)
    assert r.shots_per_minute is None  # too short to say
    one, two = k.players
    assert (one.shots, one.landed.shots, one.landed.inside, one.landed.out) == (3, 2, 1, 1)
    assert one.strokes["serve"].inside == 0  # not checked against the service box
    assert (one.depth, one.deep, one.depth_of) == (pytest.approx(4), 0, 1)
    assert (two.depth, two.deep, two.depth_of) == (pytest.approx(2), 1, 1)
    assert one.directions["middle"] == 1 and two.directions["cross-court"] == 1
    assert one.contact == pytest.approx(0.5) and two.contact == pytest.approx(0.5)
    assert (one.recovered, one.recovered_of) == (2, 2)
    assert (two.recovered, two.recovered_of) == (0, 1)
    assert one.rally_distance == 0


def test_nothing_found_gives_no_numbers():
    k = measure([], [], still((0, -12), (0, 12)), CFG)
    assert k.rallies.count == 0 and k.rallies.shots is None
    assert k.players[0].depth is None and k.players[0].rally_distance is None


def test_a_missed_shot_and_a_lost_player_are_not_judged():
    paths = still((0, -12), (0, 12))
    paths.xy[1, :] = np.nan
    shots = [Shot(1, 0, "forehand", 0, -12, 0), Shot(4, 0, "forehand", 0, -12, 0)]
    shots.append(Shot(5, 1, "forehand", None, None, 0))
    shots.append(Shot(6, 0, "forehand", 0, -12, 0))
    one, two = measure(shots, [], paths, CFG).players
    assert one.recovered_of == 1  # after the second shot, not after the first
    assert two.recovered_of == 0 and two.contact is None and two.rally_distance is None


@pytest.mark.parametrize(
    ("start", "end", "name"),
    [
        (3, -3, "cross-court"),
        (-3, 3, "cross-court"),
        (3, 3, "down the line"),
        (3, 0.5, "middle"),
        (0.2, 3, None),
    ],
)
def test_direction(start, end, name):
    assert direction(start, end, CFG) == name


def test_sprints_are_counted_once_and_shaking_feet_are_no_speed():
    fast = np.concatenate([np.zeros(30), np.full(20, 6.0), np.zeros(30), np.full(20, 6.0), [0]])
    y = np.cumsum(fast) / FPS
    shake = np.where(np.arange(len(y)) % 2, 0.2, -0.2)
    xy = np.stack([np.column_stack([0 * y, y]), np.column_stack([0 * y, shake])])
    run, stand = summarize(CourtPaths(xy, np.ones(xy.shape[:2], bool), FPS), MovementConfig())
    assert run.sprints == 2 and run.top_speed == pytest.approx(6)
    assert stand.sprints == 0 and stand.top_speed < 0.5
