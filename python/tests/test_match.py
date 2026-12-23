"""A made-up rally with known positions, seen by the simulated camera of test_court."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import cv2
import numpy as np
import pytest
from test_court import SIZE, camera, clicks
from typer.testing import CliRunner

from tennis_motion import match
from tennis_motion.calibrate import calibrate
from tennis_motion.cli import app
from tennis_motion.config import (
    CourtConfig,
    DetectionConfig,
    MovementConfig,
    PositionConfig,
    find_root,
    load_court_config,
)
from tennis_motion.court import ground_position
from tennis_motion.movement import own_side, summarize, to_paths
from tennis_motion.pose import POSE_MODELS, PoseModel
from tennis_motion.schema import BallPath, CourtPaths, Detections, PlayerTracks
from tennis_motion.tracking import BothEndsTracker

FPS = 30.0
MINIMAL = {"pose": {"name": "fake_rally"}, "tracker": {"name": "both_ends"}}
COURT = calibrate(clicks(), SIZE)
# Height and sideways offset in metres of the COCO keypoints of someone standing upright.
BODY = np.array(
    [(1.65, 0), (1.7, 0.03), (1.7, -0.03), (1.68, 0.08), (1.68, -0.08), (1.45, 0.2), (1.45, -0.2),
     (1.15, 0.28), (1.15, -0.28), (0.9, 0.3), (0.9, -0.3), (0.95, 0.13), (0.95, -0.13),
     (0.5, 0.15), (0.5, -0.15), (0.09, 0.17), (0.09, -0.17)]
)  # fmt: skip


def person(xy, rng=None, noise=0.0, ankles=0.9):
    x, y = xy
    kp = np.ones((17, 3))
    kp[:, :2] = camera(np.array([(x + dx, y, z) for z, dx in BODY]))
    corners = camera(np.array([(x - 0.35, y, 0.0), (x + 0.35, y, 0.0), (x, y, 1.8)]))
    if rng is not None:
        kp[:, :2] += rng.normal(0, noise, (17, 2))
        corners += rng.normal(0, noise, (3, 2))
    kp[15:, 2] = ankles
    return np.array([corners[0, 0], corners[2, 1], corners[1, 0], corners[:2, 1].max(), 0.8]), kp


def frame(people, rng=None, noise=0.0):
    if not people:
        return Detections.empty()
    boxes, kps = zip(*(person(p, rng, noise) for p in people), strict=True)
    return Detections(np.array(boxes), np.array(kps))


def rally(seconds=20):
    """(2, T, 2) metres: both players run side to side, and the near one comes to the net."""
    t = np.arange(int(seconds * FPS)) / FPS
    near = np.column_stack([3.5 * np.sin(1.1 * t), -12.5 + 4 * (1 - np.cos(0.5 * t))])
    far = np.column_stack([-3 * np.sin(1.3 * t), 12.8 + 0.8 * np.sin(0.7 * t)])
    return np.array([near, far])


BYSTANDERS = [(6.9, 0.4), (6.9, -0.4), (-4.5, 16.5), (5.0, -16.0), (8.0, 0.0), (0.0, 30.0)]


def detections(truth, seed=0, noise=2.0, miss=0.1, others=BYSTANDERS):
    rng = np.random.default_rng(seed)
    out = []
    for t in range(truth.shape[1]):
        people = [p for p in [*truth[:, t], *others] if rng.random() > miss]
        rng.shuffle(people)
        out.append(frame(people, rng, noise))
    return out


def follow(frames):
    tracks = BothEndsTracker().track(frames, COURT, FPS)
    return tracks, to_paths(tracks, COURT, FPS, PositionConfig())


def off(paths, truth):
    return np.linalg.norm(paths.xy - truth, axis=-1)


def test_feet_give_the_position_with_and_without_ankles():
    for xy in [(-3.0, -12.0), (4.0, 3.0), (2.0, 13.0)]:
        for ankles in (0.9, 0.0):
            box, kp = person(xy, ankles=ankles)
            np.testing.assert_allclose(ground_position(kp, box, COURT), xy, atol=0.1)


def test_someone_cut_off_by_the_picture_has_no_position():
    box, kp = person((0.0, -12.0), ankles=0.0)
    box[3] = SIZE[1]
    assert np.isnan(ground_position(kp, box, COURT)).all()


def test_guessed_ankles_do_not_place_someone_who_is_cut_off():
    box, kp = person((1.0, -12.0))
    box[1], box[3] = SIZE[1] - 0.6 * (box[3] - box[1]), SIZE[1]  # legs below the picture
    kp[15:, 1] = SIZE[1] - 5
    assert np.isnan(ground_position(kp, box, COURT)).all()


@pytest.mark.parametrize("seed", range(3))
def test_both_players_are_followed_among_bystanders(seed):
    truth = rally()
    tracks, paths = follow(detections(truth, seed))
    assert paths.seen.mean() > 0.85
    raw = ground_position(tracks.keypoints, tracks.boxes, COURT)
    assert np.nanmax(np.linalg.norm(raw - truth, axis=-1)) < 2  # never someone else
    d = off(paths, truth)
    assert np.isfinite(d).mean() > 0.95
    assert np.nanmean(d[0]) < 0.15
    assert np.nanmean(d[1]) < 0.3


def test_a_player_who_is_hidden_is_not_replaced_by_a_bystander():
    truth = rally()
    frames = detections(truth, miss=0)
    for t in range(200, 290):  # three seconds without the far player
        frames[t] = frame([truth[0, t], *BYSTANDERS])
    _, paths = follow(frames)
    assert np.isnan(paths.xy[1, 205:285]).all()
    assert not paths.seen[1, 205:285].any()
    assert np.nanmax(off(paths, truth)) < 1.5


def test_someone_alone_on_the_court_is_followed():
    for places in ([(0.0, 12.0)], [(0.0, -12.0)], [(60.0, 12.0)]):
        _, paths = follow([frame(places)] * 40)
        known = np.isfinite(paths.xy[..., 0]).mean(1) > 0.5
        assert known.tolist() == [places == [(0.0, -12.0)], places == [(0.0, 12.0)]]


def test_short_gaps_are_filled_and_marked():
    truth = rally(6)
    frames = detections(truth, noise=0, miss=0, others=[])
    for t in range(60, 70):
        frames[t] = Detections.empty()
    _, paths = follow(frames)
    assert not paths.seen[:, 60:70].any()
    assert off(paths, truth)[:, 60:70].max() < 0.4


def test_empty_video_gives_empty_results():
    _, paths = follow([Detections.empty()] * 30)
    assert np.isnan(paths.xy).all()
    assert [s.distance for s in summarize(paths, MovementConfig())] == [0, 0]


def test_changing_ends_keeps_the_players_apart():
    truth = rally(10)
    crossed = truth.copy()
    crossed[:, 150:] = truth[::-1, 150:]
    tracks, _ = follow(detections(crossed, others=[]))
    paths = to_paths(match.swap_ends(tracks, FPS, [5.0]), COURT, FPS, PositionConfig())
    assert np.nanmax(off(paths, crossed)) < 1.5


def test_distance_and_speed_of_a_known_run():
    t = np.arange(0, 10, 1 / FPS)
    xy = np.column_stack([np.clip(3 * (t - 2), 0, 9) - 4.5, np.full(len(t), -12.0)])
    paths = CourtPaths(np.array([xy]), np.ones((1, len(t)), bool), FPS)
    s = summarize(paths, MovementConfig())[0]
    assert s.distance == pytest.approx(9, abs=0.2)
    assert s.top_speed == pytest.approx(3, abs=0.05)
    assert s.zones["behind the baseline"] == 1


def test_distance_through_the_whole_chain():
    truth = rally(30)
    real = np.linalg.norm(np.diff(truth, axis=1), axis=-1).sum(1)
    _, paths = follow(detections(truth))
    got = [s.distance for s in summarize(paths, MovementConfig())]
    np.testing.assert_allclose(got, real, rtol=0.1)


def test_standing_still_adds_little_distance():
    truth = np.repeat(np.array([[[1.0, -12.5]], [[-1.0, 12.5]]]), 60 * int(FPS), axis=1)
    _, paths = follow(detections(truth, others=[]))
    near, far = summarize(paths, MovementConfig())
    assert near.distance < 3  # in a minute
    assert far.distance < 15


def test_long_gaps_add_no_distance():
    xy = np.full((1, 90, 2), [0.0, -12.0])
    xy[:, 60:] = [5.0, -12.0]
    xy[:, 30:60] = np.nan
    stats = summarize(CourtPaths(xy, np.isfinite(xy[..., 0]), FPS), MovementConfig())[0]
    assert stats.distance == 0
    assert stats.known == pytest.approx(2 / 3)


def test_own_side_turns_the_far_player_around():
    np.testing.assert_allclose(
        own_side(np.array([(2.0, 12.0), (2.0, -12.0)])), [(-2, -12), (2, -12)]
    )


@pytest.mark.parametrize(
    "detection", [DetectionConfig(), DetectionConfig(player_pixels=110, model_size=640)]
)
@pytest.mark.parametrize("view", [{}, {"at": (-16.0, 3.0, 6.0), "f": 900.0}], ids=["end", "side"])
def test_every_player_is_large_enough_for_the_model(view, detection):
    c, cfg = calibrate(clicks(**view), SIZE), detection
    areas = [(0, 0, *SIZE), *match.zoom_areas(c, cfg)]
    assert len(areas) < 14
    checked = 0
    for x in np.linspace(-6, 6, 7):
        for y in np.linspace(-14, 14, 9):
            foot = c.to_image(np.array([x, y]))
            h = 1.75 * c.pixels_per_metre(np.array([x, y]))
            if not (0 < foot[0] < SIZE[0] and h < foot[1] < SIZE[1] - 0.1 * h):
                continue
            shown = [
                h * cfg.model_size / max(x2 - x1, y2 - y1)
                for x1, y1, x2, y2 in areas
                if x1 <= max(foot[0] - 0.3 * h, 0)
                and min(foot[0] + 0.3 * h, SIZE[0]) <= x2
                and y1 <= foot[1] - h
                and foot[1] <= y2
            ]
            assert max(shown) > 0.9 * cfg.player_pixels
            checked += 1
    assert checked > 30


class TwoSteps(PoseModel):
    """Finds the same people in every picture, and places joints only when asked."""

    def __init__(self, *people):
        self.people, self.asked = frame(people), []

    def detect(self, frames):
        raise AssertionError("not needed")

    def find(self, frames):
        got = self.people
        return [Detections(got.boxes, got.keypoints * [1, 1, 0]) for _ in frames]

    def add_joints(self, picture, d):
        self.asked.append(len(d.boxes))
        return Detections(d.boxes, d.keypoints + np.array([0, 0, 0.9]))


def test_people_who_cannot_be_players_are_left_out():
    pictures = [np.zeros((SIZE[1], SIZE[0], 3), np.uint8)] * (match.TOGETHER + 1)
    model, cfg = TwoSteps((0.0, 13.0), (1.0, -12.0), (30.0, 5.0)), DetectionConfig(player_pixels=1)
    found = match.detect_people(iter(pictures), model, COURT, cfg)
    assert [len(d.boxes) for d in found] == [2] * len(pictures)
    assert not model.asked  # that waits until it is known who the players are

    model.people.boxes[1, 3] = SIZE[1]  # the picture ends there, so the box doesn't show the feet
    (d,) = match.detect_people(iter(pictures[:1]), model, COURT, cfg)
    assert model.asked == [1]
    order = np.argsort(d.boxes[:, 3])  # the far player first
    assert (d.keypoints[order][..., 2] > 0).all(1).tolist() == [False, True]


def test_joints_are_only_placed_for_the_followed_players():
    d = frame([(0.0, -12.0), (0.0, 12.0)])
    boxes = np.repeat(d.boxes[:, None], 3, axis=1)
    keypoints = np.repeat(d.keypoints[:, None], 3, axis=1) * [1, 1, 0]
    boxes[1, 1] = keypoints[1, 1] = np.nan  # the far player is lost once
    keypoints[0, 2, :, 2] = 0.5  # and the near one already has joints once
    tracks, model = PlayerTracks(keypoints, boxes), TwoSteps((0.0, 0.0))
    frames = [np.full((4, 4, 3), i, np.uint8) for i in range(7)]
    match.add_joints(frames, model, tracks, every=2)
    assert sorted(model.asked) == [1, 1, 2]
    assert not match.no_joints(tracks).any()
    assert np.isnan(tracks.boxes[1, 1]).all() and tracks.keypoints[0, 2, 0, 2] == 0.5


def test_a_head_above_a_banner_is_not_a_small_player():
    boxes = frame([(0.0, 13.0), (1.0, -12.0)]).boxes
    assert match.may_play(boxes, COURT).all()
    boxes[:, 1] = boxes[:, 3] - 0.3 * (boxes[:, 3] - boxes[:, 1])
    assert not match.may_play(boxes, COURT).any()


def test_duplicates_and_people_cut_off_by_an_area_are_removed():
    area = (700, 250, 1140, 690)
    whole = frame([(0.0, 13.0), (1.0, -12.0)])
    shift = np.array([area[0], area[1]] * 2 + [0])
    cut = np.array([[0, 50, 30, 120, 0.9]])
    zoomed = Detections(
        np.concatenate([whole.boxes[:1] - shift, cut]),
        np.concatenate([whole.keypoints[:1] - shift[[0, 1, 4]]] * 2),
    )
    got = match.merge([whole, zoomed], [area], SIZE)
    np.testing.assert_allclose(np.sort(got.boxes[:, 0]), np.sort(whole.boxes[:, 0]))


@POSE_MODELS.register("fake_rally")
class FakeRally(PoseModel):
    """Finds the made-up players in whole pictures, and nobody in enlarged areas."""

    calls = 0  # videos

    def __init__(self):
        FakeRally.calls += 1
        self.found = iter(detections(rally(2)))

    def detect(self, frames):
        whole = (SIZE[1], SIZE[0])
        return [next(self.found) if f.shape[:2] == whole else Detections.empty() for f in frames]


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "match.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, SIZE)
    for _ in range(60):
        w.write(np.full((SIZE[1], SIZE[0], 3), 90, np.uint8))
    w.release()
    return path


def test_command_writes_all_results_and_reuses_the_detections(video):
    run = CliRunner().invoke
    args = ["court", str(video), "--set", "pose.name=fake_rally"]
    missing = run(app, args)
    assert "isn't calibrated yet" in str(missing.exception)

    COURT.save(video.with_suffix(".court.json"))
    FakeRally.calls = 0
    out = run(app, args)
    assert out.exit_code == 0, out.output
    rows = video.with_suffix(".court.csv").read_text().splitlines()
    assert len(rows) == 1 + 2 * 20  # 10 positions per second, for 2 seconds and 2 players
    stats = json.loads(video.with_suffix(".court.stats.json").read_text())
    assert [s["player"] for s in stats] == ["Player 1", "Player 2"]
    assert all(s["known"] > 0.9 for s in stats)
    assert cv2.imread(str(video.with_suffix(".court.heatmap.png"))) is not None
    cap = cv2.VideoCapture(str(video.with_suffix(".court.mp4")))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 60

    assert run(app, [*args, "--no-map-video"]).exit_code == 0
    assert FakeRally.calls == 1


def test_the_ball_can_be_left_out(video):
    COURT.save(video.with_suffix(".court.json"))
    args = ["court", str(video), "--set", "pose.name=fake_rally", "--no-map-video"]
    out = CliRunner().invoke(app, [*args, "--set", "ball=null"])
    assert out.exit_code == 0, out.output
    assert "Ball" not in out.output
    assert not video.with_suffix(".court.ball.csv").exists()


def test_a_calibration_for_another_size_is_refused(video):
    c = calibrate({n: (x / 2, y / 2) for n, (x, y) in clicks().items()}, (960, 540))
    c.save(video.with_suffix(".court.json"))
    out = CliRunner().invoke(app, ["court", str(video), "--set", "pose.name=fake_rally"])
    assert "Calibrate this video" in str(out.exception)


def test_progress_covers_the_whole_work_and_a_second_run_is_quick(video):
    COURT.save(video.with_suffix(".court.json"))
    cfg = load_court_config(find_root() / "configs" / "court.yaml", ["pose.name=fake_rally"])
    shares, steps = [], []
    assert not match.is_quick(video, cfg)
    args = {"map_video": False, "progress": shares.append, "step": steps.append}
    first = match.analyze_match(video, cfg, **args)
    assert shares == sorted(shares) and shares[-1] <= 1
    assert (
        steps[0] == "Finding the ball and the players" and steps[-1] == "Finding hits and bounces"
    )

    assert match.is_quick(video, cfg)
    shares.clear()
    second = match.analyze_match(video, cfg, change_ends=[0], **args)
    assert not shares  # nothing slow happened
    np.testing.assert_array_equal(second.paths.xy[0], first.paths.xy[1])

    calibrate(clicks(noise=2.0), SIZE).save(video.with_suffix(".court.json"))
    assert not match.is_quick(video, cfg)


def test_stopping_keeps_what_was_found(video):
    COURT.save(video.with_suffix(".court.json"))
    cfg = load_court_config(find_root() / "configs" / "court.yaml", ["pose.name=fake_rally"])

    def stop(share):
        if share > match.PATH + 0.1:
            raise KeyboardInterrupt

    steps = []
    with pytest.raises(KeyboardInterrupt):
        match.analyze_match(video, cfg, map_video=False, progress=stop)
    match.analyze_match(video, cfg, map_video=False, step=steps.append)
    assert "Finding the ball and the players" not in steps  # only what comes after that


def test_saved_events_come_back_the_same(tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    saved = match.Saved(video, "events.npz", 1)
    events = [match.BallEvent("hit", 1.5, 0, np.array([3.0, 4.0]))]
    ball, tracks = BallPath(np.zeros((0, 2)), np.zeros(0, bool), 30.0), None
    for found in (events, []):
        with pytest.MonkeyPatch.context() as m:
            m.setattr(match, "find_events", lambda *_, found=found: found)
            args = (ball, tracks, 10.0, COURT, CourtConfig.model_validate(MINIMAL), saved, None)
            match._events(*args)
            m.setattr(match, "find_events", None)
            again = match._events(*args)
        assert [(e.kind, e.seconds, e.end, *e.xy) for e in again] == [
            (e.kind, e.seconds, e.end, *e.xy) for e in found
        ]
        saved.path.unlink()


def test_boxes_are_guessed_between_two_searches():
    d = frame([(0.0, -12.0), (0.0, 12.0)])
    boxes = np.full((2, 12, 5), np.nan)
    boxes[:, 0], boxes[:, 3], boxes[:, 11] = d.boxes, d.boxes + 30, d.boxes
    tracks = PlayerTracks(np.full((2, 12, 17, 3), np.nan), boxes)
    match.fill_boxes(tracks, np.arange(12) != 1, longest=6)
    known = np.isfinite(tracks.boxes[..., 0])
    assert np.flatnonzero(known[0]).tolist() == [0, 2, 3, 11]  # 1 isn't wanted; 4 to 10 is too long
    np.testing.assert_allclose(tracks.boxes[:, 2, :4], d.boxes[:, :4] + 20)
    assert (tracks.boxes[:, 2, 4] == 0).all() and match.no_joints(tracks)[:, 2].all()
    # Without joints, nobody was really seen there.
    seen = to_paths(tracks, COURT, 10.0, PositionConfig()).seen
    assert not seen[:, 2].any()


def test_joints_between_searches_are_only_placed_in_rallies(monkeypatch):
    ball = BallPath(np.zeros((900, 2)), np.ones(900, bool), 30.0)
    monkeypatch.setattr(match, "near_play", lambda *_: np.arange(900) < 300)
    play = match.in_play(ball, 3, 301, COURT)
    assert len(play) == 301 and play[:100].all() and not play[100:].any()
    assert match.in_play(None, 3, 301, COURT).all()
    assert match.search_every(DetectionConfig(), 10.0) == 3
    assert match.search_every(DetectionConfig(search_fps=None), 10.0) == 1


def test_a_model_with_joints_searches_every_picture():
    cfg = load_court_config(find_root() / "configs" / "court_yolo11.yaml")
    assert cfg.detection.search_fps is None


def test_two_steps_share_the_frames():
    got = []
    with ThreadPoolExecutor(1) as pool:
        assert list(match.alongside(range(50), got.extend, pool)) == list(range(50))
    assert got == list(range(50))


@pytest.mark.parametrize("where", ["reading", "beside", "here"])
def test_a_failure_stops_both_steps(where):
    finished = []

    def frames():
        for i in range(1000):
            if where == "reading" and i == 20:
                raise ValueError
            yield i

    def beside(given):
        for i in given:
            if where == "beside" and i == 20:
                raise ValueError
        finished.append(True)

    with (
        pytest.raises(ValueError),
        ThreadPoolExecutor(1) as pool,
        closing(match.alongside(frames(), beside, pool)) as both,
    ):
        for i in both:
            if where == "here" and i == 20:
                raise ValueError
    assert not finished  # it must not save half of the video as if that were all


def test_three_steps_share_the_frames():
    got = [[], [], []]
    match.share(iter(range(50)), *(g.extend for g in got))
    assert got == [list(range(50))] * 3


def test_a_failure_stops_all_three_steps():
    finished = []

    def fail(frames):
        raise ValueError(f"at {next(iter(frames))}")

    def other(frames):
        finished.append(len(list(frames)))

    for work in ([fail, other, other], [other, fail, other], [other, other, fail]):
        with pytest.raises(ValueError, match="at 0"):
            match.share(iter(range(1000)), *work)
    assert not finished


def test_pictures_that_are_not_searched_leave_the_others_in_place(video, monkeypatch):
    COURT.save(video.with_suffix(".court.json"))
    cfg = load_court_config(find_root() / "configs" / "court.yaml", ["pose.name=fake_rally"])
    monkeypatch.setattr(match, "near_play", lambda ball, c: np.zeros(len(ball.xy), bool))
    asked = []
    monkeypatch.setattr(
        match,
        "detect_people",
        lambda frames, *_: [frame([(0.0, 12.0)]) for f in frames if asked.append(1) is None],
    )
    m = match.analyze_match(video, cfg, map_video=False)
    T = m.paths.xy.shape[1]
    assert (T, len(asked)) == (20, 8)  # every third, and the last one
    assert np.flatnonzero(m.paths.seen[1]).tolist() == [3, 6, 9, 12, 15, 18, 19]
    assert np.isfinite(m.paths.xy[1, 1:]).all()  # filled in between
