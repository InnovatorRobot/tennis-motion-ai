"""A phone beside the court: uneven frame timing, a turned picture, and a low view."""

import csv
import json
import subprocess

import cv2
import numpy as np
import pytest
from test_court import CORNERS, SIZE, camera, clicks
from typer.testing import CliRunner

from tennis_motion.calibrate import calibrate
from tennis_motion.cli import app
from tennis_motion.schema import CourtPaths
from tennis_motion.video import ahead, plays_anywhere, read_frames, video_info, write_preview
from tennis_motion.viewpoint import Viewpoint, advice, near_view, viewpoint

WIDE = {"f": 805.0, "k1": -0.02}  # like the 0.5x lens of an iPhone
CORNER = (-7.5, -15.0)


def visible(noise=1.0, **kw):
    points = clicks(noise=noise, **kw)
    return {n: p for n, p in points.items() if 0 <= p[0] <= SIZE[0] and 0 <= p[1] <= SIZE[1]}


def phone(height, **kw):
    return calibrate(visible(at=(*CORNER, height), **{**WIDE, **kw}), SIZE)


@pytest.mark.parametrize("height", [1.5, 3.0, 5.0])
def test_the_place_of_the_phone_follows_from_the_court(height):
    v = viewpoint(phone(height))
    np.testing.assert_allclose([v.x, v.y, v.height], [*CORNER, height], atol=0.15)


def test_four_exact_corners_are_enough_for_the_place():
    v = viewpoint(calibrate(clicks(CORNERS), SIZE))
    np.testing.assert_allclose([v.x, v.y, v.height], [0.5, -20.0, 6.0], atol=0.01)


def test_hidden_ground_ends_where_the_view_over_the_net_lands():
    v = Viewpoint(0.0, -18.0, 3.0)
    at_net = v.height * v.hidden / (v.hidden - v.y)  # height of that line of sight at the net
    assert at_net == pytest.approx(0.914)
    assert Viewpoint(0.0, -18.0, 0.8).hidden == np.inf


def test_expected_error_matches_what_a_wrong_foot_does():
    c, spot = phone(2.0, noise=0.0), np.array([1.0, 11.0])
    up = camera(np.array([[*spot, 0.05]]), at=(*CORNER, 2.0), **WIDE)[0]  # a foot 5 cm too high
    off = np.linalg.norm(c.to_court(up) - spot)
    assert viewpoint(c).error(spot) == pytest.approx(off, rel=0.15)


def test_advice_only_when_something_can_be_better():
    assert advice(calibrate(clicks(), SIZE)) == []
    low = advice(phone(1.5))
    assert len(low) == 1
    assert "1.5 m high" in low[0]
    assert "whole far half" in low[0]
    assert advice(phone(4.0)) == []
    narrow = phone(4.0, f=1500.0)
    assert near_view(narrow) < 0.8
    assert "0.5x" in advice(narrow)[0]


def ffmpeg(*args):
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([exe, "-v", "error", "-y", *map(str, args)], check=True)


def clip(path, *options, size="320x180"):
    """3 seconds in which the brightness tells the time: 60 levels per second."""
    source = f"nullsrc=s={size}:r=60:d=3,format=gray,geq=lum='20+N',format=yuv420p"
    ffmpeg("-f", "lavfi", "-i", source, *options, "-crf", "8", path)


@pytest.fixture
def dark(tmp_path):
    """60 frames per second for a second, and then 30, as phones do when it gets dark."""
    path = tmp_path / "phone.mov"
    clip(
        path,
        "-vf",
        "select='lt(t,1)+gte(t,1)*not(mod(n,2))'",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
    )
    return path


def levels(path):
    return np.array([f.mean() for f in read_frames(path)])


def test_uneven_frames_become_steady(dark):
    info = video_info(dark)
    assert info.fps == pytest.approx(60, abs=0.5)
    assert info.seconds == pytest.approx(3, abs=0.1)
    seen = levels(dark)
    assert len(seen) == pytest.approx(180, abs=2)
    # Brightness grows steadily with time, so every frame has the right one within a frame or two.
    slope, start = np.polyfit(np.arange(len(seen)), seen, 1)
    assert np.abs(seen - (start + slope * np.arange(len(seen)))).max() < 3


def test_the_preview_has_the_same_frames(dark, tmp_path):
    write_preview(dark, tmp_path / "p.mp4")
    assert video_info(tmp_path / "p.mp4").fps == pytest.approx(60, abs=0.5)
    assert len(levels(tmp_path / "p.mp4")) == len(levels(dark))


@pytest.mark.parametrize(
    ("name", "options", "fine"),
    [
        ("a.mp4", ["-c:v", "libx264", "-g", "60"], True),
        ("a.mov", ["-c:v", "libx264", "-g", "60"], True),
        ("a.mkv", ["-c:v", "libx264", "-g", "60"], False),
        ("late.mp4", ["-c:v", "libx264", "-g", "60", "-output_ts_offset", "0.5"], False),
        ("ten.mp4", ["-c:v", "libx264", "-g", "60", "-pix_fmt", "yuv420p10le"], False),
        ("large.mp4", ["-c:v", "libx264", "-g", "60", "-s", "2560x1440"], False),
        ("phone.mov", ["-c:v", "libx265", "-tag:v", "hvc1"], False),
        ("rare.mp4", ["-c:v", "libx264", "-g", "999", "-vf", "setpts=2*PTS"], False),
    ],
)
def test_which_videos_browsers_can_play(tmp_path, name, options, fine):
    clip(tmp_path / name, *options)
    assert plays_anywhere(tmp_path / name) is fine


def test_steady_video_stays_as_it_is(tmp_path):
    path = tmp_path / "steady.mp4"
    clip(path, "-c:v", "libx264")
    assert video_info(path).fps == 60
    seen = levels(path)
    assert len(seen) == 180
    assert (np.diff(seen) >= 0).all()


def test_a_turned_phone_and_its_own_format(tmp_path):
    flat = tmp_path / "flat.mov"
    options = ["-c:v", "libx265", "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1"]
    clip(flat, *options, "-x265-params", "log-level=error", "-preset", "ultrafast")
    ffmpeg("-display_rotation", "90", "-i", flat, "-c", "copy", tmp_path / "turned.mov")
    info = video_info(tmp_path / "turned.mov")
    frame = next(read_frames(tmp_path / "turned.mov"))
    assert info.size == (180, 320) == (frame.shape[1], frame.shape[0])


def test_a_missing_or_broken_video(tmp_path):
    (tmp_path / "bad.mov").write_bytes(b"no video")
    for name in ("none.mov", "bad.mov"):
        with pytest.raises(ValueError, match="Can't open this video"):
            video_info(tmp_path / name)


def test_command_warns_and_positions_get_an_error(tmp_path):
    from tennis_motion.match import write_positions

    video = tmp_path / "m.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, SIZE)
    w.write(np.zeros((SIZE[1], SIZE[0], 3), np.uint8))
    w.release()
    points = visible(at=(*CORNER, 1.5), **WIDE)
    (tmp_path / "p.json").write_text(json.dumps({"size": SIZE, "points": points}))
    out = CliRunner().invoke(app, ["calibrate", str(video), "-p", str(tmp_path / "p.json")])
    assert out.exit_code == 0, out.output
    assert "Camera height: 1.5 m" in out.output
    assert "Tip: The camera is only" in out.output

    xy = np.array([[[0.0, -12.0], [np.nan, np.nan]], [[0.0, 12.0], [0.0, 12.0]]])
    paths = CourtPaths(xy, np.isfinite(xy[..., 0]), 10.0)
    for place, expected in ((Viewpoint(*CORNER, 1.5), True), (None, False)):
        write_positions(paths, place, tmp_path / "p.csv")
        errors = [r["error_m"] for r in csv.DictReader((tmp_path / "p.csv").open())]
        if expected:
            assert float(errors[1]) > 2 * float(errors[0]) > 0
            assert errors[2] == ""
        else:
            assert errors == [""] * 4


def test_reading_ahead_keeps_the_order_and_passes_errors_on():
    def frames():
        yield from range(10)
        raise ValueError("Stop.")

    got = []
    with pytest.raises(ValueError, match="Stop"):
        for f in ahead(frames()):
            got.append(f)
    assert got == list(range(10))
    some = ahead(iter(range(100)))
    assert next(some) == 0
    some.close()  # doesn't wait for the rest
