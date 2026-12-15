import json

import pytest

from tennis_motion import experiment as ex
from tennis_motion.analyzer import SwingAnalyzer
from tennis_motion.config import load_config
from tennis_motion.video import key_frames, write_overlay


def test_extract_run_promote_analyze(home):
    cfg = load_config(home / "configs" / "baseline.yaml")
    with pytest.raises(FileNotFoundError, match="tmotion extract"):
        ex.run(cfg)
    ex.extract(cfg)
    ex.extract(cfg)  # the second call has nothing left to do

    folder = ex.run(cfg)
    results, rows = ex.read_run(folder)
    assert results["clips"] == len(rows) == 24
    assert results["scores"]["accuracy"] > 0.9  # the made-up strokes are easy
    assert ex.paired_difference(rows, rows) == (0.0, 0.0, 0.0)
    assert ex.find_run("latest") == ex.find_run("fake") == folder

    ex.promote(folder)
    analyzer = SwingAnalyzer.from_bundle()
    video = home / "forehand_1_0.avi"
    a = analyzer.video(video, "right")
    assert a.stroke == "forehand"
    reference = json.loads((folder / "bundle" / "reference.json").read_text())
    assert {f.key for f in a.findings} == set(reference)

    write_overlay(video, a, home / "out.mp4")
    assert (home / "out.mp4").stat().st_size > 1000
    assert len(key_frames(video, a)) == 4
    assert analyzer.video(home / "serve_1_0.avi", "right").phases is None


def test_unreadable_video_gives_a_clear_error(home):
    cfg = load_config(home / "configs" / "baseline.yaml")
    (home / "bad.avi").write_text("not a video")
    analyzer = SwingAnalyzer(cfg, classifier=None, reference={})
    with pytest.raises(ValueError, match="Can't open"):
        analyzer.video(home / "bad.avi")
