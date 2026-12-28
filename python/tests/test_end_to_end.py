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
    assert {f.key for f in a.findings} == set(reference["forehand"])
    assert (
        set(results["scores"]["skill_auc"])
        == set(reference)
        == {
            "forehand",
            "backhand",
            "serve",
        }
    )
    assert results["scores"]["hand_by_swings"]["3"] > 0.9

    write_overlay(video, a, home / "out.mp4")
    assert (home / "out.mp4").stat().st_size > 1000
    assert len(key_frames(video, a)) == 4
    serve = analyzer.video(home / "serve_1_0.avi", "right")
    assert {f.key for f in serve.findings} == set(reference["serve"])
    assert [name for name, _ in key_frames(home / "serve_1_0.avi", serve)][2] == "Contact"
    for arm in ("right", "left", "auto"):  # evidence is about the picture, not about the guess
        assert analyzer.video(video, arm).evidence == pytest.approx(a.evidence, abs=1e-6)
    assert analyzer.video(video).swing.hand == "right"


def test_bundles_from_before_backhands_and_serves_still_work(home, trained):
    folder = home / "artifacts" / "default"
    file = folder / "reference.json"
    file.write_text(json.dumps(json.loads(file.read_text())["forehand"]))
    (folder / "hand.joblib").unlink()
    analyzer = SwingAnalyzer.from_bundle()
    assert analyzer.video(home / "forehand_1_0.avi").findings
    a = analyzer.video(home / "serve_1_0.avi")
    assert a.phases and a.findings == [] and a.evidence is None


def test_unreadable_video_gives_a_clear_error(home):
    cfg = load_config(home / "configs" / "baseline.yaml")
    (home / "bad.avi").write_text("not a video")
    analyzer = SwingAnalyzer(cfg, classifier=None, reference={})
    with pytest.raises(ValueError, match="Can't open"):
        analyzer.video(home / "bad.avi")
