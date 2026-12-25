import numpy as np
import pytest
from synthetic import BACK, FINISH, PEAK, SIZE, make_keypoints

from tennis_motion.config import PreprocessConfig
from tennis_motion.datasets import DATASETS
from tennis_motion.features import JointWindow
from tennis_motion.feedback import compare_to_reference
from tennis_motion.feedback.rules import tips
from tennis_motion.kinematics import MIRROR
from tennis_motion.metrics import METRICS, compute_metrics
from tennis_motion.preprocess import to_swing
from tennis_motion.registry import ComponentSpec
from tennis_motion.schema import Detections, PoseSequence, SwingError
from tennis_motion.segmentation import BackhandSweep, ServeSegmenter, SweepSegmenter
from tennis_motion.tracking import LargestIouTracker


def sequence(**kw):
    return PoseSequence(make_keypoints(**kw), 30.0, SIZE)


def mirrored(seq):
    kp = seq.keypoints[:, MIRROR].copy()
    kp[..., 0] = SIZE[0] - kp[..., 0]
    return PoseSequence(kp, seq.fps, seq.size)


def test_phases_match_the_known_timing():
    ph = SweepSegmenter().segment(to_swing(sequence(), PreprocessConfig(), "right"))
    assert ph.back_end / 30 == pytest.approx(BACK, abs=0.1)
    # The made-up hand moves at constant speed from BACK to PEAK, then slower until FINISH.
    assert BACK < ph.peak / 30 <= PEAK
    assert PEAK < ph.end / 30 <= FINISH + 0.1
    assert ph.start < ph.back_end < ph.peak < ph.end


def test_left_handers_get_the_same_result_as_right_handers():
    cfg = PreprocessConfig()
    right = to_swing(sequence(), cfg, "right")
    left = to_swing(mirrored(sequence()), cfg, "left")
    np.testing.assert_allclose(left.joints, right.joints, atol=1e-4)


def test_metrics_do_not_depend_on_player_size():
    cfg, seg = PreprocessConfig(), SweepSegmenter()
    small = sequence()
    big = PoseSequence(small.keypoints * [2, 2, 1], 30.0, (640, 480))
    a, b = (to_swing(s, cfg, "right") for s in (small, big))
    ma, mb = compute_metrics(a, seg.segment(a)), compute_metrics(b, seg.segment(b))
    assert ma == pytest.approx(mb, abs=1e-3)


def test_every_metric_is_finite_and_has_tips():
    seen = set()
    for stroke, segmenter in {
        "forehand": SweepSegmenter(),
        "backhand": BackhandSweep(),
        "serve": ServeSegmenter(),
    }.items():
        seq = PoseSequence(make_keypoints(stroke), 30.0, SIZE)
        s = to_swing(seq, PreprocessConfig(), "right")
        ph = segmenter.segment(s)
        assert ph.start < ph.back_end < ph.peak < ph.end
        values = compute_metrics(s, ph, stroke)
        assert np.isfinite(list(values.values())).all()
        seen |= set(values)
    assert seen == set(tips()) == set(METRICS)


def test_short_gaps_are_filled():
    seq = sequence()
    seq.keypoints[30:33] = np.nan
    assert np.isfinite(to_swing(seq, PreprocessConfig(), "right").joints).all()


@pytest.mark.parametrize("frames", [0, 5])
def test_too_short_clips_give_a_clear_error(frames):
    with pytest.raises(SwingError):
        to_swing(PoseSequence(make_keypoints()[:frames], 30.0, SIZE), PreprocessConfig())


def test_invisible_player_gives_a_clear_error():
    kp = np.full((60, 17, 3), np.nan, np.float32)
    with pytest.raises(SwingError):
        to_swing(PoseSequence(kp, 30.0, SIZE), PreprocessConfig())


def test_feature_length_is_fixed():
    cfg, f = PreprocessConfig(), JointWindow(velocity=True)
    a, b = (f(to_swing(sequence(frames=n), cfg, "right")) for n in (60, 90))
    assert a.shape == b.shape


def test_tracker_stays_on_the_biggest_person():
    def person(x, size):
        kp = np.ones((17, 3)) * [x, 50, 1]
        return [x, 0, x + size, size, 0.9], kp

    frames = []
    for t in range(10):
        people = [person(10 + t, 100), person(200 - t, 40)]
        if t % 2:
            people.reverse()
        frames.append(Detections(*(np.array(v, float) for v in zip(*people, strict=True))))
    frames[5] = Detections.empty()
    out = LargestIouTracker().track(frames)
    assert np.isnan(out[5]).all()
    assert out[9, 0, 0] == 19


def test_tips_only_for_usable_metrics_on_the_beginner_side():
    base = {"low": 1.0, "high": 2.0, "usable": True, "beginner_side": "low"}
    ref = {
        "peak_speed": base,
        "shoulder_turn": base,
        "back_time": {**base, "usable": False},
    }
    got = compare_to_reference(
        {"peak_speed": 0.5, "shoulder_turn": 3.0, "back_time": 0.5, "knee_bend": 1.0}, ref
    )
    assert {f.key: bool(f.tip) for f in got} == {
        "peak_speed": True,
        "shoulder_turn": False,
        "back_time": False,
    }


def test_thetis_knows_the_racket_hand_and_repairs_two_swapped_players(tmp_path, monkeypatch):
    monkeypatch.setenv("TMOTION_HOME", str(tmp_path))
    folder = tmp_path / "data" / "thetis"
    folder.mkdir(parents=True)
    names = ["forehand_flat/p18_foreflat_s1.avi", "flat_service/p18_serflat_s1.avi"]
    names += [n.replace("p18", "p19") for n in names]
    (folder / "clips.txt").write_text("\n".join(names))
    clips = {c.id: (c.player, c.hand) for c in DATASETS.build(ComponentSpec(name="thetis")).clips()}
    assert clips == {
        "forehand_flat__p18_foreflat_s1": ("p18", "left"),
        "flat_service__p18_serflat_s1": ("p19", "right"),
        "forehand_flat__p19_foreflat_s1": ("p19", "right"),
        "flat_service__p19_serflat_s1": ("p18", "left"),
    }
