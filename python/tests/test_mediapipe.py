"""The steps around the MediaPipe models, with made-up models instead of the real ones."""

import cv2
import numpy as np
import pytest

from tennis_motion.pose import mediapipe as mp

HIPS, EDGE = np.array([400.0, 300.0]), np.array([400.0, 180.0])  # an upright person, in pixels


def model(monkeypatch, present, people=((HIPS, EDGE),), size=(640, 480)):
    """`present` says for each reading whether the second model sees somebody."""
    calls = {"find": 0, "read": 0}
    s = mp.FIND / max(size)
    margin = (mp.FIND - np.array(size) * s) / 2

    def find(_):
        calls["find"] += 1
        raw, score = np.zeros((1, 2254, 12)), np.full((1, 2254, 1), -50.0)
        for n, (hips, edge) in enumerate(people):
            raw[0, n, 4:6] = hips * s + margin - mp.anchors()[n] * mp.FIND
            raw[0, n, 6:8] = edge * s + margin - mp.anchors()[n] * mp.FIND
            score[0, n] = 5
        return [raw, score]

    def read(_):
        """All points in the middle of the crop, except the edge of the circle."""
        calls["read"] += 1
        raw = np.zeros((39, 5))
        raw[:, :2] = mp.READ / 2
        raw[mp.EDGE, 1] -= mp.READ / 2 / mp.MARGIN
        raw[:, 3] = 50
        seen = present[calls["read"] - 1]
        return [raw[None], np.array([[float(seen)]]), None, np.full((1, 64, 64, 39), -50.0)]

    monkeypatch.setattr(mp.MediaPipePose, "load", staticmethod(lambda *_: (find, read)))
    return mp.MediaPipePose(), calls


def frames(n, size=(640, 480)):
    return [np.zeros((size[1], size[0], 3), np.uint8)] * n


def test_points_come_back_in_pixels_of_the_frame(monkeypatch):
    pose, calls = model(monkeypatch, [True] * 3)
    found = pose.detect(frames(3))
    assert calls == {"find": 1, "read": 3}  # after the first frame, the points show the way
    for f in found:
        assert f.keypoints.shape == (1, 17, 3) and f.boxes.shape == (1, 5)
        np.testing.assert_allclose(f.keypoints[0, :, :2], np.tile(HIPS, (17, 1)), atol=0.5)
        assert f.keypoints[0, :, 2].min() > 0.99


def test_a_lost_person_is_searched_again(monkeypatch):
    pose, calls = model(monkeypatch, [True, False, True, False, False, True])
    found = pose.detect(frames(4))
    assert [len(f.boxes) for f in found] == [1, 1, 0, 1]
    assert calls["find"] == 4


def test_nobody_there(monkeypatch):
    pose, calls = model(monkeypatch, [], people=())
    assert [len(f.boxes) for f in pose.detect(frames(2))] == [0, 0]
    assert calls["read"] == 0


def test_the_biggest_person_is_followed(monkeypatch):
    small = np.array([100.0, 300.0]), np.array([100.0, 260.0])
    pose, _ = model(monkeypatch, [True], people=(small, (HIPS, EDGE)))
    assert pose.detect(frames(1))[0].keypoints[0, 0, 0] == pytest.approx(HIPS[0], abs=0.5)


@pytest.mark.parametrize(("fits", "reads"), [(mp.FITS, 1), (-1, 2)])
def test_a_rough_place_is_read_twice_only_when_it_was_off(monkeypatch, fits, reads):
    monkeypatch.setattr(mp, "FITS", fits)
    pose, calls = model(monkeypatch, [True] * 2)
    joints = pose.around(frames(1)[0], HIPS, EDGE)
    np.testing.assert_allclose(joints[:, :2], np.tile(HIPS, (17, 1)), atol=0.5)
    assert calls["read"] == reads


def test_the_crop_turns_the_body_upright():
    for up in ([0, -100], [100, 0], [-60, -80]):
        m = mp.crop_matrix(HIPS, HIPS + up)
        head = m[:, :2] @ (HIPS + up) + m[:, 2]
        np.testing.assert_allclose(head, [128, 128 - 128 / mp.MARGIN], atol=1e-3)
        assert cv2.determinant(m[:, :2]) > 0  # turned, not mirrored


def test_heat_moves_a_point_only_when_it_is_clear():
    points = np.array([[128.0, 128.0], [128.0, 128.0], [-9.0, 400.0]])
    heat = np.full((64, 64, 3), -50.0)
    heat[33, 34, 0] = 50
    heat[33, 34, 1] = -1
    np.testing.assert_allclose(mp.refine(points, heat), [[136, 132], [128, 128], [-9, 400]])
