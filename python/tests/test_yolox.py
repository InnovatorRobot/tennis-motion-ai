"""The steps around the YOLOX model, with made-up output instead of the real one."""

import numpy as np

from tennis_motion.pose import yolox
from tennis_motion.pose.yolox import YoloxMediaPipe
from tennis_motion.schema import Detections


def output(people, size=416):
    """What the model gives for (x1, y1, x2, y2, object, person) in pixels of its input."""
    cells = yolox.grid(size)
    out = np.zeros((1, len(cells), 85), np.float32)
    for n, (x1, y1, x2, y2, thing, person) in enumerate(people):
        i = 60 * 52 // 2 + n if n < 2 else len(cells) - n  # any cells, of two sizes
        col, row, stride = cells[i]
        out[0, i, :2] = (x1 + x2) / 2 / stride - col, (y1 + y2) / 2 / stride - row
        out[0, i, 2:4] = np.log((x2 - x1) / stride), np.log((y2 - y1) / stride)
        out[0, i, 4:6] = thing, person
    return out, cells


def test_cells_cover_the_picture_at_three_sizes():
    cells = yolox.grid(416)
    assert len(cells) == 52**2 + 26**2 + 13**2
    assert (cells[:, 0] * cells[:, 2]).max() < 416


def test_boxes_come_back_in_pixels_of_the_frame():
    person = (100, 50, 140, 150, 0.9, 0.9)
    copy = (102, 51, 141, 149, 0.8, 0.8)
    racket = (200, 200, 220, 240, 0.9, 0.1)
    out, cells = output([person, copy, racket])
    got = yolox.decode(out, cells, 0.5, confidence=0.3, iou=0.6)
    np.testing.assert_allclose(got, [[200, 100, 280, 300, 0.81]], rtol=1e-4)


def test_nobody_found():
    out, cells = output([])
    assert yolox.decode(out, cells, 1.0, 0.3, 0.6).shape == (0, 5)


def test_wide_pictures_are_shrunk_without_stretching():
    x, scale = yolox.shrink(np.full((200, 832, 3), 7, np.uint8), 416)
    assert x.shape == (1, 3, 416, 416) and scale == 0.5
    assert (x[:, :, :100] == 7).all() and (x[:, :, 100:] == 114).all()


def add_joints(kp, boxes):
    class Joints:
        def around(self, frame, center, edge):
            np.testing.assert_allclose(center - edge, [0, 55])  # from the hips past the head
            return None if center[0] > 100 else kp.copy()

    model = YoloxMediaPipe.__new__(YoloxMediaPipe)
    model.joints, model.threads = Joints(), yolox.ThreadPoolExecutor(2)
    d = Detections(np.array(boxes, float), np.zeros((len(boxes), 17, 3)))
    got = model.add_joints(np.zeros((90, 400, 3), np.uint8), d)
    assert not d.keypoints.any()  # the input is left as it was
    return got.keypoints


def test_people_without_visible_joints_are_kept():
    got = add_joints(np.ones((17, 3)), [[0, 0, 40, 100, 0.9], [300, 0, 340, 100, 0.9]])
    assert got[:, 0, 2].tolist() == [1, 0]


def test_joints_beyond_the_edge_are_unknown():
    kp = np.ones((17, 3))
    kp[15:, 1] = 95  # ankles below a picture of 90 pixels
    got = add_joints(kp, [[0, 0, 40, 100, 0.9]])[0]
    assert got[:15, 2].all() and not got[15:, 2].any()
