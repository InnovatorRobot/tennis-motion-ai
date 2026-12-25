"""Draw a court as a phone would film it: painted lines, net, fence, people and noise."""

import cv2
import numpy as np
from test_court import SIZE, camera

from tennis_motion.court import HALF_DOUBLES, HALF_LENGTH, HALF_SINGLES, SERVICE, TENNIS

PAINT = 0.05  # metres; the baseline is wider


def _strips(kind):
    if kind.sport != "tennis":
        half = 0.02
        for (x0, y0), (x1, y1) in kind.paint:
            across = y0 == y1
            dx, dy = (0, half) if across else (half, 0)
            yield (x0 - dx, y0 - dy), (x1 + dx, y1 + dy)
        return
    x, s, y = HALF_DOUBLES, HALF_SINGLES, HALF_LENGTH
    for end in (-1, 1):
        yield (-x, end * y), (x, end * (y - 0.08))
        yield (-s, end * SERVICE), (s, end * (SERVICE - PAINT))
        yield (-0.025, end * y), (0.025, end * (y - 0.18))  # centre mark
        for side in (x, s):
            yield (end * side, -y), (end * (side - PAINT), y)
    yield (-0.025, -SERVICE), (0.025, SERVICE)


def _shape(img, corners, color, view):
    """Fill a flat shape in the world, a small piece at a time because the lens bends it."""
    a, b, c, d = (np.array([*p, 0.0][:3], float) for p in corners)
    n = 24
    up, down = (np.linspace(p, q, n) for p, q in ((a, b), (d, c)))
    at = np.array(view["at"])
    look = np.array([0.0, 0.0, 0.0]) - at
    for i in range(n - 1):
        piece = np.array([up[i], up[i + 1], down[i + 1], down[i]])
        if (((piece - at) @ look) / np.linalg.norm(look) > 0.3).all():
            px = camera(piece, **view)
            if (np.abs(px) < 6000).all():
                cv2.fillPoly(img, [np.round(px * 16).astype(np.int32)], color, cv2.LINE_AA, 4)


def draw_court_scene(seed=0, people=True, court=True, kind=TENNIS, paint=(225, 230, 228), **view):
    """A picture in BGR. `view` goes to `test_court.camera`."""
    rng = np.random.default_rng(seed)
    ground, around = (
        ((120, 80, 45), (70, 110, 60)),  # blue on green
        ((75, 115, 70), (70, 80, 140)),  # green on red
        ((60, 95, 165), (60, 95, 165)),  # clay
    )[seed % 3]
    img = np.full((SIZE[1], SIZE[0], 3), (190, 175, 160), np.uint8)
    cv2.randu(img[: SIZE[1] // 2], (90, 100, 80), (200, 190, 180))
    img[:] = cv2.GaussianBlur(img, (0, 0), 6)
    for x in np.arange(-24, 24, 4.0):  # the ground, in pieces so that all of it can be drawn
        for y in np.arange(-24, 24, 4.0):
            _shape(img, [(x, y), (x + 4, y), (x + 4, y + 4), (x, y + 4)], around, view)
    if court:
        x, y = kind.half_doubles, kind.half_length
        for y0 in np.linspace(-y, y, 13)[:-1]:
            y1 = y0 + 2 * y / 12
            _shape(img, [(-x, y0), (x, y0), (x, y1), (-x, y1)], ground, view)
        for (x0, y0), (x1, y1) in _strips(kind):
            if abs(x1 - x0) > abs(y1 - y0):
                _shape(img, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], paint, view)
            else:
                _shape(img, [(x0, y0), (x0, y1), (x1, y1), (x1, y0)], paint, view)
    for x in np.arange(-10, 10.1, 3):  # fence posts at the far end
        _shape(
            img, [(x, 18, 0), (x, 18, 3), (x + 0.08, 18, 3), (x + 0.08, 18, 0)], (90, 90, 90), view
        )
    net = img.copy()
    w, top = kind.posts, kind.net
    low = 0.0 if kind.sport == "tennis" else 0.76
    mesh = [(-w, 0, low), (w, 0, low), (w, 0, top), (-w, 0, top)]
    _shape(net, mesh, (35, 35, 35), view)
    img = cv2.addWeighted(img, 0.55, net, 0.45, 0)
    _shape(
        img,
        [(-w, 0, top), (w, 0, top), (w, 0, top + 0.07), (-w, 0, top + 0.07)],
        (235, 235, 235),
        view,
    )
    if kind.sport == "tennis":
        band = [(-0.025, 0, 0), (-0.025, 0, top), (0.025, 0, top), (0.025, 0, 0)]
        _shape(img, band, (235, 235, 235), view)
    if people:
        for y in (-0.93 * kind.half_length, kind.half_length):
            x = rng.uniform(-0.7, 0.7) * kind.half_doubles
            for low, high, color in (
                (0, 0.9, (40, 40, 40)),
                (0.9, 1.5, (235, 235, 235)),
                (1.5, 1.8, (90, 120, 170)),
            ):
                _shape(
                    img,
                    [(x, y, low), (x, y, high), (x + 0.45, y, high), (x + 0.45, y, low)],
                    color,
                    view,
                )
    light = cv2.resize(
        rng.uniform(0.75, 1.1, (5, 8)).astype(np.float32), SIZE, interpolation=cv2.INTER_CUBIC
    )
    noisy = img * light[..., None] + rng.normal(0, 5, img.shape)
    return cv2.GaussianBlur(np.clip(noisy, 0, 255).astype(np.uint8), (3, 3), 0)
