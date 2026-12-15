"""Made-up swings with known timing. Also the source of the golden file for the C++ port."""

import numpy as np

SIZE = (320, 240)
BACK, PEAK, FINISH = 1.0, 1.3, 1.6  # seconds


def make_keypoints(stroke="forehand", seed=0, frames=75, fps=30.0):
    """(T, 17, 3) pixels of a right-hander facing an ordinary, unmirrored camera."""
    rng = np.random.default_rng(seed)
    t = np.arange(frames) / fps
    body = {
        0: (0, 1.55), 1: (0.05, 1.6), 2: (-0.05, 1.6), 3: (0.12, 1.57), 4: (-0.12, 1.57),
        5: (0.35, 1), 6: (-0.35, 1), 7: (0.45, 0.5), 8: (-0.45, 0.5), 9: (0.3, 0.2),
        10: (-0.3, 0.2), 11: (0.2, 0), 12: (-0.2, 0), 13: (0.25, -0.8), 14: (-0.25, -0.8),
        15: (0.3, -1.6), 16: (-0.3, -1.6),
    }  # fmt: skip
    p = np.tile(np.array([body[i] for i in range(17)], float), (frames, 1, 1))
    reach = 1 + 0.1 * rng.uniform(-1, 1)
    keys = {
        "forehand": [(-0.2, 0.2), (-1.0 * reach, 0.1), (0.1, 0.4), (0.5, 1.1)],
        "backhand": [(-0.2, 0.2), (0.7 * reach, 0.3), (-0.4, 0.4), (-1.0, 0.9)],
        "serve": [(-0.2, 0.2), (-0.5, 1.2), (-0.3, 2.0 * reach), (0.5, 0.0)],
    }[stroke]
    when = [0.4, BACK, PEAK, FINISH]
    for a in range(2):
        p[:, 10, a] = np.interp(t, when, [k[a] for k in keys])
    p[:, 8] = (p[:, 6] + p[:, 10]) / 2 + (0, -0.1)
    p += rng.normal(0, 0.005, p.shape)
    out = np.ones((frames, 17, 3), np.float32)
    out[..., 0] = SIZE[0] / 2 + p[..., 0] * 50
    out[..., 1] = SIZE[1] / 2 - p[..., 1] * 50
    return out
