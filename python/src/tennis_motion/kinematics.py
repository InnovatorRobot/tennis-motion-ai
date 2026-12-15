"""Joint indices and small geometry helpers shared by every stage."""

import numpy as np

NOSE, LSH, RSH, LEL, REL, LWR, RWR = 0, 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKN, RKN, LAN, RAN = 11, 12, 13, 14, 15, 16
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
BONES = [
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (11, 12),
    (5, 11), (6, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]  # fmt: skip


def mid(j: np.ndarray, a: int, b: int) -> np.ndarray:
    return j[:, [a, b]].mean(1)


def hips(j: np.ndarray) -> np.ndarray:
    return mid(j, LHIP, RHIP)


def shoulders(j: np.ndarray) -> np.ndarray:
    return mid(j, LSH, RSH)


def speed(p: np.ndarray, fps: float) -> np.ndarray:
    return np.linalg.norm(np.gradient(p, 1 / fps, axis=0), axis=-1)


def hand_speed(j: np.ndarray, fps: float, wrist: int = RWR) -> np.ndarray:
    """Wrist speed relative to the hips, so walking doesn't count as swinging."""
    return speed(j[:, wrist] - hips(j), fps)


def peak_frame(j: np.ndarray, fps: float) -> int:
    """Fastest racket-hand moment, ignoring the clip's edges. Stands in for ball contact."""
    s = hand_speed(j, fps)
    edge = min(5, len(s) // 6)
    return edge + int(np.argmax(s[edge : len(s) - edge]))


def angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle at b, in degrees."""
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def turn(j: np.ndarray, left: int, right: int) -> np.ndarray:
    """Estimated rotation away from the camera in degrees, from how narrow the body looks."""
    w = np.abs(j[:, left, 0] - j[:, right, 0])
    return np.degrees(np.arccos(np.clip(w / (np.percentile(w, 95) + 1e-9), 0, 1)))
