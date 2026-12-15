"""PoseSequence -> Swing: fill gaps, resample, smooth, normalise, and flip to right-handed."""

from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

from .config import PreprocessConfig
from .kinematics import LWR, MIRROR, RWR, hand_speed, hips, shoulders
from .schema import PoseSequence, Swing, SwingError


def clean(seq: PoseSequence, cfg: PreprocessConfig) -> tuple[np.ndarray, float]:
    kp = np.asarray(seq.keypoints, float)
    T = len(kp)
    conf = np.nan_to_num(kp[..., 2])
    visible = float(np.mean(conf[:, 5:] > cfg.min_confidence)) if T else 0.0
    if T < 12 or visible < cfg.min_visible:
        raise SwingError(
            "The player isn't visible enough. Film the whole body, for at least a second."
        )
    t = np.arange(T) / seq.fps
    tt = np.arange(0, t[-1], 1 / cfg.fps)
    out = np.zeros((len(tt), 17, 2))
    for j in range(17):
        ok = conf[:, j] > cfg.min_confidence
        if ok.sum() < 4:
            ok = np.isfinite(kp[:, j, 0])
        for a in range(2):
            out[:, j, a] = np.interp(tt, t[ok], kp[ok, j, a])
    win = min(cfg.smooth_window, len(tt) - (1 - len(tt) % 2))
    if win <= cfg.smooth_order:
        raise SwingError("The clip is too short to contain a whole swing.")
    return savgol_filter(out, win, cfg.smooth_order, axis=0), visible


def normalise(xy: np.ndarray) -> np.ndarray:
    """Torso-length units, origin at the hips' typical position, y up."""
    hip = hips(xy)
    torso = np.median(np.linalg.norm(shoulders(xy) - hip, axis=1))
    if not torso > 5:
        raise SwingError("The player is too small in the picture.")
    n = (xy - np.median(hip, axis=0)) / torso
    n[..., 1] *= -1
    return n


def flip(joints: np.ndarray) -> np.ndarray:
    """Mirror a skeleton, turning a left-hander into a right-hander."""
    m = joints[:, MIRROR].copy()
    m[..., 0] *= -1
    return m


def guess_hand(joints: np.ndarray, fps: float) -> str:
    """The wrist that travels further. Unreliable on a single clip: ask the user when you can."""
    left, right = (hand_speed(joints, fps, w).sum() for w in (LWR, RWR))
    return "right" if right >= left else "left"


def to_swing(seq: PoseSequence, cfg: PreprocessConfig, hand: str = "auto") -> Swing:
    xy, visible = clean(seq, cfg)
    joints = normalise(xy)
    if hand == "auto":
        hand = guess_hand(joints, cfg.fps)
    if hand not in ("left", "right"):
        raise ValueError("hand must be 'auto', 'left' or 'right'")
    return Swing(flip(joints) if hand == "left" else joints, xy, cfg.fps, hand, visible)
