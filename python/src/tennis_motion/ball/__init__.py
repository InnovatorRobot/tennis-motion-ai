"""Follows the ball in the picture, at the frame rate of the video."""

from . import moving_spots  # noqa: F401  (registers itself)
from .base import BALL_DETECTORS, BallDetector
from .path import find_path
from .pauses import near_play
from .repeats import Distinct

__all__ = ["BALL_DETECTORS", "BallDetector", "Distinct", "find_path", "near_play"]
