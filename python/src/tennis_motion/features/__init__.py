"""Feature extractors: a swing -> a fixed-length vector, for classical classifiers."""

from .base import FEATURES, FeatureExtractor
from .joint_window import JointWindow

__all__ = ["FEATURES", "FeatureExtractor", "JointWindow"]
