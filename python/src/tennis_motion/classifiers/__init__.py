"""Stroke classifiers: a swing -> forehand, backhand or serve."""

from .base import CLASSIFIERS, StrokeClassifier
from .sklearn_models import SklearnClassifier

__all__ = ["CLASSIFIERS", "SklearnClassifier", "StrokeClassifier"]
