"""Any scikit-learn estimator on top of a feature extractor."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..features import FEATURES
from ..registry import ComponentSpec
from ..schema import Swing
from .base import CLASSIFIERS, StrokeClassifier


class SklearnClassifier(StrokeClassifier):
    def __init__(self, estimator: Any, features: dict[str, Any] | None = None) -> None:
        self.model = make_pipeline(StandardScaler(), estimator)
        self.features = FEATURES.build(ComponentSpec(**(features or {"name": "joint_window"})))

    def _matrix(self, swings: list[Swing]) -> np.ndarray:
        return np.stack([self.features(s) for s in swings])

    def fit(self, swings: list[Swing], labels: list[str]) -> None:
        self.model.fit(self._matrix(swings), labels)

    def predict(self, swings: list[Swing]) -> list[str]:
        return [str(p) for p in self.model.predict(self._matrix(swings))]

    def save(self, folder: Path) -> None:
        joblib.dump(self.model, folder / "classifier.joblib")

    def load(self, folder: Path) -> None:
        # joblib files can run code when opened: only load bundles you trained yourself.
        self.model = joblib.load(folder / "classifier.joblib")


@CLASSIFIERS.register("svm")
def svm(features: dict[str, Any] | None = None, **params: Any) -> SklearnClassifier:
    return SklearnClassifier(SVC(**{"C": 5, "class_weight": "balanced", **params}), features)


@CLASSIFIERS.register("logistic_regression")
def logistic_regression(features: dict[str, Any] | None = None, **params: Any) -> SklearnClassifier:
    defaults = {"C": 0.1, "class_weight": "balanced", "max_iter": 2000}
    return SklearnClassifier(LogisticRegression(**{**defaults, **params}), features)


@CLASSIFIERS.register("random_forest")
def random_forest(features: dict[str, Any] | None = None, **params: Any) -> SklearnClassifier:
    defaults = {"n_estimators": 300, "class_weight": "balanced", "random_state": 0}
    return SklearnClassifier(RandomForestClassifier(**{**defaults, **params}), features)
