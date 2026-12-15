from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from ..registry import Registry
from ..schema import Swing


class StrokeClassifier(ABC):
    """Takes whole swings, not feature vectors, so sequence models (TCN, ST-GCN) fit as well."""

    @abstractmethod
    def fit(self, swings: list[Swing], labels: list[str]) -> None: ...

    @abstractmethod
    def predict(self, swings: list[Swing]) -> list[str]: ...

    @abstractmethod
    def save(self, folder: Path) -> None:
        """Write everything that load() needs into an existing folder."""

    @abstractmethod
    def load(self, folder: Path) -> None: ...


CLASSIFIERS: Registry[StrokeClassifier] = Registry("classifier")
