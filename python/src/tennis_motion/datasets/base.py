from __future__ import annotations

from abc import ABC, abstractmethod

from ..registry import Registry
from ..schema import Clip


class Dataset(ABC):
    @abstractmethod
    def clips(self) -> list[Clip]:
        """All labelled clips, in a fixed order. Must work before the videos are downloaded
        if cached poses are enough, or raise FileNotFoundError that says what to do."""

    def download(self) -> None:
        raise NotImplementedError("This dataset has to be downloaded by hand.")


DATASETS: Registry[Dataset] = Registry("dataset")
