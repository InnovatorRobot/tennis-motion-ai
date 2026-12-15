"""Datasets: where labelled clips come from."""

from .base import DATASETS, Dataset
from .thetis import Thetis

__all__ = ["DATASETS", "Dataset", "Thetis"]
