"""One video in, one analysis out, using a trained bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .classifiers import CLASSIFIERS, StrokeClassifier
from .config import ExperimentConfig, find_root, load_config
from .feedback import Finding, compare_to_reference
from .metrics import compute_metrics
from .pose import POSE_MODELS, PoseModel
from .preprocess import to_swing
from .registry import load_plugins
from .schema import Phases, PoseSequence, Swing
from .segmentation import SEGMENTERS
from .tracking import TRACKERS
from .video import extract_pose


def default_bundle() -> Path:
    return find_root() / "artifacts" / "default"


@dataclass(frozen=True)
class Analysis:
    stroke: str
    swing: Swing
    phases: Phases | None  # only forehands have phases and findings so far
    findings: list[Finding]
    fps: float  # of the source video
    size: tuple[int, int]


class SwingAnalyzer:
    def __init__(
        self,
        cfg: ExperimentConfig,
        classifier: StrokeClassifier,
        reference: dict,
        pose: PoseModel | None = None,
    ) -> None:
        self.cfg, self.classifier, self.reference = cfg, classifier, reference
        self._pose = pose
        self.tracker = TRACKERS.build(cfg.tracker)
        self.segmenter = SEGMENTERS.build(cfg.segmenter)

    @classmethod
    def from_bundle(cls, folder: Path | None = None) -> SwingAnalyzer:
        folder = folder or default_bundle()
        if not (folder / "config.yaml").exists():
            raise FileNotFoundError(
                f"No trained bundle in {folder}. Run 'tmotion run', then 'tmotion promote latest'."
            )
        cfg = load_config(folder / "config.yaml")
        load_plugins(cfg.plugins)
        classifier = CLASSIFIERS.build(cfg.classifier)
        classifier.load(folder)
        reference = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
        return cls(cfg, classifier, reference)

    @property
    def pose(self) -> PoseModel:
        if self._pose is None:
            self._pose = POSE_MODELS.build(self.cfg.pose)
        return self._pose

    def video(self, path: Path, hand: str = "auto", stroke: str = "auto") -> Analysis:
        return self.sequence(extract_pose(path, self.pose, self.tracker), hand, stroke)

    def sequence(self, seq: PoseSequence, hand: str = "auto", stroke: str = "auto") -> Analysis:
        """`hand` is the racket hand as seen in the video, so swap it for mirrored video."""
        swing = to_swing(seq, self.cfg.preprocess, hand)
        if stroke == "auto":
            stroke = self.classifier.predict([swing])[0]
        phases, findings = None, []
        if stroke == "forehand":
            phases = self.segmenter.segment(swing)
            findings = compare_to_reference(compute_metrics(swing, phases), self.reference)
        return Analysis(stroke, swing, phases, findings, seq.fps, seq.size)
