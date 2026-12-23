"""One video in, one analysis out, using a trained bundle."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .classifiers import CLASSIFIERS, StrokeClassifier
from .config import ExperimentConfig, find_root, load_config
from .feedback import Finding, compare_to_reference
from .hands import HandModel, mirrored
from .metrics import compute_metrics
from .pose import POSE_MODELS, PoseModel
from .preprocess import to_swing
from .reference import for_kind
from .registry import load_plugins
from .schema import Phases, PoseSequence, Swing, kind_of
from .segmentation import build_segmenters
from .tracking import TRACKERS
from .video import extract_pose

GRIP = "backhand_hands"  # folder in a bundle with the model for one or two hands


def default_bundle() -> Path:
    return find_root() / "artifacts" / "default"


@dataclass(frozen=True)
class Analysis:
    stroke: str
    swing: Swing
    phases: Phases | None
    findings: list[Finding]
    fps: float  # of the source video
    size: tuple[int, int]
    kind: str = ""  # like `stroke`, but tells one-handed from two-handed backhands
    evidence: float | None = None  # which hand holds the racket; see hands.py


class SwingAnalyzer:
    def __init__(
        self,
        cfg: ExperimentConfig,
        classifier: StrokeClassifier,
        reference: dict,
        pose: PoseModel | None = None,
        hands: HandModel | None = None,
        grip: StrokeClassifier | None = None,
    ) -> None:
        self.cfg, self.classifier, self.reference = cfg, classifier, reference
        self.hands, self.grip = hands, grip
        self._pose = pose
        self.tracker = TRACKERS.build(cfg.tracker)
        self.segmenters = build_segmenters(cfg)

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
        grip = None
        if (folder / GRIP).exists():  # bundles trained before this don't have it
            grip = CLASSIFIERS.build(cfg.classifier)
            grip.load(folder / GRIP)
        return cls(cfg, classifier, reference, hands=HandModel.load(folder), grip=grip)

    @property
    def pose(self) -> PoseModel:
        if self._pose is None:
            self._pose = POSE_MODELS.build(self.cfg.pose)
        return self._pose

    def video(self, path: Path, hand: str = "auto", stroke: str = "auto") -> Analysis:
        return self.sequence(extract_pose(path, self.pose, self.tracker), hand, stroke)

    def find_hand(self, seq: PoseSequence) -> float | None:
        """Evidence for the racket hand in the picture: above 0 for right. None if unknown."""
        if not self.hands:
            return None
        return float(self.hands.evidence([to_swing(seq, self.cfg.preprocess)])[0])

    def sequence(self, seq: PoseSequence, hand: str = "auto", stroke: str = "auto") -> Analysis:
        """`hand` is the racket hand as seen in the video, so swap it for mirrored video."""
        swing = to_swing(seq, self.cfg.preprocess, hand)
        evidence = float(self.hands.evidence([swing])[0]) if self.hands else None
        if hand == "auto" and evidence is not None:
            hand = "right" if evidence > 0 else "left"
            swing = swing if swing.hand == hand else mirrored(swing)
        if stroke == "auto":
            stroke = self.classifier.predict([swing])[0]
        phases, findings, kind = None, [], stroke
        if stroke == "backhand" and self.grip:
            kind = kind_of(stroke, int(self.grip.predict([swing])[0]))
        if stroke in self.segmenters:
            phases = self.segmenters[stroke].segment(swing)
            values = compute_metrics(swing, phases, stroke)
            findings = compare_to_reference(values, for_kind(self.reference, kind))
        return Analysis(stroke, swing, phases, findings, seq.fps, seq.size, kind, evidence)
