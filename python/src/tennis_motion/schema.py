"""Data passed between pipeline stages. Stages only know these types, never each other."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

STROKES = ("forehand", "backhand", "serve")


class SwingError(ValueError):
    """A clip can't be analysed. The message is written for the end user."""


@dataclass(frozen=True)
class Detections:
    """Everyone found in one frame, in pixels."""

    boxes: np.ndarray  # (N, 5): x1, y1, x2, y2, score
    keypoints: np.ndarray  # (N, 17, 3): x, y, confidence, in COCO order

    @classmethod
    def empty(cls) -> Detections:
        return cls(np.zeros((0, 5), np.float32), np.zeros((0, 17, 3), np.float32))


@dataclass(frozen=True)
class PoseSequence:
    """One player over a whole clip. Frames where the player was lost are NaN."""

    keypoints: np.ndarray  # (T, 17, 3): x, y, confidence, in pixels
    fps: float
    size: tuple[int, int]  # width, height

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, kp=self.keypoints, fps=self.fps, size=self.size)

    @classmethod
    def load(cls, path: Path) -> PoseSequence:
        with np.load(path) as d:
            w, h = d["size"]
            return cls(d["kp"], float(d["fps"]), (int(w), int(h)))


@dataclass(frozen=True)
class PlayerTracks:
    """Several players over a whole video, in pixels. Frames where a player was lost are NaN."""

    keypoints: np.ndarray  # (P, T, 17, 3): x, y, confidence
    boxes: np.ndarray  # (P, T, 5): x1, y1, x2, y2, score


@dataclass(frozen=True)
class CourtPaths:
    """Where each player stood, in court metres (see court.py). Unknown positions are NaN."""

    xy: np.ndarray  # (P, T, 2)
    seen: np.ndarray  # (P, T): True where the player was detected, not filled in
    fps: float


@dataclass(frozen=True)
class Swing:
    """A cleaned clip in canonical form: right-handed, torso-length units, y up, fixed rate."""

    joints: np.ndarray  # (T, 17, 2)
    pixels: np.ndarray  # (T, 17, 2): smoothed, not flipped, for drawing
    fps: float
    hand: str  # racket hand as it appears in the video: "left" or "right"
    visible: float  # share of body keypoints that were detected


def kind_of(stroke: str, hands: int | None) -> str:
    """Strokes that need their own expert reference."""
    names = {1: "one-handed backhand", 2: "two-handed backhand"}
    return names.get(hands, stroke) if stroke == "backhand" else stroke


# What the four frames in Phases are called, and what happens between them.
_GROUND = ("Start", "End of backswing", "Peak speed", "Finish")
_GROUND_PARTS = ("Backswing", "Forward swing", "Peak speed")
MOMENTS = {
    "forehand": _GROUND,
    "backhand": _GROUND,
    "serve": ("Start of toss", "Trophy position", "Contact", "Finish"),
}
PARTS = {
    "forehand": _GROUND_PARTS,
    "backhand": _GROUND_PARTS,
    "serve": ("Toss", "Upward swing", "Contact"),
}


@dataclass(frozen=True)
class Phases:
    """Frame indices into a Swing. MOMENTS has their names for each stroke."""

    start: int
    back_end: int
    peak: int
    end: int

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    def name_at(self, i: int, stroke: str = "forehand") -> str:
        back, forward, peak = PARTS[stroke]
        if i < self.start:
            return "Ready"
        if i < self.back_end:
            return back
        if i < self.peak - 1:
            return forward
        if i <= self.peak + 1:
            return peak
        return "Follow-through" if i <= self.end else "Recovery"


@dataclass(frozen=True)
class Clip:
    """One labelled video in a dataset."""

    id: str
    video: Path
    stroke: str
    player: str  # used to keep a player out of both train and test
    expert: bool | None = None
    group: str = ""  # finer label, such as a stroke variant; used for repeatability
    hands: int | None = None  # 1 or 2 hands on the racket, for backhands
    hand: str | None = None  # racket hand as it looks in the video, if known: "left" or "right"


@dataclass(frozen=True)
class BallPath:
    """The ball in the picture, at the frame rate of the video.

    One camera can't tell how high the ball is, so these pixels don't give a place on the court.
    """

    xy: np.ndarray  # frames x (x, y) in pixels, NaN where unknown
    seen: np.ndarray  # frames; False where the position is unknown or fills a short gap
    fps: float


@dataclass(frozen=True)
class BallEvent:
    """A moment at which the ball changed direction."""

    kind: str  # "hit" or "bounce"
    seconds: float
    end: int  # hits: 0 for the player at the near end, 1 for the far end; bounces: -1
    xy: np.ndarray  # (2,) pixels, where the ball was
    # What the user said, see corrections.py. None leaves it to the program.
    stroke: str | None = None
    call: str | None = None
    corrected: bool = False
