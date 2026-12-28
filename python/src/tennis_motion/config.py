"""Experiment configuration: one YAML file describes one complete, repeatable run."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from .registry import ComponentSpec


class Strict(BaseModel):
    """A typo in a config must be an error, not a silently ignored setting."""

    model_config = ConfigDict(extra="forbid")


class PreprocessConfig(Strict):
    fps: float = 30.0
    min_confidence: float = 0.3
    min_visible: float = 0.6
    smooth_window: int = 7
    smooth_order: int = 2


class EvaluationConfig(Strict):
    folds: int = Field(5, ge=2)
    repeats: int = Field(5, ge=1)  # different player splits, because one split can be lucky
    bootstrap: int = Field(2000, ge=0)
    seed: int = 0


class FeedbackConfig(Strict):
    """A metric is used for tips only if it repeats within a player AND separates skill levels."""

    min_repeatability: float = 0.5
    min_separation: float = 0.12


class ExperimentConfig(Strict):
    name: str
    description: str = ""
    plugins: list[str] = Field(default_factory=list)
    dataset: ComponentSpec
    pose: ComponentSpec
    tracker: ComponentSpec
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    segmenter: ComponentSpec  # for forehands
    segmenters: dict[str, ComponentSpec] = Field(  # for the other strokes
        default_factory=lambda: {
            "backhand": ComponentSpec(name="sweep_backhand"),
            "serve": ComponentSpec(name="serve"),
        }
    )
    classifier: ComponentSpec
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)

    @property
    def pose_key(self) -> str:
        """Cache folder for extracted poses. Changes only when the poses themselves would."""
        spec = {"pose": self.pose.model_dump(), "tracker": self.tracker.model_dump()}
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8]
        return f"{self.pose.name}-{self.tracker.name}-{digest}"


Sport = Literal["tennis", "badminton"]


class DetectionConfig(Strict):
    fps: float = 10.0  # pictures analysed per second of video; enough for running players
    # People are searched this often. In between, joints are placed on the two players, but only in
    # rallies. None searches every picture, for models that find people and joints in one step.
    search_fps: float | None = 3.0
    # These two belong to the model that finds people. The defaults fit YOLOX-tiny.
    player_pixels: float = 50.0  # smallest player height in the model's input
    model_size: int = 416  # the width and height of the model's input


class PositionConfig(Strict):
    """Times in seconds, speeds in metres per second."""

    max_gap: float = 0.5  # fill shorter gaps, and leave longer ones empty
    median: float = 0.4  # window that removes jumps and single bad frames
    smooth: float = 0.15  # width of the Gaussian that follows
    max_speed: float = 12.0  # a faster move is a tracking jump, not running


class MovementConfig(Strict):
    min_speed: float = 0.5  # slower is standing still, so that jitter adds no distance
    # Top speed is held for this long. Shorter measures the feet more than the player.
    speed_window: float = 1.0
    sprint: float = 15 / 3.6  # faster than this counts as a sprint


class RallyConfig(Strict):
    reach: float = 0.45  # from hand to ball at a hit, in heights of the player
    pause: float = 3.0  # seconds without a hit or bounce that end a rally


class KpiConfig(Strict):
    """In metres, unless it says otherwise."""

    deep: float = 3.0  # a deep shot lands at most this far before the baseline
    centre: float = 1.0  # closer to the middle than this, a player has no "own" side
    recovered: float = 1.5  # at most this far from the middle when the opponent hits
    min_speed: float = 0.5  # metres per second, as in MovementConfig
    enough_seen: float = 0.8  # share of a rally in which a position is needed
    enough_play: float = 10.0  # seconds of rallies before counting shots per minute


class CourtConfig(Strict):
    """How to analyse a court video. See configs/court.yaml."""

    pose: ComponentSpec
    tracker: ComponentSpec
    ball: ComponentSpec | None = None  # None leaves the ball out
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    positions: PositionConfig = Field(default_factory=PositionConfig)
    movement: MovementConfig = Field(default_factory=MovementConfig)
    rallies: RallyConfig = Field(default_factory=RallyConfig)
    kpis: KpiConfig = Field(default_factory=KpiConfig)


def find_root() -> Path:
    """Repository root: $TMOTION_HOME, or the nearest parent that has configs/baseline.yaml."""
    if home := os.environ.get("TMOTION_HOME"):
        return Path(home).resolve()
    for start in (Path.cwd(), Path(__file__).resolve()):
        for p in (start, *start.parents):
            if (p / "configs" / "baseline.yaml").exists():
                return p
    raise FileNotFoundError("Run this inside the repository, or set TMOTION_HOME to its folder.")


def court_file(sport: str) -> Path:
    """How matches in this sport are analysed, unless someone chooses another file."""
    return find_root() / "configs" / ("court.yaml" if sport == "tennis" else f"{sport}.yaml")


def merge(base: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    """Deep merge. Choosing another component drops the old one's params, which wouldn't fit it."""
    if "name" in new and "name" in base and "params" in base and new["name"] != base["name"]:
        base = {k: v for k, v in base.items() if k != "params"}
    out = dict(base)
    for k, v in new.items():
        both = isinstance(v, dict) and isinstance(out.get(k), dict)
        out[k] = merge(out[k], v) if both else v
    return out


def _read(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Configs extend each other in a loop: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    return merge(_read(path.parent / parent, (*seen, path)), data) if parent else data


def load_config(path: Path, overrides: list[str] | None = None) -> ExperimentConfig:
    return ExperimentConfig.model_validate(_load(path, overrides))


def load_court_config(path: Path, overrides: list[str] | None = None) -> CourtConfig:
    return CourtConfig.model_validate(_load(path, overrides))


def _load(path: Path, overrides: list[str] | None) -> dict[str, Any]:
    """Read YAML, follow `extends`, then apply `a.b.c=value` overrides from the command line."""
    data = _read(path)
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"Override '{item}' must look like classifier.params.C=1")
        patch: Any = yaml.safe_load(value)
        for part in reversed(key.split(".")):
            patch = {part: patch}
        data = merge(data, patch)
    return data
