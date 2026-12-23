"""Single swings.

    data/swings/<id>/swing.json             player, date, racket arm, and the stroke if chosen
                     video.<ext>            the imported video
                     preview.mp4            the video in a format that browsers can play
                     pose-<settings>.npz    the found skeleton, to try other settings quickly
                     moment-<n>.jpg         pictures of the key moments, for forehands
                     analysis.json          written last, so it exists only for a complete analysis

The measurements are stored without judging them. The expert ranges come from the trained model when
someone looks, so that a better model improves old swings too.
"""

from __future__ import annotations

import json
from datetime import date
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..analyzer import Analysis, SwingAnalyzer, default_bundle
from ..config import find_root, load_config
from ..feedback import compare_to_reference
from ..kinematics import BONES, hand_speed, peak_frame
from ..metrics import METRICS, compute_metrics
from ..schema import PoseSequence
from ..video import extract_pose, key_frames
from .items import Item, write_json
from .jobs import Job, prepare_preview

MAX_SECONDS = 60
MOMENTS = ("Start", "End of backswing", "Peak speed", "Finish")


class SwingInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    player: str = Field(min_length=1, max_length=60)
    date: date
    arm: Literal["right", "left"] = "right"
    mirrored: bool = False
    stroke: Literal["auto", "forehand", "backhand", "serve"] = "auto"

    @property
    def hand(self) -> str:
        """The racket hand as it appears in the video."""
        return {"right": "left", "left": "right"}[self.arm] if self.mirrored else self.arm


class SwingItem(Item):
    file, results_name, schema = "swing.json", "analysis.json", SwingInfo

    def clear_results(self) -> None:
        super().clear_results()
        for f in self.folder.glob("moment-*.jpg"):
            f.unlink()

    def analysis(self) -> dict[str, Any] | None:
        if not self.results.exists():
            return None
        return json.loads(self.results.read_text(encoding="utf-8"))


def trained() -> bool:
    return (default_bundle() / "config.yaml").exists()


def model() -> dict[str, Any]:
    """What the app knows about experts. Works without a trained model, but then knows nothing."""
    reference, about = {}, None
    if trained():
        reference = json.loads((default_bundle() / "reference.json").read_text(encoding="utf-8"))
        r = json.loads((default_bundle() / "results.json").read_text(encoding="utf-8"))
        about = {
            "name": r["name"],
            "accuracy": r["scores"]["accuracy"],
            "clips": r["clips"],
            "players": r["players"],
        }
    measurements = []
    for key, m in METRICS.items():
        ref = reference.get(key)
        measurements.append(
            {
                "key": key,
                "label": m.label,
                "unit": m.unit,
                "low": ref["low"] if ref else None,
                "high": ref["high"] if ref else None,
                "used_for_tips": bool(ref and ref["usable"]),
            }
        )
    return {"about": about, "measurements": measurements}


def tips(values: dict[str, float]) -> list[dict[str, str]]:
    if not trained():
        return []
    reference = json.loads((default_bundle() / "reference.json").read_text(encoding="utf-8"))
    known = {k: v for k, v in values.items() if k in METRICS}
    found = compare_to_reference(known, reference)
    return [{"key": f.key, "tip": f.tip} for f in found if f.tip]


def analyze_swing(item: SwingItem, job: Job) -> None:
    info = item.info
    item.clear_results()
    prepare_preview(item, job)
    progress = job.progress("Finding the player")
    if trained():
        analyzer = SwingAnalyzer.from_bundle()
    elif info.stroke == "auto":
        raise ValueError("There's no trained model, so choose the stroke yourself.")
    else:
        cfg = load_config(find_root() / "configs" / "baseline.yaml")
        analyzer = SwingAnalyzer(cfg, classifier=None, reference={})
    cache = item.folder / f"pose-{analyzer.cfg.pose_key}.npz"
    if cache.exists():
        seq = PoseSequence.load(cache)
    else:
        seq = extract_pose(item.video, analyzer.pose, analyzer.tracker, progress)
        seq.save(cache)
    a = analyzer.sequence(seq, info.hand, info.stroke)
    progress(1.0)  # last chance to cancel
    for i, (_, picture) in enumerate(key_frames(item.video, a)):
        cv2.imwrite(str(item.folder / f"moment-{i}.jpg"), picture)
    write_json(item.results, as_json(a))


def as_json(a: Analysis) -> dict[str, Any]:
    fps = a.swing.fps
    arm = [10, 8, 6] if a.swing.hand == "right" else [9, 7, 5]
    moments = []
    if a.phases:
        times = a.phases.as_dict().values()
        moments = [{"name": n, "seconds": t / fps} for n, t in zip(MOMENTS, times, strict=True)]
    values = compute_metrics(a.swing, a.phases) if a.phases else {}
    return {
        "stroke": a.stroke,
        "fps": fps,
        "size": a.size,
        "pixels": np.round(a.swing.pixels, 1).tolist(),
        "bones": BONES,
        "arm": arm,
        "speed": np.round(hand_speed(a.swing.joints, fps), 3).tolist(),
        "moments": moments,
        # Used to line up two swings. Without phases, the fastest moment has to do.
        "peak": (a.phases.peak if a.phases else peak_frame(a.swing.joints, fps)) / fps,
        "values": {k: v for k, v in values.items() if np.isfinite(v)},
    }
