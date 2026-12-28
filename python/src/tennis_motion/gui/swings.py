"""Single swings.

    data/swings/<id>/swing.json             player, date, racket arm, and the stroke if chosen
                     video.<ext>            the imported video
                     preview.mp4            the video in a format that browsers can play
                     pose-<settings>.npz    the found skeleton, to try other settings quickly
                     moment-<n>.jpg         pictures of the key moments
                     analysis.json          written last, so it exists only for a complete analysis

The measurements are stored without judging them. The expert ranges come from the trained model when
someone looks, so that a better model improves old swings too.
"""

from __future__ import annotations

import json
import time
from datetime import date
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..analyzer import Analysis, SwingAnalyzer, default_bundle
from ..config import find_root, load_config
from ..feedback import compare_to_reference
from ..hands import SURE
from ..kinematics import BONES, hand_speed, peak_frame
from ..metrics import METRICS, compute_metrics
from ..reference import for_kind
from ..schema import MOMENTS, PoseSequence, kind_of
from ..video import extract_pose, key_frames
from .items import Item, write_json
from .jobs import Job, prepare_preview

MAX_SECONDS = 60
KINDS = {  # what the page calls it, and which measurements fit
    "forehand": "forehand",
    **{kind_of("backhand", n): "backhand" for n in (None, 1, 2)},
    "serve": "serve",
}


def other(arm: str) -> str:
    return {"right": "left", "left": "right"}.get(arm, arm)


class SwingInfo(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    player: str = Field(min_length=1, max_length=60)
    date: date
    arm: Literal["auto", "right", "left"] = "auto"
    mirrored: bool = False
    stroke: Literal["auto", "forehand", "backhand", "serve"] = "auto"

    @property
    def hand(self) -> str:
        """The racket hand as it appears in the video."""
        return other(self.arm) if self.mirrored else self.arm

    @property
    def settings(self) -> tuple[Any, ...]:
        """Another analysis is needed when these change."""
        return self.hand, self.stroke, self.arm == "auto" and self.mirrored


class SwingItem(Item):
    file, results_name, schema = "swing.json", "analysis.json", SwingInfo

    def clear_results(self) -> None:
        super().clear_results()
        for f in self.folder.glob("moment-*.jpg"):
            f.unlink()

    def analysis(self) -> dict[str, Any] | None:
        if not self.results.exists():
            return None
        out = json.loads(self.results.read_text(encoding="utf-8"))
        kept = [f.stem.removeprefix("pose-") for f in self.folder.glob("pose-*.npz")]
        if "pose" not in out and len(kept) == 1:  # analysed before this was written down
            out["pose"] = kept[0]
        return out


def trained() -> bool:
    return (default_bundle() / "config.yaml").exists()


def pose_key() -> str:
    """Which skeletons the trained model learned from. Others give slightly other measurements."""
    return load_config(default_bundle() / "config.yaml").pose_key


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
            "pose": pose_key(),
        }
    return {
        "about": about,
        "kinds": {k: measurements(for_kind(reference, k), stroke) for k, stroke in KINDS.items()},
    }


def measurements(reference: dict[str, Any], stroke: str) -> list[dict[str, Any]]:
    out = []
    for key, m in METRICS.items():
        if stroke not in m.strokes:
            continue
        ref = reference.get(key)
        out.append(
            {
                "key": key,
                "label": m.label,
                "unit": m.unit,
                "low": ref["low"] if ref else None,
                "high": ref["high"] if ref else None,
                "used_for_tips": bool(ref and ref["usable"]),
            }
        )
    return out


def tips(values: dict[str, float], kind: str) -> list[dict[str, str]]:
    if not trained():
        return []
    reference = json.loads((default_bundle() / "reference.json").read_text(encoding="utf-8"))
    known = {k: v for k, v in values.items() if k in METRICS}
    found = compare_to_reference(known, for_kind(reference, kind))
    return [{"key": f.key, "tip": f.tip} for f in found if f.tip]


def find_arm(item: SwingItem, own: float | None) -> tuple[str | None, bool]:
    """The player's racket arm, and whether that is sure.

    `own` is the evidence of this swing, above 0 for the right arm. Other swings of the same player
    help. An arm that the user chose for one of them settles it.
    """
    total, seen = own or 0.0, own is not None
    chosen = []
    for f in item.folder.parent.glob(f"*/{SwingItem.file}"):
        try:
            s = SwingItem(f.parent)
            info, a = s.info, s.analysis()
        except (ValueError, KeyError, OSError):  # a damaged item doesn't matter here
            continue
        if s.id == item.id or info.player != item.info.player:
            continue
        if info.arm != "auto":
            chosen.append((s.created, info.arm))
        elif a and a.get("arm_evidence") is not None:
            total, seen = total + a["arm_evidence"], True
    if chosen:
        return max(chosen)[1], True
    return ("right" if total > 0 else "left") if seen else None, abs(total) >= SURE


def analyze_swing(item: SwingItem, job: Job) -> None:
    info = item.info
    item.clear_results()
    done = prepare_preview(item, job, 0.5)
    progress = job.progress("Finding the player", done)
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
    evidence = analyzer.find_hand(seq)
    if evidence is not None and info.mirrored:
        evidence = -evidence
    hand, sure = info.hand, True
    if info.arm == "auto":
        arm, sure = find_arm(item, evidence)
        if arm:
            hand = other(arm) if info.mirrored else arm
    a = analyzer.sequence(seq, hand, info.stroke)
    progress(1.0)  # last chance to cancel
    for i, (_, picture) in enumerate(key_frames(item.video, a)):
        cv2.imwrite(str(item.folder / f"moment-{i}.jpg"), picture)
    out = as_json(a)
    arm = other(a.swing.hand) if info.mirrored else a.swing.hand
    out.update(pose=analyzer.cfg.pose_key, made=time.time())
    write_json(item.results, {**out, "arm_found": arm, "arm_evidence": evidence, "arm_sure": sure})


def as_json(a: Analysis) -> dict[str, Any]:
    fps = a.swing.fps
    arm = [10, 8, 6] if a.swing.hand == "right" else [9, 7, 5]
    moments = []
    if a.phases:
        times = a.phases.as_dict().values()
        moments = [
            {"name": n, "seconds": t / fps} for n, t in zip(MOMENTS[a.stroke], times, strict=True)
        ]
    values = compute_metrics(a.swing, a.phases, a.stroke) if a.phases else {}
    return {
        "stroke": a.stroke,
        "kind": a.kind or a.stroke,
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
