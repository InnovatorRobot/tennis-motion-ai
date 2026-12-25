"""Builds the expert reference, and checks which metrics deserve to be used for tips."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

from .config import FeedbackConfig
from .schema import Clip


def icc(groups: list[np.ndarray]) -> float:
    """ICC(1): share of the variation that is between players rather than between repeats."""
    groups = [g for g in groups if len(g) > 1]
    if len(groups) < 2:
        return 0.0  # nobody repeated the stroke, so nothing shows that the metric is stable
    k = np.mean([len(g) for g in groups])
    grand = np.mean(np.concatenate(groups))
    between = sum(len(g) * (np.mean(g) - grand) ** 2 for g in groups) / (len(groups) - 1)
    within = sum(((g - np.mean(g)) ** 2).sum() for g in groups) / sum(len(g) - 1 for g in groups)
    return float((between - within) / (between + (k - 1) * within + 1e-12))


def build_reference(
    clips: list[Clip], values: list[dict[str, float]], cfg: FeedbackConfig
) -> tuple[dict[str, dict[str, Any]], float]:
    """-> per-metric reference, and how well all metrics together tell experts from beginners."""
    keys = list(values[0])
    M = np.array([[v[k] for k in keys] for v in values])
    who = np.array([c.player for c in clips])
    players = sorted(set(who))
    expert_clip = np.array([bool(c.expert) for c in clips])
    expert = np.array([expert_clip[who == p][0] for p in players])
    P = np.array([np.median(M[who == p], axis=0) for p in players])
    # Repeatability within one stroke variant, so that variants don't count as noise.
    variant = np.array([c.group for c in clips])
    same = variant == sorted(set(variant))[0]

    ref: dict[str, dict[str, Any]] = {}
    for i, k in enumerate(keys):
        repeat = icc([M[(who == p) & same, i] for p in players])
        auc = float(roc_auc_score(expert, P[:, i]))
        low, median, high = np.percentile(M[expert_clip, i], [10, 50, 90])
        ref[k] = {
            "low": float(low),
            "median": float(median),
            "high": float(high),
            "beginner_median": float(np.median(P[~expert, i])),
            "repeatability": repeat,
            "auc": auc,
            "beginner_side": "low" if auc > 0.5 else "high",
            "usable": bool(
                repeat >= cfg.min_repeatability and abs(auc - 0.5) >= cfg.min_separation
            ),
        }
    jobs = -1 if len(players) > 20 else 1
    forest = RandomForestClassifier(500, min_samples_leaf=3, random_state=0)
    prob = cross_val_predict(
        forest, P, expert, cv=LeaveOneOut(), method="predict_proba", n_jobs=jobs
    )[:, 1]
    return ref, float(roc_auc_score(expert, prob))


def for_kind(reference: dict[str, Any], kind: str) -> dict[str, dict[str, Any]]:
    """The part of a bundle's reference that fits a stroke. Older bundles only have forehands."""
    if any("low" in v for v in reference.values()):
        return reference if kind == "forehand" else {}
    return reference.get(kind, {})
