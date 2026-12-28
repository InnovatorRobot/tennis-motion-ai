"""Which hand holds the racket?

The model sees every training swing the right way round and mirrored, and learns which one looks
like tennis. One swing can mislead it, so add up the evidence of several swings by the same player.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import JointWindow
from .preprocess import flip
from .schema import Swing

FILE = "hand.joblib"
SURE = 0.5  # with less evidence, ask the user


def mirrored(swing: Swing) -> Swing:
    other = {"left": "right", "right": "left"}[swing.hand]
    return replace(swing, joints=flip(swing.joints), hand=other)


class HandModel:
    def __init__(self) -> None:
        self.features = JointWindow()
        self.model = make_pipeline(StandardScaler(), SVC(C=5))

    def fit(self, swings: list[Swing]) -> None:
        """Every `hand` must be right."""
        x = [self.features(s) for s in swings]
        y = [self.features(mirrored(s)) for s in swings]
        self.model.fit(np.array(x + y), [1] * len(x) + [0] * len(y))

    def evidence(self, swings: list[Swing]) -> np.ndarray:
        """Above 0 when the racket is in the hand on the right of the picture's body, else below.

        It doesn't matter which hand the swings have now.
        """
        a = self.model.decision_function(np.array([self.features(s) for s in swings]))
        b = self.model.decision_function(np.array([self.features(mirrored(s)) for s in swings]))
        way = np.array([1 if s.hand == "right" else -1 for s in swings])
        return way * (a - b) / 2

    def save(self, folder: Path) -> None:
        joblib.dump(self.model, folder / FILE)

    @classmethod
    def load(cls, folder: Path) -> HandModel | None:
        """None for bundles that were trained before this existed."""
        if not (folder / FILE).exists():
            return None
        out = cls()
        # joblib files can run code when opened: only load bundles you trained yourself.
        out.model = joblib.load(folder / FILE)
        return out


def accuracy_by_swings(
    evidence: np.ndarray, players: np.ndarray, counts: tuple[int, ...] = (1, 2, 3, 5, 8)
) -> dict[str, float]:
    """`evidence` is above 0 where it is right. Draws swings of one player, many times."""
    rng = np.random.default_rng(0)
    out = {}
    for n in counts:
        right = [
            evidence[rng.choice(mine, n, replace=False)].sum() > 0
            for p in sorted(set(players))
            if len(mine := np.flatnonzero(players == p)) >= n
            for _ in range(200)
        ]
        if right:
            out[str(n)] = float(np.mean(right))
    return out
