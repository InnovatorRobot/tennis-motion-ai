"""Leaves out repeated pictures.

Video that was converted to another frame rate, as on television, often shows every sixth picture
twice. The ball then seems to stop for a moment, which would break the smooth curve of its flight.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import cv2
import numpy as np


class Distinct:
    """Gives only the distinct frames. Afterwards, `index` tells which of those each frame was."""

    def __init__(self, frames: Iterable[np.ndarray]) -> None:
        self.frames = frames
        self.index: list[int] = []
        self.height = 0

    def __iter__(self) -> Iterator[np.ndarray]:
        self.index, kept = [], -1
        held, last_small = None, None  # a frame waits until the change after it is known
        before = change = np.inf
        for f in self.frames:
            self.height = f.shape[0]
            grey = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(grey, (320, 180), interpolation=cv2.INTER_AREA).astype(np.int16)
            after = np.inf if last_small is None else float(np.abs(small - last_small).mean())
            if held is not None:
                if not change < 0.4 * min(before, after):
                    kept += 1
                    yield held
                self.index.append(kept)
                before, change = change, after
            held, last_small = f, small
        if held is not None:
            if not change < 0.4 * before:
                kept += 1
                yield held
            self.index.append(kept)
