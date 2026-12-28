from __future__ import annotations

import numpy as np

from ..court import Calibration, ground_position
from ..schema import Detections, PlayerTracks
from .base import COURT_TRACKERS, CourtTracker


@COURT_TRACKERS.register("both_ends")
class BothEndsTracker(CourtTracker):
    """Singles: one player on each side of the net.

    For each side it finds the best path through the whole video. A frame on the path is worth more
    when the person stands where players stand, and less when someone is always at that same place,
    as ball kids and umpires are. Moves faster than a person can run aren't allowed.
    """

    def __init__(
        self,
        margin: tuple[float, float] = (4.0, 6.0),  # metres beyond the side lines and baselines
        free: tuple[float, float] = (1.0, 3.0),  # part of the margin where players often are
        outside_cost: float = 0.5,  # per metre beyond `free`
        still_cost: float = 0.8,
        max_speed: float = 9.0,
        max_gap: float = 1.0,  # seconds; after a longer gap the path may restart anywhere
        restart_cost: float = 0.5,  # in seconds of tracking
    ) -> None:
        self.margin, self.often = margin, free
        self.outside_cost, self.still_cost = outside_cost, still_cost
        self.max_speed, self.max_gap, self.restart_cost = max_speed, max_gap, restart_cost

    def track(self, frames: list[Detections], court: Calibration, fps: float) -> PlayerTracks:
        line = np.array([court.court.half_doubles, court.court.half_length])
        limit, free = line + self.margin, line + self.often
        T = len(frames)
        tracks = PlayerTracks(np.full((2, T, 17, 3), np.nan), np.full((2, T, 5), np.nan))
        count = [len(f.boxes) for f in frames]
        if not sum(count):
            return tracks
        frame = np.repeat(np.arange(T), count)
        boxes = np.concatenate([f.boxes for f in frames])
        keypoints = np.concatenate([f.keypoints for f in frames])
        at = ground_position(keypoints, boxes, court)
        ok = (np.abs(np.nan_to_num(at, nan=np.inf)) <= limit).all(1)
        frame, boxes, keypoints, at = frame[ok], boxes[ok], keypoints[ok], at[ok]

        outside = np.linalg.norm(np.maximum(np.abs(at) - free, 0), axis=1)
        still = 2 * np.maximum(self._occupied(frame, at, limit) - 0.5, 0)
        value = (
            1
            - self.outside_cost * outside
            - (self.still_cost + outside) * still
            - 0.3 * (1 - np.clip(boxes[:, 4], 0, 1))
        )
        noise = 0.3 + 3 / court.pixels_per_metre(at)  # a few pixels are many cm at the far end
        for end, side in enumerate((at[:, 1] < 0, at[:, 1] >= 0)):
            i = np.flatnonzero(side)
            path = i[self._best_path(frame[i], at[i], value[i], noise[i], fps)]
            tracks.keypoints[end, frame[path]] = keypoints[path]
            tracks.boxes[end, frame[path]] = boxes[path]
        return tracks

    def _occupied(self, frame: np.ndarray, at: np.ndarray, limit: np.ndarray) -> np.ndarray:
        """How often anyone is within about a metre of each position.

        As a share of the pictures with anyone in them, because not every picture is searched.
        """
        cell = np.floor((at + limit) / 0.5).astype(int) + 1
        shape = tuple(np.ceil(limit * 4).astype(int) + 3)
        near = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
        marks = np.concatenate([np.ravel_multi_index((cell + d).T, shape) for d in near])
        once = np.unique(np.tile(frame, len(near)) * np.int64(np.prod(shape)) + marks)
        share = np.bincount(once % np.prod(shape), minlength=int(np.prod(shape)))
        share = share / max(1, len(np.unique(frame)))
        return share[np.ravel_multi_index(cell.T, shape)]

    def _best_path(
        self, frame: np.ndarray, at: np.ndarray, value: np.ndarray, noise: np.ndarray, fps: float
    ) -> np.ndarray:
        """Indices of the path with the highest total value. Skipped frames are worth nothing."""
        n = len(frame)
        if not n:  # nobody was ever at this end
            return np.zeros(0, int)
        total, previous = value.copy(), np.full(n, -1)
        window, restart = max(1, round(self.max_gap * fps)), self.restart_cost * fps
        starts = np.flatnonzero(np.diff(frame, prepend=-1))
        ends = np.append(starts[1:], n)
        best = -1  # end of the best path before this frame
        for a, b in zip(starts, ends, strict=True):
            first = np.searchsorted(frame, frame[a] - window)
            move = np.linalg.norm(at[a:b, None] - at[None, first:a], axis=2)
            reach = self.max_speed * (frame[a] - frame[first:a]) / fps
            effort = move / (reach + noise[a:b, None])
            gain = np.where(effort <= 1, total[first:a] - effort**2, -np.inf)
            for k in range(b - a):
                options = [(0.0, -1)]
                if a > first:
                    j = int(gain[k].argmax())
                    options.append((gain[k, j], first + j))
                if best >= 0:
                    options.append((total[best] - restart, best))
                extra, previous[a + k] = max(options)
                total[a + k] += extra
            top = a + int(total[a:b].argmax())
            if best < 0 or total[top] > total[best]:
                best = top
        path = []
        if best >= 0 and total[best] > 0:
            while best >= 0:
                path.append(best)
                best = previous[best]
        return np.array(path[::-1], int)
