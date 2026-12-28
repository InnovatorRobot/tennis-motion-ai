"""What a camera can and can't see from where it stands.

The camera's place follows from the calibration: a court of known size looks like this from only one
spot. This assumes square pixels and a picture that isn't cropped to one side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .court import SERVICE, TENNIS, Calibration

# Feet were found to about 2% of a person's height in television clips. A lifted foot adds to that.
FOOT_ERROR = 0.05
GOOD_HEIGHT = 3.0
LOW = 2.5  # for badminton, where every camera looks through the net at the far half


@dataclass(frozen=True)
class Viewpoint:
    x: float  # metres on the court, like positions of players
    y: float
    height: float
    net: float = TENNIS.net

    def error(self, xy: np.ndarray) -> np.ndarray:
        """(..., 2) positions -> about how far off they can be, in metres.

        Nearly all of it is towards or away from the camera, and it grows when the camera is lower.
        """
        away = np.linalg.norm(np.asarray(xy, float) - [self.x, self.y], axis=-1)
        return FOOT_ERROR * np.hypot(away, self.height) / self.height

    @property
    def hidden(self) -> float:
        """How many metres of ground behind the net are only visible through it."""
        if self.height <= self.net:
            return np.inf
        return abs(self.y) * self.net / (self.height - self.net)


def viewpoint(c: Calibration) -> Viewpoint | None:
    """None when the points don't tell where the camera is."""
    H = np.array(c.homography, float)
    (a, b, _), (d, e, _), (g, i, _) = H
    # The two directions on the ground are at right angles and equally long, for one focal length.
    left = np.array([g * i, g * g - i * i])
    right = -np.array([a * b + d * e, a * a + d * d - b * b - e * e])
    size = float(left @ left)
    square = float(left @ right) / size if size > 1e-18 else 0.0
    if square <= 0:
        return None
    M = np.diag([1 / np.sqrt(square)] * 2 + [1.0]) @ H
    M *= 2 / (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    across, along, move = M.T
    x, y, z = -np.linalg.inv(np.column_stack([across, along, np.cross(across, along)])) @ move
    return Viewpoint(float(x), float(y), float(z), c.court.net) if z > 0 else None


def near_view(c: Calibration) -> float:
    """Share of the places where the near player usually stands that are inside the picture."""
    wide, long = c.court.half_singles, c.court.half_length
    x = np.linspace(-wide - 0.5, wide + 0.5, 21)
    y = np.linspace(-long - c.court.room[1] / 2, -1, 27)
    feet = c.to_image(np.stack(np.meshgrid(x, y), -1))
    return float(((feet >= 0) & (feet < c.size)).all(-1).mean())


def advice(c: Calibration) -> list[str]:
    """What the user could do to get better results. Empty when the camera stands well."""
    out = []
    v = viewpoint(c)
    long = c.court.half_length
    if v and c.sport == "badminton":
        if v.height < LOW:
            out.append(
                f"The camera is only about {v.height:.1f} m high. The far player's position can be "
                f"about {v.error(np.array([0, long])):.1f} m off. {GOOD_HEIGHT:.0f} m or higher is "
                "much better."
            )
    elif v and v.hidden > SERVICE + 2:
        part = (
            "the whole far half"
            if v.hidden >= long
            else f"the first {v.hidden:.0f} m behind the net"
        )
        out.append(
            f"The camera is only about {v.height:.1f} m high, so the net is in front of the ground "
            f"in {part}. The far player's position can be about "
            f"{v.error(np.array([0, long])):.1f} m off, and bounces there will be hard to "
            f"place. {GOOD_HEIGHT:.0f} m or higher is much better."
        )
    seen = near_view(c)
    if seen < 0.88:
        out.append(
            f"The picture shows only {seen:.0%} of the area where the near player usually stands. "
            "Use the wide lens (0.5x on an iPhone), or move the camera back."
        )
    return out
