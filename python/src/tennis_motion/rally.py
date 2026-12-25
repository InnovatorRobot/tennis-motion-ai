"""The ball's path and the players -> hits and bounces -> shots and rallies.

A ball in the air follows a smooth curve, so every sharp turn is a hit, a bounce or a mistake in the
path. What the turn looks like and who is near tell which. Because players take turns, the whole
series is chosen at once instead of judging each turn alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .config import RallyConfig
from .court import HALF_DOUBLES, HALF_LENGTH, HALF_SINGLES, SERVICE, Calibration
from .kinematics import LSH, LWR, NOSE, RSH, RWR
from .schema import BallEvent, BallPath, CourtPaths, PlayerTracks
from .viewpoint import Viewpoint, viewpoint

NEAR, FAR = 0, 1
Series = list[tuple[int, int]]
BALL_RADIUS = 0.033
CENTRE_LINE = 0.025  # metres from the middle of the court to the edge of the line
SERVE_FROM = 2.0  # metres inside the baseline; whoever hits from further in isn't serving
SERVE_SIDE = 0.4  # metres; closer to the middle, the side that someone serves from is unsure
BALL_ERROR = 0.0025  # how far off a bounce is in the picture, as a share of its height


@dataclass(frozen=True)
class Turn:
    """One sharp turn of the ball. Speeds are in the picture, in metres per second."""

    seconds: float
    xy: np.ndarray
    clear: float  # how much better a curve with a turn fits than one without, from 0 up
    lift: float  # change of speed upwards
    drift: float  # change of speed sideways
    away: float  # change of speed along the court, away from the camera
    leaves: float  # speed along the court after the turn, away from the camera
    place: np.ndarray  # where on the court, if the ball touched the ground
    reach: tuple[float, float]  # distance to each player, in player heights
    lost: bool  # the ball was out of sight at the turn


def steady_times(ball: BallPath) -> np.ndarray:
    """Seconds for every frame, without the jumps that repeated frames cause.

    Video that was converted from 25 to 30 frames per second repeats every fifth frame.
    """
    still = np.zeros(len(ball.xy), bool)
    known = np.isfinite(ball.xy[:, 0])
    pair = known[1:] & known[:-1]
    still[1:] = pair & (ball.xy[1:] == ball.xy[:-1]).all(1)
    share = still.sum() / max(1, pair.sum())
    step = np.where(still, 0.0, 1.0)
    step[1:][~pair] = 1 - share
    t = np.cumsum(step) - step[0]
    # Follow the real clock in the long run.
    clock = np.arange(len(t)) / ball.fps
    return clock if share < 0.02 else _follow(t / ball.fps / (1 - share), clock, ball.fps)


def _follow(t: np.ndarray, clock: np.ndarray, fps: float) -> np.ndarray:
    width = max(1, round(fps))
    pad = np.pad(clock - t, width, mode="edge")
    return t + np.convolve(pad, np.ones(2 * width + 1) / (2 * width + 1), "valid")


def _reach(tracks: PlayerTracks, k: int, xy: np.ndarray) -> tuple[float, float]:
    """Distance from the ball to the nearest hand, or to the box when no hand is visible."""
    out = []
    for p in range(2):
        box = tracks.boxes[p, k]
        height = box[3] - box[1]
        if not height > 0:
            out.append(np.nan)
            continue
        hands = tracks.keypoints[p, k, [LWR, RWR]]
        hands = hands[hands[:, 2] > 0.3, :2]
        gap = np.maximum(np.maximum(box[:2] - xy, xy - box[2:4]), 0)
        far = np.linalg.norm(hands - xy, axis=1).min() if len(hands) else np.linalg.norm(gap)
        out.append(float(far / height))
    return out[0], out[1]


def _knot(s: np.ndarray, xy: np.ndarray) -> tuple[float, np.ndarray]:
    """The exact moment and place of a turn near 0. It is usually between two frames."""
    step = np.median(np.diff(s))
    k = np.linspace(-1.5 * step, 1.5 * step, 31)
    s = s - k[:, None]
    # All 31 least-squares fits at once. The curve's value at the knot is its first number.
    q, r = np.linalg.qr(np.stack([np.ones_like(s), s, s**2, np.maximum(s, 0)], -1))
    along = np.swapaxes(q, 1, 2) @ xy
    i = int(((xy - q @ along) ** 2).sum((1, 2)).argmin())
    return float(k[i]), np.linalg.solve(r[i], along[i])[0]


def find_turns(
    ball: BallPath,
    tracks: PlayerTracks,
    fps: float,
    c: Calibration,
    progress: Callable[[float], None] | None = None,
) -> list[Turn]:
    """`fps` belongs to `tracks`, whose first player is at the near end."""
    known = np.isfinite(ball.xy[:, 0])
    t, xy = steady_times(ball), ball.xy
    fresh = known.copy()
    fresh[1:] &= ~(known[1:] & known[:-1] & (xy[1:] == xy[:-1]).all(1))
    at = np.flatnonzero(fresh)
    t, xy = t[at], xy[at]
    noise = (0.0015 * c.size[1]) ** 2
    n, window = len(at), 0.2

    def turn(when: float, where: np.ndarray, v1, v2, clear: float, lost: bool) -> Turn:
        place = c.to_court(where)
        inside = np.nan_to_num(place, nan=1e3)
        inside = np.clip(inside, [-9, -HALF_LENGTH - 6], [9, HALF_LENGTH + 6])
        scale = float(c.pixels_per_metre(inside))
        step = np.array([0, 0.5])
        along = c.to_image(inside + step) - c.to_image(inside - step)
        along /= np.linalg.norm(along)
        dv = (v2 - v1) / scale
        k = min(int(when * fps + 0.5), tracks.boxes.shape[1] - 1)
        reach = _reach(tracks, k, where)
        return Turn(
            when, where, clear, -dv[1], dv[0], dv @ along, v2 @ along / scale, place, reach, lost
        )

    gain, fits = np.zeros(n), {}
    for i in range(3, n - 3):
        if progress and i % 30 == 0:
            progress(i / n)
        near = np.flatnonzero(np.abs(t - t[i]) <= window)
        s = t[near] - t[i]
        if (s < 0).sum() < 3 or (s > 0).sum() < 3:
            continue
        # The same curve on both sides, with and without a sudden change of speed.
        smooth = np.stack([np.ones_like(s), s, s**2], 1)
        sharp = np.column_stack([smooth, np.maximum(s, 0)])
        a = np.linalg.lstsq(smooth, xy[near], rcond=None)[0]
        b = np.linalg.lstsq(sharp, xy[near], rcond=None)[0]
        ra, rb = ((xy[near] - m @ f) ** 2 for m, f in ((smooth, a), (sharp, b)))
        gain[i] = (ra.sum() - rb.sum()) / (rb.sum() / len(near) + noise)
        fits[i] = (b[1], b[1] + b[3], _knot(s, xy[near]))
    out = []
    for i in np.flatnonzero(gain > 4):
        if gain[i] == gain[np.abs(t - t[i]) < 0.08].max():
            v1, v2, (when, where) = fits[i]
            out.append(turn(float(t[i] + when), where, v1, v2, float(gain[i]), False))
    for i in range(3, n - 4):
        if not 0.1 < t[i + 1] - t[i] < 1.2:
            continue
        # Out of sight, so only the paths before and after it tell that something happened.
        v1, v2 = (np.polyfit(t[s], xy[s], 1)[0] for s in (slice(i - 3, i + 1), slice(i + 1, i + 5)))
        # Both paths, continued, come closest at the turn.
        dv, gap = v1 - v2, t[i + 1] - t[i]
        when = ((xy[i + 1] - v2 * gap - xy[i]) @ dv) / max(dv @ dv, 1e-9)
        share = float(np.clip(when / gap, 0, 1))
        where = xy[i] + share * (xy[i + 1] - xy[i])
        out.append(turn(float(t[i] + share * gap), where, v1, v2, 20.0, True))
    return sorted(out, key=lambda x: x.seconds)


def _hit(k: Turn, end: int, cfg: RallyConfig) -> float:
    """How much better than a mistake this turn is explained by a hit. Below 0 means worse."""
    reach = k.reach[end]
    near = 0.3 if np.isnan(reach) else 2.0 - 4 * max(0.0, reach - cfg.reach)
    way = 1 if end == NEAR else -1  # the ball must go to the other side
    change, leaves = way * k.away, way * k.leaves
    # Behind the near player, a camera sees a lob from the far end go up, as if it went away.
    low = -1.0 if end == NEAR else -0.3
    turn = np.clip(change / 6, low, 1.5) + np.clip(leaves / 6, low, 1)
    return float(np.log(k.clear / 8) + near + turn - (0.5 if k.lost else 0))


def _bounce(k: Turn, cfg: RallyConfig) -> float:
    if k.lost or np.isnan(k.place).any():
        return -np.inf
    over = np.maximum(np.abs(k.place) - [HALF_DOUBLES + 3, HALF_LENGTH + 4], 0).max()
    side = max(0.0, abs(k.drift) - 0.5 * abs(k.lift))
    lift = np.clip((k.lift - 4) / 2, -3, 1.5) - max(0.0, k.lift - 18) / 3
    return float(np.log(k.clear / 8) + 1.5 + lift - side / 2 - over)


def find_events(
    ball: BallPath,
    tracks: PlayerTracks,
    fps: float,
    c: Calibration,
    cfg: RallyConfig,
    progress: Callable[[float], None] | None = None,
) -> list[BallEvent]:
    """The best series of hits and bounces, in time order.

    `tracks` must have the player at the near end first, all the time. `fps` belongs to it.
    """
    turns = find_turns(ball, tracks, fps, c, progress)
    # What came last: the end of the last hit (or 2 at first), and the bounces since then.
    # A path holds pairs of turn and end. The end is -1 for a bounce, and the turn is -1 for a hit
    # that nothing shows, but that must have happened.
    best: dict[tuple[int, int], tuple[float, float, Series]] = {(2, 0): (0.0, -np.inf, [])}
    for i, k in enumerate(turns):
        before = dict(best)
        for (last, bounces), (total, when, path) in best.items():
            since = k.seconds - when
            if last != 2 and bounces and 0.3 < since < cfg.pause:
                state, score = (1 - last, 0), total - 2.5
                if score > before.get(state, (-np.inf,))[0]:
                    before[state] = (score, k.seconds - since / 2, [*path, (-1, 1 - last)])
        new = dict(best)
        for (last, bounces), (total, when, path) in before.items():
            since = k.seconds - when
            pause = since > cfg.pause
            offers = []
            for end in (NEAR, FAR):
                again = 0.0 if pause or end != last else 4.0  # players take turns
                quick = 3.0 if since < 0.12 or (last != 2 and end != last and since < 0.25) else 0
                late = 1.5 if bounces > 1 and not pause else 0.0  # the rally had ended
                offers.append(((end, 0), end, _hit(k, end, cfg) - again - quick - late))
            score = _bounce(k, cfg) - (2.0 if bounces else 0.0) - (3.0 if since < 0.12 else 0.0)
            # The ball goes to the other half, so a bounce close to who hit it is unlikely.
            if last != 2 and not pause and (k.place[1] < 0) == (last == NEAR):
                score -= 2.5
            offers.append(((last, min(bounces + 1, 2)), -1, score))
            for state, end, score in offers:
                if total + score > new.get(state, (-np.inf,))[0]:
                    new[state] = (total + score, k.seconds, [*path, (i, end)])
        best = new
    _, _, path = max(best.values(), key=lambda x: x[0])
    out = []
    for n, (i, end) in enumerate(path):
        if i >= 0:
            k = turns[i]
            out.append(BallEvent("bounce" if end < 0 else "hit", k.seconds, end, k.xy))
        elif found := _closest(
            ball, tracks, fps, end, out[-1].seconds, turns[path[n + 1][0]].seconds
        ):
            out.append(BallEvent("hit", found[0], end, found[1]))
    return out


def _closest(
    ball: BallPath, tracks: PlayerTracks, fps: float, end: int, start: float, stop: float
) -> tuple[float, np.ndarray] | None:
    """When and where the ball was closest to a player's hands. None when it never came near."""
    best = (0.8, None)
    for f in range(int((start + 0.1) * ball.fps), int((stop - 0.1) * ball.fps)):
        k = min(int(f / ball.fps * fps + 0.5), tracks.boxes.shape[1] - 1)
        reach = _reach(tracks, k, ball.xy[f])[end]
        if reach < best[0]:
            best = (reach, (f / ball.fps, ball.xy[f]))
    return best[1]


@dataclass(frozen=True)
class Bounce:
    seconds: float
    x: float  # metres on the court
    y: float
    error: float  # metres; about two in three bounces are closer than this
    call: str  # "in", "out" or "unclear": the singles court, or the box for a serve
    rally: int
    shot: int | None  # index of the shot that landed here
    x_px: float | None = None  # where it is in the picture
    y_px: float | None = None
    corrected: bool = False  # the user said so


@dataclass(frozen=True)
class Shot:
    seconds: float
    player: int
    stroke: str  # "forehand", "backhand", "serve", "overhead" or "unknown"
    x: float | None  # where the player stood
    y: float | None
    rally: int
    corrected: bool = False


def bounce_place(
    pixel: np.ndarray, c: Calibration, camera: Viewpoint | None
) -> tuple[np.ndarray, float]:
    """Metres on the court, and about how far off that can be."""
    step = 2.0
    size = BALL_ERROR * c.size[1]
    moved = c.to_court(pixel + np.array([[0, 0], [step, 0], [0, step]]))
    error = float(np.hypot(np.linalg.norm((moved[1:] - moved[0]) / step * size, 2), 0.05))
    place = moved[0]
    if camera:  # the middle of the ball is above the ground, which makes it look further away
        eye = np.array([camera.x, camera.y])
        place = place + (eye - place) * BALL_RADIUS / camera.height
    return place, error


def call(place: np.ndarray, error: float) -> str:
    """Not a line call: "unclear" whenever a line is closer than the possible error."""
    beyond = float((np.abs(place) - [HALF_SINGLES, HALF_LENGTH]).max()) - BALL_RADIUS
    if abs(beyond) <= 2 * error:
        return "unclear"
    return "out" if beyond > 0 else "in"


def call_serve(place: np.ndarray, error: float, server: tuple[float | None, int]) -> str:
    """The same for a serve, which must land in the box diagonally across the net.

    `server` is where the player stood from left to right, and at which end. Both boxes count when
    that is unknown or too close to the middle.
    """
    x, end = server
    away = place[1] * (1 if end == NEAR else -1)
    beyond = max(abs(place[0]) - HALF_SINGLES, away - SERVICE)
    if x is not None and abs(x) >= SERVE_SIDE:
        beyond = max(beyond, place[0] * np.sign(x) - CENTRE_LINE)
    beyond -= BALL_RADIUS
    if abs(beyond) <= 2 * error:
        return "unclear"
    return "out" if beyond > 0 else "in"


def stroke_of(e: BallEvent, tracks: PlayerTracks, fps: float, hand: str, serve: bool) -> str:
    """From the side of the body on which the ball was hit, and how high.

    The stroke model isn't used: it was trained on swings filmed from the front.
    """
    k = min(int(e.seconds * fps + 0.5), tracks.boxes.shape[1] - 1)
    p = tracks.keypoints[e.end, k]
    if not (p[[LSH, RSH], 2] > 0.3).all() or not np.isfinite(e.xy).all():
        return "unknown"
    middle, height = (
        p[[LSH, RSH], :2].mean(0),
        tracks.boxes[e.end, k, 3] - tracks.boxes[e.end, k, 1],
    )
    head = p[NOSE, 1] if p[NOSE, 2] > 0.3 else middle[1] - 0.12 * height
    if e.xy[1] < head - 0.12 * height:
        return "serve" if serve else "overhead"
    side = (e.xy[0] - middle[0]) / height * (1 if e.end == NEAR else -1)  # to the player's right
    if abs(side) < 0.08:
        return "unknown"
    return "forehand" if (side > 0) == (hand == "right") else "backhand"


def find_shots(
    events: list[BallEvent],
    tracks: PlayerTracks,
    paths: CourtPaths,
    c: Calibration,
    cfg: RallyConfig,
    hands: tuple[str, str] = ("right", "right"),
    change_ends: list[float] | None = None,
) -> tuple[list[Shot], list[Bounce]]:
    """`tracks` are by end, as in `find_events`. `paths` and `hands` are by player."""
    camera, fps = viewpoint(c), paths.fps
    shots: list[Shot] = []
    bounces: list[Bounce] = []
    rally = -1
    groups: list[list[BallEvent]] = []
    for e in events:
        if not groups or e.seconds - groups[-1][-1].seconds > cfg.pause:
            groups.append([])
        groups[-1].append(e)
    for group in groups:
        sides = {
            np.sign(c.to_court(e.xy)[1]) if e.kind == "bounce" else (-1.0, 1.0)[e.end]
            for e in group
        }
        # A ball that stays at one end is someone bouncing it, not playing.
        sure = any(e.corrected and e.kind == "hit" for e in group)
        if not sure and (len(sides) < 2 or all(e.kind == "bounce" for e in group)):
            continue
        rally += 1
        first, landed, hit_from = True, True, NEAR
        for e in group:
            if e.kind == "bounce":
                place, error = bounce_place(e.xy, c, camera)
                # On the side of who hit it, it is another ball, the net, or a hit that was missed.
                across = not first and place[1] * (1 if hit_from == NEAR else -1) > -2 * error
                shot = len(shots) - 1 if across and not landed else None
                x, y = place.round(2).tolist()
                if e.call:
                    said = e.call
                elif shot is not None and shots[shot].stroke == "serve":
                    said = call_serve(place, error, (shots[shot].x, hit_from))
                else:
                    said = call(place, error)
                at = e.xy.round(1).tolist()
                bounces.append(Bounce(e.seconds, x, y, error, said, rally, shot, *at, e.corrected))
                landed |= across
                continue
            player = (
                e.end + int(np.searchsorted(sorted(change_ends or []), e.seconds, "right"))
            ) % 2
            k = min(int(e.seconds * fps + 0.5), paths.xy.shape[1] - 1)
            at = paths.xy[player, k]
            x, y = at.round(2).tolist() if np.isfinite(at).all() else (None, None)
            back = y is None or abs(y) > HALF_LENGTH - SERVE_FROM
            stroke = e.stroke or stroke_of(e, tracks, fps, hands[player], first and back)
            shots.append(Shot(e.seconds, player, stroke, x, y, rally, e.corrected))
            first, landed, hit_from = False, False, e.end
    return shots, bounces
