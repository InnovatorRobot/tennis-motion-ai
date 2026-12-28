"""Made-up rallies: a ball with gravity and air drag, two players, and any camera."""

import numpy as np
from test_court import camera

from tennis_motion.schema import BallPath, PlayerTracks

BODY = {  # sideways and up, in metres, for someone facing away from the near end
    0: (0, 1.65), 1: (-0.03, 1.7), 2: (0.03, 1.7), 3: (-0.07, 1.67), 4: (0.07, 1.67),
    5: (-0.2, 1.45), 6: (0.2, 1.45), 7: (-0.35, 1.2), 8: (0.35, 1.2), 9: (-0.3, 1.0),
    10: (0.3, 1.0), 11: (-0.12, 0.95), 12: (0.12, 0.95), 13: (-0.13, 0.5), 14: (0.13, 0.5),
    15: (-0.15, 0.08), 16: (0.15, 0.08),
}  # fmt: skip
DT = 1 / 600


def fly(p, v, until):
    """Steps of the ball from p with speed v. `until(p, v, steps)` ends it."""
    out = []
    while not until(p, v, len(out)):
        v = v + DT * (np.array([0, 0, -9.81]) - 0.015 * np.linalg.norm(v) * v)
        p = p + DT * v
        out.append(p)
    return out, p, v


def aim(p, target, seconds):
    """Speed that brings the ball from p to a place on the ground."""
    v = np.array([*(target - p[:2]) / seconds, 4.9 * seconds - p[2] / seconds])
    for _ in range(8):
        _, q, _ = fly(p, v, lambda q, w, n: q[2] < 0.033 and w[2] < 0)
        v[:2] += (target - q[:2]) / seconds
    return v


def rally(rng, shots=6):
    """-> ball (steps, 3), events [(kind, seconds, end, xy)], and feet and side of both players."""
    end = int(rng.integers(2))
    way = 1 if end == 0 else -1
    p = np.array([rng.uniform(-3, 3), -way * rng.uniform(11, 13), rng.uniform(0.7, 1.3)])
    path, events, hits = [p], [], [[], []]
    for _ in range(shots):
        way = 1 if end == 0 else -1
        events.append(("hit", len(path) * DT, end, p[:2]))
        side = rng.choice([-1, 1])
        hits[end].append((len(path) * DT, p[:2] - [0.75 * side, 0.2 * way], side))
        target = np.array([rng.uniform(-3.8, 3.8), way * rng.uniform(6, 11.3)])
        v = aim(p, target, rng.uniform(0.95, 1.5))
        steps, p, v = fly(p, v, lambda q, w, n: q[2] < 0.033 and w[2] < 0)
        path += steps
        events.append(("bounce", len(path) * DT, -1, p[:2]))
        v = v * [0.7, 0.7, -0.75]
        wait = rng.uniform(0.3, 0.65) / DT
        steps, p, v = fly(p, v, lambda q, w, n, wait=wait: n > wait or (q[2] < 0.3 and w[2] < 0))
        path += steps
        end = 1 - end
    return np.array(path), events, hits


def filmed(rng, fps=60.0, noise=1.0, lost=0.08, every=6, **view):
    """What the camera sees: (BallPath, PlayerTracks by end, their fps, the true events)."""
    path, events, hits = rally(rng)
    n = int(len(path) * DT * fps)
    at = (np.arange(n) / fps / DT).astype(int)
    xy = camera(path[at], **view) + rng.normal(0, noise, (n, 2))
    xy[rng.random(n) < lost] = np.nan
    t = at[::every] * DT
    kp = np.zeros((2, len(t), 17, 3))
    for end in range(2):
        when = [h[0] for h in hits[end]]
        feet = np.array([h[1] for h in hits[end]])
        feet = np.stack([np.interp(t, when, feet[:, a]) for a in range(2)], -1)
        turn = 1 if end == 0 else -1  # the players face each other
        for j, (side, up) in BODY.items():
            body = np.column_stack([feet[:, 0] + turn * side, feet[:, 1], np.full(len(t), up)])
            if j in (9, 10):  # one hand goes to the ball
                for h, _, s in hits[end]:
                    if s * turn == (1 if j == 10 else -1):
                        k = np.clip(1 - np.abs(t - h) / 0.25, 0, 1)[:, None]
                        ball = path[min(int(h / DT), len(path) - 1)]
                        body = body + k * (ball - [0.4 * s, 0, 0] - body)
            kp[end, :, j, :2] = camera(body, **view)
    kp[..., :2] += rng.normal(0, 2, kp[..., :2].shape)
    kp[..., 2] = 0.9
    low, high = kp[..., :2].min(2) - 5, kp[..., :2].max(2) + 5
    boxes = np.concatenate([low, high, np.full((2, len(t), 1), 0.9)], -1)
    ball = BallPath(xy, np.isfinite(xy[:, 0]), fps)
    return ball, PlayerTracks(kp, boxes), fps / every, events, hits
