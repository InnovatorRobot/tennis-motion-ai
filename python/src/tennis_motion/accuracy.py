"""How often the program was right, in the rallies that the user checked.

The user puts a rally right and says so. Then what the program found by itself is compared with it.
Rallies that were made up or missed completely only count when the user checked them, so the real
numbers can be a little lower.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import sqrt

from .corrections import SAME, Fix
from .rally import Bounce, Shot

Counts = dict[str, tuple[int, int]]  # how many were right, and of how many
NAMES = {
    "hits_found": "Shots that were found",
    "hits_real": "Found shots that really happened",
    "players": "Right player",
    "strokes": "Right stroke",
    "landings_found": "Landings that were found",
    "landings_real": "Found landings that really happened",
    "calls": "Right when it said in or out",
}


@dataclass(frozen=True)
class Checked:
    """The part of the video around a rally in which everything is right."""

    start: float
    end: float


def checked_rallies(fixes: Iterable[Fix]) -> list[Checked]:
    out: list[Checked] = []
    for f in fixes:
        if f.kind == "rally":
            out = [c for c in out if c.end < f.seconds or c.start > f.until]
            if not f.remove:
                out.append(Checked(f.seconds, f.until))
    return sorted(out, key=lambda c: c.start)


def _pairs(real: Sequence, found: Sequence) -> list[tuple[int, int]]:
    """Which ones are the same event: the closest first, and each only once."""
    near = sorted(
        (abs(a.seconds - b.seconds), i, j)
        for i, a in enumerate(real)
        for j, b in enumerate(found)
        if abs(a.seconds - b.seconds) <= SAME
    )
    out: dict[int, int] = {}
    for _, i, j in near:
        if i not in out and j not in out.values():
            out[i] = j
    return list(out.items())


def compare(
    real: tuple[list[Shot], list[Bounce]],
    found: tuple[list[Shot], list[Bounce]],
    checked: list[Checked],
) -> Counts:
    counts = dict.fromkeys(NAMES, (0, 0))

    def add(name: str, right: int, of: int) -> None:
        counts[name] = (counts[name][0] + right, counts[name][1] + of)

    for c in checked:

        def inside(events: list, c: Checked = c) -> list:
            return [e for e in events if c.start <= e.seconds <= c.end]

        a, b = inside(real[0]), inside(found[0])
        same = [(a[i], b[j]) for i, j in _pairs(a, b)]
        add("hits_found", len(same), len(a))
        add("hits_real", len(same), len(b))
        add("players", sum(x.player == y.player for x, y in same), len(same))
        named = [(x, y) for x, y in same if x.stroke != "unknown"]
        add("strokes", sum(x.stroke == y.stroke for x, y in named), len(named))
        # The page only shows bounces that belong to a shot, so nobody checked the others.
        a, b = ([e for e in inside(s[1]) if e.shot is not None] for s in (real, found))
        same = [(a[i], b[j]) for i, j in _pairs(a, b)]
        add("landings_found", len(same), len(a))
        add("landings_real", len(same), len(b))
        said = [(x, y) for x, y in same if "unclear" not in (x.call, y.call)]
        add("calls", sum(x.call == y.call for x, y in said), len(said))
    return counts


def total(parts: Iterable[Counts]) -> Counts:
    out = dict.fromkeys(NAMES, (0, 0))
    for p in parts:
        out = {k: (r + p[k][0], n + p[k][1]) for k, (r, n) in out.items()}
    return out


def interval(right: int, of: int) -> tuple[float, float]:
    """95% interval of a share (Wilson). It treats every shot as independent."""
    z, p = 1.96, right / of
    size = 1 + z * z / of
    middle = (p + z * z / (2 * of)) / size
    half = z * sqrt(p * (1 - p) / of + z * z / (4 * of * of)) / size
    return max(0.0, middle - half), min(1.0, middle + half)


def table(counts: Counts) -> list[dict[str, object]]:
    """For people. Rows without anything to judge are left out."""
    return [
        {"name": NAMES[k], "right": r, "of": n, "range": interval(r, n)}
        for k, (r, n) in counts.items()
        if n
    ]
