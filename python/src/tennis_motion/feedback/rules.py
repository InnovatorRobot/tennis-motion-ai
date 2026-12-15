from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Any

import yaml

from ..metrics import METRICS


@dataclass(frozen=True)
class Finding:
    key: str
    label: str
    unit: str
    value: float
    low: float
    high: float
    status: str  # "low", "ok" or "high", against the expert range
    used_for_tips: bool
    tip: str


@lru_cache(1)
def tips() -> dict[str, dict[str, str]]:
    return yaml.safe_load(files(__package__).joinpath("tips.yaml").read_text(encoding="utf-8"))


def compare_to_reference(
    values: dict[str, float], reference: dict[str, dict[str, Any]]
) -> list[Finding]:
    out = []
    for k, v in values.items():
        r = reference.get(k)
        if r is None:  # metric added after the bundle was trained
            continue
        status = "low" if v < r["low"] else "high" if v > r["high"] else "ok"
        # Only the side where beginners differ from experts counts as a fault.
        fault = r["usable"] and status == r["beginner_side"]
        tip = tips().get(k, {}).get(status, "") if fault else ""
        m = METRICS[k]
        out.append(Finding(k, m.label, m.unit, v, r["low"], r["high"], status, r["usable"], tip))
    return out
