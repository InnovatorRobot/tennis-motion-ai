"""Runs one config end to end and saves everything needed to compare or reuse the result."""

from __future__ import annotations

import csv
import json
import platform
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import sklearn
import yaml
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from . import __version__
from .analyzer import default_bundle
from .classifiers import CLASSIFIERS
from .config import ExperimentConfig, find_root
from .datasets import DATASETS
from .metrics import compute_metrics
from .pose import POSE_MODELS
from .preprocess import flip, to_swing
from .reference import build_reference
from .registry import load_plugins
from .schema import STROKES, Clip, PoseSequence, Swing, SwingError
from .segmentation import SEGMENTERS
from .tracking import TRACKERS
from .video import extract_pose


@dataclass(frozen=True)
class Sample:
    clip: Clip
    swing: Swing  # with the player's voted racket hand
    guessed: Swing  # with the hand guessed from this clip alone


def pose_dir(cfg: ExperimentConfig) -> Path:
    return find_root() / "data" / "poses" / cfg.pose_key


def extract(cfg: ExperimentConfig, limit: int | None = None) -> None:
    """Fill the pose cache. Safe to stop and restart."""
    load_plugins(cfg.plugins)
    clips = DATASETS.build(cfg.dataset).clips()[:limit]
    out = pose_dir(cfg)
    todo = [c for c in clips if not (out / f"{c.id}.npz").exists()]
    print(f"{len(clips) - len(todo)} of {len(clips)} clips already done in {out}")
    if not todo:
        return
    model, tracker = POSE_MODELS.build(cfg.pose), TRACKERS.build(cfg.tracker)
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        part = out / f"{c.id}.part.npz"
        extract_pose(c.video, model, tracker).save(part)
        part.replace(out / f"{c.id}.npz")
        if i % 25 == 0 or i == len(todo):
            left = (time.time() - t0) / i * (len(todo) - i)
            print(f"{i}/{len(todo)}  about {left / 60:.0f} min left", flush=True)


def with_hand(swing: Swing, hand: str) -> Swing:
    if swing.hand == hand:
        return swing
    return replace(swing, joints=flip(swing.joints), hand=hand)


def load_samples(cfg: ExperimentConfig) -> tuple[list[Sample], dict[str, str]]:
    """-> samples, and {clip id: reason} for clips that can't be used."""
    folder, usable, skipped = pose_dir(cfg), [], {}
    segmenter = SEGMENTERS.build(cfg.segmenter)
    for c in DATASETS.build(cfg.dataset).clips():
        path = folder / f"{c.id}.npz"
        if not path.exists():
            raise FileNotFoundError(f"No cached pose for {c.id}. Run: tmotion extract")
        try:
            swing = to_swing(PoseSequence.load(path), cfg.preprocess)
            segmenter.segment(swing)
            usable.append((c, swing))
        except SwingError as e:
            skipped[c.id] = str(e)
    # A player's racket hand never changes, so vote over their clips. Backhands don't vote:
    # with two hands on the racket, the guess says little.
    votes: dict[str, Counter] = defaultdict(Counter)
    for c, s in usable:
        votes[c.player][s.hand] += 1 if c.stroke != "backhand" else 0
    hand = {p: v.most_common(1)[0][0] for p, v in votes.items()}
    return [Sample(c, with_hand(s, hand[c.player]), s) for c, s in usable], skipped


def player_bootstrap(
    correct: np.ndarray, players: np.ndarray, n: int, seed: int
) -> tuple[float, float]:
    """95% interval of the mean. Resamples players, because clips of one player are alike."""
    if n == 0:
        return float("nan"), float("nan")
    ids = np.unique(players)
    hits = np.array([correct[players == p].sum() for p in ids], float)
    size = np.array([(players == p).sum() for p in ids], float)
    pick = np.random.default_rng(seed).integers(0, len(ids), (n, len(ids)))
    low, high = np.percentile(hits[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])
    return float(low), float(high)


def git_state() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(find_root()), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "-s") else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def run(cfg: ExperimentConfig) -> Path:
    """Evaluate with folds split by player, then train a bundle on everything."""
    load_plugins(cfg.plugins)
    samples, skipped = load_samples(cfg)
    y = np.array([s.clip.stroke for s in samples])
    players = np.array([s.clip.player for s in samples])
    swings, guessed = [s.swing for s in samples], [s.guessed for s in samples]

    ev = cfg.evaluation
    shape = (ev.repeats, len(y))
    predicted, predicted_guess = np.empty(shape, object), np.empty(shape, object)
    for r in range(ev.repeats):
        folds = GroupKFold(ev.folds, shuffle=True, random_state=ev.seed + r)
        for train, test in folds.split(y, y, players):
            model = CLASSIFIERS.build(cfg.classifier)
            model.fit([swings[i] for i in train], [str(y[i]) for i in train])
            predicted[r, test] = model.predict([swings[i] for i in test])
            predicted_guess[r, test] = model.predict([guessed[i] for i in test])
    correct = (predicted == y).mean(0)  # per clip, averaged over repeats
    true_all, predicted_all = np.tile(y, ev.repeats), predicted.ravel().astype(str)
    scores = {
        "accuracy": float(correct.mean()),
        "accuracy_ci95": player_bootstrap(correct, players, ev.bootstrap, ev.seed),
        "accuracy_per_repeat": [float(a) for a in (predicted == y).mean(1)],
        "accuracy_guessed_hand": float((predicted_guess == y).mean()),
        "macro_f1": float(f1_score(true_all, predicted_all, average="macro")),
        "labels": list(STROKES),
        "confusion": confusion_matrix(true_all, predicted_all, labels=list(STROKES)).tolist(),
    }

    reference: dict = {}
    forehands = [s for s in samples if s.clip.stroke == "forehand" and s.clip.expert is not None]
    if len({s.clip.expert for s in forehands}) == 2:
        segmenter = SEGMENTERS.build(cfg.segmenter)
        values = [compute_metrics(s.swing, segmenter.segment(s.swing)) for s in forehands]
        reference, scores["skill_auc"] = build_reference(
            [s.clip for s in forehands], values, cfg.feedback
        )

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = find_root() / "runs" / f"{stamp}-{cfg.name}"
    bundle = folder / "bundle"
    bundle.mkdir(parents=True)
    final = CLASSIFIERS.build(cfg.classifier)
    final.fit(swings, [str(v) for v in y])
    final.save(bundle)
    results = {
        "name": cfg.name,
        "created": stamp,
        "clips": len(samples),
        "players": len(set(players)),
        "skipped": skipped,
        "scores": scores,
        "environment": {
            "git": git_state(),
            "tennis_motion": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    config = yaml.safe_dump(cfg.model_dump(), sort_keys=False)
    for path, text in {
        folder / "config.yaml": config,
        bundle / "config.yaml": config,
        bundle / "reference.json": json.dumps(reference, indent=1),
        bundle / "results.json": json.dumps(results, indent=1),
        folder / "results.json": json.dumps(results, indent=1),
    }.items():
        path.write_text(text, encoding="utf-8")
    with open(folder / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["repeat", "clip", "player", "true", "predicted", "predicted_guessed_hand"])
        for r in range(ev.repeats):
            for s, p, g in zip(samples, predicted[r], predicted_guess[r], strict=True):
                w.writerow([r, s.clip.id, s.clip.player, s.clip.stroke, p, g])
    return folder


def list_runs() -> list[Path]:
    return sorted(p.parent for p in (find_root() / "runs").glob("*/results.json"))


def find_run(name: str) -> Path:
    """Accepts 'latest', a folder name, or an experiment name (its newest run)."""
    runs = list_runs()
    hits = [r for r in runs if name in ("latest", r.name) or r.name.split("-", 2)[2] == name]
    if not hits:
        raise FileNotFoundError(f"No run '{name}'. See: tmotion compare")
    return hits[-1]


def read_run(folder: Path) -> tuple[dict, dict[str, tuple[str, float]]]:
    """-> results, and {clip: (player, share of repeats in which it was right)}."""
    hits: dict[str, list[bool]] = defaultdict(list)
    player = {}
    with open(folder / "predictions.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            player[r["clip"]] = r["player"]
            hits[r["clip"]].append(r["true"] == r["predicted"])
    results = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    return results, {c: (player[c], float(np.mean(h))) for c, h in hits.items()}


def paired_difference(
    a: dict[str, tuple[str, float]], b: dict[str, tuple[str, float]], n: int = 5000
) -> tuple[float, float, float]:
    """Accuracy of b minus a on the clips both used, with a 95% interval over players."""
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError("These runs have no clips in common, so they can't be compared.")
    diff = np.array([b[c][1] - a[c][1] for c in common])
    low, high = player_bootstrap(diff, np.array([a[c][0] for c in common]), n, 0)
    return float(diff.mean()), low, high


def promote(folder: Path) -> Path:
    """Make a run's bundle the one that the app and `tmotion analyze` use."""
    dst = default_bundle()
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(folder / "bundle", dst)
    return dst
