"""Command line: tmotion --help"""

from __future__ import annotations

import subprocess
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from . import experiment as ex
from .config import ExperimentConfig, Sport, find_root, load_config

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)

Config = Annotated[
    Path | None, typer.Option("--config", "-c", help="Default: configs/baseline.yaml")
]
Set = Annotated[list[str] | None, typer.Option("--set", "-s", help="e.g. classifier.params.C=1")]


class Arm(StrEnum):
    auto = "auto"
    right = "right"
    left = "left"


def _config(path: Path | None, overrides: list[str] | None) -> ExperimentConfig:
    return load_config(path or find_root() / "configs" / "baseline.yaml", overrides)


@app.command()
def download(config: Config = None) -> None:
    """Download the dataset's videos."""
    from .datasets import DATASETS

    DATASETS.build(_config(config, None).dataset).download()


@app.command()
def extract(config: Config = None, set_: Set = None, limit: int | None = None) -> None:
    """Run the pose model over the dataset and cache the skeletons."""
    ex.extract(_config(config, set_), limit)


@app.command()
def run(config: Config = None, set_: Set = None, name: str | None = None) -> None:
    """Train and evaluate one config. Results go to runs/."""
    cfg = _config(config, set_)
    if name:
        cfg = cfg.model_copy(update={"name": name})
    folder = ex.run(cfg)
    s = ex.read_run(folder)[0]["scores"]
    low, high = s["accuracy_ci95"]
    print(f"{folder.name}: accuracy {s['accuracy']:.1%} (95% interval {low:.1%} to {high:.1%})")
    by_swings = ", ".join(f"{v:.1%} from {n}" for n, v in s["hand_by_swings"].items())
    print(f"Racket hand found, by number of swings: {by_swings}")
    if "backhand_hands_accuracy" in s:
        print(f"One- or two-handed backhand: {s['backhand_hands_accuracy']:.1%}")
    for kind, auc in s["skill_auc"].items():
        print(f"Measurements tell experts from beginners: {kind} {auc:.2f} (0.5 is chance)")


@app.command()
def compare(baseline: str = "baseline") -> None:
    """List all runs, with each one's difference from the baseline."""
    runs = ex.list_runs()
    if not runs:
        raise SystemExit("No runs yet. Start with: tmotion run")
    try:
        base = ex.find_run(baseline)
    except FileNotFoundError:
        base = runs[0]
    base_rows = ex.read_run(base)[1]
    width = max(len(r.name) for r in runs)
    print(f"{'run':{width}}  accuracy  guessed hand  change vs {base.name}")
    for r in runs:
        res, rows = ex.read_run(r)
        s = res["scores"]
        line = f"{r.name:{width}}  {s['accuracy']:8.1%}  {s['accuracy_guessed_hand']:12.1%}  "
        if r != base:
            d, low, high = ex.paired_difference(base_rows, rows)
            verdict = "better" if low > 0 else "worse" if high < 0 else "no clear difference"
            line += f"{100 * d:+.1f} points ({100 * low:+.1f} to {100 * high:+.1f}), {verdict}"
        print(line)


@app.command()
def promote(run_name: str = typer.Argument("latest")) -> None:
    """Make a run the default for the app and `analyze`."""
    folder = ex.find_run(run_name)
    print(f"{folder.name} -> {ex.promote(folder)}")


@app.command()
def analyze(
    video: Path,
    arm: Arm = Arm.auto,
    mirrored: Annotated[bool, typer.Option(help="For selfie video and THETIS clips")] = False,
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Write an overlay mp4")] = None,
) -> None:
    """Analyse one swing video."""
    from .analyzer import SwingAnalyzer
    from .hands import SURE
    from .video import write_overlay

    other = {"left": "right", "right": "left", "auto": "auto"}
    hand = other[arm.value] if mirrored else arm.value
    a = SwingAnalyzer.from_bundle().video(video, hand)
    print(f"Stroke: {a.kind}")
    if arm == Arm.auto:
        used = other[a.swing.hand] if mirrored else a.swing.hand
        sure = a.evidence is not None and abs(a.evidence) >= SURE
        doubt = "" if sure else ". This is uncertain, so check it and use --arm if it is wrong"
        print(f"Racket arm: {used}, found automatically{doubt}")
    for f in a.findings:
        print(f"  {f.label:36} {f.value:7.2f} {f.unit:8} experts {f.low:.2f} to {f.high:.2f}")
    for f in a.findings:
        if f.tip:
            print(f"Tip: {f.tip}")
    if out:
        write_overlay(video, a, out)
        print(f"Wrote {out}")


@app.command()
def calibrate(
    video: Path,
    points: Annotated[
        Path | None, typer.Option("--points", "-p", help="The file saved by the click page")
    ] = None,
    at: Annotated[float, typer.Option(help="Use the picture at this many seconds")] = 0,
    find: Annotated[bool, typer.Option("--find", help="Find the court lines by itself")] = False,
    sport: Annotated[Sport, typer.Option(help="Which court this is")] = "tennis",
) -> None:
    """Map a fixed camera to the court. Use --find, or run it without options to mark the court."""
    import cv2

    from . import calibrate as cal
    from .court import COURTS
    from .find_court import find_court
    from .video import frame_at, spread_frames
    from .viewpoint import advice, viewpoint

    frame, kind = frame_at(video, at), COURTS[sport]
    if points is None and not find:
        page = video.with_suffix(".court.html")
        cal.write_click_page(frame, page, kind)
        print(f"Open {page} in a browser, mark the court and save the points. Then run:")
        extra = "" if sport == "tennis" else f" --sport {sport}"
        print(f'  tmotion calibrate "{video}" --points <the saved court-points.json>{extra}')
        return
    size = (frame.shape[1], frame.shape[0])
    marked = cal.read_points(points, size) if points else find_court(spread_frames(video), kind)
    c = cal.calibrate(marked, size, kind)
    out, picture = video.with_suffix(".court.json"), video.with_suffix(".court.jpg")
    c.save(out)
    if not cv2.imwrite(str(picture), cal.draw_court(frame, c)):
        raise ValueError(f"Can't write {picture}")
    if c.errors:
        worst = max(c.errors, key=c.errors.__getitem__)
        mean = sum(c.errors.values()) / len(c.errors)
        print(f"Error on points left out of the fit: {mean:.2f} m on average, over {len(c.errors)}")
        print(f"Largest: {c.errors[worst]:.2f} m at {worst}")
    else:
        print("The error is unknown with so few points. Mark 8 or more to measure it.")
    if v := viewpoint(c):
        print(f"Camera height: {v.height:.1f} m")
    for text in advice(c):
        print(f"Tip: {text}")
    print(f"Lens correction: {'on' if c.lens else 'not needed or not enough points'}")
    print(f"Wrote {out}")
    print(f"Check that the drawn lines cover the real ones: {picture}")


@app.command()
def court(
    video: Path,
    calibration: Annotated[
        Path | None, typer.Option(help="Default: the file that `calibrate` wrote for this video")
    ] = None,
    change_ends: Annotated[
        list[float] | None,
        typer.Option(help="Second at which the players changed ends. Repeat for each change."),
    ] = None,
    config: Annotated[
        Path | None, typer.Option("--config", "-c", help="Default: the one for this sport")
    ] = None,
    set_: Set = None,
    left_handed: Annotated[
        list[int] | None, typer.Option(help="Player who plays with the left hand: 1 or 2")
    ] = None,
    map_video: Annotated[bool, typer.Option(help="Write the video with the court map")] = True,
) -> None:
    """Follow both players of a singles match and the ball, and map where the players move."""
    import numpy as np

    from .accuracy import table
    from .config import court_file, load_court_config
    from .court import Calibration
    from .match import analyze_match

    if config is None:
        file = calibration or video.with_suffix(".court.json")
        config = court_file(Calibration.load(file).sport if file.exists() else "tennis")
    cfg = load_court_config(config, set_)
    hands = tuple("left" if p in (left_handed or []) else "right" for p in (1, 2))
    m = analyze_match(video, cfg, calibration, change_ends or [], map_video, hands)
    if m.moved:
        print(
            f"Warning: the camera moved after {m.moved['seconds']:.0f} s. Positions after that can "
            f"be {m.moved['metres']:.1f} m off. Cut the video there and calibrate the second part."
        )
    for s in m.stats:
        print(f"{s.player}: position known {s.known:.0%} of the time")
        if s.known:
            print(f"  distance {s.distance:.0f} m, top speed {s.top_speed:.1f} m/s")
            print("  " + ", ".join(f"{k} {v:.0%}" for k, v in s.zones.items()))
    if m.ball:
        print(f"Ball: found in {np.isfinite(m.ball.xy[:, 0]).mean():.0%} of the pictures")
        r = m.kpis.rallies
        print(f"Shots: {len(m.shots)} in {r.count} rallies, {len(m.bounces)} bounces")
        if r.count:
            print(f"  a typical rally has {r.shots:g} shots, the longest {r.longest}")
        for p in m.kpis.players:
            known = p.landed.inside + p.landed.out
            print(f"  {p.player}: {p.shots} shots, {p.landed.inside} of {known} clear ones in")
        if m.accuracy:
            print(f"Compared with what you checked (rallies: {len(m.checked)}):")
            for row in table(m.accuracy):
                low, high = row["range"]
                count = f"{row['right']} of {row['of']}"
                print(f"  {row['name']}: {count} ({low:.0%} to {high:.0%} likely)")
    for f in m.files:
        print(f"Wrote {f}")


@app.command()
def components() -> None:
    """List everything that a config can choose from."""
    from .ball import BALL_DETECTORS
    from .classifiers import CLASSIFIERS
    from .datasets import DATASETS
    from .features import FEATURES
    from .metrics import METRICS
    from .pose import POSE_MODELS
    from .segmentation import SEGMENTERS
    from .tracking import COURT_TRACKERS, TRACKERS

    registries = (DATASETS, POSE_MODELS, TRACKERS, COURT_TRACKERS, BALL_DETECTORS, SEGMENTERS)
    for r in (*registries, FEATURES, CLASSIFIERS):
        print(f"{r.kind:18} {', '.join(r.names())}")
    print(f"{'metrics':18} {', '.join(METRICS)}")


@app.command()
def gui(
    port: int = 8600,
    browser: Annotated[bool, typer.Option(help="Open the page in your browser")] = True,
) -> None:
    """Start the app: import, analyse and review matches and swings."""
    try:
        import uvicorn  # noqa: F401  (only installed with the gui extra)

        from .gui import serve
    except ImportError as e:
        raise SystemExit(f"The GUI isn't installed ({e}). Run: uv sync --all-extras") from None
    serve(port, browser)


@app.command(name="app")
def web_app() -> None:
    """Start the earlier app, for one swing at a time."""
    page = Path(__file__).with_name("app.py")
    raise SystemExit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(page)]))


def main() -> None:
    try:
        app()
    except (FileNotFoundError, KeyError, ValueError) as e:
        message = e.args[0] if isinstance(e, KeyError) else e
        raise SystemExit(f"Error: {message}") from None


if __name__ == "__main__":
    main()
