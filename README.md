# Tennis Motion AI

Analyze tennis swings from video. The system tracks the player, names the stroke, splits it into
phases, and compares it with expert players.

It's built for experiments: every stage can be swapped from a config file, and every run is saved so
that you can compare it with the baseline.

```mermaid
flowchart LR
  V[Video] --> P[Pose model] --> T[Tracker] --> C[(Pose cache)]
  C --> N[Preprocess] --> K[Classifier] --> S[Stroke]
  N --> G[Segmenter] --> M[Metrics] --> F[Feedback]
  R[Expert reference] --> F
```

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Git.

```bash
cd python
uv sync --all-extras          # installs everything into python/.venv
uv run tmotion download       # THETIS videos, about 1.6 GB
uv run tmotion extract        # skeletons, about 20 minutes on 2 CPU cores
uv run tmotion run            # train and evaluate the baseline
uv run tmotion promote latest # use that model in the app
uv run tmotion gui            # open the app in your browser
```

## Experiment

```bash
uv run tmotion components                                      # what can be swapped
uv run tmotion run -c ../configs/experiments/random_forest.yaml
uv run tmotion run --set classifier.params.C=1 --name svm_c1   # quick try without a new file
uv run tmotion compare                                         # every run against the baseline
```

A config extends the baseline and changes as little as possible:

```yaml
extends: ../baseline.yaml
name: random_forest
classifier: {name: random_forest}
```

### Swings without YOLO11

Google's MediaPipe Pose does as well for single swings, and its Apache-2.0 licence allows closed-source products.
These commands train with it and use it in the app:

```bash
uv run tmotion extract -c ../configs/experiments/mediapipe.yaml
uv run tmotion run -c ../configs/experiments/mediapipe.yaml
uv run tmotion promote latest
```

Swings that were analysed before have to be analysed again, and the app says so. Matches never use YOLO11,
unless you ask for it with `-c ../configs/court_yolo11.yaml`.

To add your own model, tracker, metric or dataset, see [docs/extending.md](docs/extending.md).

## The app

```bash
uv run tmotion gui
```

- **Matches**: import a match video, mark the court, start the analysis and review it: the video in sync with
  the ball, a map from above, heatmaps, a shot map, a list of shots, rally length, depth and direction of shots,
  distance and speed.
- **Swings**: import a short video of one stroke and see the skeleton, key moments, measurements and tips.
  Compare two swings side by side, and follow each measurement from day to day.

It runs on this computer only, and the videos stay here, in `data/`. Matches work without a trained model.
The earlier app for one swing at a time is still there as `uv run tmotion app`. See
[docs/gui.md](docs/gui.md).

## Map a match from the command line

Use a fixed, raised camera that sees the whole court. [docs/filming.md](docs/filming.md) explains where to put an
iPhone. This follows both players of a singles match and the ball, and finds shots and bounces.

```bash
uv run tmotion calibrate match.mp4                              # writes a page for marking the court
uv run tmotion calibrate match.mp4 --points court-points.json   # writes match.court.json
uv run tmotion court match.mp4                                  # positions, statistics and map
uv run tmotion court match.mp4 --change-ends 312 --change-ends 840   # seconds when they swapped ends
uv run tmotion court match.mp4 --left-handed 2                  # for forehand and backhand
```

`tmotion court` writes these beside the video:

| File | Contents |
|---|---|
| `match.court.mp4` | The video beside a map of the court from above |
| `match.court.heatmap.png` | Where each player spent time |
| `match.court.stats.json` | Distance, speed and court zones |
| `match.court.kpis.json` | Rallies, and how each player's shots landed |
| `match.court.csv` | Every position in metres, marked as seen, filled in or unknown |
| `match.court.ball.csv` | The ball in every picture, in pixels, marked in the same way |
| `match.court.shots.csv` | Every shot: time, player, stroke and position |
| `match.court.bounces.csv` | Every bounce: place in metres, possible error, and in, out or unclear |

`tmotion calibrate <video> --find` finds the court lines by itself. To do it by hand, mark at least 4 court points, and preferably 8 or more, so that the calibration can measure its own
error and correct a curved lens. Calibrate again if the camera moves or zooms.

**This was only tried on a few short clips from television**, not on amateur video. There, the ball was found
in 82% of the pictures, and 93% of the reported places were right. See [docs/ball.md](docs/ball.md) for the
limits of these numbers. On 4 CPU cores, the analysis takes about 3 to 4 times as long as the
rallies, and less for the time between them. The slow steps are saved, so running it again, for example after a
change of ends, takes seconds.

## Results so far

825 clips, 55 players. Players never appear in both train and test. Each score is the average over 5
different player splits.

| Experiment | Accuracy | Change from baseline (95% interval) |
|---|---|---|
| `baseline` (YOLO11 skeletons, SVM) | 98.1% | |
| `mediapipe` (MediaPipe skeletons) | 98.6% | +0.6 points (-0.7 to +1.7) |
| `no_smoothing` | 97.7% | -0.4 points (-1.4 to +0.5) |
| `random_forest` | 97.3% | -0.8 points (-2.1 to +0.2) |
| `logistic_regression` | 97.4% | -0.7 points (-1.5 to +0.1) |
| `svm_velocity` | 97.1% | -0.9 points (-1.6 to -0.3) |

These scores need the correct racket hand. If the hand is guessed from a single clip, the baseline
drops to 78.5%, so the app asks for it.

## Known limits

- **2D, one front camera.** Turn angles are estimated from how narrow the body looks.
- **No ball in swing analysis.** THETIS has practice swings at about 18 FPS. Peak hand speed stands in for contact.
- **Not tested on rallies or phone video.**
- **Phases have no ground truth.** They were only checked by eye on a few dozen frames.
- **Tips are hints.** All metrics together tell experts from beginners only moderately (AUC 0.73), and
  no coach has checked the wording.

## Repository

| Folder | Contents |
|---|---|
| `python/` | The Python version |
| `cpp/` | Plan for the C++ version |
| `shared/` | The contract that both versions follow, with test cases |
| `configs/` | One file per experiment |
| `docs/` | [Architecture](docs/architecture.md), [ball tracking](docs/ball.md), [shots and bounces](docs/shots.md), [how to film](docs/filming.md), [licences](docs/licences.md) and [how to extend it](docs/extending.md) |
| `data/`, `runs/`, `artifacts/` | Local only, never committed |

## Licences

[docs/licences.md](docs/licences.md) lists the terms of every model and dataset, and the choices that are open.

- This project has no licence yet, so nobody else may reuse the code.
- **YOLOX and MediaPipe**, which find the players in matches, are Apache-2.0.
- **YOLO11** weights (Ultralytics) are AGPL-3.0, or need a paid licence for closed-source products. The baseline
  for single swings still uses them. All weights are downloaded on first use and aren't part of this repository.
- **THETIS** states no licence. Don't publish its videos or anything extracted from them. Cite
  Gourgari et al., *THETIS: Three Dimensional Tennis Shots, a Human Action Dataset*, CVPR Workshops 2013.
