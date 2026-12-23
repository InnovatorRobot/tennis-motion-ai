# Architecture

## Stages

Each stage is an interface with named implementations. Stages share only the types in `schema.py` and
never import each other.

| Stage | Interface | Input | Output |
|---|---|---|---|
| Dataset | `Dataset` | | `list[Clip]` |
| Pose model | `PoseModel` | BGR frames | `Detections` per frame |
| Tracker | `PlayerTracker` | `Detections` per frame | One player's keypoints |
| Preprocess | `to_swing` | `PoseSequence` | `Swing` |
| Segmenter | `SwingSegmenter` | `Swing` | `Phases` |
| Features | `FeatureExtractor` | `Swing` | Fixed-length vector |
| Classifier | `StrokeClassifier` | `Swing` | Stroke name |
| Metrics | functions with `@metric` | `Swing` and `Phases` | One number each |
| Feedback | `compare_to_reference` | Metrics and reference | `Finding` per metric |

`gui/` is the browser interface for matches and swings, described in [gui.md](gui.md).

`experiment.py` connects the stages for training, and `analyzer.py` connects the same stages for one
video. The CLI and the app are thin layers on top.

## Court calibration

`calibrate.py` turns clicked court points into a `Calibration`, saved as one JSON file per camera.
`court.py` holds the court's size and the mapping, for any stage to import, like `kinematics.py`.
A calibration describes a camera and not an experiment, so it isn't part of the config.

- **Coordinates:** metres on the ground, origin under the middle of the net. Seen from behind the near
  baseline, x points right and y points away. All cameras on a court must use the same near end.
- **Ground only:** `to_court` is right for feet and bounces, and wrong for a ball in the air.
- **Error:** each point is left out in turn and predicted from the others.
- **Place of the camera:** `viewpoint.py` derives it from the calibration. It gives the expected error of each
  position, and tells the user when the camera is too low or misses part of the court.
- **Lens:** one curvature parameter, used only if it cuts that error by at least 20%. It needs 7 points.

## Reading video

`read_frames` gives frames at one steady rate, so frame i is always at i / fps seconds. Phones save fewer frames
when it gets dark. Always take the rate from `video_info`, never from OpenCV: it reports an average that fits no
part of such a video.

## Match analysis

`match.py` connects these steps for `tmotion court`, configured by `configs/court.yaml`.

| Step | Where | Output |
|---|---|---|
| Find people | `PoseModel`, on the picture and on zoomed areas | `Detections` per frame |
| Follow both players | `CourtTracker` | `PlayerTracks`, near end first |
| Positions | `movement.to_paths` | `CourtPaths` in metres |
| Statistics | `movement.summarize` | `Movement` per player |
| Find the ball | `BallDetector`, then `ball.find_path` | `BallPath` in pixels, for every frame |
| Hits, bounces, shots | `rally.py` | `Shot` and `Bounce`, with place and rally |
| Did the camera move | `steady.py` | When, and what it does to positions |
| Pictures | `court_map.py` | Map video and heatmaps |

- **Zoomed areas:** the pose model shrinks pictures to 640 pixels. In a check with pasted photos it found
  every player at 100 pixels, half at 76 and none at 48. `zoom_areas` covers the court so that players are
  always larger than that. This takes about 10 areas in full HD, and nearly all of the computing time.
- **Best path:** `both_ends` looks at the whole video at once, so a ball kid isn't picked up when a player
  is hidden for a while. It assumes one player per side, so doubles needs another `CourtTracker`.
- **Ends and players:** tracks belong to an end of the court. The user says when the players change ends.
- **Unknown stays unknown:** gaps up to half a second are filled and marked. Longer ones stay empty and
  add no distance.
- **Known errors:** a jump looks like a step away from the camera. When the net hides the far player's
  feet, they seem further away.

More about [the ball](ball.md) and [shots and bounces](shots.md).

## Decisions

**One canonical swing.** After preprocessing, every swing is right-handed, in torso lengths, at 30 FPS.
Later stages never deal with handedness, camera distance or frame rate.

**Cached poses.** Pose extraction takes minutes and everything after it takes seconds. The cache folder
name contains a hash of the pose and tracker settings, so changing them never mixes old and new
skeletons. If you change the *code* of a pose model or tracker, delete its cache folder.

**Classifiers take swings, not vectors.** Classical models use a feature extractor inside. A sequence
model such as a TCN or ST-GCN can read the joints directly, with no change elsewhere.

**Split by player, several times.** Clips of one player look alike, so a random split would inflate the
scores. One split can also be lucky: on the same data and model, we saw 97.5% to 98.4%. The runner
averages 5 splits.

**Paired comparison.** `tmotion compare` looks at the same clips in both runs and resamples players. It
says "better" or "worse" only when the 95% interval excludes zero. If you try many variants, some will
pass by luck, so confirm a winner on new data.

**Metrics must earn their place.** A metric produces tips only if it repeats within a player and differs
between experts and beginners. The thresholds are in the config, under `feedback`. They are applied to
the same 55 players that set the reference, so treat the selection as provisional.

**Plain files instead of a tracking server.** Each run is a folder with `config.yaml`, `results.json`,
`predictions.csv` and a `bundle/` that the app can load. MLflow or similar can be added later in
`experiment.run`.

## Room to grow

- **Backhand and serve analysis:** needs a segmenter per stroke, and metrics marked by stroke. For now
  all metrics are for forehands.
- **3D and several cameras:** `Swing.joints` is `(T, 17, 2)`. Going to 3D means a new type for a
  synchronized, calibrated clip and a triangulation stage before preprocessing. CalTennis (CC BY-NC
  4.0, so non-commercial only) comes with calibration and would be the dataset for it.
- **Racket:** a new detector stage next to the pose model, with its own cache.
