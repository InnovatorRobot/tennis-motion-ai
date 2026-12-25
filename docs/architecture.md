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

`find_court.py` looks for the court lines and proposes the points; the user checks or corrects them.
`calibrate.py` turns court points into a `Calibration`, saved as one JSON file per camera.
`court.py` holds the size of each sport's court and the mapping, for any stage to import, like `kinematics.py`.
A calibration describes a camera and not an experiment, so it isn't part of the config.

- **Sports:** a `Court` has the lines, named points, net and zones of one sport, and a `Calibration` knows its sport, so
  use `c.court` instead of fixed sizes. `HALF_LENGTH` and the other constants are tennis only, for the ball, shots and
  KPIs. `analyze_match` refuses to look for a ball in another sport.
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

`match.py` connects these steps for `tmotion court`, configured by `configs/court.yaml`,
or `configs/badminton.yaml` for badminton, which has no ball steps.

| Step | Where | Output |
|---|---|---|
| Find people | `PoseModel`, on the picture and on zoomed areas | `Detections` per frame |
| Follow both players | `CourtTracker` | `PlayerTracks`, near end first |
| Positions | `movement.to_paths` | `CourtPaths` in metres |
| Statistics | `movement.summarize` | `Movement` per player |
| Find the ball | `BallDetector`, then `ball.find_path` | `BallPath` in pixels, for every frame |
| Hits, bounces, shots | `rally.py` | `Shot` and `Bounce`, with place and rally |
| What the user corrected | `corrections.py` | Hits and bounces, before they become shots |
| How accurate is it | `accuracy.py` | What was found, compared with rallies that the user checked |
| Did the camera move | `steady.py` | When, and what it does to positions |
| Pictures | `court_map.py` | Map video and heatmaps |

- **Two models:** YOLOX-tiny finds the people, and `both_ends` picks the players from the boxes. MediaPipe then places
  the joints of those two. Someone at the bottom
  edge of the picture gets joints earlier, because the box doesn't show the feet. Ankles give the position, wrists
  and shoulders the shots.
- **Few full searches:** finding people takes most of the time, so the whole court is only searched 3 times per second
  (`search_fps`). In between, only the joints of the two players are placed, in boxes guessed from the searches before
  and after, and only while `near_play` says that the ball goes up and down the court. On six clips this found the same
  hits and bounces as 10 searches per second, with positions typically 0.01 to 0.04 m apart. With 2 per second, one
  forehand became a serve. A guessed box without joints doesn't count as a sighting.
- **One reading:** the ball and the people are searched at the same time (`alongside`), so that the video is read twice
  and not three times. What fails on one side stops the other.
- **Joints:** MediaPipe looks a second time with a better crop only if the first crop was off (`FITS`).

  | Time as a multiple of the video, on 4 cores at 2.8 GHz | Before | Now |
  |---|---|---|
  | Rally, 1080p at 30 pictures per second | 3.2 | 1.7 |
  | Rally, 1080p at 60 | 3.5 | 1.7 |
  | Two thirds of it a pause, 1080p at 60 | 2.1 | 1.2 |
  | Rally, 4K at 60 | | 3.2 |

  The clips are 5 to 24 seconds long, and times vary by about 15% between runs. A graphics chip wasn't tried.
  The app may also have to make a copy for the browser. It does so during the first reading (`share`), which saved
  20 to 25% of the whole time in 4K and about 5% in 1080p.
- **Saved steps:** `Steps` in `match.py` keeps people, tracks, ball spots, the ball's path and events beside the video. Each
  key covers the settings, the steps before it and, from the tracker on, the source code. If you change the code
  of a pose model or ball detector, delete `*.court.npz` and `*.court.ball.npz`. A change of ends needs none of
  the slow steps, so the app runs it at once, also while another match is analysed.
- **Zoomed areas:** YOLOX-tiny shrinks pictures to 416 pixels. In a check with pasted photos it found every player
  of 24 pixels or more there, and YOLO11n needed 100 of 640. `zoom_areas` covers the court so that players are always
  at least 50 pixels, with about 5 areas in full HD. `player_pixels` and `model_size` belong to the model, so change
  them together, as `configs/court_yolo11.yaml` does.
- **Partly hidden people:** MediaPipe always draws a whole skeleton, also into a head above a banner. So someone
  below 45% of the expected height is left out. Someone cut off by the bottom of the picture gets no position below 75%.
  A little less missing can still put them up to 1 to 2 m off.
- **Best path:** `both_ends` looks at the whole video at once, so a ball kid isn't picked up when a player
  is hidden for a while. It assumes one player per side, so doubles needs another `CourtTracker`.
- **Ends and players:** tracks belong to an end of the court. The user says when the players change ends.
- **Unknown stays unknown:** gaps up to half a second are filled and marked. Longer ones stay empty and
  add no distance.
- **Known errors:** a jump looks like a step away from the camera. When the net hides the far player's
  feet, they seem further away.

More about [the ball](ball.md) and [shots and bounces](shots.md).

## Strokes

| Stroke | Segmenter | The four moments | Tells experts apart (0.5 is chance) |
|---|---|---|---|
| Forehand | `sweep` | Start, end of backswing, peak speed, finish | 0.70 |
| One-handed backhand | `sweep_backhand` | The same | 0.85 |
| Two-handed backhand | `sweep_backhand` | The same | 0.81 |
| Serve | `serve` | Start of toss, trophy position, contact, finish | 0.82 |

The last column says how well all measurements together tell the 24 experts from the 31 beginners, each
player judged by a model that hasn't seen them. It is the area under the ROC curve.

- **Each kind has its own reference.** One- and two-handed backhands share segmenter and measurements, but not
  expert ranges. A small model tells them apart, right for 98.2% of backhands by players it hadn't seen.
- **Contact in a serve** is where the racket hand is highest. The ball isn't used, so it can be a few
  pictures off. The phases were only checked by eye, on 10 random clips of each kind. In a swing where the
  player hardly lifts the tossing arm, the trophy position means little.
- **`segmenters` in the config** adds strokes to `segmenter`, which stays the one for forehands. Bundles
  from before this still load. They have no expert ranges for backhands and serves.

## The racket hand

`hands.py` compares each swing with its mirror image and learns which of the two looks like tennis. One swing
can mislead it, so the evidence of a player's swings is added up. Tested on players it hadn't seen:

| Swings | 1 | 2 | 3 | 5 | 8 |
|---|---|---|---|---|---|
| Right hand found, YOLO11 | 94.3% | 97.7% | 99.0% | 99.6% | 99.9% |
| 95% interval, from resampling the 55 players | 91 to 96% | 96 to 99% | 97 to 100% | 99 to 100% | 100% |
| Right hand found, MediaPipe | 96.1% | 98.7% | 99.2% | 99.5% | 99.8% |

- **The app asks when it isn't sure.** That happens for 18% of single swings, and the answer is right
  for 99% of the others. With three swings it asks in 2%. The user can always choose the arm, and a choice counts
  for the player's later swings.
- **The right answers were checked by eye** for all 55 players, because THETIS doesn't say who is left-handed.
  They are in `datasets/thetis.py`. An earlier version let each player's clips vote, which was wrong for 4
  players with MediaPipe and cost 6 points of accuracy.
- **Two players of THETIS are mixed up:** the serves of p18 and p19 are filed under each other's number. The loader
  puts them right.
- **A mirrored video looks like the other hand.** Nothing in a skeleton shows that, so the user has to say it.

## Pose models for swings

`yolo_onnx` finds everyone in a picture. `mediapipe` follows one person: the biggest one in the first picture,
until they are lost. It suits a video of one swing. `yolox_mediapipe` finds everyone, and is made for matches.

`mediapipe` runs Google's model files on OpenVINO and doesn't install the `mediapipe` package. That package
contains code that sends usage reports to Google, and brings a second copy of OpenCV. The steps around the
models are in `pose/mediapipe.py`. On 40 clips, the joints were typically 1 to 2% of a torso away from the
package's own output, and it took 9 ms per picture on 4 CPU cores instead of 27.

Expert ranges only fit measurements from the same pose model. The app compares the two and asks for a new
analysis when they differ.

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

- **More strokes:** volleys, slices and smashes need a segmenter, metrics marked with the stroke, and
  training clips. THETIS has them, but the classifier only learns forehand, backhand and serve.
- **3D and several cameras:** `Swing.joints` is `(T, 17, 2)`. Going to 3D means a new type for a
  synchronized, calibrated clip and a triangulation stage before preprocessing. CalTennis (CC BY-NC
  4.0, so non-commercial only) comes with calibration and would be the dataset for it.
- **Racket:** a new detector stage next to the pose model, with its own cache.
