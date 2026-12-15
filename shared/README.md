# Shared contract

Both versions must turn the same keypoints into the same results. Python is the reference.
`golden/swings.json` holds made-up swings with the expected output, and contains no THETIS data.

## Input

- `keypoints`: `[frame][keypoint][x, y, confidence]`, in pixels with y down.
- 17 keypoints in COCO order: nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles. Left
  comes before right in every pair.
- `hand`: the racket hand as it appears in the video.

## Steps

1. Fill low-confidence points, resample to 30 FPS and smooth: `preprocess.clean`.
2. Scale to torso lengths, with the origin at the median hip position and y up: `preprocess.normalise`.
3. Mirror left-handers: `preprocess.flip`.
4. Find the phases: `segmentation/sweep.py`.
5. Compute the metrics: `metrics/forehand.py`. Compute the classifier input: `features/joint_window.py`.

All steps use the default settings of `PreprocessConfig`, `SweepSegmenter` and `JointWindow`.

## Expected output

- `phases`: exact frame numbers at 30 FPS.
- `metrics`: within 0.0001.
- `joint_window`: 624 values (24 time steps of 13 joints, x and y), within 0.0001.
