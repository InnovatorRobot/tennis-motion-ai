# Extending the system

Run commands from `python/`. After any change, run `uv run pytest` and compare with the baseline.

## Try an idea without touching the package

Put a module anywhere on the Python path, and name it under `plugins` in a config:

```python
# python/my_models.py
from sklearn.neighbors import KNeighborsClassifier

from tennis_motion.classifiers import CLASSIFIERS, SklearnClassifier


@CLASSIFIERS.register("knn")
def knn(features=None, **params):
    return SklearnClassifier(KNeighborsClassifier(**params), features)
```

```yaml
# configs/experiments/knn.yaml
extends: ../baseline.yaml
name: knn
plugins: [my_models]
classifier: {name: knn, params: {n_neighbors: 5}}
```

```bash
PYTHONPATH=. uv run tmotion run -c ../configs/experiments/knn.yaml
uv run tmotion compare
```

If the idea works, move it into the package and add a test.

## Add a component to the package

1. Create a file in the stage's folder, and implement the interface from its `base.py`.
2. Register it, for example `@TRACKERS.register("my_tracker")`.
3. Import it in the folder's `__init__.py`.
4. Add a config in `configs/experiments/`, and a test.

Constructor arguments become the config's `params`.

| To add | Folder | Interface |
|---|---|---|
| Pose model (RTMPose, ViTPose...) | `pose/` | `PoseModel.detect`, and `find` and `add_joints` if joints take extra time |
| Player tracker | `tracking/` | `PlayerTracker.track` |
| Tracker for a whole court | `tracking/` | `CourtTracker.track` |
| Ball detector | `ball/` | `BallDetector.detect` |
| Phase detection | `segmentation/` | `SwingSegmenter.segment` |
| Features | `features/` | `FeatureExtractor.__call__` |
| Classifier or deep model | `classifiers/` | `StrokeClassifier` |
| Dataset | `datasets/` | `Dataset.clips` |

Pose models must return COCO-17 keypoints. Run `tmotion extract -c <config>` before `tmotion run` when
a config changes the pose model or tracker.

## Add a metric

Write one function in `metrics/forehand.py`, `backhand.py` or `serve.py`, and its tips in `feedback/tips.yaml`:

```python
@metric("Hand height at peak speed", "torso", ("forehand", "backhand"))
def peak_height(c: MetricContext) -> float:
    return c.j[c.peak, RWR, 1] - c.hips[c.peak, 1]
```

The last argument lists the strokes it fits. Run `tmotion run`, then check the new metric's `repeatability`, `auc` and `usable` in the run's
`bundle/reference.json`.

## Add a stroke

Register a segmenter that returns `Phases`, and name it under `segmenters` in the config. Name its moments in
`MOMENTS` and `PARTS` in `schema.py`, write its metrics and tips, and let the dataset return clips of it.

## Change a shared algorithm

Preprocessing, the `sweep` segmenter, `joint_window` and the metrics are part of the contract with C++.
If you change their results on purpose, run `uv run python scripts/make_golden.py` and explain the
change in the commit.
