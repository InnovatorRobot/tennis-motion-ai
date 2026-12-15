# C++ version

Not started. The plan is to settle the algorithms in Python first, and then port only what runs on a
video, not the training.

## Plan

1. **Core library** with CMake and Eigen: preprocessing, segmentation, metrics and features. It's done
   when it passes every case in [`shared/golden`](../shared/README.md).
2. **Pose** with ONNX Runtime and OpenCV, using the same `.onnx` weights as Python.
3. **Classifier** exported from a Python run to ONNX. The current `.joblib` bundle can't be read from C++,
   so Python needs an export command first.
4. **Command-line tool** that matches `tmotion analyze`.

Planned layout: `include/tennis_motion/`, `src/`, `apps/`, `tests/`.
