"""Pose models: video frames -> people in each frame."""

from .base import POSE_MODELS, PoseModel
from .yolo_onnx import YoloOnnxPose

__all__ = ["POSE_MODELS", "PoseModel", "YoloOnnxPose"]
