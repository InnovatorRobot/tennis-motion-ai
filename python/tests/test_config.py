import pytest
from pydantic import ValidationError

from tennis_motion.classifiers import CLASSIFIERS
from tennis_motion.config import find_root, load_config, load_court_config
from tennis_motion.pose import POSE_MODELS
from tennis_motion.registry import ComponentSpec, Registry
from tennis_motion.tracking import COURT_TRACKERS

BASE = find_root() / "configs" / "baseline.yaml"
CONFIGS = [BASE, *sorted((find_root() / "configs" / "experiments").glob("*.yaml"))]


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_config_is_valid(path):
    cfg = load_config(path)
    assert cfg.name == path.stem
    CLASSIFIERS.build(cfg.classifier)


@pytest.mark.parametrize("name", ["court", "court_yolo11", "badminton"])
def test_court_config_is_valid(name):
    cfg = load_court_config(find_root() / "configs" / f"{name}.yaml")
    assert cfg.pose.name in POSE_MODELS.names()
    COURT_TRACKERS.build(cfg.tracker)


def test_the_defaults_do_not_need_yolo11():
    """Its licence rules out a closed-source product. See docs/licences.md."""
    assert "yolo11" not in load_config(BASE).model_dump_json()
    assert "yolo11" not in load_court_config(find_root() / "configs/court.yaml").model_dump_json()


def test_overrides():
    cfg = load_config(BASE, ["classifier.params.C=1.5", "evaluation.folds=3"])
    assert cfg.classifier.params["C"] == 1.5
    assert cfg.classifier.params["features"]["name"] == "joint_window"
    assert cfg.evaluation.folds == 3


def test_choosing_another_component_drops_the_old_params():
    cfg = load_config(BASE, ["classifier.name=random_forest"])
    assert cfg.classifier.params == {}


def test_typos_are_errors():
    with pytest.raises(ValidationError):
        load_config(BASE, ["evaluation.fold=3"])


def test_pose_cache_key_follows_pose_settings_only():
    key = load_config(BASE).pose_key
    assert load_config(BASE, ["classifier.params.C=1"]).pose_key == key
    assert load_config(BASE, ["pose.params.confidence=0.5"]).pose_key != key
    assert load_config(BASE, ["tracker.params.min_iou=0.5"]).pose_key != key


def test_unknown_names_list_the_options():
    r = Registry("thing")
    r.register("a")(dict)
    with pytest.raises(KeyError, match="Available: a"):
        r.build(ComponentSpec(name="b"))
    with pytest.raises(ValueError, match="already registered"):
        r.register("a")(dict)
