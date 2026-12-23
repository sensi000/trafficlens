"""Unit tests for TrafficLens configuration handling."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from trafficlens.config import (
    AnalysisConfig,
    AnalyticsConfig,
    CountingConfig,
    LineConfig,
    OutputConfig,
    PolygonConfig,
)

ROOT = Path(__file__).resolve().parents[1]


def test_defaults_are_valid() -> None:
    config = AnalysisConfig()
    assert config.model == "yolo11n.pt"
    assert config.tracker == "bytetrack.yaml"
    assert config.classes == ["car", "motorcycle", "bus", "truck"]
    assert config.class_labels["car"] == "小汽车"
    assert config.counting.lines == []
    assert config.active_polygons == []


def test_demo_yaml_roundtrip() -> None:
    path = ROOT / "configs" / "highway_demo.yaml"
    config = AnalysisConfig.from_yaml(path)
    assert config.source == "data/demo/highway_demo.mp4"
    assert len(config.counting.lines) == 1
    line = config.counting.lines[0]
    assert line.name == "mainline"
    assert line.forward_label == "驶近"
    assert line.start == (0.18, 0.82)
    assert line.end == (1.0, 0.76)
    assert config.counting.min_track_hits == 3
    assert config.counting.count_once_per_line is True
    assert config.analytics.flow_window_sec == 10.0
    assert config.analytics.occupancy_thresholds == (0.06, 0.14)
    assert len(config.active_polygons) == 1

    data = config.to_dict()
    reloaded = AnalysisConfig.from_dict(data)
    assert reloaded.to_dict() == data
    assert reloaded.counting.lines[0].start == (0.18, 0.82)


def test_yaml_file_roundtrip(tmp_path: Path) -> None:
    config = AnalysisConfig.from_yaml(ROOT / "configs" / "highway_demo.yaml")
    output = tmp_path / "copy.yaml"
    config.to_yaml(output)
    loaded = AnalysisConfig.from_yaml(output)
    assert loaded.to_dict() == config.to_dict()
    raw = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert raw["counting"]["lines"][0]["name"] == "mainline"


def test_copy_is_deep() -> None:
    config = AnalysisConfig.from_yaml(ROOT / "configs" / "highway_demo.yaml")
    clone = config.copy()
    clone.counting.lines[0].start = (0.5, 0.5)
    clone.class_labels["car"] = "changed"
    assert config.counting.lines[0].start == (0.18, 0.82)
    assert config.class_labels["car"] == "小汽车"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "", "start": (0, 0), "end": (1, 1)},
        {"name": "line", "start": (0, 0), "end": (0, 0)},
        {"name": "line", "start": (0, 0), "end": (1.2, 0)},
        {"name": "line", "start": (0, 0), "end": (0, -0.1)},
        {"name": "line", "start": (0, 0), "end": (1,)},
    ],
)
def test_invalid_line(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        LineConfig(**kwargs)


@pytest.mark.parametrize(
    "points",
    [[], [(0, 0), (1, 0)], [(0, 0), (1, 0), (2, 0)], "not-a-polygon"],
)
def test_invalid_polygon(points) -> None:
    with pytest.raises(ValueError):
        PolygonConfig(name="roi", points=points)


def test_duplicate_line_names_rejected() -> None:
    line_a = LineConfig("a", (0, 0), (1, 1))
    line_b = LineConfig("a", (0, 1), (1, 0))
    with pytest.raises(ValueError, match="unique"):
        CountingConfig(lines=[line_a, line_b])


def test_duplicate_zone_names_rejected() -> None:
    zone_a = PolygonConfig("roi", [(0, 0), (1, 0), (1, 1)])
    zone_b = PolygonConfig("roi", [(0, 0), (0.5, 0), (0.5, 0.5)])
    with pytest.raises(ValueError, match="unique"):
        CountingConfig(polygons=[zone_a, zone_b])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"conf": 0.0},
        {"conf": 1.1},
        {"iou": -0.1},
        {"iou": 1.1},
        {"imgsz": 0},
        {"classes": []},
        {"classes": ["car", "car"]},
        {"min_track_hits": 0},
    ],
)
def test_invalid_scalar_fields(kwargs: dict) -> None:
    if "min_track_hits" in kwargs:
        with pytest.raises(ValueError, match="min_track_hits"):
            CountingConfig(min_track_hits=kwargs["min_track_hits"])
    else:
        with pytest.raises(ValueError):
            AnalysisConfig(**kwargs)


@pytest.mark.parametrize(
    "thresholds",
    [[-0.1, 0.2], [0.2, 0.2], [0.3, 0.2], [0.1], ["a", "b"]],
)
def test_invalid_thresholds(thresholds) -> None:
    with pytest.raises(ValueError):
        AnalyticsConfig(occupancy_thresholds=thresholds)


def test_roi_toggle() -> None:
    config = AnalysisConfig.from_yaml(ROOT / "configs" / "highway_demo.yaml")
    assert len(config.active_polygons) == 1
    config.counting.use_roi = False
    assert config.active_polygons == []
    assert AnalysisConfig.from_dict(config.to_dict()).counting.use_roi is False


def test_class_labels_filled_for_all_classes() -> None:
    config = AnalysisConfig(
        classes=["car", "van"], class_labels={"car": "小汽车", "van": "厢式车", "bus": "客车"}
    )
    assert config.class_labels == {"car": "小汽车", "van": "厢式车"}
    fallback = AnalysisConfig(classes=["car", "van"], class_labels={})
    assert fallback.class_labels == {"car": "小汽车", "van": "van"}


def test_from_dict_nested_sections_defaults() -> None:
    config = AnalysisConfig.from_dict(
        {
            "source": "clip.mp4",
            "counting": {
                "lines": [
                    {"name": "l1", "start": [0.1, 0.9], "end": [0.9, 0.9]},
                ]
            },
        }
    )
    assert config.counting.lines[0].forward_label == "驶近"
    assert config.analytics.flow_window_sec == 10.0
    assert config.output.dir == "outputs/run"
    assert isinstance(config.counting, CountingConfig)
    assert isinstance(config.analytics, AnalyticsConfig)
    assert isinstance(config.output, OutputConfig)


def test_from_yaml_requires_mapping(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AnalysisConfig.from_yaml(bad)
    with pytest.raises(FileNotFoundError):
        AnalysisConfig.from_yaml(tmp_path / "missing.yaml")
