"""Configuration model for TrafficLens.

All geometry in YAML files is expressed in normalized image coordinates
(0..1, origin at the top-left corner) so that a configuration can be reused
for different resolutions of the same scene.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence
import copy
import math

import yaml

DEFAULT_CLASSES: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")
DEFAULT_CLASS_LABELS: dict[str, str] = {
    "car": "小汽车",
    "motorcycle": "摩托车",
    "bus": "客车",
    "truck": "货车",
}
DEFAULT_FORWARD_LABEL = "驶近"
DEFAULT_BACKWARD_LABEL = "驶离"

Point = tuple[float, float]


def _as_point(value: Any, field_name: str) -> Point:
    """Validate and normalize a 2D point into a tuple of floats."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must be a [x, y] pair, got {value!r}")
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain numbers, got {value!r}") from exc
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{field_name} must be normalized to [0, 1], got {value!r}")
    return (x, y)


def _positive(name: str, value: Any, *, minimum: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or number <= minimum:
        raise ValueError(f"{name} must be > {minimum}, got {value!r}")
    return number


@dataclass
class LineConfig:
    """A finite counting line in normalized image coordinates."""

    name: str
    start: Point
    end: Point
    forward_label: str = DEFAULT_FORWARD_LABEL
    backward_label: str = DEFAULT_BACKWARD_LABEL

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("line name must not be empty")
        self.name = str(self.name).strip()
        self.start = _as_point(self.start, f"line[{self.name}].start")
        self.end = _as_point(self.end, f"line[{self.name}].end")
        if math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]) < 1e-9:
            raise ValueError(f"line[{self.name}] start and end must differ")
        self.forward_label = str(self.forward_label or DEFAULT_FORWARD_LABEL)
        self.backward_label = str(self.backward_label or DEFAULT_BACKWARD_LABEL)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start": [self.start[0], self.start[1]],
            "end": [self.end[0], self.end[1]],
            "forward_label": self.forward_label,
            "backward_label": self.backward_label,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LineConfig":
        if not isinstance(data, Mapping):
            raise ValueError(f"line entry must be a mapping, got {data!r}")
        if "name" not in data or "start" not in data or "end" not in data:
            raise ValueError("line entry requires name, start and end")
        return cls(
            name=data["name"],
            start=data["start"],
            end=data["end"],
            forward_label=data.get("forward_label", DEFAULT_FORWARD_LABEL),
            backward_label=data.get("backward_label", DEFAULT_BACKWARD_LABEL),
        )


@dataclass
class PolygonConfig:
    """A polygon ROI in normalized image coordinates."""

    name: str
    points: list[Point]

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("polygon name must not be empty")
        self.name = str(self.name).strip()
        if not isinstance(self.points, (list, tuple)) or len(self.points) < 3:
            raise ValueError(f"polygon[{self.name}] requires at least 3 points")
        self.points = [
            _as_point(p, f"polygon[{self.name}].points[{i}]")
            for i, p in enumerate(self.points)
        ]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "points": [[x, y] for x, y in self.points]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PolygonConfig":
        if not isinstance(data, Mapping):
            raise ValueError(f"polygon entry must be a mapping, got {data!r}")
        if "name" not in data or "points" not in data:
            raise ValueError("polygon entry requires name and points")
        return cls(name=data["name"], points=data["points"])


@dataclass
class CountingConfig:
    lines: list[LineConfig] = field(default_factory=list)
    polygons: list[PolygonConfig] = field(default_factory=list)
    use_roi: bool = True
    min_track_hits: int = 3
    count_once_per_line: bool = True

    def __post_init__(self) -> None:
        self.lines = list(self.lines)
        self.polygons = list(self.polygons)
        if not all(isinstance(line, LineConfig) for line in self.lines):
            raise ValueError("counting.lines must contain LineConfig objects")
        if not all(isinstance(zone, PolygonConfig) for zone in self.polygons):
            raise ValueError("counting.polygons must contain PolygonConfig objects")
        line_names = [line.name for line in self.lines]
        if len(set(line_names)) != len(line_names):
            raise ValueError(f"counting line names must be unique, got {line_names}")
        zone_names = [zone.name for zone in self.polygons]
        if len(set(zone_names)) != len(zone_names):
            raise ValueError(f"ROI polygon names must be unique, got {zone_names}")
        self.min_track_hits = int(self.min_track_hits)
        if self.min_track_hits < 1:
            raise ValueError("counting.min_track_hits must be >= 1")
        self.use_roi = bool(self.use_roi)
        self.count_once_per_line = bool(self.count_once_per_line)

    def to_dict(self) -> dict[str, Any]:
        return {
            "lines": [line.to_dict() for line in self.lines],
            "polygons": [zone.to_dict() for zone in self.polygons],
            "use_roi": self.use_roi,
            "min_track_hits": self.min_track_hits,
            "count_once_per_line": self.count_once_per_line,
        }


@dataclass
class AnalyticsConfig:
    flow_window_sec: float = 10.0
    occupancy_thresholds: tuple[float, float] = (0.08, 0.18)
    occupancy_scale: float = 0.25

    def __post_init__(self) -> None:
        self.flow_window_sec = _positive("analytics.flow_window_sec", self.flow_window_sec)
        thresholds = self.occupancy_thresholds
        if not isinstance(thresholds, (list, tuple)) or len(thresholds) != 2:
            raise ValueError("analytics.occupancy_thresholds must contain [low, high]")
        low, high = float(thresholds[0]), float(thresholds[1])
        if not (0.0 <= low < high <= 1.0):
            raise ValueError(
                "analytics.occupancy_thresholds must satisfy 0 <= low < high <= 1, "
                f"got {thresholds!r}"
            )
        self.occupancy_thresholds = (low, high)
        self.occupancy_scale = _positive("analytics.occupancy_scale", self.occupancy_scale)

    def to_dict(self) -> dict[str, Any]:
        return {
            "flow_window_sec": self.flow_window_sec,
            "occupancy_thresholds": list(self.occupancy_thresholds),
            "occupancy_scale": self.occupancy_scale,
        }


@dataclass
class OutputConfig:
    dir: str = "outputs/run"
    save_video: bool = True
    save_events: bool = True
    save_summary: bool = True
    save_windows: bool = True
    show_trails: bool = True
    show_roi: bool = True

    def __post_init__(self) -> None:
        self.dir = str(self.dir or "outputs/run")
        for flag in (
            "save_video",
            "save_events",
            "save_summary",
            "save_windows",
            "show_trails",
            "show_roi",
        ):
            setattr(self, flag, bool(getattr(self, flag)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dir": self.dir,
            "save_video": self.save_video,
            "save_events": self.save_events,
            "save_summary": self.save_summary,
            "save_windows": self.save_windows,
            "show_trails": self.show_trails,
            "show_roi": self.show_roi,
        }


@dataclass
class AnalysisConfig:
    """Complete specification of one TrafficLens analysis run."""

    source: str = ""
    model: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    device: str = "cpu"
    classes: list[str] = field(default_factory=lambda: list(DEFAULT_CLASSES))
    class_labels: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CLASS_LABELS))
    counting: CountingConfig = field(default_factory=CountingConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def __post_init__(self) -> None:
        self.source = str(self.source or "")
        self.model = str(self.model or "yolo11n.pt")
        self.tracker = str(self.tracker or "bytetrack.yaml")
        self.conf = float(self.conf)
        self.iou = float(self.iou)
        if not (0.0 < self.conf <= 1.0):
            raise ValueError("conf must be in (0, 1]")
        if not (0.0 <= self.iou <= 1.0):
            raise ValueError("iou must be in [0, 1]")
        self.imgsz = int(self.imgsz)
        if self.imgsz <= 0:
            raise ValueError("imgsz must be positive")
        self.device = str(self.device or "cpu")
        self.classes = [str(c) for c in self.classes]
        if not self.classes:
            raise ValueError("classes must not be empty")
        if len(set(self.classes)) != len(self.classes):
            raise ValueError(f"classes must be unique, got {self.classes}")
        labels = dict(DEFAULT_CLASS_LABELS)
        labels.update({str(k): str(v) for k, v in (self.class_labels or {}).items()})
        self.class_labels = {name: labels.get(name, name) for name in self.classes}
        if not isinstance(self.counting, CountingConfig):
            raise ValueError("counting must be a CountingConfig")
        if not isinstance(self.analytics, AnalyticsConfig):
            raise ValueError("analytics must be an AnalyticsConfig")
        if not isinstance(self.output, OutputConfig):
            raise ValueError("output must be an OutputConfig")
        if not self.classes:
            raise ValueError("classes must not be empty")

    @property
    def active_polygons(self) -> list[PolygonConfig]:
        """ROI polygons actually used for filtering/occupancy."""
        return self.counting.polygons if self.counting.use_roi else []

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "model": self.model,
            "tracker": self.tracker,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "device": self.device,
            "classes": list(self.classes),
            "class_labels": dict(self.class_labels),
            "counting": self.counting.to_dict(),
            "analytics": self.analytics.to_dict(),
            "output": self.output.to_dict(),
        }

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> "AnalysisConfig":
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise ValueError(f"config must be a mapping, got {type(data).__name__}")
        counting_raw = data.get("counting") or {}
        if not isinstance(counting_raw, Mapping):
            raise ValueError("counting section must be a mapping")
        lines = [
            item if isinstance(item, LineConfig) else LineConfig.from_dict(item)
            for item in (counting_raw.get("lines") or [])
        ]
        polygons = [
            item if isinstance(item, PolygonConfig) else PolygonConfig.from_dict(item)
            for item in (counting_raw.get("polygons") or [])
        ]
        counting = CountingConfig(
            lines=lines,
            polygons=polygons,
            use_roi=counting_raw.get("use_roi", True),
            min_track_hits=counting_raw.get("min_track_hits", 3),
            count_once_per_line=counting_raw.get("count_once_per_line", True),
        )
        analytics_raw = data.get("analytics") or {}
        if not isinstance(analytics_raw, Mapping):
            raise ValueError("analytics section must be a mapping")
        analytics = AnalyticsConfig(
            flow_window_sec=analytics_raw.get("flow_window_sec", 10.0),
            occupancy_thresholds=tuple(
                analytics_raw.get("occupancy_thresholds", (0.08, 0.18))
            ),
            occupancy_scale=analytics_raw.get("occupancy_scale", 0.25),
        )
        output_raw = data.get("output") or {}
        if not isinstance(output_raw, Mapping):
            raise ValueError("output section must be a mapping")
        output = OutputConfig(
            dir=output_raw.get("dir", "outputs/run"),
            save_video=output_raw.get("save_video", True),
            save_events=output_raw.get("save_events", True),
            save_summary=output_raw.get("save_summary", True),
            save_windows=output_raw.get("save_windows", True),
            show_trails=output_raw.get("show_trails", True),
            show_roi=output_raw.get("show_roi", True),
        )
        classes = list(data.get("classes") or DEFAULT_CLASSES)
        labels = data.get("class_labels") or {}
        if not isinstance(labels, Mapping):
            raise ValueError("class_labels must be a mapping")
        return cls(
            source=data.get("source", ""),
            model=data.get("model", "yolo11n.pt"),
            tracker=data.get("tracker", "bytetrack.yaml"),
            conf=data.get("conf", 0.25),
            iou=data.get("iou", 0.5),
            imgsz=data.get("imgsz", 640),
            device=data.get("device", "cpu"),
            classes=classes,
            class_labels={str(k): str(v) for k, v in labels.items()},
            counting=counting,
            analytics=analytics,
            output=output,
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AnalysisConfig":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"YAML root must be a mapping: {path}")
        return cls.from_dict(raw)

    def copy(self) -> "AnalysisConfig":
        """Deep copy; convenient for the dashboard and tests."""
        return copy.deepcopy(self)
