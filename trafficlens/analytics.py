"""Flow windows, ROI occupancy and summary construction for TrafficLens.

This module implements the analytics interface of ``docs/design.md`` section 6.

Notes and numerical conventions
-------------------------------
* ``OccupancyMeter`` rasterizes the detection boxes and the ROI polygons on a
  downscaled mask (``scale``, default 0.25).  A mask pixel is covered when its
  centre falls inside the box (half-open: ``[x1, x2) x [y1, y2)``) or inside a
  ROI polygon (even-odd rule).  The numerator is the union of all detection
  boxes intersected with the union of the ROI polygons; the denominator is the
  ROI mask area, or the whole mask when no ROI is configured.  The ROI mask and
  the union mask are allocated once in ``__init__`` and the union mask is
  cleared and reused on every ``update``.
* Time windows are half-open ``[k * window_sec, min((k + 1) * window_sec,
  duration_sec))``.  Events and occupancy samples exactly on a boundary belong
  to the later window; anything at ``timestamp == duration_sec`` belongs to no
  window.  The last window is clipped to the video duration and its flow is
  scaled by the *actual* covered seconds:
  ``flow_per_min = count * 60 / (end_sec - start_sec)``.  A tiny floating-point
  tolerance (1e-9 of a window) avoids creating a spurious zero-length window
  when ``duration / window_sec`` is mathematically an integer.
* A window's ``occupancy_mean`` is the arithmetic mean of the occupancy
  samples in that window (0.0 when the window has no samples).  Congestion
  levels use ``< low`` -> ``smooth`` (畅通), ``[low, high)`` -> ``slow`` (缓行),
  ``>= high`` -> ``congested`` (拥堵); equality with ``low`` is slow and
  equality with ``high`` is congested.
* ``build_summary`` sets ``counts.total`` to the number of events.  Each event
  is one counted line crossing: a vehicle that crosses two configured lines
  produces two events and contributes to both lines (the ``by_line`` totals
  sum to ``total``).  ``flow.avg_per_min = total * 60 / duration_sec``
  (0.0 when the duration is 0).  ``flow.peak_window`` is the window with the
  largest ``count``; ties go to the earliest window (lowest ``start_sec``,
  then lowest index).  ``flow.peak_per_min`` is that window's flow.
* ``occupancy.mean`` / ``occupancy.peak`` are computed from the occupancy
  samples (arithmetic mean and maximum of the ratios); only samples with
  ``0 <= timestamp <= duration_sec`` are used.  ``occupancy.seconds_above_low``
  is the total actual duration of windows whose ``occupancy_mean >= low``.
  The overall congestion level applies the window thresholds to
  ``occupancy.mean``.
* ``build_summary`` returns ``windows`` at the top level and the same content
  under ``congestion.windows`` (independent copies).  Window levels are
  recomputed from ``occupancy_mean`` and the supplied thresholds so all
  sections of the summary agree.  Extra keys on supplied window dicts (for
  example ``by_class`` produced by ``build_windows``) are preserved.
* ``build_summary`` accepts the design-keyword arguments plus three optional
  keyword-only arguments: ``min_track_hits`` and ``count_once_per_line``
  (explicit values for the ``counting`` section; defaults 3 and True) and
  ``extra`` (a mapping merged at the top level after the standard sections,
  e.g. ``{"artifacts": {...}}``).  Values are never inferred from metadata.
  The pipeline sets ``summary["artifacts"]`` after the call.
* ``build_summary`` echoes extra keys found in ``video_meta`` / ``run_meta``
  (for example ``resolved_path``, ``torch_version``) alongside the required
  contract keys, while ``video.duration_sec`` always equals the
  ``duration_sec`` argument.
* ``occupancy.samples`` is included for parity with the Summary JSON contract:
  samples are downsampled to at most 5000 points (step
  ``ceil(n / 5000)``, keeping the final sample), with timestamps rounded to 4
  decimals and ratios to 6 decimals.  The pipeline's guard skips adding them
  again when the key already exists.
* Inputs are never mutated.  Only the standard library and numpy are used.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["OccupancyMeter", "build_windows", "build_summary"]

SMOOTH = "smooth"
SLOW = "slow"
CONGESTED = "congested"
LEVEL_LABELS: dict[str, str] = {SMOOTH: "畅通", SLOW: "缓行", CONGESTED: "拥堵"}

DEFAULT_THRESHOLDS: tuple[float, float] = (0.08, 0.18)
DEFAULT_WINDOW_SEC = 10.0
DEFAULT_MIN_TRACK_HITS = 3
DEFAULT_COUNT_ONCE_PER_LINE = True
DEFAULT_FORWARD_LABEL = "正向"
DEFAULT_BACKWARD_LABEL = "反向"

#: Tolerance, relative to one window, for floating point window counts.
_WINDOW_EPS = 1e-9
#: Maximum number of occupancy samples embedded in the summary.
_MAX_SAMPLE_POINTS = 5000

Point = tuple[float, float]


# ---------------------------------------------------------------------------
# Small validation / conversion helpers
# ---------------------------------------------------------------------------


def _finite_float(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return number


def _as_float(value: Any, default: float = 0.0) -> float:
    """Lenient float conversion for metadata; non-finite/none -> default."""
    if value is None:
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _as_int(value: Any, default: int = 0) -> int:
    """Lenient int conversion for metadata and windows."""
    if isinstance(value, bool):
        return int(value)
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        pass
    try:
        number = float(value)
    except (TypeError, ValueError):
        return int(default)
    if not math.isfinite(number):
        return int(default)
    return int(number)


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"0", "false", "no", "off"}:
            return False
        return default
    try:
        return bool(value)
    except Exception:  # pragma: no cover - defensive
        return default


def _normalized_point(value: Any, field_name: str) -> Point:
    try:
        first, second = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an (x, y) pair, got {value!r}") from exc
    x = _finite_float(first, f"{field_name}[0]")
    y = _finite_float(second, f"{field_name}[1]")
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{field_name} must be normalized to [0, 1], got {value!r}")
    return (x, y)


def _json_safe(value: Any) -> Any:
    """Recursively convert a value into plain JSON-serializable Python types."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _normalize_duration(value: Any) -> float:
    if value is None:
        return 0.0
    duration = _finite_float(value, "duration_sec")
    if duration < 0.0:
        raise ValueError(f"duration_sec must be >= 0, got {value!r}")
    return duration


def _normalize_window_sec(value: Any) -> float:
    if value is None:
        return DEFAULT_WINDOW_SEC
    window = _finite_float(value, "window_sec")
    if window <= 0.0:
        raise ValueError(f"window_sec must be > 0, got {value!r}")
    return window


def _normalize_thresholds(value: Any) -> tuple[float, float]:
    if value is None:
        return DEFAULT_THRESHOLDS
    if isinstance(value, (str, bytes)):
        raise ValueError(f"thresholds must be a (low, high) pair, got {value!r}")
    try:
        low_raw, high_raw = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"thresholds must be a (low, high) pair, got {value!r}") from exc
    low = _finite_float(low_raw, "thresholds[0]")
    high = _finite_float(high_raw, "thresholds[1]")
    if not (0.0 <= low < high <= 1.0):
        raise ValueError(
            "thresholds must satisfy 0 <= low < high <= 1, "
            f"got {value!r}"
        )
    return (low, high)


def _classify(occupancy: float, low: float, high: float) -> str:
    """``< low`` smooth, ``[low, high)`` slow, ``>= high`` congested."""
    if occupancy < low:
        return SMOOTH
    if occupancy < high:
        return SLOW
    return CONGESTED


# ---------------------------------------------------------------------------
# Event / sample / class helpers
# ---------------------------------------------------------------------------


def _get_field(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(key, default)
    return getattr(item, key, default)


def _event_list(events: Any) -> list[Any]:
    if events is None:
        return []
    if isinstance(events, Mapping) or hasattr(events, "timestamp"):
        return [events]
    return list(events)


def _event_timestamp(event: Any) -> float | None:
    raw = _get_field(event, "timestamp", None)
    if raw is None:
        return None
    try:
        timestamp = float(raw)
    except (TypeError, ValueError):
        return None
    return timestamp if math.isfinite(timestamp) else None


def _event_class(event: Any) -> str:
    raw = _get_field(event, "class_name", None)
    if raw is None:
        return "unknown"
    text = str(raw)
    return text if text else "unknown"


def _event_line(event: Any) -> str:
    raw = _get_field(event, "line_name", None)
    if raw is None:
        return "unknown"
    text = str(raw)
    return text if text else "unknown"


def _event_direction(event: Any) -> str:
    raw = _get_field(event, "direction", None)
    if raw is None:
        return ""
    return str(raw).strip().lower()


def _normalize_samples(samples: Any) -> list[tuple[float, float]]:
    """Keep finite ``(timestamp, ratio)`` pairs; silently drop malformed ones."""
    result: list[tuple[float, float]] = []
    if samples is None:
        return result
    for item in samples:
        try:
            timestamp_raw, ratio_raw = item
        except (TypeError, ValueError):
            continue
        try:
            timestamp = float(timestamp_raw)
            ratio = float(ratio_raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(timestamp) and math.isfinite(ratio):
            result.append((timestamp, ratio))
    return result


def _class_order(class_names: Any, class_labels: Any, events: Sequence[Any]) -> list[str]:
    """Ordered configured classes followed by event-only classes."""
    ordered: list[str] = []

    def add(name: Any) -> None:
        text = str(name)
        if text and text not in ordered:
            ordered.append(text)

    if class_names is not None:
        if isinstance(class_names, str):
            add(class_names)
        else:
            try:
                for name in class_names:
                    add(name)
            except TypeError:
                pass
    if class_labels is not None:
        if isinstance(class_labels, Mapping):
            for name in class_labels.keys():
                add(name)
        elif not isinstance(class_labels, (str, bytes)):
            try:
                for name in class_labels:
                    add(name)
            except TypeError:
                pass
    for event in events:
        add(_event_class(event))
    return ordered


def _label_map(class_labels: Any) -> dict[str, str]:
    if isinstance(class_labels, Mapping):
        return {str(key): str(value) for key, value in class_labels.items()}
    return {}


def _label_or(value: Any, fallback: str) -> str:
    text = "" if value is None else str(value).strip()
    return text or fallback


# ---------------------------------------------------------------------------
# OccupancyMeter
# ---------------------------------------------------------------------------


def _looks_like_point(value: Any) -> bool:
    if isinstance(value, (str, bytes, Mapping)):
        return False
    try:
        if len(value) != 2:
            return False
        float(value[0])
        float(value[1])
    except (TypeError, ValueError):
        return False
    return True


def _coerce_polygon(item: Any) -> list[Point]:
    """Return one polygon as normalized points from Zone-like input."""
    if isinstance(item, Mapping):
        raw_points = item.get("points")
    elif hasattr(item, "points"):
        raw_points = item.points
    else:
        raw_points = item
    if raw_points is None:
        raise ValueError(f"ROI zone requires points, got {item!r}")
    try:
        points = list(raw_points)
    except TypeError as exc:
        raise ValueError(f"ROI zone points must be a sequence, got {item!r}") from exc
    if len(points) < 3:
        raise ValueError(f"ROI zone requires at least 3 points, got {len(points)}")
    return [
        _normalized_point(point, f"roi.points[{index}]")
        for index, point in enumerate(points)
    ]


def _coerce_zones(zones: Any) -> list[list[Point]]:
    """Normalize the ``zones`` argument into polygons of normalized points."""
    if zones is None:
        return []
    if isinstance(zones, Mapping) or hasattr(zones, "points"):
        raw_items = [zones]
    elif isinstance(zones, (list, tuple)) and zones and _looks_like_point(zones[0]):
        # A single polygon supplied as a sequence of points.
        raw_items = [zones]
    else:
        try:
            raw_items = list(zones)
        except TypeError:
            raw_items = [zones]
    return [_coerce_polygon(item) for item in raw_items]


def _fill_polygon_mask(mask: np.ndarray, polygon: Sequence[Point]) -> None:
    """Rasterize a normalized polygon onto the full-frame ``mask``.

    Polygon coordinates are normalized (0..1), so they map to the mask by
    multiplying with the mask dimensions (not with the pixel->mask scale).
    Mask pixels whose centres fall inside the polygon are set to 255.
    """
    height, width = mask.shape
    points = [(x * width, y * height) for x, y in polygon]
    ys = [point[1] for point in points]
    if not ys:
        return
    y_lo = max(0, int(math.floor(min(ys) - 0.5)))
    y_hi = min(height - 1, int(math.ceil(max(ys) - 0.5)))
    vertex_count = len(points)
    for row in range(y_lo, y_hi + 1):
        y_centre = row + 0.5
        intersections: list[float] = []
        for index in range(vertex_count):
            x1, y1 = points[index]
            x2, y2 = points[(index + 1) % vertex_count]
            # Half-open in y: vertices are handled exactly once (even-odd).
            if (y1 <= y_centre < y2) or (y2 <= y_centre < y1):
                intersections.append(
                    x1 + (y_centre - y1) * (x2 - x1) / (y2 - y1)
                )
        if len(intersections) < 2:
            continue
        intersections.sort()
        for pair in range(0, len(intersections) - 1, 2):
            left = intersections[pair]
            right = intersections[pair + 1]
            if right < left:
                left, right = right, left
            col_start = max(0, math.ceil(left - 0.5))
            col_end = min(width, math.ceil(right - 0.5))
            if col_end > col_start:
                mask[row, col_start:col_end] = 255


def _fill_box_mask(
    mask: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> None:
    """Mark mask pixels whose centre lies in ``[x1, x2) x [y1, y2)``."""
    height, width = mask.shape
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    col_start = math.ceil(x1 - 0.5)
    col_end = math.ceil(x2 - 0.5)
    row_start = math.ceil(y1 - 0.5)
    row_end = math.ceil(y2 - 0.5)
    col_start = max(0, min(width, col_start))
    col_end = max(0, min(width, col_end))
    row_start = max(0, min(height, row_start))
    row_end = max(0, min(height, row_end))
    if col_end > col_start and row_end > row_start:
        mask[row_start:row_end, col_start:col_end] = 255


class OccupancyMeter:
    """2D detection-box union occupancy inside an optional ROI.

    The ratio is ``|union(boxes) & ROI| / |ROI|`` where areas are measured on
    a downscaled binary mask (scale ``scale``).  When no ROI is configured the
    denominator is the full frame mask.  ``update`` returns a float in
    ``[0.0, 1.0]``.  If the configured ROI is so small that it covers no mask
    pixel at the chosen scale, the result is ``0.0``.
    """

    def __init__(
        self,
        width: float,
        height: float,
        zones: Sequence[Any] = (),
        scale: float = 0.25,
    ) -> None:
        w = _finite_float(width, "width")
        h = _finite_float(height, "height")
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"frame size must be positive, got {width!r}x{height!r}")
        factor = _finite_float(scale, "scale")
        if factor <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale!r}")

        self.width: float = int(w) if w.is_integer() else w
        self.height: float = int(h) if h.is_integer() else h
        self.scale = factor

        # Mask resolution (always at least one pixel in each dimension).
        self._mask_width = max(1, int(round(w * factor)))
        self._mask_height = max(1, int(round(h * factor)))
        self._scale_x = self._mask_width / w
        self._scale_y = self._mask_height / h

        polygons = _coerce_zones(zones)
        self._roi_mask: np.ndarray | None = None
        self._roi_area_px = self._mask_width * self._mask_height
        if polygons:
            roi_mask = np.zeros((self._mask_height, self._mask_width), dtype=np.uint8)
            for polygon in polygons:
                _fill_polygon_mask(roi_mask, polygon)
            self._roi_mask = roi_mask
            self._roi_area_px = int(np.count_nonzero(roi_mask))
        # Reusable temporary mask for the union of detection boxes.  It is
        # cleared on every update, so no per-frame mask is allocated.
        self._union_mask = np.zeros(
            (self._mask_height, self._mask_width), dtype=np.uint8
        )

    @property
    def has_roi(self) -> bool:
        return self._roi_mask is not None

    @property
    def mask_shape(self) -> tuple[int, int]:
        """``(height, width)`` of the internal masks."""
        return (self._mask_height, self._mask_width)

    def update(self, detections: Sequence[Any]) -> float:
        """Return the occupied fraction of the ROI (or full frame) in 0..1."""
        mask = self._union_mask
        mask.fill(0)

        if detections:
            for detection in detections:
                try:
                    x1, y1, x2, y2 = (float(value) for value in detection.xyxy)
                except (AttributeError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"detection has invalid xyxy: {getattr(detection, 'xyxy', None)!r}"
                    ) from exc
                if not (
                    math.isfinite(x1)
                    and math.isfinite(y1)
                    and math.isfinite(x2)
                    and math.isfinite(y2)
                ):
                    continue
                _fill_box_mask(
                    mask,
                    x1 * self._scale_x,
                    y1 * self._scale_y,
                    x2 * self._scale_x,
                    y2 * self._scale_y,
                )

        if self._roi_mask is not None:
            if self._roi_area_px <= 0:
                return 0.0
            # In-place intersection keeps the reusable buffer allocation-free.
            np.bitwise_and(mask, self._roi_mask, out=mask)
            occupied = int(np.count_nonzero(mask))
            return float(min(1.0, max(0.0, occupied / self._roi_area_px)))

        occupied = int(np.count_nonzero(mask))
        total = self._mask_width * self._mask_height
        return float(min(1.0, max(0.0, occupied / total)))


# ---------------------------------------------------------------------------
# Window construction
# ---------------------------------------------------------------------------


def build_windows(
    events: Sequence[Any],
    duration_sec: float,
    window_sec: float,
    occupancy_samples: Sequence[Sequence[float]],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    class_labels: Mapping[str, str] | Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate events and occupancy samples into fixed time windows.

    Returns a list of window dicts with ``index``, ``start_sec``, ``end_sec``,
    ``count``, ``flow_per_min``, ``occupancy_mean``, ``level``, ``level_label``
    and the extra per-class breakdown ``by_class`` (all classes from
    ``class_labels`` plus any event classes, zero-filled in configured order).
    Returns ``[]`` when ``duration_sec`` is 0.  See the module docstring for
    boundary and flow semantics.
    """
    duration = _normalize_duration(duration_sec)
    width = _normalize_window_sec(window_sec)
    low, high = _normalize_thresholds(thresholds)
    event_list = _event_list(events)
    samples = _normalize_samples(occupancy_samples)
    classes = _class_order([], class_labels, event_list)

    if duration <= 0.0:
        return []

    window_count = max(1, int(math.ceil(duration / width - _WINDOW_EPS)))
    windows: list[dict[str, Any]] = []
    for index in range(window_count):
        start = index * width
        end = min((index + 1) * width, duration)
        actual = end - start
        if actual <= 0.0:
            continue

        count = 0
        by_class: dict[str, int] = {name: 0 for name in classes}
        for event in event_list:
            timestamp = _event_timestamp(event)
            if timestamp is None or not (start <= timestamp < end):
                continue
            count += 1
            class_name = _event_class(event)
            by_class[class_name] = by_class.get(class_name, 0) + 1

        ratios = [ratio for timestamp, ratio in samples if start <= timestamp < end]
        occupancy_mean = float(sum(ratios) / len(ratios)) if ratios else 0.0
        level = _classify(occupancy_mean, low, high)
        windows.append(
            {
                "index": index,
                "start_sec": float(start),
                "end_sec": float(end),
                "count": int(count),
                "flow_per_min": float(count * 60.0 / actual),
                "occupancy_mean": occupancy_mean,
                "level": level,
                "level_label": LEVEL_LABELS[level],
                "by_class": by_class,
            }
        )
    return windows


# ---------------------------------------------------------------------------
# Summary construction
# ---------------------------------------------------------------------------


def _sample_rows(samples: Sequence[tuple[float, float]]) -> list[list[float]]:
    """Downsample + round occupancy samples (max 5000 points, keep last)."""
    selected = list(samples)
    if len(selected) > _MAX_SAMPLE_POINTS:
        step = int(math.ceil(len(selected) / _MAX_SAMPLE_POINTS))
        selected = selected[::step]
        if selected and samples and selected[-1][0] < samples[-1][0]:
            selected = list(selected) + [samples[-1]]
    return [[round(float(t), 4), round(float(r), 6)] for t, r in selected]


def _parse_line_meta(line_meta: Any) -> dict[str, dict[str, str]]:
    """Return an ordered mapping name -> {forward_label, backward_label}."""
    if line_meta is None:
        return {}
    if isinstance(line_meta, (str, bytes, Mapping)) or (
        not isinstance(line_meta, (list, tuple, set)) and hasattr(line_meta, "name")
    ):
        raw_items: list[Any] = [line_meta]
    else:
        raw_items = list(line_meta)
    definitions: dict[str, dict[str, str]] = {}
    for item in raw_items:
        if isinstance(item, str):
            name = item.strip()
            forward = backward = None
        else:
            name_raw = _get_field(item, "name", None)
            name = "" if name_raw is None else str(name_raw).strip()
            forward = _get_field(item, "forward_label", None)
            backward = _get_field(item, "backward_label", None)
        if not name:
            raise ValueError(f"line_meta entries require a non-empty name, got {item!r}")
        if name in definitions:
            continue
        definitions[name] = {
            "forward_label": _label_or(forward, DEFAULT_FORWARD_LABEL),
            "backward_label": _label_or(backward, DEFAULT_BACKWARD_LABEL),
        }
    return definitions


def _normalize_window(window: Any, low: float, high: float) -> dict[str, Any]:
    """Copy a window dict, guarantee the contract fields, recompute its level."""
    if not isinstance(window, Mapping):
        raise TypeError(f"windows entries must be mappings, got {window!r}")
    normalized: dict[str, Any] = {
        str(key): _json_safe(value) for key, value in window.items()
    }
    index = _as_int(normalized.get("index", 0), 0)
    start = _as_float(normalized.get("start_sec", 0.0), 0.0)
    end = _as_float(normalized.get("end_sec", 0.0), 0.0)
    count = _as_int(normalized.get("count", 0), 0)
    occupancy_mean = _as_float(normalized.get("occupancy_mean", 0.0), 0.0)
    if normalized.get("flow_per_min") is not None:
        flow = _as_float(normalized.get("flow_per_min"), 0.0)
    else:
        flow = (count * 60.0 / (end - start)) if end > start else 0.0
    level = _classify(occupancy_mean, low, high)
    normalized.update(
        {
            "index": index,
            "start_sec": start,
            "end_sec": end,
            "count": count,
            "flow_per_min": float(flow),
            "occupancy_mean": occupancy_mean,
            "level": level,
            "level_label": LEVEL_LABELS[level],
        }
    )
    return normalized


def build_summary(
    *,
    events: Sequence[Any],
    windows: Sequence[Mapping[str, Any]] | None,
    occupancy_samples: Sequence[Sequence[float]],
    video_meta: Mapping[str, Any] | None,
    run_meta: Mapping[str, Any] | None,
    line_meta: Sequence[Any] | None,
    class_names: Sequence[str] | None,
    class_labels: Mapping[str, str] | None,
    duration_sec: float,
    thresholds: Sequence[float] | None,
    window_sec: float | None,
    roi_enabled: bool,
    min_track_hits: int | None = None,
    count_once_per_line: bool | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Summary JSON dict described in ``docs/design.md`` section 6.

    All design keyword arguments are required.  ``min_track_hits`` and
    ``count_once_per_line`` are optional explicit values for the ``counting``
    section (defaults 3 / True); they are never inferred from metadata.  The
    optional ``extra`` mapping is merged at the top level after the standard
    sections (used by the pipeline for ``artifacts``).  See the module
    docstring for the exact numerical conventions and the input requirements.
    """
    duration = _normalize_duration(duration_sec)
    low, high = _normalize_thresholds(thresholds)
    default_window = _normalize_window_sec(window_sec)

    event_list = _event_list(events)
    samples = _normalize_samples(occupancy_samples)
    video_in: Mapping[str, Any] = video_meta if isinstance(video_meta, Mapping) else {}
    run_in: Mapping[str, Any] = run_meta if isinstance(run_meta, Mapping) else {}

    # -- counting configuration -----------------------------------------
    if min_track_hits is None:
        hits_limit = DEFAULT_MIN_TRACK_HITS
    else:
        try:
            hits_limit = int(min_track_hits)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"min_track_hits must be an integer >= 1, got {min_track_hits!r}"
            ) from exc
        if hits_limit < 1:
            raise ValueError(f"min_track_hits must be >= 1, got {min_track_hits!r}")
    count_once = (
        DEFAULT_COUNT_ONCE_PER_LINE
        if count_once_per_line is None
        else _as_bool(count_once_per_line, DEFAULT_COUNT_ONCE_PER_LINE)
    )

    # -- classes and lines ----------------------------------------------
    class_names_list = _class_order(class_names, class_labels, event_list)
    labels_map = _label_map(class_labels)
    class_labels_out = {
        name: labels_map.get(name, name) for name in class_names_list
    }

    line_defs = _parse_line_meta(line_meta)
    for event in event_list:
        line_name = _event_line(event)
        if line_name not in line_defs:
            line_defs[line_name] = {
                "forward_label": DEFAULT_FORWARD_LABEL,
                "backward_label": DEFAULT_BACKWARD_LABEL,
            }

    # -- counts ----------------------------------------------------------
    by_class: dict[str, int] = {name: 0 for name in class_names_list}
    by_direction: dict[str, int] = {"forward": 0, "backward": 0}
    by_line: dict[str, dict[str, Any]] = {
        name: {
            "total": 0,
            "forward": 0,
            "backward": 0,
            "forward_label": info["forward_label"],
            "backward_label": info["backward_label"],
            "by_class": {cls: 0 for cls in class_names_list},
            "by_class_direction": {
                cls: {"forward": 0, "backward": 0} for cls in class_names_list
            },
        }
        for name, info in line_defs.items()
    }

    for event in event_list:
        class_name = _event_class(event)
        line_name = _event_line(event)
        direction = _event_direction(event)
        by_class[class_name] = by_class.get(class_name, 0) + 1
        stats = by_line[line_name]
        stats["total"] += 1
        stats["by_class"][class_name] = stats["by_class"].get(class_name, 0) + 1
        if direction in ("forward", "backward"):
            by_direction[direction] += 1
            stats[direction] += 1
            stats["by_class_direction"][class_name][direction] += 1

    total = len(event_list)
    counts: dict[str, Any] = {
        "total": int(total),
        "by_class": by_class,
        "class_labels": class_labels_out,
        "by_direction": by_direction,
        "by_line": by_line,
    }

    # -- windows ---------------------------------------------------------
    if windows is None:
        raw_windows: list[Mapping[str, Any]] = build_windows(
            events=event_list,
            duration_sec=duration,
            window_sec=default_window,
            occupancy_samples=samples,
            thresholds=(low, high),
            class_labels=class_labels,
        )
    elif isinstance(windows, Mapping):
        raw_windows = [windows]
    else:
        raw_windows = list(windows)
    normalized_windows = [_normalize_window(window, low, high) for window in raw_windows]

    # -- flow ------------------------------------------------------------
    avg_per_min = (total * 60.0 / duration) if duration > 0.0 else 0.0
    peak_window: dict[str, Any] | None = None
    peak_per_min = 0.0
    if normalized_windows:
        best_count = max(window["count"] for window in normalized_windows)
        candidates = [
            window for window in normalized_windows if window["count"] == best_count
        ]
        best = min(
            candidates, key=lambda window: (window["start_sec"], window["index"])
        )
        peak_window = copy.deepcopy(best)
        peak_per_min = float(best["flow_per_min"])

    # -- occupancy and congestion ---------------------------------------
    valid_samples = [
        (timestamp, ratio)
        for timestamp, ratio in samples
        if 0.0 <= timestamp <= duration
    ]
    if valid_samples:
        ratios = [ratio for _timestamp, ratio in valid_samples]
        occupancy_mean = float(sum(ratios) / len(ratios))
        occupancy_peak = float(max(ratios))
    else:
        occupancy_mean = 0.0
        occupancy_peak = 0.0

    seconds_above_low = 0.0
    for window in normalized_windows:
        if window["occupancy_mean"] >= low:
            seconds_above_low += max(0.0, window["end_sec"] - window["start_sec"])

    level_counts: dict[str, int] = {SMOOTH: 0, SLOW: 0, CONGESTED: 0}
    for window in normalized_windows:
        level_counts[window["level"]] = level_counts.get(window["level"], 0) + 1
    overall = _classify(occupancy_mean, low, high)

    occupancy: dict[str, Any] = {
        "mean": occupancy_mean,
        "peak": occupancy_peak,
        "unit": "ratio",
        "thresholds": [float(low), float(high)],
        "seconds_above_low": float(seconds_above_low),
        "method": "bbox-union-area-ratio",
        "samples": _sample_rows(valid_samples),
    }

    congestion: dict[str, Any] = {
        "levels": level_counts,
        "labels": dict(LEVEL_LABELS),
        "overall": overall,
        "overall_label": LEVEL_LABELS[overall],
        "windows": copy.deepcopy(normalized_windows),
    }

    # -- video / run metadata -------------------------------------------
    video: dict[str, Any] = {
        "path": _as_str(video_in.get("path", ""), ""),
        "width": _as_int(video_in.get("width", 0), 0),
        "height": _as_int(video_in.get("height", 0), 0),
        "fps": _as_float(video_in.get("fps", 0.0), 0.0),
        "frame_count": _as_int(video_in.get("frame_count", 0), 0),
        "duration_sec": float(duration),
    }
    for key, value in video_in.items():
        key_text = str(key)
        if key_text not in video:
            video[key_text] = _json_safe(value)

    run: dict[str, Any] = {
        "model": _as_str(run_in.get("model", ""), ""),
        "tracker": _as_str(run_in.get("tracker", ""), ""),
        "conf": _as_float(run_in.get("conf", 0.0), 0.0),
        "iou": _as_float(run_in.get("iou", 0.0), 0.0),
        "imgsz": _as_int(run_in.get("imgsz", 0), 0),
        "device": _as_str(run_in.get("device", ""), ""),
        "created_at": _as_str(run_in.get("created_at", ""), ""),
        "processing_sec": _as_float(run_in.get("processing_sec", 0.0), 0.0),
        "processing_fps": _as_float(run_in.get("processing_fps", 0.0), 0.0),
        "frames_processed": _as_int(run_in.get("frames_processed", 0), 0),
    }
    for key, value in run_in.items():
        key_text = str(key)
        if key_text not in run:
            run[key_text] = _json_safe(value)

    first_line = next(iter(line_defs.items()), None)
    forward_label = first_line[1]["forward_label"] if first_line else DEFAULT_FORWARD_LABEL
    backward_label = (
        first_line[1]["backward_label"] if first_line else DEFAULT_BACKWARD_LABEL
    )
    counting: dict[str, Any] = {
        "roi_enabled": bool(roi_enabled),
        "min_track_hits": int(hits_limit),
        "count_once_per_line": bool(count_once),
        "forward_label": forward_label,
        "backward_label": backward_label,
    }

    summary: dict[str, Any] = {
        "schema_version": 1,
        "video": video,
        "run": run,
        "counting": counting,
        "counts": counts,
        "flow": {
            "avg_per_min": float(avg_per_min),
            "peak_per_min": float(peak_per_min),
            "peak_window": peak_window,
        },
        "occupancy": occupancy,
        "congestion": congestion,
        "windows": copy.deepcopy(normalized_windows),
    }

    if extra is not None:
        if not isinstance(extra, Mapping):
            raise TypeError(f"extra must be a mapping or None, got {type(extra).__name__}")
        for key, value in extra.items():
            summary[str(key)] = _json_safe(value)

    return summary
