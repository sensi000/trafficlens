"""Virtual counting-line crossing geometry for TrafficLens.

This module implements the counting interface of ``docs/design.md`` section 5.

Coordinate conventions
----------------------
* ``CountingLine`` and ``Zone`` geometry is configured in *normalized* image
  coordinates (0..1, origin at the top-left corner).  It is converted to
  pixels with the frame width/height inside the geometry helpers.
* ``Detection.xyxy``, every ``*_px`` value and event point are in pixels.
* The vehicle anchor is the bottom-centre of its bounding box,
  ``((x1 + x2) / 2, y2)``.

Crossing semantics
------------------
* The signed side of a point is ``cross(end - start, point - start)``.  A
  crossing is a sign change between two observations of the same track:
  negative -> positive is ``"forward"`` and positive -> negative is
  ``"backward"``.  The display labels come from the counting line
  (``forward_label`` / ``backward_label``).
* The crossing point is the sub-pixel intersection of the anchor movement
  segment with the counting line.  It must lie on the *finite* counting line
  (endpoints included with a tiny tolerance, ~1e-9 of the line length) and,
  when ROI zones are configured, inside (or on the boundary of) at least one
  ROI polygon.
* A track's first observation only seeds its state and never counts.  A track
  must have accumulated at least ``min_track_hits`` observations before it is
  allowed to produce an event; a crossing that happens earlier is not
  counted (the track's side is still updated, so a later crossing can count).
* With ``count_once_per_line=True`` the pair ``(track_id, line.name)`` counts
  at most once.  With ``count_once_per_line=False`` a track may cross the same
  line repeatedly, in either direction, and every crossing counts.
* Missing frames do not change state.  When a track reappears, the virtual
  movement segment runs from its last known anchor to the new anchor (the gap
  is treated as one straight move from the last known position).  The track is
  evaluated normally, so a track that reappears on the other side of the line
  after a gap is counted at the first frame it is seen again, using the
  sub-pixel intersection of that virtual segment with the line.  Track ids are
  assumed never to be reused, so state is kept for the whole run.
* An anchor exactly on the line is "on the line" (side 0).  It does not count
  immediately: the side of the last off-line observation is remembered and
  the crossing is attributed to the frame where the track leaves the line on
  the other side (the intersection point is the last on-line anchor).
* If a ``track_id`` appears more than once in one ``update`` call, only the
  first observation is used; later duplicates are ignored.  This keeps hit
  counting at one per frame and prevents phantom crossings.  Distinct track
  ids are processed independently, so the result does not depend on the order
  of the detections.

Only the standard library is used here; ROI point-in-polygon tests are a
self-contained ray-casting implementation (verified against
``cv2.pointPolygonTest`` in the test-suite).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "Detection",
    "CountingLine",
    "Zone",
    "CrossingEvent",
    "LineCrossingCounter",
]

DEFAULT_FORWARD_LABEL = "正向"
DEFAULT_BACKWARD_LABEL = "反向"

#: Perpendicular distance (pixels) below which a point counts as "on" a line.
_ON_LINE_EPS_PX = 1e-9
#: Dimensionless tolerance on the counting-line parameter u (0..1).
_LINE_PARAM_EPS = 1e-9
#: Dimensionless tolerance on the movement parameter t (0..1).
_MOVE_PARAM_EPS = 1e-9
#: Absolute tolerance for the segment/segment determinant (pixel**2).
_DENOM_EPS = 1e-12
#: Absolute tolerance (pixels) used when classifying ROI boundary points.
_BOUNDARY_EPS_PX = 1e-9

Point = tuple[float, float]


# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------


def _finite_float(value: Any, field_name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return number


def _pair(value: Any, field_name: str) -> Point:
    try:
        first, second = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be an (x, y) pair, got {value!r}") from exc
    return (_finite_float(first, f"{field_name}[0]"), _finite_float(second, f"{field_name}[1]"))


def _normalized_point(value: Any, field_name: str) -> Point:
    point = _pair(value, field_name)
    x, y = point
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"{field_name} must be normalized to [0, 1], got {value!r}")
    return point


def _frame_size(width: Any, height: Any) -> Point:
    w = _finite_float(width, "width")
    h = _finite_float(height, "height")
    if w <= 0.0 or h <= 0.0:
        raise ValueError(f"frame size must be positive, got {width!r}x{height!r}")
    return (w, h)


def _require_name(value: Any, field_name: str) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must not be empty")
    return text


def _label(value: Any, fallback: str) -> str:
    text = "" if value is None else str(value).strip()
    return text or fallback


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _point_on_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
    eps: float = _BOUNDARY_EPS_PX,
) -> bool:
    """True when (px, py) lies on the closed segment (ax, ay)-(bx, by)."""
    dx = bx - ax
    dy = by - ay
    length = math.hypot(dx, dy)
    if length <= eps:
        return math.hypot(px - ax, py - ay) <= eps
    # Perpendicular distance from the point to the infinite edge line.
    if abs(dx * (py - ay) - dy * (px - ax)) > eps * length:
        return False
    # Projection must fall between the two endpoints.
    dot = (px - ax) * dx + (py - ay) * dy
    return -eps * length <= dot <= length * length + eps * length


def point_in_polygon(
    point: Any,
    polygon: Sequence[Any],
    *,
    include_boundary: bool = True,
    eps: float = _BOUNDARY_EPS_PX,
) -> bool:
    """Robust even-odd ray-casting point-in-polygon test.

    Works for convex, concave and self-intersecting polygons (even-odd rule).
    Points on an edge or vertex are considered inside when
    ``include_boundary`` is true.  All coordinates are pixels.
    """
    px, py = _pair(point, "point")
    vertices = [_pair(vertex, "polygon vertex") for vertex in polygon]
    count = len(vertices)
    if count < 3:
        return False

    inside = False
    for index in range(count):
        ax, ay = vertices[index]
        bx, by = vertices[(index + 1) % count]
        if include_boundary and _point_on_segment(px, py, ax, ay, bx, by, eps):
            return True
        # Standard half-open ray casting towards +x.
        if (ay > py) != (by > py):
            x_intersection = ax + (py - ay) * (bx - ax) / (by - ay)
            if px < x_intersection:
                inside = not inside
    return inside


# ---------------------------------------------------------------------------
# Public data types
# ---------------------------------------------------------------------------


@dataclass
class Detection:
    """One tracked detection in pixel coordinates."""

    track_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]  # pixel coordinates

    def __post_init__(self) -> None:
        self.track_id = int(self.track_id)
        self.class_name = str(self.class_name)
        self.confidence = float(self.confidence)
        try:
            x1, y1, x2, y2 = (float(value) for value in self.xyxy)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"xyxy must contain 4 numbers, got {self.xyxy!r}") from exc
        self.xyxy = (x1, y1, x2, y2)

    @property
    def anchor(self) -> tuple[float, float]:
        """Bottom-centre of the box: ``((x1 + x2) / 2, y2)``."""
        x1, _y1, x2, y2 = self.xyxy
        return ((x1 + x2) / 2.0, y2)


class CountingLine:
    """A finite counting line stored in normalized image coordinates."""

    def __init__(
        self,
        name: str,
        start: Sequence[float],
        end: Sequence[float],
        forward_label: str = DEFAULT_FORWARD_LABEL,
        backward_label: str = DEFAULT_BACKWARD_LABEL,
    ) -> None:
        self.name = _require_name(name, "counting line name")
        self.start = _normalized_point(start, f"line[{self.name}].start")
        self.end = _normalized_point(end, f"line[{self.name}].end")
        if math.hypot(self.end[0] - self.start[0], self.end[1] - self.start[1]) <= 1e-12:
            raise ValueError(f"line[{self.name}] start and end must differ")
        self.forward_label = _label(forward_label, DEFAULT_FORWARD_LABEL)
        self.backward_label = _label(backward_label, DEFAULT_BACKWARD_LABEL)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"CountingLine(name={self.name!r}, start={self.start!r}, end={self.end!r}, "
            f"forward_label={self.forward_label!r}, backward_label={self.backward_label!r})"
        )

    def to_pixel(self, width: float, height: float) -> tuple[Point, Point]:
        """Return ``(start_px, end_px)`` for the given frame size."""
        w, h = _frame_size(width, height)
        return (
            (self.start[0] * w, self.start[1] * h),
            (self.end[0] * w, self.end[1] * h),
        )

    def signed_side(self, point_px: Sequence[float], width: float, height: float) -> float:
        """``cross(end - start, point - start)`` in pixel coordinates."""
        (start_x, start_y), (end_x, end_y) = self.to_pixel(width, height)
        point_x, point_y = _pair(point_px, "point_px")
        return (end_x - start_x) * (point_y - start_y) - (end_y - start_y) * (
            point_x - start_x
        )

    def side_sign(self, point_px: Sequence[float], width: float, height: float) -> int:
        """Return -1, 0 or +1 for the side of ``point_px``.

        ``0`` means the point is within ~1e-9 pixels of the infinite line
        (used to make "anchor exactly on the line" behaviour robust against
        floating point noise).
        """
        (start_x, start_y), (end_x, end_y) = self.to_pixel(width, height)
        point_x, point_y = _pair(point_px, "point_px")
        side = (end_x - start_x) * (point_y - start_y) - (end_y - start_y) * (
            point_x - start_x
        )
        length = math.hypot(end_x - start_x, end_y - start_y)
        tolerance = _ON_LINE_EPS_PX * max(length, 1.0)
        if side > tolerance:
            return 1
        if side < -tolerance:
            return -1
        return 0

    def intersection(
        self,
        prev_px: Sequence[float],
        curr_px: Sequence[float],
        width: float,
        height: float,
        *,
        line_eps: float = _LINE_PARAM_EPS,
        move_eps: float = _MOVE_PARAM_EPS,
    ) -> Point | None:
        """Sub-pixel intersection of segment ``prev_px -> curr_px`` with the line.

        Returns ``None`` when the movement segment is parallel to the line or
        when the intersection falls outside the finite counting line (with a
        small tolerance on the endpoints) or outside the movement segment.
        The returned point is clamped onto the finite line.
        """
        (start_x, start_y), (end_x, end_y) = self.to_pixel(width, height)
        prev_x, prev_y = _pair(prev_px, "prev_px")
        curr_x, curr_y = _pair(curr_px, "curr_px")

        move_x = curr_x - prev_x
        move_y = curr_y - prev_y
        line_x = end_x - start_x
        line_y = end_y - start_y
        denominator = move_x * line_y - move_y * line_x
        if abs(denominator) <= _DENOM_EPS:
            return None  # parallel (or degenerate movement)
        offset_x = start_x - prev_x
        offset_y = start_y - prev_y
        t = (offset_x * line_y - offset_y * line_x) / denominator
        u = (offset_x * move_y - offset_y * move_x) / denominator
        if t < -move_eps or t > 1.0 + move_eps:
            return None
        if u < -line_eps or u > 1.0 + line_eps:
            return None
        u_clamped = 0.0 if u < 0.0 else (1.0 if u > 1.0 else u)
        return (start_x + u_clamped * line_x, start_y + u_clamped * line_y)


class Zone:
    """A polygonal ROI stored in normalized image coordinates."""

    def __init__(self, name: str, points: Sequence[Sequence[float]]) -> None:
        self.name = _require_name(name, "ROI zone name")
        try:
            raw_points = list(points)
        except TypeError as exc:
            raise ValueError(f"zone[{self.name}] points must be a sequence") from exc
        if len(raw_points) < 3:
            raise ValueError(
                f"zone[{self.name}] requires at least 3 points, got {len(raw_points)}"
            )
        self.points = [
            _normalized_point(point, f"zone[{self.name}].points[{index}]")
            for index, point in enumerate(raw_points)
        ]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Zone(name={self.name!r}, points={self.points!r})"

    def to_pixel(self, width: float, height: float) -> list[Point]:
        """Return the polygon vertices in pixel coordinates."""
        w, h = _frame_size(width, height)
        return [(x * w, y * h) for x, y in self.points]

    def contains(self, point_px: Sequence[float], width: float, height: float) -> bool:
        """True when ``point_px`` is inside or on the boundary of the zone."""
        w, h = _frame_size(width, height)
        point = _pair(point_px, "point_px")
        return point_in_polygon(point, self.to_pixel(w, h), include_boundary=True)


@dataclass
class CrossingEvent:
    """One counted line crossing."""

    track_id: int
    class_name: str
    confidence: float
    line_name: str
    direction: str  # "forward" | "backward"
    direction_label: str
    frame_index: int
    timestamp: float
    point_px: tuple[float, float]
    point_norm: tuple[float, float]
    bbox: tuple[float, float, float, float]
    hits: int

    def to_dict(self) -> dict[str, Any]:
        """Plain JSON-serializable dict (Python floats/ints/strings/lists only)."""
        return {
            "track_id": int(self.track_id),
            "class_name": str(self.class_name),
            "confidence": float(self.confidence),
            "line_name": str(self.line_name),
            "direction": str(self.direction),
            "direction_label": str(self.direction_label),
            "frame_index": int(self.frame_index),
            "timestamp": float(self.timestamp),
            "point_px": [float(self.point_px[0]), float(self.point_px[1])],
            "point_norm": [float(self.point_norm[0]), float(self.point_norm[1])],
            "bbox": [float(value) for value in self.bbox],
            "hits": int(self.hits),
        }


# ---------------------------------------------------------------------------
# Coercion helpers (accept config objects as a convenience)
# ---------------------------------------------------------------------------


def _coerce_line(value: Any) -> CountingLine:
    """Accept a :class:`CountingLine`, a LineConfig-like object or a mapping."""
    if isinstance(value, CountingLine):
        return value
    if isinstance(value, Mapping):
        try:
            name = value["name"]
            start = value["start"]
            end = value["end"]
        except KeyError as exc:
            raise TypeError(
                f"line mapping requires name/start/end, got {value!r}"
            ) from exc
        return CountingLine(
            name,
            start,
            end,
            value.get("forward_label", DEFAULT_FORWARD_LABEL),
            value.get("backward_label", DEFAULT_BACKWARD_LABEL),
        )
    if all(hasattr(value, attr) for attr in ("name", "start", "end")):
        return CountingLine(
            value.name,
            value.start,
            value.end,
            getattr(value, "forward_label", DEFAULT_FORWARD_LABEL),
            getattr(value, "backward_label", DEFAULT_BACKWARD_LABEL),
        )
    raise TypeError(f"unsupported counting line: {value!r}")


def _looks_like_point(value: Any) -> bool:
    """True for a 2-element numeric sequence (used to detect a bare polygon)."""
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


def _coerce_zone(value: Any, default_name: str = "roi") -> Zone:
    """Accept a :class:`Zone`, a PolygonConfig-like object, a mapping or points."""
    if isinstance(value, Zone):
        return value
    if isinstance(value, Mapping):
        points = value.get("points")
        if points is None:
            raise TypeError(f"zone mapping requires 'points', got {value!r}")
        name = value.get("name") or default_name
        return Zone(name, points)
    if hasattr(value, "points"):
        name = getattr(value, "name", None) or default_name
        return Zone(name, value.points)
    if isinstance(value, (list, tuple)):
        return Zone(default_name, value)
    raise TypeError(f"unsupported ROI zone: {value!r}")


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------


@dataclass
class _TrackState:
    hits: int
    last_anchor: tuple[float, float]
    #: Last *non-zero* side sign per line name (0 = no off-line observation yet).
    last_signs: dict[str, int] = field(default_factory=dict)
    #: Line names already counted for this track (only consulted with count_once).
    counted: set[str] = field(default_factory=set)


class LineCrossingCounter:
    """Stateful virtual line-crossing counter.

    Parameters
    ----------
    width, height:
        Frame size in pixels.  Counting lines and zones are normalized and are
        converted to pixels with this size.
    lines:
        Sequence of :class:`CountingLine` (LineConfig-like objects and
        mappings are accepted too).  Line names must be unique.
    zones:
        Optional sequence of :class:`Zone` objects.  When non-empty, a crossing
        only counts if its crossing point lies inside (or on the boundary of)
        at least one zone.  ``()`` disables ROI filtering.
    min_track_hits:
        Minimum number of observations of a track before it may count.
    count_once_per_line:
        When true, each ``(track_id, line.name)`` pair counts at most once.
    """

    def __init__(
        self,
        width: float,
        height: float,
        lines: Sequence[Any],
        zones: Sequence[Any] = (),
        min_track_hits: int = 3,
        count_once_per_line: bool = True,
    ) -> None:
        w, h = _frame_size(width, height)
        self.width: float = int(w) if w.is_integer() else w
        self.height: float = int(h) if h.is_integer() else h

        # A single line object is accepted as a convenience.
        if lines is None:
            line_items: list[Any] = []
        elif isinstance(lines, (CountingLine, Mapping)) or (
            not isinstance(lines, (list, tuple, set))
            and all(hasattr(lines, attr) for attr in ("name", "start", "end"))
        ):
            line_items = [lines]
        else:
            line_items = list(lines)
        self.lines: list[CountingLine] = [_coerce_line(item) for item in line_items]
        names = [line.name for line in self.lines]
        if len(set(names)) != len(names):
            raise ValueError(f"counting line names must be unique, got {names}")

        if zones is None:
            zone_items: list[Any] = []
        elif isinstance(zones, (Zone, Mapping)) or (
            not isinstance(zones, (list, tuple, set)) and hasattr(zones, "points")
        ):
            zone_items = [zones]
        elif isinstance(zones, (list, tuple)) and zones and _looks_like_point(zones[0]):
            # A single raw polygon given as a sequence of (x, y) points.
            zone_items = [zones]
        else:
            zone_items = list(zones)
        self.zones: list[Zone] = [
            _coerce_zone(item, f"roi-{index}") for index, item in enumerate(zone_items)
        ]

        try:
            hits_limit = int(min_track_hits)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"min_track_hits must be an integer >= 1, got {min_track_hits!r}"
            ) from exc
        if hits_limit < 1:
            raise ValueError(f"min_track_hits must be >= 1, got {min_track_hits!r}")
        self.min_track_hits = hits_limit
        self.count_once_per_line = bool(count_once_per_line)
        self._tracks: dict[int, _TrackState] = {}

    # -- helpers ---------------------------------------------------------

    def _inside_any_zone(self, point_px: Point) -> bool:
        if not self.zones:
            return True
        return any(zone.contains(point_px, self.width, self.height) for zone in self.zones)

    @staticmethod
    def _detection_anchor(detection: Any, bbox: tuple[float, float, float, float]) -> Point:
        anchor = getattr(detection, "anchor", None)
        if anchor is not None:
            try:
                anchor_x, anchor_y = anchor
            except (TypeError, ValueError):
                pass
            else:
                return (float(anchor_x), float(anchor_y))
        x1, _y1, x2, y2 = bbox
        return ((x1 + x2) / 2.0, y2)

    # -- public API ------------------------------------------------------

    def update(
        self,
        frame_index: int,
        timestamp: float,
        detections: Sequence[Detection],
    ) -> list[CrossingEvent]:
        """Process one frame's tracked detections and return the new events.

        Events are returned in detection order, then configured line order.
        Calling this method with an empty ``detections`` sequence is a no-op
        for state and returns ``[]``.
        """
        events: list[CrossingEvent] = []
        if not detections:
            return events

        frame = int(frame_index)
        time_sec = float(timestamp)
        width, height = self.width, self.height
        seen_tracks: set[int] = set()

        for detection in detections:
            track_id = int(detection.track_id)
            if track_id in seen_tracks:
                # Duplicate observation of the same track in one frame: ignore.
                continue
            seen_tracks.add(track_id)

            try:
                x1, y1, x2, y2 = (float(value) for value in detection.xyxy)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"detection {track_id} has invalid xyxy: "
                    f"{getattr(detection, 'xyxy', None)!r}"
                ) from exc
            bbox = (x1, y1, x2, y2)
            anchor = self._detection_anchor(detection, bbox)

            state = self._tracks.get(track_id)
            if state is None:
                # First observation: seed the state, never count.
                state = _TrackState(hits=1, last_anchor=anchor)
                for line in self.lines:
                    state.last_signs[line.name] = line.side_sign(anchor, width, height)
                self._tracks[track_id] = state
                continue

            state.hits += 1
            previous_anchor = state.last_anchor

            for line in self.lines:
                current_sign = line.side_sign(anchor, width, height)
                previous_sign = state.last_signs.get(line.name, 0)

                if current_sign == 0:
                    # Anchor is on the line: keep the last off-line side and
                    # wait for the track to leave the line on either side.
                    continue

                crossed = (
                    previous_sign != 0
                    and current_sign != previous_sign
                    and state.hits >= self.min_track_hits
                )
                if crossed:
                    already_counted = (
                        self.count_once_per_line and line.name in state.counted
                    )
                    if not already_counted:
                        point = line.intersection(previous_anchor, anchor, width, height)
                        if point is not None and self._inside_any_zone(point):
                            if previous_sign < 0:
                                direction = "forward"
                                direction_label = line.forward_label
                            else:
                                direction = "backward"
                                direction_label = line.backward_label
                            events.append(
                                CrossingEvent(
                                    track_id=track_id,
                                    class_name=str(detection.class_name),
                                    confidence=float(detection.confidence),
                                    line_name=line.name,
                                    direction=direction,
                                    direction_label=direction_label,
                                    frame_index=frame,
                                    timestamp=time_sec,
                                    point_px=(float(point[0]), float(point[1])),
                                    point_norm=(
                                        float(point[0]) / width,
                                        float(point[1]) / height,
                                    ),
                                    bbox=bbox,
                                    hits=state.hits,
                                )
                            )
                            state.counted.add(line.name)

                # The track is now on the current side, whether or not this
                # particular sign change produced an event (min hits, ROI or
                # deduplication may have rejected it).
                state.last_signs[line.name] = current_sign

            state.last_anchor = anchor

        return events
