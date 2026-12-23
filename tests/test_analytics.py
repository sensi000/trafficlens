"""Tests for trafficlens.analytics (design.md section 6).

Covers the OccupancyMeter (2D bbox-union area on a downscaled mask, with and
without ROI), build_windows (half-open time windows, partial last window,
occupancy means, class breakdowns, threshold boundaries) and build_summary
(the Summary JSON contract, counts, flow peak tie-breaking, occupancy,
congestion, metadata handling, immutability and JSON-serializability).
"""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from trafficlens.analytics import (
    OccupancyMeter,
    build_summary,
    build_windows,
)
from trafficlens.counter import Detection, Zone

CLASS_LABELS = {
    "car": "小汽车",
    "motorcycle": "摩托车",
    "bus": "客车",
    "truck": "货车",
}
CLASS_NAMES = list(CLASS_LABELS)
LINE_META = [
    {"name": "mainline", "forward_label": "驶近", "backward_label": "驶离"},
    {"name": "side", "forward_label": "驶入", "backward_label": "驶出"},
]
EVENT_FIELDS = (
    "track_id",
    "class_name",
    "confidence",
    "line_name",
    "direction",
    "direction_label",
    "frame_index",
    "timestamp",
    "point_px",
    "point_norm",
    "bbox",
    "hits",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def box(track_id: int, x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(track_id, "car", 0.9, (x1, y1, x2, y2))


def make_event(
    class_name: str,
    line_name: str,
    direction: str,
    timestamp: float,
    *,
    track_id: int = 1,
    frame_index: int = 0,
    confidence: float = 0.9,
) -> dict:
    """Build a full CrossingEvent.to_dict()-shaped event for analytics tests."""
    direction_label = {
        "forward": "驶近",
        "backward": "驶离",
    }.get(direction, "")
    return {
        "track_id": track_id,
        "class_name": class_name,
        "confidence": confidence,
        "line_name": line_name,
        "direction": direction,
        "direction_label": direction_label,
        "frame_index": frame_index,
        "timestamp": float(timestamp),
        "point_px": [640.0, 360.0],
        "point_norm": [0.5, 0.5],
        "bbox": [600.0, 300.0, 680.0, 360.0],
        "hits": 3,
    }


def _summary(
    events=None,
    samples=None,
    *,
    duration=30.0,
    window_sec=10.0,
    thresholds=(0.08, 0.18),
    line_meta=None,
    class_names=None,
    class_labels=None,
    video_meta=None,
    run_meta=None,
    roi_enabled=True,
    windows="auto",
    **kwargs,
):
    """Call build_summary with sensible defaults; ``windows='auto'`` builds them."""
    events = [] if events is None else events
    samples = [] if samples is None else samples
    labels = CLASS_LABELS if class_labels is None else class_labels
    if windows == "auto":
        windows = build_windows(
            events, duration, window_sec, samples, thresholds, class_labels=labels
        )
    return build_summary(
        events=events,
        windows=windows,
        occupancy_samples=samples,
        video_meta={} if video_meta is None else video_meta,
        run_meta={} if run_meta is None else run_meta,
        line_meta=LINE_META if line_meta is None else line_meta,
        class_names=CLASS_NAMES if class_names is None else class_names,
        class_labels=labels,
        duration_sec=duration,
        thresholds=thresholds,
        window_sec=window_sec,
        roi_enabled=roi_enabled,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# OccupancyMeter
# ---------------------------------------------------------------------------


def test_occupancy_meter_full_frame_and_empty():
    meter = OccupancyMeter(100, 100, scale=1.0)
    assert meter.update([]) == 0.0
    assert meter.update([box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)
    assert meter.update([box(1, 0, 0, 100, 50)]) == pytest.approx(0.5)
    assert meter.update([box(1, 0, 0, 100, 100), box(2, 0, 0, 100, 100)]) == pytest.approx(1.0)
    # Repeated/duplicate boxes do not change the union.
    assert meter.update([box(1, 0, 0, 100, 100), box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)


def test_occupancy_meter_union_of_overlapping_boxes():
    meter = OccupancyMeter(100, 100, scale=1.0)
    assert meter.update([box(1, 0, 0, 50, 100)]) == pytest.approx(0.5)
    assert meter.update([box(1, 0, 0, 50, 100), box(2, 50, 0, 100, 100)]) == pytest.approx(1.0)
    # Union width 75, not the 100 that summing the areas would give.
    assert meter.update([box(1, 0, 0, 50, 100), box(2, 25, 0, 75, 100)]) == pytest.approx(0.75)
    # Three overlapping boxes: [0,40] U [20,60] U [40,80] -> width 80.
    assert meter.update(
        [box(1, 0, 0, 40, 100), box(2, 20, 0, 60, 100), box(3, 40, 0, 80, 100)]
    ) == pytest.approx(0.80)


def test_occupancy_meter_clips_boxes_to_frame_and_normalizes_xyxy():
    meter = OccupancyMeter(100, 100, scale=1.0)
    assert meter.update([box(1, -50, -50, 50, 50)]) == pytest.approx(0.25)
    assert meter.update([box(1, 50, 50, 150, 150)]) == pytest.approx(0.25)
    assert meter.update([box(1, 200, 200, 300, 300)]) == pytest.approx(0.0)
    assert meter.update([box(1, -100, -100, 200, 200)]) == pytest.approx(1.0)
    # Degenerate boxes cover nothing.
    assert meter.update([box(1, 50, 50, 50, 80)]) == pytest.approx(0.0)
    assert meter.update([box(1, 50, 50, 80, 50)]) == pytest.approx(0.0)
    # Non-finite coordinates are ignored.
    assert meter.update([box(1, float("nan"), 0, 100, 100)]) == pytest.approx(0.0)
    # Inverted xyxy is normalized (x1/x2, y1/y2 swapped).
    assert meter.update([box(1, 50, 100, 0, 0)]) == pytest.approx(0.5)


def test_occupancy_meter_downscale_consistency_and_mask_size():
    full = OccupancyMeter(1280, 720, scale=1.0)
    quarter = OccupancyMeter(1280, 720, scale=0.25)
    assert quarter.mask_shape == (180, 320)
    assert full.mask_shape == (720, 1280)
    cases = [
        (box(1, 0, 0, 1280, 720), 1.0),
        (box(1, 0, 0, 640, 720), 0.5),
        (box(1, 0, 0, 640, 360), 0.25),
        (box(1, 0, 0, 1280, 180), 0.25),
        (box(1, 0, 0, 64, 36), 0.0025),
    ]
    for detection, expected in cases:
        assert full.update([detection]) == pytest.approx(expected, abs=1e-12)
        assert quarter.update([detection]) == pytest.approx(expected, abs=1e-12)


def test_occupancy_meter_is_deterministic_and_reuses_masks():
    meter = OccupancyMeter(100, 100, scale=1.0)
    temp = meter._union_mask
    detections = [box(1, 0, 0, 40, 100), box(2, 20, 0, 60, 100)]
    first = meter.update(detections)
    assert meter.update(detections) == first
    assert meter._union_mask is temp  # reusable temporary mask
    # Different content in between must not leave residue in the reused mask.
    assert meter.update([box(9, 80, 0, 100, 100)]) == pytest.approx(0.20)
    assert meter.update(detections) == first
    assert meter.update([]) == 0.0
    assert meter.update(detections) == first
    # Fresh instance with identical inputs gives the identical result.
    twin = OccupancyMeter(100, 100, scale=1.0)
    assert twin.update(detections) == first


def test_occupancy_meter_roi_left_half():
    zone = Zone("left", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)])
    meter = OccupancyMeter(100, 100, zones=[zone], scale=1.0)
    assert meter.has_roi is True
    assert meter._roi_mask is not None
    assert int(np.count_nonzero(meter._roi_mask)) == 5000
    # Whole frame covers the ROI entirely.
    assert meter.update([box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)
    # Entirely inside the ROI.
    assert meter.update([box(1, 0, 0, 50, 100)]) == pytest.approx(1.0)
    # Entirely outside the ROI.
    assert meter.update([box(1, 50, 0, 100, 100)]) == pytest.approx(0.0)
    assert meter.update([box(1, 200, 200, 300, 300)]) == pytest.approx(0.0)
    # Half of the box is inside the ROI: [25, 50] of a 50-wide ROI.
    assert meter.update([box(1, 25, 0, 75, 100)]) == pytest.approx(0.5)
    # The intersection is with the ROI, so the union of a full-frame box and
    # anything else is still 1.0.
    assert meter.update([box(1, 0, 0, 100, 100), box(2, 0, 0, 50, 100)]) == pytest.approx(1.0)
    # Union of two partial boxes inside the ROI: [0,25] U [40,50] covers 35 of
    # the ROI's 50 columns -> 0.70.
    assert meter.update([box(1, 0, 0, 25, 100), box(2, 40, 0, 50, 100)]) == pytest.approx(0.70)


def test_occupancy_meter_full_frame_roi_matches_no_roi():
    zone = Zone("all", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    with_roi = OccupancyMeter(100, 100, zones=[zone], scale=1.0)
    without = OccupancyMeter(100, 100, scale=1.0)
    for detection in [
        box(1, 0, 0, 50, 100),
        box(1, 0, 0, 100, 25),
        box(1, 20, 20, 60, 80),
        box(1, 100, 100, 200, 200),
    ]:
        assert with_roi.update([detection]) == pytest.approx(without.update([detection]))


def test_occupancy_meter_roi_triangle_is_not_a_bbox():
    # Triangle (200,200), (800,200), (200,800): hypotenuse x + y = 1000.
    zone = Zone("tri", [(0.2, 0.2), (0.8, 0.2), (0.2, 0.8)])
    meter = OccupancyMeter(100, 100, zones=[zone], scale=1.0)
    # The triangle's bounding-box lower-right corner is entirely outside the ROI.
    assert meter.update([box(1, 50, 50, 80, 80)]) == pytest.approx(0.0)
    # Full frame and the full bounding box both cover the whole ROI.
    assert meter.update([box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)
    assert meter.update([box(1, 20, 20, 80, 80)]) == pytest.approx(1.0)


def test_occupancy_meter_roi_diamond_partial_coverage():
    zone = Zone("diamond", [(0.5, 0.1), (0.9, 0.5), (0.5, 0.9), (0.1, 0.5)])
    meter = OccupancyMeter(100, 100, zones=[zone], scale=1.0)
    assert meter.update([box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)
    # The diamond is symmetric: the top half is exactly half of the ROI.
    assert meter.update([box(1, 0, 0, 100, 50)]) == pytest.approx(0.5, abs=0.005)
    assert meter.update([box(1, 0, 50, 100, 100)]) == pytest.approx(0.5, abs=0.005)
    # Left/right halves are each ~half (pixel-centre sampling is not perfectly
    # symmetric because the mask has an even number of columns).
    assert meter.update([box(1, 0, 0, 50, 100)]) == pytest.approx(0.5, abs=0.02)
    assert meter.update([box(1, 50, 0, 100, 100)]) == pytest.approx(0.5, abs=0.02)
    # Top-left quadrant is ~1/4 of the diamond.
    assert meter.update([box(1, 0, 0, 50, 50)]) == pytest.approx(0.25, abs=0.01)
    # The centred square [25, 75]^2 covers exactly 23/32 of the diamond
    # (continuous area and pixel-centre count agree here).
    assert meter.update([box(1, 25, 25, 75, 75)]) == pytest.approx(0.71875, abs=1e-9)


def test_occupancy_meter_multiple_zones_union():
    left = Zone("left", [(0.0, 0.0), (0.25, 0.0), (0.25, 1.0), (0.0, 1.0)])
    right = Zone("right", [(0.75, 0.0), (1.0, 0.0), (1.0, 1.0), (0.75, 1.0)])
    meter = OccupancyMeter(100, 100, zones=[left, right], scale=1.0)
    assert int(np.count_nonzero(meter._roi_mask)) == 5000
    assert meter.update([box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)
    # The middle half lies between the two zones: nothing is counted.
    assert meter.update([box(1, 25, 0, 75, 100)]) == pytest.approx(0.0)
    # Only the left zone (half of the ROI) is covered: 2500 / 5000 = 0.5.
    assert meter.update([box(1, 0, 0, 25, 100)]) == pytest.approx(0.5)
    # Covers the left zone and the middle gap: still 25 of 50 ROI columns -> 0.5.
    assert meter.update([box(1, 0, 0, 50, 100)]) == pytest.approx(0.5)
    # Covering both zones gives 1.0.
    assert meter.update([box(1, 0, 0, 25, 100), box(1, 75, 0, 100, 100)]) == pytest.approx(1.0)
    # Overlapping zones are a union, not a sum: duplicate the left zone.
    meter2 = OccupancyMeter(100, 100, zones=[left, Zone("left2", left.points)], scale=1.0)
    assert int(np.count_nonzero(meter2._roi_mask)) == 2500
    assert meter2.update([box(1, 0, 0, 100, 100)]) == pytest.approx(1.0)


def test_occupancy_meter_roi_mask_matches_pixel_centre_point_in_polygon():
    cv2 = pytest.importorskip("cv2")
    width, height, scale = 200, 100, 0.25  # mask 50 x 25
    zone = Zone(
        "concave",
        [(0.15, 0.12), (0.82, 0.2), (0.9, 0.75), (0.4, 0.92), (0.08, 0.6)],
    )
    meter = OccupancyMeter(width, height, zones=[zone], scale=scale)
    roi = meter._roi_mask
    assert roi is not None and roi.shape == (25, 50)
    polygon = np.array(zone.to_pixel(50, 25), dtype=np.float32)
    checked = 0
    for row in range(roi.shape[0]):
        for col in range(roi.shape[1]):
            distance = cv2.pointPolygonTest(
                polygon, (col + 0.5, row + 0.5), True
            )
            if abs(distance) < 1e-6:
                continue  # pixel centre exactly on the polygon edge
            checked += 1
            assert bool(roi[row, col] != 0) == (distance > 0), (row, col, distance)
    assert checked > 500


def test_occupancy_meter_roi_too_small_for_mask_returns_zero():
    # 8x8 frame at scale 0.25 -> 2x2 mask; the tiny ROI covers no pixel centre.
    zone = Zone("tiny", [(0.0, 0.0), (0.05, 0.0), (0.05, 0.05), (0.0, 0.05)])
    meter = OccupancyMeter(8, 8, zones=[zone], scale=0.25)
    assert meter.mask_shape == (2, 2)
    assert meter.has_roi is True
    assert int(np.count_nonzero(meter._roi_mask)) == 0
    assert meter.update([box(1, 0, 0, 8, 8)]) == 0.0


def test_occupancy_meter_accepts_zone_like_inputs_and_raw_polygons():
    from trafficlens.config import PolygonConfig

    zone = Zone("left", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)])
    polygon_cfg = PolygonConfig(
        "left", [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]
    )
    detection = box(1, 0, 0, 100, 100)
    meters = [
        OccupancyMeter(100, 100, zones=[zone], scale=1.0),
        OccupancyMeter(100, 100, zones=[polygon_cfg], scale=1.0),
        # A single raw polygon given as a sequence of points.
        OccupancyMeter(100, 100, zones=[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)], scale=1.0),
        OccupancyMeter(100, 100, zones=[[(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]], scale=1.0),
    ]
    for meter in meters:
        assert meter.update([detection]) == pytest.approx(1.0)
        assert meter.update([box(1, 50, 0, 100, 100)]) == pytest.approx(0.0)


def test_occupancy_meter_validation():
    with pytest.raises(ValueError):
        OccupancyMeter(0, 100)
    with pytest.raises(ValueError):
        OccupancyMeter(100, -1)
    with pytest.raises(ValueError):
        OccupancyMeter(100, 100, scale=0.0)
    with pytest.raises(ValueError):
        OccupancyMeter(100, 100, scale=-0.25)
    with pytest.raises(ValueError):
        OccupancyMeter(100, 100, zones=[[(0.0, 0.0), (0.5, 0.5)]])  # too few points
    with pytest.raises(ValueError):
        OccupancyMeter(100, 100, zones=[[(0.0, 0.0), (1.5, 0.0), (1.0, 1.0)]])


# ---------------------------------------------------------------------------
# build_windows
# ---------------------------------------------------------------------------


def test_build_windows_basic_counts_flow_and_occupancy():
    events = [
        make_event("car", "l", "forward", 1.0, track_id=1),
        make_event("car", "l", "backward", 2.5, track_id=2),
        make_event("bus", "l", "forward", 5.0, track_id=3),
        make_event("truck", "l", "forward", 11.0, track_id=4),
        make_event("car", "l", "forward", 15.0, track_id=5),
        make_event("car", "l", "backward", 25.0, track_id=6),
    ]
    samples = [(0.0, 0.02), (5.0, 0.06), (10.0, 0.10), (15.0, 0.14), (20.0, 0.20), (25.0, 0.24)]
    windows = build_windows(
        events,
        30.0,
        10.0,
        samples,
        thresholds=(0.08, 0.18),
        class_labels=CLASS_LABELS,
    )
    assert len(windows) == 3
    assert [w["index"] for w in windows] == [0, 1, 2]
    assert [w["start_sec"] for w in windows] == [0.0, 10.0, 20.0]
    assert [w["end_sec"] for w in windows] == [10.0, 20.0, 30.0]
    assert [w["count"] for w in windows] == [3, 2, 1]
    assert [w["flow_per_min"] for w in windows] == pytest.approx([18.0, 12.0, 6.0])
    assert [w["occupancy_mean"] for w in windows] == pytest.approx([0.04, 0.12, 0.22])
    assert [w["level"] for w in windows] == ["smooth", "slow", "congested"]
    assert [w["level_label"] for w in windows] == ["畅通", "缓行", "拥堵"]
    # by_class includes every configured class (zeros included).
    assert windows[0]["by_class"] == {"car": 2, "motorcycle": 0, "bus": 1, "truck": 0}
    assert windows[1]["by_class"] == {"car": 1, "motorcycle": 0, "bus": 0, "truck": 1}
    assert windows[2]["by_class"] == {"car": 1, "motorcycle": 0, "bus": 0, "truck": 0}
    # Required contract keys are present.
    for window in windows:
        assert {
            "index",
            "start_sec",
            "end_sec",
            "count",
            "flow_per_min",
            "occupancy_mean",
            "level",
            "level_label",
        } <= set(window)


def test_build_windows_partial_last_window_scales_flow():
    # duration 25 -> windows [0,10), [10,20), [20,25); the 5 s last window has
    # its flow multiplied by 60/5, not 60/10.
    events = [
        make_event("car", "l", "forward", 2.0),
        make_event("car", "l", "forward", 12.0),
        make_event("car", "l", "forward", 22.0),
        make_event("car", "l", "forward", 24.0),
    ]
    samples = [(1.0, 0.05), (11.0, 0.10), (21.0, 0.20), (24.0, 0.30)]
    windows = build_windows(
        events, 25.0, 10.0, samples, thresholds=(0.08, 0.18), class_labels={"car": "小汽车"}
    )
    assert [w["start_sec"] for w in windows] == [0.0, 10.0, 20.0]
    assert [w["end_sec"] for w in windows] == [10.0, 20.0, 25.0]
    assert [w["count"] for w in windows] == [1, 1, 2]
    assert [w["flow_per_min"] for w in windows] == pytest.approx([6.0, 6.0, 24.0])
    assert [w["occupancy_mean"] for w in windows] == pytest.approx([0.05, 0.10, 0.25])
    assert [w["level"] for w in windows] == ["smooth", "slow", "congested"]
    assert windows[2]["by_class"] == {"car": 2}


def test_build_windows_duration_shorter_than_window():
    events = [make_event("car", "l", "forward", 1.0), make_event("car", "l", "forward", 3.0)]
    windows = build_windows(events, 4.0, 10.0, [(2.0, 0.5)], thresholds=(0.08, 0.18))
    assert len(windows) == 1
    window = windows[0]
    assert window["start_sec"] == 0.0 and window["end_sec"] == 4.0
    assert window["count"] == 2
    assert window["flow_per_min"] == pytest.approx(2 * 60.0 / 4.0)  # 30/min
    assert window["occupancy_mean"] == pytest.approx(0.5)
    assert window["level"] == "congested"


def test_build_windows_empty_and_zero_duration():
    # duration 0 -> no windows, even with events and samples present.
    assert build_windows([], 0.0, 10.0, []) == []
    assert build_windows([make_event("car", "l", "forward", 0.0)], 0.0, 10.0, [(0.0, 0.5)]) == []
    # Empty events/samples with a positive duration still yields zeroed windows.
    windows = build_windows([], 30.0, 10.0, [], class_labels={"car": "小汽车", "bus": "客车"})
    assert len(windows) == 3
    for index, window in enumerate(windows):
        assert window["index"] == index
        assert window["count"] == 0
        assert window["flow_per_min"] == 0.0
        assert window["occupancy_mean"] == 0.0
        assert window["level"] == "smooth"
        assert window["level_label"] == "畅通"
        assert window["by_class"] == {"car": 0, "bus": 0}


def test_build_windows_exact_multiple_and_float_artifacts():
    assert len(build_windows([], 20.0, 10.0, [])) == 2
    # 20.000000000000004 / 10 would give 3 windows without the tolerance.
    assert len(build_windows([], 20.000000000000004, 10.0, [])) == 2
    assert len(build_windows([], 20.5, 10.0, [])) == 3
    assert len(build_windows([], 0.3, 0.1, [])) == 3
    assert len(build_windows([], 30.0, 0.1, [])) == 300
    assert build_windows([], 20.0, 10.0, [])[-1]["end_sec"] == pytest.approx(20.0)
    assert build_windows([], 20.5, 10.0, [])[-1]["end_sec"] == pytest.approx(20.5)


def test_build_windows_half_open_boundaries_for_events_and_samples():
    events = [
        make_event("car", "l", "forward", t, track_id=index)
        for index, t in enumerate([0.0, 9.999, 10.0, 19.999, 20.0, 29.999, 30.0])
    ]
    samples = [
        (0.0, 0.1),
        (9.999, 0.3),
        (10.0, 0.5),
        (19.999, 0.7),
        (20.0, 0.9),
        (29.999, 0.2),
        (30.0, 0.5),  # timestamp == duration belongs to no window
    ]
    windows = build_windows(events, 30.0, 10.0, samples, thresholds=(0.08, 0.18))
    assert [w["count"] for w in windows] == [2, 2, 2]  # event at 30.0 excluded
    assert [w["occupancy_mean"] for w in windows] == pytest.approx([0.2, 0.6, 0.55])
    # Events exactly on the boundaries go to the later window:
    assert build_windows(
        [make_event("car", "l", "forward", 10.0, track_id=1)], 20.0, 10.0, []
    )[0]["count"] == 0
    assert build_windows(
        [make_event("car", "l", "forward", 10.0, track_id=1)], 20.0, 10.0, []
    )[1]["count"] == 1


def test_build_windows_classes_without_class_labels_and_event_only_classes():
    # No class_labels: observed classes in first-seen order.
    events = [
        make_event("truck", "l", "forward", 1.0, track_id=1),
        make_event("car", "l", "forward", 2.0, track_id=2),
        make_event("truck", "l", "backward", 3.0, track_id=3),
    ]
    windows = build_windows(events, 10.0, 10.0, [], class_labels=None)
    assert list(windows[0]["by_class"].items()) == [("truck", 2), ("car", 1)]

    # Configured classes (from class_labels) are zero-filled; event-only classes
    # are appended so no event is lost.
    windows = build_windows(
        [make_event("car", "l", "forward", 1.0), make_event("bicycle", "l", "forward", 2.0)],
        10.0,
        10.0,
        [],
        class_labels={"car": "小汽车", "bus": "客车"},
    )
    assert windows[0]["by_class"] == {"car": 1, "bus": 0, "bicycle": 1}
    assert windows[0]["count"] == 2


def test_build_windows_threshold_boundaries():
    # One sample per window fixes each window's occupancy_mean exactly.
    samples = [(1.0, 0.079999), (11.0, 0.08), (21.0, 0.179999), (31.0, 0.18)]
    windows = build_windows([], 40.0, 10.0, samples, thresholds=(0.08, 0.18))
    # < low smooth, [low, high) slow, >= high congested.
    assert [w["level"] for w in windows] == ["smooth", "slow", "slow", "congested"]
    assert [w["level_label"] for w in windows] == ["畅通", "缓行", "缓行", "拥堵"]

    # Exact binary fractions make the equality boundaries unambiguous.
    samples = [(1.0, 0.249999), (11.0, 0.25), (21.0, 0.499999), (31.0, 0.5)]
    windows = build_windows([], 40.0, 10.0, samples, thresholds=(0.25, 0.5))
    assert [w["level"] for w in windows] == ["smooth", "slow", "slow", "congested"]


def test_build_windows_occupancy_mean_arithmetic_and_no_samples():
    samples = [(0.0, 0.1), (1.0, 0.2), (2.0, 0.3), (12.0, 0.4)]
    windows = build_windows([], 20.0, 10.0, samples)
    assert windows[0]["occupancy_mean"] == pytest.approx(0.2)
    assert windows[1]["occupancy_mean"] == pytest.approx(0.4)
    # No samples in a window -> 0.0 and smooth (for low > 0).
    windows = build_windows([], 20.0, 10.0, [(12.0, 0.4)], thresholds=(0.08, 0.18))
    assert windows[0]["occupancy_mean"] == 0.0
    assert windows[0]["level"] == "smooth"


def test_build_windows_does_not_mutate_inputs():
    events = [make_event("car", "l", "forward", 1.0)]
    samples = [(1.0, 0.05)]
    events_before = copy.deepcopy(events)
    samples_before = copy.deepcopy(samples)
    labels = {"car": "小汽车"}
    labels_before = copy.deepcopy(labels)
    build_windows(events, 10.0, 10.0, samples, class_labels=labels)
    assert events == events_before
    assert samples == samples_before
    assert labels == labels_before


def test_build_windows_validation():
    with pytest.raises(ValueError):
        build_windows([], 10.0, 0.0, [])
    with pytest.raises(ValueError):
        build_windows([], 10.0, -1.0, [])
    with pytest.raises(ValueError):
        build_windows([], -1.0, 10.0, [])
    with pytest.raises(ValueError):
        build_windows([], 10.0, 10.0, [], thresholds=(0.2, 0.1))
    with pytest.raises(ValueError):
        build_windows([], 10.0, 10.0, [], thresholds=(0.1, 0.2, 0.3))
    with pytest.raises(ValueError):
        build_windows([], 10.0, 10.0, [], thresholds=(0.1, 1.2))


# ---------------------------------------------------------------------------
# build_summary: full contract fixture
# ---------------------------------------------------------------------------


def fixture_events():
    return [
        # window 0 [0, 10)
        make_event("car", "mainline", "forward", 1.0, track_id=1),
        make_event("car", "mainline", "backward", 2.5, track_id=2),
        make_event("bus", "mainline", "forward", 5.0, track_id=3),
        make_event("truck", "side", "forward", 7.0, track_id=4),
        # window 1 [10, 20)
        make_event("car", "mainline", "forward", 11.0, track_id=5),
        make_event("motorcycle", "mainline", "forward", 12.0, track_id=6),
        make_event("car", "side", "backward", 13.0, track_id=7),
        make_event("car", "mainline", "forward", 19.5, track_id=8),
        # window 2 [20, 30)
        make_event("car", "mainline", "backward", 20.0, track_id=9),
        make_event("truck", "mainline", "forward", 29.0, track_id=10),
        make_event("bus", "side", "forward", 25.0, track_id=11),
    ]


def fixture_samples():
    return [
        (0.0, 0.04),
        (5.0, 0.06),
        (10.0, 0.10),
        (15.0, 0.14),
        (20.0, 0.20),
        (25.0, 0.24),
        (29.96, 0.20),
    ]


def fixture_video_meta():
    return {
        "path": "data/demo/highway_demo.mp4",
        "width": 1280,
        "height": 720,
        "fps": 25.0,
        "frame_count": 750,
        "duration_sec": 30.0,
        "resolved_path": "E:/bulefish/TrafficLens/data/demo/highway_demo.mp4",
    }


def fixture_run_meta():
    return {
        "model": "yolo11n.pt",
        "tracker": "bytetrack.yaml",
        "conf": 0.25,
        "iou": 0.5,
        "imgsz": 640,
        "device": "cpu",
        "created_at": "2026-12-23T13:00:00+08:00",
        "processing_sec": 12.5,
        "processing_fps": 60.0,
        "frames_processed": 750,
        "torch_version": "2.6.0+cpu",
    }


def build_fixture_summary(**overrides):
    events = fixture_events()
    samples = fixture_samples()
    thresholds = (0.08, 0.18)
    windows = build_windows(
        events, 30.0, 10.0, samples, thresholds, class_labels=CLASS_LABELS
    )
    kwargs = dict(
        events=events,
        windows=windows,
        occupancy_samples=samples,
        video_meta=fixture_video_meta(),
        run_meta=fixture_run_meta(),
        line_meta=LINE_META,
        class_names=CLASS_NAMES,
        class_labels=CLASS_LABELS,
        duration_sec=30.0,
        thresholds=thresholds,
        window_sec=10.0,
        roi_enabled=True,
        min_track_hits=3,
        count_once_per_line=True,
    )
    kwargs.update(overrides)
    return build_summary(**kwargs)


def test_summary_top_level_schema_and_video_run_sections():
    summary = build_fixture_summary()
    assert summary["schema_version"] == 1
    assert list(summary)[:9] == [
        "schema_version",
        "video",
        "run",
        "counting",
        "counts",
        "flow",
        "occupancy",
        "congestion",
        "windows",
    ]
    assert "artifacts" not in summary  # added by the pipeline after the call

    video = summary["video"]
    assert video["path"] == "data/demo/highway_demo.mp4"
    assert video["width"] == 1280 and video["height"] == 720
    assert video["fps"] == 25.0
    assert video["frame_count"] == 750
    assert video["duration_sec"] == 30.0
    assert video["resolved_path"] == "E:/bulefish/TrafficLens/data/demo/highway_demo.mp4"

    run = summary["run"]
    assert run["model"] == "yolo11n.pt"
    assert run["tracker"] == "bytetrack.yaml"
    assert run["conf"] == 0.25 and run["iou"] == 0.5 and run["imgsz"] == 640
    assert run["device"] == "cpu"
    assert run["created_at"] == "2026-12-23T13:00:00+08:00"
    assert run["processing_sec"] == 12.5 and run["processing_fps"] == 60.0
    assert run["frames_processed"] == 750
    assert run["torch_version"] == "2.6.0+cpu"  # extra run metadata is echoed


def test_summary_duration_argument_overrides_video_meta_duration():
    summary = build_fixture_summary(
        video_meta={**fixture_video_meta(), "duration_sec": 999.0},
        duration_sec=30.0,
    )
    assert summary["video"]["duration_sec"] == 30.0


def test_summary_counting_section_and_optional_kwargs():
    summary = build_fixture_summary()
    counting = summary["counting"]
    assert counting == {
        "roi_enabled": True,
        "min_track_hits": 3,
        "count_once_per_line": True,
        "forward_label": "驶近",
        "backward_label": "驶离",
    }
    # Explicit optional kwargs are authoritative.
    summary = build_fixture_summary(min_track_hits=5, count_once_per_line=False)
    assert summary["counting"]["min_track_hits"] == 5
    assert summary["counting"]["count_once_per_line"] is False
    # Defaults when not supplied: 3 / True.
    events = fixture_events()
    samples = fixture_samples()
    windows = build_windows(events, 30.0, 10.0, samples, class_labels=CLASS_LABELS)
    summary = build_summary(
        events=events,
        windows=windows,
        occupancy_samples=samples,
        video_meta={},
        run_meta={},
        line_meta=LINE_META,
        class_names=CLASS_NAMES,
        class_labels=CLASS_LABELS,
        duration_sec=30.0,
        thresholds=(0.08, 0.18),
        window_sec=10.0,
        roi_enabled=False,
    )
    assert summary["counting"]["min_track_hits"] == 3
    assert summary["counting"]["count_once_per_line"] is True
    assert summary["counting"]["roi_enabled"] is False
    # Nothing is inferred from metadata: run_meta/line_meta values are ignored.
    summary = build_summary(
        events=events,
        windows=windows,
        occupancy_samples=samples,
        video_meta={},
        run_meta={"min_track_hits": 9, "count_once_per_line": False},
        line_meta=[
            {
                "name": "mainline",
                "forward_label": "驶近",
                "backward_label": "驶离",
                "min_track_hits": 9,
                "count_once_per_line": False,
            }
        ],
        class_names=CLASS_NAMES,
        class_labels=CLASS_LABELS,
        duration_sec=30.0,
        thresholds=(0.08, 0.18),
        window_sec=10.0,
        roi_enabled=True,
    )
    assert summary["counting"]["min_track_hits"] == 3
    assert summary["counting"]["count_once_per_line"] is True
    with pytest.raises(ValueError):
        build_fixture_summary(min_track_hits=0)


def test_summary_counts_full_contract():
    summary = build_fixture_summary()
    counts = summary["counts"]
    assert counts["total"] == 11
    # Every configured class is present, including zero-event classes.
    assert counts["by_class"] == {
        "car": 6,
        "motorcycle": 1,
        "bus": 2,
        "truck": 2,
    }
    assert counts["class_labels"] == CLASS_LABELS
    assert counts["by_direction"] == {"forward": 8, "backward": 3}
    assert list(counts["by_direction"]) == ["forward", "backward"]

    by_line = counts["by_line"]
    assert list(by_line) == ["mainline", "side"]
    mainline = by_line["mainline"]
    assert mainline["total"] == 8
    assert mainline["forward"] == 6 and mainline["backward"] == 2
    assert mainline["forward_label"] == "驶近"
    assert mainline["backward_label"] == "驶离"
    assert mainline["by_class"] == {
        "car": 5,
        "motorcycle": 1,
        "bus": 1,
        "truck": 1,
    }
    assert mainline["by_class_direction"] == {
        "car": {"forward": 3, "backward": 2},
        "motorcycle": {"forward": 1, "backward": 0},
        "bus": {"forward": 1, "backward": 0},
        "truck": {"forward": 1, "backward": 0},
    }

    side = by_line["side"]
    assert side["total"] == 3
    assert side["forward"] == 2 and side["backward"] == 1
    assert side["forward_label"] == "驶入"
    assert side["backward_label"] == "驶出"
    assert side["by_class"] == {"car": 1, "motorcycle": 0, "bus": 1, "truck": 1}
    assert side["by_class_direction"] == {
        "car": {"forward": 0, "backward": 1},
        "motorcycle": {"forward": 0, "backward": 0},
        "bus": {"forward": 1, "backward": 0},
        "truck": {"forward": 1, "backward": 0},
    }
    # Totals are consistent: an event is one counted line crossing.
    assert sum(by_line[name]["total"] for name in by_line) == counts["total"]
    assert sum(counts["by_class"].values()) == counts["total"]
    assert sum(counts["by_direction"].values()) == counts["total"]
    for line in by_line.values():
        assert sum(line["by_class"].values()) == line["total"]
        assert line["forward"] + line["backward"] == line["total"]
        assert sum(line["by_class_direction"][cls]["forward"] for cls in line["by_class_direction"]) == line["forward"]
        assert sum(line["by_class_direction"][cls]["backward"] for cls in line["by_class_direction"]) == line["backward"]


def test_summary_windows_and_flow():
    summary = build_fixture_summary()
    windows = summary["windows"]
    assert len(windows) == 3
    assert [w["index"] for w in windows] == [0, 1, 2]
    assert [w["start_sec"] for w in windows] == [0.0, 10.0, 20.0]
    assert [w["end_sec"] for w in windows] == [10.0, 20.0, 30.0]
    assert [w["count"] for w in windows] == [4, 4, 3]
    assert [w["flow_per_min"] for w in windows] == pytest.approx([24.0, 24.0, 18.0])
    assert [w["level"] for w in windows] == ["smooth", "slow", "congested"]
    assert [w["level_label"] for w in windows] == ["畅通", "缓行", "拥堵"]
    assert windows[2]["occupancy_mean"] == pytest.approx((0.20 + 0.24 + 0.20) / 3)
    assert windows[0]["by_class"] == {"car": 2, "motorcycle": 0, "bus": 1, "truck": 1}
    assert windows[1]["by_class"] == {"car": 3, "motorcycle": 1, "bus": 0, "truck": 0}
    assert windows[2]["by_class"] == {"car": 1, "motorcycle": 0, "bus": 1, "truck": 1}

    flow = summary["flow"]
    # avg = total * 60 / duration = 11 * 60 / 30 = 22/min.
    assert flow["avg_per_min"] == pytest.approx(22.0)
    # Windows 0 and 1 tie at count 4; the earliest (index 0) wins.
    assert flow["peak_per_min"] == pytest.approx(24.0)
    peak = flow["peak_window"]
    assert peak is not None
    assert peak["index"] == 0
    assert peak["start_sec"] == 0.0 and peak["end_sec"] == 10.0
    assert peak["count"] == 4
    assert peak["flow_per_min"] == pytest.approx(24.0)
    # peak_window is the full window copy, including the by_class extension.
    assert peak == windows[0]
    assert peak is not windows[0]


def test_summary_windows_duplicated_in_congestion_and_top_level():
    summary = build_fixture_summary()
    assert summary["windows"] == summary["congestion"]["windows"]
    assert summary["windows"] is not summary["congestion"]["windows"]
    # Same content, independent objects.
    summary["windows"][0]["count"] = 999
    assert summary["congestion"]["windows"][0]["count"] == 4
    assert summary["flow"]["peak_window"]["count"] == 4


def test_summary_occupancy_section():
    summary = build_fixture_summary()
    occupancy = summary["occupancy"]
    assert occupancy["mean"] == pytest.approx(0.98 / 7)  # 0.14
    assert occupancy["peak"] == pytest.approx(0.24)
    assert occupancy["unit"] == "ratio"
    assert occupancy["thresholds"] == [0.08, 0.18]
    # Windows 1 (0.12) and 2 (0.2133...) are >= low; window 0 (0.05) is not.
    assert occupancy["seconds_above_low"] == pytest.approx(20.0)
    assert occupancy["method"] == "bbox-union-area-ratio"
    expected_samples = [
        [round(t, 4), round(ratio, 6)] for t, ratio in fixture_samples()
    ]
    assert occupancy["samples"] == expected_samples
    assert all(isinstance(row, list) and len(row) == 2 for row in occupancy["samples"])


def test_summary_congestion_section():
    summary = build_fixture_summary()
    congestion = summary["congestion"]
    assert congestion["levels"] == {"smooth": 1, "slow": 1, "congested": 1}
    assert congestion["labels"] == {"smooth": "畅通", "slow": "缓行", "congested": "拥堵"}
    # Overall occupancy mean is 0.14: [0.08, 0.18) -> slow.
    assert congestion["overall"] == "slow"
    assert congestion["overall_label"] == "缓行"
    assert len(congestion["windows"]) == 3


def test_summary_extra_artifacts_and_json_roundtrip():
    extra = {
        "artifacts": {
            "annotated_video": "annotated.mp4",
            "events_csv": "events.csv",
            "windows_csv": "windows.csv",
            "summary_json": "summary.json",
        },
        "custom": ("a", 1),
    }
    extra_before = copy.deepcopy(extra)
    summary = build_fixture_summary(extra=extra)
    assert summary["artifacts"] == extra["artifacts"]
    assert summary["artifacts"] is not extra["artifacts"]
    assert summary["custom"] == ["a", 1]  # JSON-safe copy (tuple -> list)
    assert extra == extra_before  # extra is not mutated
    with pytest.raises(TypeError):
        build_fixture_summary(extra=["not", "a", "mapping"])

    # Strict JSON: no NaN/Infinity, no numpy types, and a lossless round-trip.
    text = json.dumps(summary, ensure_ascii=False, allow_nan=False)
    restored = json.loads(text)
    assert restored == summary
    assert isinstance(summary["counts"]["total"], int)
    assert isinstance(summary["counts"]["by_class"]["car"], int)
    assert isinstance(summary["flow"]["avg_per_min"], float)
    assert isinstance(summary["occupancy"]["mean"], float)
    assert isinstance(summary["occupancy"]["thresholds"], list)
    assert all(isinstance(value, float) for value in summary["occupancy"]["thresholds"])


def test_summary_does_not_mutate_inputs():
    events = fixture_events()
    samples = fixture_samples()
    video_meta = fixture_video_meta()
    run_meta = fixture_run_meta()
    line_meta = copy.deepcopy(LINE_META)
    class_names = list(CLASS_NAMES)
    labels = dict(CLASS_LABELS)
    thresholds = (0.08, 0.18)
    windows = build_windows(events, 30.0, 10.0, samples, thresholds, class_labels=labels)
    snapshots = {
        "events": copy.deepcopy(events),
        "samples": copy.deepcopy(samples),
        "video_meta": copy.deepcopy(video_meta),
        "run_meta": copy.deepcopy(run_meta),
        "line_meta": copy.deepcopy(line_meta),
        "class_names": copy.deepcopy(class_names),
        "labels": copy.deepcopy(labels),
        "windows": copy.deepcopy(windows),
    }
    summary = build_summary(
        events=events,
        windows=windows,
        occupancy_samples=samples,
        video_meta=video_meta,
        run_meta=run_meta,
        line_meta=line_meta,
        class_names=class_names,
        class_labels=labels,
        duration_sec=30.0,
        thresholds=thresholds,
        window_sec=10.0,
        roi_enabled=True,
        min_track_hits=3,
        count_once_per_line=True,
    )
    assert events == snapshots["events"]
    assert samples == snapshots["samples"]
    assert video_meta == snapshots["video_meta"]
    assert run_meta == snapshots["run_meta"]
    assert line_meta == snapshots["line_meta"]
    assert class_names == snapshots["class_names"]
    assert labels == snapshots["labels"]
    assert windows == snapshots["windows"]
    # The summary must not alias the input window dicts.
    windows[0]["count"] = 12345
    windows[0]["by_class"]["car"] = 12345
    assert summary["windows"][0]["count"] == 4
    assert summary["windows"][0]["by_class"]["car"] == 2
    assert summary["congestion"]["windows"][0]["count"] == 4
    assert summary["flow"]["peak_window"]["count"] == 4


def test_summary_full_window_copy_without_recomputing_windows_when_none():
    summary = _summary(
        fixture_events(), fixture_samples(), windows=None, duration=30.0
    )
    expected = build_windows(
        fixture_events(), 30.0, 10.0, fixture_samples(), (0.08, 0.18), class_labels=CLASS_LABELS
    )
    assert summary["windows"] == expected
    assert summary["congestion"]["windows"] == expected


# ---------------------------------------------------------------------------
# build_summary: zeros, edges and metadata defaults
# ---------------------------------------------------------------------------


def test_summary_empty_events_and_zero_duration():
    summary = build_summary(
        events=[],
        windows=[],
        occupancy_samples=[],
        video_meta={},
        run_meta={},
        line_meta=LINE_META,
        class_names=CLASS_NAMES,
        class_labels=CLASS_LABELS,
        duration_sec=0.0,
        thresholds=(0.08, 0.18),
        window_sec=10.0,
        roi_enabled=False,
    )
    assert summary["schema_version"] == 1
    counts = summary["counts"]
    assert counts["total"] == 0
    assert counts["by_class"] == {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
    assert counts["class_labels"] == CLASS_LABELS
    assert counts["by_direction"] == {"forward": 0, "backward": 0}
    assert list(counts["by_line"]) == ["mainline", "side"]
    for name, line in counts["by_line"].items():
        expected_labels = {"mainline": ("驶近", "驶离"), "side": ("驶入", "驶出")}[name]
        assert line["total"] == 0 and line["forward"] == 0 and line["backward"] == 0
        assert line["forward_label"] == expected_labels[0]
        assert line["backward_label"] == expected_labels[1]
        assert line["by_class"] == {"car": 0, "motorcycle": 0, "bus": 0, "truck": 0}
        assert line["by_class_direction"] == {
            cls: {"forward": 0, "backward": 0}
            for cls in ("car", "motorcycle", "bus", "truck")
        }
    assert summary["flow"] == {"avg_per_min": 0.0, "peak_per_min": 0.0, "peak_window": None}
    assert summary["occupancy"]["mean"] == 0.0
    assert summary["occupancy"]["peak"] == 0.0
    assert summary["occupancy"]["seconds_above_low"] == 0.0
    assert summary["occupancy"]["samples"] == []
    assert summary["congestion"]["levels"] == {"smooth": 0, "slow": 0, "congested": 0}
    assert summary["congestion"]["overall"] == "smooth"
    assert summary["congestion"]["overall_label"] == "畅通"
    assert summary["congestion"]["windows"] == []
    assert summary["windows"] == []
    assert summary["counting"]["roi_enabled"] is False
    # Metadata defaults.
    assert summary["video"] == {
        "path": "",
        "width": 0,
        "height": 0,
        "fps": 0.0,
        "frame_count": 0,
        "duration_sec": 0.0,
    }
    assert summary["run"]["model"] == ""
    assert summary["run"]["tracker"] == ""
    assert summary["run"]["conf"] == 0.0
    assert summary["run"]["iou"] == 0.0
    assert summary["run"]["imgsz"] == 0
    assert summary["run"]["device"] == ""
    assert summary["run"]["created_at"] == ""
    assert summary["run"]["processing_sec"] == 0.0
    assert summary["run"]["processing_fps"] == 0.0
    assert summary["run"]["frames_processed"] == 0
    json.dumps(summary, allow_nan=False)


def test_summary_no_events_with_duration_keeps_zero_windows_and_first_peak():
    summary = _summary([], [], duration=30.0)
    assert len(summary["windows"]) == 3
    assert all(w["count"] == 0 and w["flow_per_min"] == 0.0 for w in summary["windows"])
    flow = summary["flow"]
    assert flow["avg_per_min"] == 0.0
    assert flow["peak_per_min"] == 0.0
    # All windows tie at count 0; the earliest window is the peak.
    assert flow["peak_window"] is not None
    assert flow["peak_window"]["index"] == 0
    assert summary["occupancy"]["mean"] == 0.0
    assert summary["occupancy"]["seconds_above_low"] == 0.0
    assert summary["congestion"]["levels"] == {"smooth": 3, "slow": 0, "congested": 0}
    assert summary["congestion"]["overall"] == "smooth"


def test_summary_peak_tie_breaking_and_count_over_flow():
    # Case A: counts [2, 2, 1] -> earliest (index 0) wins.
    events_a = [
        make_event("car", "mainline", "forward", 1.0, track_id=1),
        make_event("car", "mainline", "forward", 2.0, track_id=2),
        make_event("car", "mainline", "forward", 11.0, track_id=3),
        make_event("car", "mainline", "forward", 12.0, track_id=4),
        make_event("car", "mainline", "forward", 21.0, track_id=5),
    ]
    summary_a = _summary(events_a, [])
    assert [w["count"] for w in summary_a["windows"]] == [2, 2, 1]
    assert summary_a["flow"]["peak_window"]["index"] == 0
    assert summary_a["flow"]["peak_per_min"] == pytest.approx(12.0)

    # Case B: counts [1, 2, 2] -> earliest of the tied maxima (index 1).
    events_b = [
        make_event("car", "mainline", "forward", 1.0, track_id=1),
        make_event("car", "mainline", "forward", 11.0, track_id=2),
        make_event("car", "mainline", "forward", 12.0, track_id=3),
        make_event("car", "mainline", "forward", 21.0, track_id=4),
        make_event("car", "mainline", "forward", 22.0, track_id=5),
    ]
    summary_b = _summary(events_b, [])
    assert [w["count"] for w in summary_b["windows"]] == [1, 2, 2]
    assert summary_b["flow"]["peak_window"]["index"] == 1
    assert summary_b["flow"]["peak_window"]["start_sec"] == 10.0
    assert summary_b["flow"]["peak_per_min"] == pytest.approx(12.0)

    # Count beats flow: window 0 has 3 crossings in 10 s (18/min); the clipped
    # last window [20, 25) has 2 crossings in 5 s (24/min).  Peak = window 0.
    events_c = [
        make_event("car", "mainline", "forward", 1.0, track_id=1),
        make_event("car", "mainline", "forward", 2.0, track_id=2),
        make_event("car", "mainline", "forward", 3.0, track_id=3),
        make_event("car", "mainline", "forward", 21.0, track_id=4),
        make_event("car", "mainline", "forward", 22.0, track_id=5),
    ]
    summary_c = _summary(events_c, [], duration=25.0)
    assert [w["count"] for w in summary_c["windows"]] == [3, 0, 2]
    assert [w["flow_per_min"] for w in summary_c["windows"]] == pytest.approx([18.0, 0.0, 24.0])
    assert summary_c["flow"]["peak_window"]["index"] == 0
    assert summary_c["flow"]["peak_per_min"] == pytest.approx(18.0)
    # avg uses the total over the whole 25 s: 5 * 60 / 25 = 12/min.
    assert summary_c["flow"]["avg_per_min"] == pytest.approx(12.0)


def test_summary_occupancy_mean_peak_and_seconds_above_low():
    # One sample per window: means 0.05, 0.10, 0.20 -> smooth, slow, congested.
    samples = [(1.0, 0.05), (11.0, 0.10), (21.0, 0.20)]
    summary = _summary([], samples, duration=30.0, thresholds=(0.08, 0.18))
    occupancy = summary["occupancy"]
    assert occupancy["mean"] == pytest.approx((0.05 + 0.10 + 0.20) / 3)
    assert occupancy["peak"] == pytest.approx(0.20)
    assert occupancy["seconds_above_low"] == pytest.approx(20.0)
    assert summary["congestion"]["levels"] == {"smooth": 1, "slow": 1, "congested": 1}
    # 0.1166... is in [0.08, 0.18) -> overall slow.
    assert summary["congestion"]["overall"] == "slow"
    assert summary["congestion"]["overall_label"] == "缓行"
    # Samples are echoed (rounded).
    assert occupancy["samples"] == [[1.0, 0.05], [11.0, 0.1], [21.0, 0.2]]


def test_summary_seconds_above_low_uses_actual_window_durations_and_boundary():
    # Last window is 5 s; occupancy mean exactly low counts as "above low".
    samples = [(1.0, 0.25), (11.0, 0.25), (21.0, 0.25)]
    summary = _summary([], samples, duration=25.0, thresholds=(0.25, 0.5))
    assert [w["level"] for w in summary["windows"]] == ["slow", "slow", "slow"]
    assert summary["occupancy"]["seconds_above_low"] == pytest.approx(25.0)
    assert summary["congestion"]["overall"] == "slow"

    # Just below low -> smooth windows and zero seconds above low.
    samples = [(1.0, 0.249999), (11.0, 0.249999), (21.0, 0.249999)]
    summary = _summary([], samples, duration=25.0, thresholds=(0.25, 0.5))
    assert [w["level"] for w in summary["windows"]] == ["smooth", "smooth", "smooth"]
    assert summary["occupancy"]["seconds_above_low"] == pytest.approx(0.0)
    assert summary["congestion"]["overall"] == "smooth"


def test_summary_overall_congestion_threshold_boundaries():
    cases = [
        (0.249999, "smooth", "畅通"),
        (0.25, "slow", "缓行"),
        (0.499999, "slow", "缓行"),
        (0.5, "congested", "拥堵"),
    ]
    for value, level, label in cases:
        samples = [(1.0, value), (11.0, value), (21.0, value)]
        summary = _summary([], samples, duration=30.0, thresholds=(0.25, 0.5))
        assert summary["occupancy"]["mean"] == pytest.approx(value), value
        assert summary["congestion"]["overall"] == level, (value, level)
        assert summary["congestion"]["overall_label"] == label
        # Window levels agree with the same boundary rule.
        assert {w["level"] for w in summary["windows"]} == {level}, value
        assert {
            w["level"] for w in summary["congestion"]["windows"]
        } == {level}, value


def test_summary_occupancy_samples_downsampling_and_rounding():
    count = 6000
    samples = [(index * 0.001, 0.1 if index < count - 1 else 0.2) for index in range(count)]
    summary = _summary([], samples, duration=6.0, window_sec=2.0)
    rendered = summary["occupancy"]["samples"]
    assert len(rendered) == 3001  # step 2 -> 3000 + last sample
    assert len(rendered) <= 5001
    step = math.ceil(count / 5000)
    expected = [
        [round(t, 4), round(ratio, 6)] for t, ratio in samples[::step]
    ]
    expected.append([round(samples[-1][0], 4), round(samples[-1][1], 6)])
    assert rendered == expected
    assert rendered[-1][0] == pytest.approx(5.999)
    assert rendered[0] == [0.0, 0.1]
    # Mean/peak use the full sample list, not the downsampled rows.
    expected_mean = (0.1 * (count - 1) + 0.2) / count
    assert summary["occupancy"]["mean"] == pytest.approx(expected_mean)
    assert summary["occupancy"]["peak"] == pytest.approx(0.2)
    # Fewer than 5000 samples are emitted untouched (rounded only).
    small = [(0.1234567, 0.1234567), (0.5, 0.25)]
    summary = _summary([], small, duration=1.0)
    assert summary["occupancy"]["samples"] == [
        [round(0.1234567, 4), round(0.1234567, 6)],
        [0.5, 0.25],
    ]


def test_summary_occupancy_samples_outside_duration_are_ignored():
    samples = [(-1.0, 0.9), (5.0, 0.1), (10.0, 0.2), (31.0, 0.9)]
    summary = _summary([], samples, duration=30.0, window_sec=10.0)
    occupancy = summary["occupancy"]
    # Only the two samples in [0, 30] contribute.
    assert occupancy["mean"] == pytest.approx(0.15)
    assert occupancy["peak"] == pytest.approx(0.2)
    assert occupancy["samples"] == [[5.0, 0.1], [10.0, 0.2]]
    assert summary["windows"][0]["occupancy_mean"] == pytest.approx(0.1)
    assert summary["windows"][1]["occupancy_mean"] == pytest.approx(0.2)
    assert summary["windows"][2]["occupancy_mean"] == 0.0


def test_summary_events_only_line_and_class_are_appended():
    events = [
        make_event("bicycle", "extra-line", "forward", 1.0, track_id=1),
    ]
    summary = build_summary(
        events=events,
        windows=None,
        occupancy_samples=[],
        video_meta={},
        run_meta={},
        line_meta=[{"name": "mainline", "forward_label": "驶近", "backward_label": "驶离"}],
        class_names=["car"],
        class_labels={"car": "小汽车"},
        duration_sec=10.0,
        thresholds=(0.08, 0.18),
        window_sec=10.0,
        roi_enabled=True,
    )
    counts = summary["counts"]
    assert counts["total"] == 1
    # Configured class/line are present with zero; event-only ones are appended.
    assert counts["by_class"] == {"car": 0, "bicycle": 1}
    assert counts["class_labels"] == {"car": "小汽车", "bicycle": "bicycle"}
    assert list(counts["by_line"]) == ["mainline", "extra-line"]
    assert counts["by_line"]["mainline"]["total"] == 0
    extra = counts["by_line"]["extra-line"]
    assert extra["total"] == 1 and extra["forward"] == 1 and extra["backward"] == 0
    assert extra["forward_label"] == "正向"  # fallback when no metadata exists
    assert extra["backward_label"] == "反向"
    assert extra["by_class"] == {"car": 0, "bicycle": 1}
    # Flow still counts the event.
    assert summary["flow"]["avg_per_min"] == pytest.approx(6.0)
    assert summary["windows"][0]["count"] == 1
    assert summary["windows"][0]["by_class"]["bicycle"] == 1


def test_summary_unknown_direction_is_tolerated():
    events = [make_event("car", "mainline", "sideways", 1.0, track_id=1)]
    summary = _summary(events, [], duration=10.0)
    counts = summary["counts"]
    assert counts["total"] == 1
    assert counts["by_direction"] == {"forward": 0, "backward": 0}
    assert counts["by_class"]["car"] == 1
    line = counts["by_line"]["mainline"]
    assert line["total"] == 1
    assert line["forward"] == 0 and line["backward"] == 0
    assert line["by_class"]["car"] == 1
    assert line["by_class_direction"]["car"] == {"forward": 0, "backward": 0}


def test_summary_accepts_config_line_objects_and_string_names():
    from trafficlens.config import LineConfig

    events = [make_event("car", "mainline", "forward", 1.0, track_id=1)]
    line_meta = [
        LineConfig("mainline", (0.5, 0.0), (0.5, 1.0), "驶近", "驶离"),
        "side",
    ]
    summary = _summary(events, [], duration=10.0, line_meta=line_meta)
    by_line = summary["counts"]["by_line"]
    assert list(by_line) == ["mainline", "side"]
    assert by_line["mainline"]["forward_label"] == "驶近"
    assert by_line["mainline"]["forward"] == 1
    assert by_line["side"]["total"] == 0
    assert by_line["side"]["forward_label"] == "正向"
    assert by_line["side"]["backward_label"] == "反向"
    assert summary["counting"]["forward_label"] == "驶近"
    assert summary["counting"]["backward_label"] == "驶离"


def test_summary_no_line_meta_falls_back_to_event_lines_and_defaults():
    events = [make_event("car", "mainline", "forward", 1.0, track_id=1)]
    summary = _summary(events, [], duration=10.0, line_meta=[])
    assert list(summary["counts"]["by_line"]) == ["mainline"]
    assert summary["counting"]["forward_label"] == "正向"
    assert summary["counting"]["backward_label"] == "反向"
    # No line metadata: configured class names still appear with zero counts.
    assert summary["counts"]["by_class"] == {
        "car": 1,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }


def test_summary_recomputes_window_levels_without_mutating_input():
    # A stale/mismatched level in the supplied window is recomputed from the
    # occupancy mean and the supplied thresholds; the input dict is untouched.
    windows = [
        {
            "index": 0,
            "start_sec": 0.0,
            "end_sec": 10.0,
            "count": 1,
            "flow_per_min": 6.0,
            "occupancy_mean": 0.2,
            "level": "smooth",  # stale
            "level_label": "畅通",  # stale
        }
    ]
    original = copy.deepcopy(windows)
    summary = build_summary(
        events=[],
        windows=windows,
        occupancy_samples=[],
        video_meta={},
        run_meta={},
        line_meta=LINE_META,
        class_names=CLASS_NAMES,
        class_labels=CLASS_LABELS,
        duration_sec=10.0,
        thresholds=(0.08, 0.18),
        window_sec=10.0,
        roi_enabled=True,
    )
    assert windows == original
    assert summary["windows"][0]["level"] == "congested"
    assert summary["windows"][0]["level_label"] == "拥堵"
    assert summary["congestion"]["levels"] == {"smooth": 0, "slow": 0, "congested": 1}
    assert summary["congestion"]["windows"][0]["level"] == "congested"


def test_summary_minimal_windows_are_normalized():
    # Missing optional window fields are filled: flow from count/actual time,
    # index default, required keys guaranteed; extra keys are preserved.
    windows = [
        {"start_sec": 0.0, "end_sec": 5.0, "count": 2, "occupancy_mean": 0.1, "custom": "x"},
    ]
    summary = _summary(
        [], [], duration=5.0, windows=windows, window_sec=5.0, thresholds=(0.08, 0.18)
    )
    window = summary["windows"][0]
    assert window["index"] == 0
    assert window["count"] == 2
    assert window["flow_per_min"] == pytest.approx(24.0)
    assert window["level"] == "slow" and window["level_label"] == "缓行"
    assert window["custom"] == "x"
    assert summary["flow"]["peak_window"] == window
    assert summary["flow"]["peak_per_min"] == pytest.approx(24.0)


def test_summary_multi_line_same_track_crossing_two_lines():
    """Counter -> to_dict -> windows -> summary: one track crossing two lines.

    The same vehicle produces two events (one per line), so ``total == 2`` and
    each configured line reports one forward crossing.  This mirrors the
    multi-line behaviour documented for the pipeline.
    """
    from trafficlens.counter import CountingLine, LineCrossingCounter

    counter = LineCrossingCounter(
        1000,
        1000,
        [
            CountingLine("line_a", (0.4, 0.0), (0.4, 1.0), "A-fwd", "A-bwd"),
            CountingLine("line_b", (0.6, 0.0), (0.6, 1.0), "B-fwd", "B-bwd"),
        ],
        min_track_hits=1,
        count_once_per_line=True,
    )

    def det(x: float) -> Detection:
        return Detection(7, "car", 0.9, (x - 20.0, 460.0, x + 20.0, 500.0))

    # Frame 0: right of both lines.  Frame 1: left of both lines -> both
    # crossings happen in a single update, emitted in configured line order.
    assert counter.update(0, 0.0, [det(700.0)]) == []
    events = counter.update(1, 1.0, [det(300.0)])
    assert len(events) == 2
    event_dicts = [event.to_dict() for event in events]
    assert [event["line_name"] for event in event_dicts] == ["line_a", "line_b"]
    assert all(event["track_id"] == 7 for event in event_dicts)
    assert all(event["direction"] == "forward" for event in event_dicts)
    assert [event["point_px"] for event in event_dicts] == [
        [400.0, 500.0],
        [600.0, 500.0],
    ]
    # Re-crossing the same lines does not count again (count_once_per_line).
    assert counter.update(2, 2.0, [det(300.0)]) == []
    assert counter.update(3, 3.0, [det(700.0)]) == []

    samples = [(0.0, 0.01), (1.0, 0.02)]
    line_meta = [
        {"name": "line_a", "forward_label": "A-fwd", "backward_label": "A-bwd"},
        {"name": "line_b", "forward_label": "B-fwd", "backward_label": "B-bwd"},
    ]
    windows = build_windows(
        event_dicts, 2.0, 2.0, samples, thresholds=(0.08, 0.18), class_labels={"car": "小汽车"}
    )
    summary = build_summary(
        events=event_dicts,
        windows=windows,
        occupancy_samples=samples,
        video_meta={
            "path": "synthetic.mp4",
            "width": 1000,
            "height": 1000,
            "fps": 1.0,
            "frame_count": 2,
            "duration_sec": 2.0,
        },
        run_meta={},
        line_meta=line_meta,
        class_names=["car", "bus"],
        class_labels={"car": "小汽车", "bus": "客车"},
        duration_sec=2.0,
        thresholds=(0.08, 0.18),
        window_sec=2.0,
        roi_enabled=False,
        min_track_hits=1,
        count_once_per_line=True,
    )
    counts = summary["counts"]
    assert counts["total"] == 2  # two counted line crossings, not one vehicle
    assert counts["by_direction"] == {"forward": 2, "backward": 0}
    assert counts["by_class"] == {"car": 2, "bus": 0}
    assert counts["class_labels"] == {"car": "小汽车", "bus": "客车"}
    assert list(counts["by_line"]) == ["line_a", "line_b"]
    for name in ("line_a", "line_b"):
        line = counts["by_line"][name]
        assert line["total"] == 1
        assert line["forward"] == 1 and line["backward"] == 0
        assert line["by_class"] == {"car": 1, "bus": 0}
        assert line["by_class_direction"] == {
            "car": {"forward": 1, "backward": 0},
            "bus": {"forward": 0, "backward": 0},
        }
    assert counts["by_line"]["line_a"]["forward_label"] == "A-fwd"
    assert counts["by_line"]["line_b"]["forward_label"] == "B-fwd"
    assert summary["counting"]["forward_label"] == "A-fwd"
    assert summary["counting"]["backward_label"] == "A-bwd"
    # One window covering the whole 2 s: 2 crossings -> 60/min.
    assert len(summary["windows"]) == 1
    window = summary["windows"][0]
    assert window["count"] == 2
    assert window["flow_per_min"] == pytest.approx(60.0)
    assert window["by_class"] == {"car": 2}
    flow = summary["flow"]
    assert flow["avg_per_min"] == pytest.approx(60.0)
    assert flow["peak_per_min"] == pytest.approx(60.0)
    assert flow["peak_window"]["count"] == 2
    assert summary["congestion"]["windows"] == summary["windows"]


def test_summary_validation_errors():
    # Negative duration is invalid (duration 0 is valid and covered above).
    with pytest.raises(ValueError):
        _summary([], [], windows=[], duration=-1.0)
    # build_summary itself validates thresholds even when windows are supplied.
    with pytest.raises(ValueError):
        _summary([], [], windows=[], duration=10.0, thresholds=(0.3, 0.2))
    with pytest.raises(ValueError):
        _summary([], [], windows=[], duration=10.0, thresholds=(0.1, 0.2, 0.3))
    with pytest.raises(ValueError):
        _summary([], [], windows=[], duration=10.0, thresholds=(0.1, 1.2))
    # Non-mapping window entries are rejected.
    with pytest.raises(TypeError):
        _summary([], [], windows=["not-a-window"], duration=10.0)
    # Non-mapping extra is rejected.
    with pytest.raises(TypeError):
        _summary([], [], extra=["bad"])
