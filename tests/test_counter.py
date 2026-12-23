"""Tests for trafficlens.counter (design.md section 5).

Geometry conventions used throughout: frame 1000x1000 px, a vertical counting
line at x = 500 running from the top (y = 0) to the bottom (y = 1000).
Its side value is ``cross((0, 1000), (x - 500, y)) = 1000 * (500 - x)``, so
points left of the line are on the positive side and points right of it on the
negative side.  Moving right -> left is therefore "forward" and left -> right
is "backward" for this line.
"""

from __future__ import annotations

import json
import math

import pytest

from trafficlens.counter import (
    CountingLine,
    CrossingEvent,
    Detection,
    LineCrossingCounter,
    Zone,
)

W = H = 1000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_det(
    track_id: int,
    x: float,
    y: float = 500.0,
    *,
    width: float = 40.0,
    height: float = 40.0,
    class_name: str = "car",
    confidence: float = 0.9,
) -> Detection:
    """Detection whose anchor (bottom-centre) is exactly (x, y)."""
    return Detection(
        track_id,
        class_name,
        confidence,
        (x - width / 2.0, y - height, x + width / 2.0, y),
    )


def vertical_line(
    name: str = "mid",
    x_norm: float = 0.5,
    y0: float = 0.0,
    y1: float = 1.0,
    forward_label: str = "forward-label",
    backward_label: str = "backward-label",
) -> CountingLine:
    return CountingLine(name, (x_norm, y0), (x_norm, y1), forward_label, backward_label)


def make_counter(
    *,
    lines=None,
    zones=(),
    min_track_hits: int = 1,
    count_once_per_line: bool = True,
) -> LineCrossingCounter:
    if lines is None:
        lines = [vertical_line()]
    return LineCrossingCounter(
        W, H, lines, zones, min_track_hits=min_track_hits, count_once_per_line=count_once_per_line
    )


def observe(counter: LineCrossingCounter, frame: int, x: float, y: float = 500.0, **kwargs):
    """Call update for one track; returns the events of that frame."""
    track_id = kwargs.pop("track_id", 1)
    timestamp = kwargs.pop("timestamp", frame / 25.0)
    return counter.update(frame, timestamp, [make_det(track_id, x, y, **kwargs)])


def cross_once(
    counter: LineCrossingCounter,
    track_id: int,
    x_from: float,
    x_to: float,
    *,
    y_from: float = 500.0,
    y_to: float | None = None,
    frame: int = 0,
    **kwargs,
):
    """Seed a track at (x_from, y_from) and then move it to (x_to, y_to)."""
    if y_to is None:
        y_to = y_from
    counter.update(frame, frame / 25.0, [make_det(track_id, x_from, y_from, **kwargs)])
    return counter.update(
        frame + 1, (frame + 1) / 25.0, [make_det(track_id, x_to, y_to, **kwargs)]
    )


# ---------------------------------------------------------------------------
# Data types and geometry primitives
# ---------------------------------------------------------------------------


def test_detection_anchor_is_bottom_centre():
    det = Detection(7, "car", 0.83, (10, 20, 50, 80))
    assert det.anchor == (30.0, 80.0)
    assert det.xyxy == (10.0, 20.0, 50.0, 80.0)
    assert det.track_id == 7 and det.class_name == "car" and det.confidence == 0.83
    # Fractional bottom-centre (odd box width) and int coercion.
    det2 = Detection("3", "bus", 1, (0, 0, 11, 20))
    assert det2.track_id == 3
    assert det2.anchor == (5.5, 20.0)


def test_counting_line_to_pixel_and_signed_side():
    # 200x100 frame: normalized (0.2, 0.2)-(0.8, 0.8) -> pixels (40, 20)-(160, 80)
    line = CountingLine("diag", (0.2, 0.2), (0.8, 0.8))
    assert line.to_pixel(200, 100) == ((40.0, 20.0), (160.0, 80.0))

    # Direct cross-product check against the contract formula.
    start, end = line.to_pixel(200, 100)
    for point in [(0.0, 50.0), (50.0, 0.0), (40.0, 20.0), (100.0, 50.0)]:
        expected = (end[0] - start[0]) * (point[1] - start[1]) - (
            end[1] - start[1]
        ) * (point[0] - start[0])
        assert line.signed_side(point, 200, 100) == pytest.approx(expected)

    # (50, 0) is above-right of the line: negative side. (0, 50) is below-left: positive.
    assert line.signed_side((50.0, 0.0), 200, 100) < 0
    assert line.signed_side((0.0, 50.0), 200, 100) > 0
    assert line.signed_side((40.0, 20.0), 200, 100) == pytest.approx(0.0, abs=1e-9)


def test_counting_line_default_labels_and_side_sign():
    line = CountingLine("l", (0.0, 0.5), (1.0, 0.5))
    # Section 5 defaults.
    assert line.forward_label == "正向"
    assert line.backward_label == "反向"
    # Horizontal line (left -> right): y above the line is negative, below positive.
    assert line.signed_side((300.0, 400.0), W, H) < 0
    assert line.signed_side((300.0, 600.0), W, H) > 0
    assert line.signed_side((300.0, 500.0), W, H) == pytest.approx(0.0, abs=1e-9)
    assert line.side_sign((300.0, 400.0), W, H) == -1
    assert line.side_sign((300.0, 600.0), W, H) == 1
    assert line.side_sign((300.0, 500.0), W, H) == 0
    # 1e-12 px off the line is treated as "on the line" (robust zero handling).
    assert line.side_sign((300.0, 500.0 + 1e-12), W, H) == 0


def test_zone_contains_inside_outside_and_boundary():
    zone = Zone("tri", [(0.2, 0.2), (0.8, 0.2), (0.2, 0.8)])
    assert zone.contains((300.0, 300.0), W, H) is True
    assert zone.contains((500.0, 300.0), W, H) is True
    assert zone.contains((700.0, 700.0), W, H) is False
    assert zone.contains((100.0, 100.0), W, H) is False
    # Bounding-box-only checks would wrongly accept (700, 700); the triangle
    # hypotenuse is x + y = 1000.
    assert zone.contains((700.0, 300.0), W, H) is True  # on hypotenuse
    assert zone.contains((500.0, 500.0), W, H) is True  # on hypotenuse
    assert zone.contains((500.0, 501.0), W, H) is False  # just outside
    assert zone.contains((200.0, 200.0), W, H) is True  # vertex


def test_zone_concave_polygon():
    # L-shape: upper-left corner and arms; (0.7, 0.7) is inside the bbox but outside.
    zone = Zone(
        "L",
        [
            (0.1, 0.1),
            (0.9, 0.1),
            (0.9, 0.4),
            (0.4, 0.4),
            (0.4, 0.9),
            (0.1, 0.9),
        ],
    )
    assert zone.contains((700.0, 700.0), W, H) is False
    assert zone.contains((200.0, 700.0), W, H) is True
    assert zone.contains((700.0, 200.0), W, H) is True
    assert zone.contains((700.0, 400.0), W, H) is True  # boundary of the notch


def test_zone_ray_casting_matches_cv2_reference():
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    polygons = [
        [(0.1, 0.1), (0.9, 0.1), (0.9, 0.4), (0.4, 0.4), (0.4, 0.9), (0.1, 0.9)],
        [(0.2, 0.3), (0.7, 0.1), (0.9, 0.7), (0.5, 0.9), (0.15, 0.75)],
    ]
    for index, points in enumerate(polygons):
        zone = Zone(f"z{index}", points)
        polygon_px = np.array(zone.to_pixel(W, H), dtype=np.float32)
        for xi in range(0, 1001, 37):
            for yi in range(0, 1001, 41):
                distance = cv2.pointPolygonTest(polygon_px, (float(xi), float(yi)), True)
                if abs(distance) < 1e-6:
                    continue  # boundary convention may differ; counter is inclusive
                assert zone.contains((float(xi), float(yi)), W, H) is (distance > 0), (
                    index,
                    xi,
                    yi,
                    distance,
                )


def test_diagonal_and_antidiagonal_direction_convention():
    # Main diagonal (0,0)->(1,1): side = 1000 * (y - x).
    diag = CountingLine("diag", (0.0, 0.0), (1.0, 1.0), "D-F", "D-B")
    counter = make_counter(lines=[diag])
    assert diag.signed_side((700.0, 300.0), W, H) < 0
    assert diag.signed_side((300.0, 700.0), W, H) > 0
    events = cross_once(counter, 1, 700.0, 300.0, y_from=300.0, y_to=700.0)
    assert len(events) == 1
    event = events[0]
    assert event.direction == "forward" and event.direction_label == "D-F"
    assert event.point_px == pytest.approx((500.0, 500.0), abs=1e-9)

    # Reverse direction -> backward.
    counter2 = make_counter(lines=[CountingLine("diag", (0.0, 0.0), (1.0, 1.0), "D-F", "D-B")])
    events = cross_once(counter2, 1, 300.0, 700.0, y_from=700.0, y_to=300.0)
    assert len(events) == 1
    assert events[0].direction == "backward" and events[0].direction_label == "D-B"

    # Anti-diagonal (0,1)->(1,0): side = 1000 * (x + y - 1000).
    anti = CountingLine("anti", (0.0, 1.0), (1.0, 0.0), "A-F", "A-B")
    assert anti.signed_side((100.0, 100.0), W, H) < 0
    assert anti.signed_side((900.0, 900.0), W, H) > 0
    counter3 = make_counter(lines=[anti])
    events = cross_once(counter3, 1, 100.0, 900.0, y_from=100.0, y_to=900.0)
    assert len(events) == 1
    assert events[0].direction == "forward"
    assert events[0].point_px == pytest.approx((500.0, 500.0), abs=1e-9)


def test_horizontal_line_direction():
    line = CountingLine("h", (0.0, 0.5), (1.0, 0.5), "F", "B")
    counter = make_counter(lines=[line])
    # y increases downwards: negative (above) -> positive (below) is forward.
    events = cross_once(counter, 1, 300.0, 300.0, y_from=400.0, y_to=600.0)
    assert len(events) == 1
    assert events[0].direction == "forward"
    assert events[0].point_px == pytest.approx((300.0, 500.0), abs=1e-9)

    counter2 = make_counter(lines=[CountingLine("h", (0.0, 0.5), (1.0, 0.5), "F", "B")])
    events = cross_once(counter2, 1, 300.0, 300.0, y_from=600.0, y_to=400.0)
    assert len(events) == 1
    assert events[0].direction == "backward"


# ---------------------------------------------------------------------------
# Basic crossings
# ---------------------------------------------------------------------------


def test_forward_crossing_event_fields():
    counter = make_counter(min_track_hits=1)
    assert counter.update(0, 0.0, [make_det(1, 600.0, 500.0, class_name="car", confidence=0.86)]) == []
    det = make_det(1, 400.0, 500.0, class_name="car", confidence=0.86)
    events = counter.update(1, 0.04, [det])
    assert len(events) == 1
    event = events[0]
    assert isinstance(event, CrossingEvent)
    assert event.track_id == 1
    assert event.class_name == "car"
    assert event.confidence == pytest.approx(0.86)
    assert event.line_name == "mid"
    assert event.direction == "forward"
    assert event.direction_label == "forward-label"
    assert event.frame_index == 1
    assert event.timestamp == pytest.approx(0.04)
    assert event.point_px[0] == pytest.approx(500.0)
    assert event.point_px[1] == pytest.approx(500.0)
    assert event.point_norm == pytest.approx((0.5, 0.5))
    assert event.bbox == det.xyxy
    assert event.hits == 2
    # Not the first observation: nothing was counted when the state was seeded.
    assert counter.update(2, 0.08, [det]) == []


def test_backward_crossing_uses_backward_label():
    counter = make_counter()
    events = cross_once(counter, 1, 400.0, 600.0)
    assert len(events) == 1
    event = events[0]
    assert event.direction == "backward"
    assert event.direction_label == "backward-label"
    assert event.point_px == pytest.approx((500.0, 500.0))
    assert event.frame_index == 1
    assert event.timestamp == pytest.approx(0.04)
    assert event.hits == 2


def test_default_line_labels_reach_events():
    counter = make_counter(lines=[CountingLine("mid", (0.5, 0.0), (0.5, 1.0))])
    events = cross_once(counter, 1, 600.0, 400.0)
    assert events[0].direction == "forward"
    assert events[0].direction_label == "正向"
    counter2 = make_counter(lines=[CountingLine("mid", (0.5, 0.0), (0.5, 1.0))])
    events = cross_once(counter2, 1, 400.0, 600.0)
    assert events[0].direction == "backward"
    assert events[0].direction_label == "反向"


def test_first_observation_never_counts_even_with_min_hits_one():
    counter = make_counter(min_track_hits=1)
    # A single observation, even of a very confident detection, is state only.
    assert observe(counter, 0, 400.0) == []
    assert observe(counter, 0, 600.0, track_id=2) == []
    # Within the same update call, a new track never produces an event.
    assert counter.update(1, 0.04, [make_det(3, 400.0), make_det(4, 600.0)]) == []
    # The next frames can count.
    assert len(observe(counter, 1, 600.0)) == 1


def test_subpixel_crossing_point():
    counter = make_counter()
    counter.update(0, 0.0, [make_det(1, 620.0, 100.0)])
    events = counter.update(1, 0.04, [make_det(1, 430.0, 260.0)])
    assert len(events) == 1
    expected_y = 100.0 + (620.0 - 500.0) / (620.0 - 430.0) * (260.0 - 100.0)
    assert events[0].point_px[0] == pytest.approx(500.0, abs=1e-9)
    assert events[0].point_px[1] == pytest.approx(expected_y, abs=1e-9)
    assert events[0].point_px[1] == pytest.approx(201.05263157894737, abs=1e-9)
    assert events[0].point_norm[0] == pytest.approx(0.5, abs=1e-12)
    assert events[0].point_norm[1] == pytest.approx(expected_y / H, abs=1e-12)
    assert events[0].direction == "forward"


def test_no_event_without_crossing_same_side():
    counter = make_counter(min_track_hits=1)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []
    for frame, x in enumerate([620.0, 580.0, 700.0, 550.0, 900.0], start=1):
        assert counter.update(frame, frame / 25.0, [make_det(1, x)]) == []
    assert counter.update(10, 0.4, []) == []
    # Still able to count when a real crossing happens later.
    events = counter.update(11, 0.44, [make_det(1, 450.0)])
    assert len(events) == 1 and events[0].direction == "forward"


# ---------------------------------------------------------------------------
# Finite line segment boundaries
# ---------------------------------------------------------------------------


def test_crossing_outside_line_endpoints_not_counted():
    # Vertical line only spans y in [200, 800].
    counter = make_counter(lines=[vertical_line(y0=0.2, y1=0.8)])
    # Cross at y = 100 (above the segment): on the infinite line, off the finite one.
    assert cross_once(counter, 1, 600.0, 400.0, y_from=100.0, y_to=100.0) == []
    # Cross at y = 900 (below the segment): also rejected.
    assert cross_once(counter, 2, 600.0, 400.0, y_from=900.0, y_to=900.0) == []
    # The track state still moved to the other side (last anchor 400, 100):
    # a later real crossing on the finite segment counts once.
    counter2 = make_counter(lines=[vertical_line(y0=0.2, y1=0.8)])
    assert cross_once(counter2, 1, 600.0, 400.0, y_from=100.0, y_to=100.0) == []
    # From the last anchor (400, 100) to (600, 900) the segment crosses the finite
    # line at (500, 500), which is inside [200, 800].
    events = counter2.update(2, 0.08, [make_det(1, 600.0, 900.0)])
    assert len(events) == 1
    assert events[0].direction == "backward"
    assert events[0].point_px == pytest.approx((500.0, 500.0), abs=1e-9)


def test_diagonal_line_extension_outside_finite_segment_not_counted():
    # Segment (200, 200)-(800, 800); the movement crosses the infinite line at
    # (100, 100), which is beyond the segment's start.
    counter = make_counter(lines=[CountingLine("diag", (0.2, 0.2), (0.8, 0.8))])
    assert cross_once(counter, 1, 200.0, 0.0, y_from=0.0, y_to=200.0) == []
    # Same movement but through the finite segment counts.
    counter2 = make_counter(lines=[CountingLine("diag", (0.2, 0.2), (0.8, 0.8))])
    events = cross_once(counter2, 1, 900.0, 300.0, y_from=300.0, y_to=900.0)
    assert len(events) == 1
    assert events[0].point_px == pytest.approx((600.0, 600.0), abs=1e-9)


def test_line_endpoints_are_inclusive_with_tiny_epsilon():
    # Vertical line spans y in [200, 800].  A crossing just inside either
    # endpoint counts; anything beyond the endpoints (even by 0.001 px) does not.
    for y, expected in [
        (200.0, True),
        (800.0, True),
        (200.001, True),
        (799.999, True),
        (199.999, False),
        (800.001, False),
    ]:
        counter = make_counter(lines=[vertical_line(y0=0.2, y1=0.8)])
        events = cross_once(counter, 1, 600.0, 400.0, y_from=y, y_to=y)
        assert (len(events) == 1) is expected, y
        if expected:
            assert events[0].point_px == pytest.approx((500.0, y), abs=1e-9)
    # Well outside, by 1 px, is still rejected (not a bbox/extension shortcut).
    counter = make_counter(lines=[vertical_line(y0=0.2, y1=0.8)])
    assert cross_once(counter, 1, 600.0, 400.0, y_from=199.0, y_to=199.0) == []


def test_intersection_helper_contract():
    line = CountingLine("v", (0.5, 0.2), (0.5, 0.8))
    point = line.intersection((600.0, 500.0), (400.0, 500.0), W, H)
    assert point == pytest.approx((500.0, 500.0), abs=1e-9)
    # Movement segment does not reach the line.
    assert line.intersection((600.0, 500.0), (550.0, 500.0), W, H) is None
    # Parallel movement.
    assert line.intersection((600.0, 500.0), (600.0, 700.0), W, H) is None
    # Outside the finite segment.
    assert line.intersection((600.0, 100.0), (400.0, 100.0), W, H) is None
    # Endpoint can be returned.
    assert line.intersection((600.0, 200.0), (400.0, 200.0), W, H) == pytest.approx(
        (500.0, 200.0), abs=1e-9
    )


# ---------------------------------------------------------------------------
# ROI filtering
# ---------------------------------------------------------------------------


def test_roi_accepts_inside_crossing_and_rejects_outside():
    # Triangle ROI with vertices (200,200), (800,200), (200,800); hypotenuse
    # x + y = 1000.  Crossings happen at x = 500:
    #   y = 250 -> inside, y = 500 -> on the hypotenuse (inclusive), y = 700 -> outside.
    zone = Zone("tri", [(0.2, 0.2), (0.8, 0.2), (0.2, 0.8)])
    counter = make_counter(zones=[zone])
    counter.update(
        0,
        0.0,
        [
            make_det(1, 600.0, 250.0),
            make_det(2, 600.0, 700.0),
            make_det(3, 600.0, 500.0),
        ],
    )
    events = counter.update(
        1,
        0.04,
        [
            make_det(1, 400.0, 250.0),
            make_det(2, 400.0, 700.0),
            make_det(3, 400.0, 500.0),
        ],
    )
    # Track 2 crosses inside the ROI's bounding box but outside the polygon.
    assert [event.track_id for event in events] == [1, 3]
    assert events[0].point_px == pytest.approx((500.0, 250.0))
    assert events[1].point_px == pytest.approx((500.0, 500.0))
    assert all(event.direction == "forward" for event in events)


def test_roi_uses_any_zone():
    # First zone is in the top-left corner, second covers the crossing point.
    zones = [
        Zone("corner", [(0.0, 0.0), (0.1, 0.0), (0.1, 0.1), (0.0, 0.1)]),
        Zone("middle", [(0.4, 0.4), (0.6, 0.4), (0.6, 0.6), (0.4, 0.6)]),
    ]
    counter = make_counter(zones=zones)
    events = cross_once(counter, 1, 600.0, 400.0, y_from=500.0, y_to=500.0)
    assert len(events) == 1
    # A crossing at y = 200 is outside both zones.
    counter2 = make_counter(zones=zones)
    assert cross_once(counter2, 1, 600.0, 400.0, y_from=200.0, y_to=200.0) == []


def test_roi_rejected_crossing_does_not_consume_count_once():
    # ROI covers y in [300, 700]; the line is x = 500.
    zone = Zone("band", [(0.0, 0.3), (1.0, 0.3), (1.0, 0.7), (0.0, 0.7)])
    counter = make_counter(zones=[zone])
    assert counter.update(0, 0.0, [make_det(1, 600.0, 100.0)]) == []
    # Cross outside the ROI (y = 100): rejected, but the track is now on the + side.
    assert counter.update(1, 0.04, [make_det(1, 400.0, 100.0)]) == []
    assert counter.update(2, 0.08, [make_det(1, 400.0, 500.0)]) == []
    # Cross back inside the ROI: still the first counted crossing for this track.
    events = counter.update(3, 0.12, [make_det(1, 600.0, 500.0)])
    assert len(events) == 1
    assert events[0].direction == "backward"
    assert events[0].point_px == pytest.approx((500.0, 500.0))
    assert events[0].hits == 4
    # And now count_once suppresses further crossings.
    counter.update(4, 0.16, [make_det(1, 400.0, 500.0)])
    events = counter.update(5, 0.20, [make_det(1, 600.0, 500.0)])
    assert events == []


# ---------------------------------------------------------------------------
# min_track_hits
# ---------------------------------------------------------------------------


def test_min_track_hits_blocks_early_crossing_but_later_crossing_counts():
    counter = make_counter(min_track_hits=3)
    # hit 1: seed at x = 600 (negative side)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []
    # hit 2: crossing to x = 400 with only 2 hits -> not counted
    assert counter.update(1, 0.04, [make_det(1, 400.0)]) == []
    # hit 3: same side, threshold now met
    assert counter.update(2, 0.08, [make_det(1, 400.0)]) == []
    # hit 4: crossing back -> backward, counted with hits == 4
    events = counter.update(3, 0.12, [make_det(1, 600.0)])
    assert len(events) == 1
    assert events[0].direction == "backward"
    assert events[0].frame_index == 3
    assert events[0].timestamp == pytest.approx(0.12)
    assert events[0].hits == 4


def test_min_track_hits_reached_on_the_crossing_frame_allows_count():
    counter = make_counter(min_track_hits=3)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []  # hit 1
    assert counter.update(1, 0.04, [make_det(1, 550.0)]) == []  # hit 2, same side
    events = counter.update(2, 0.08, [make_det(1, 450.0)])  # hit 3, crossing
    assert len(events) == 1
    assert events[0].hits == 3
    assert events[0].direction == "forward"
    assert events[0].point_px == pytest.approx((500.0, 500.0), abs=1e-9)


def test_min_track_hits_counts_only_observed_frames():
    counter = make_counter(min_track_hits=3)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []  # hit 1
    # Four frames elapse with no observation of track 1; hits stay at 1.
    for frame in range(1, 5):
        assert counter.update(frame, frame / 25.0, []) == []
    # Crossing on the second observation: only 2 hits -> not counted.
    assert counter.update(5, 0.2, [make_det(1, 400.0)]) == []
    # Third observation, same side: threshold reached, but no crossing.
    assert counter.update(6, 0.24, [make_det(1, 400.0)]) == []
    # Fourth observation (frames 0, 5, 6, 7): crossing back counts with hits == 4.
    events = counter.update(7, 0.28, [make_det(1, 600.0)])
    assert len(events) == 1
    assert events[0].hits == 4
    assert events[0].frame_index == 7


# ---------------------------------------------------------------------------
# count_once_per_line and re-crossing
# ---------------------------------------------------------------------------


def test_count_once_true_counts_pair_once():
    counter = make_counter(count_once_per_line=True)
    observed = []
    for frame, x in enumerate([600.0, 400.0, 600.0, 400.0, 600.0]):
        observed.append(observe(counter, frame, x))
    assert [len(events) for events in observed] == [0, 1, 0, 0, 0]
    assert observed[1][0].direction == "forward"
    assert observed[1][0].hits == 2


def test_count_once_false_allows_recrossing_both_directions():
    counter = make_counter(count_once_per_line=False)
    xs = [600.0, 400.0, 600.0, 400.0, 400.0, 600.0]
    events = []
    for frame, x in enumerate(xs):
        events.extend(observe(counter, frame, x))
    assert [event.direction for event in events] == [
        "forward",
        "backward",
        "forward",
        "backward",
    ]
    assert [event.direction_label for event in events] == [
        "forward-label",
        "backward-label",
        "forward-label",
        "backward-label",
    ]
    assert [event.hits for event in events] == [2, 3, 4, 6]
    assert [event.frame_index for event in events] == [1, 2, 3, 5]
    assert [event.timestamp for event in events] == pytest.approx([0.04, 0.08, 0.12, 0.2])


def test_count_once_is_per_track_and_per_line():
    # Two tracks cross the same line: each counts once.
    counter = make_counter(count_once_per_line=True)
    for frame, x in enumerate([600.0, 400.0, 600.0, 400.0]):
        events = counter.update(
            frame,
            frame / 25.0,
            [make_det(1, x, 300.0), make_det(2, x, 700.0)],
        )
        if frame == 1:
            assert sorted(event.track_id for event in events) == [1, 2]
            assert all(event.direction == "forward" for event in events)
        else:
            assert events == []
    # A third track still counts on the same line.
    events = cross_once(counter, 3, 600.0, 400.0, y_from=500.0)
    assert [event.track_id for event in events] == [3]


def test_multiple_lines_same_track_and_frame():
    # Line A at x=400, line B at x=600; a single move 700 -> 300 crosses both.
    lines = [
        CountingLine("A", (0.4, 0.0), (0.4, 1.0), "A-fwd", "A-bwd"),
        CountingLine("B", (0.6, 0.0), (0.6, 1.0), "B-fwd", "B-bwd"),
    ]
    counter = make_counter(lines=lines)
    counter.update(0, 0.0, [make_det(1, 700.0)])
    events = counter.update(1, 0.04, [make_det(1, 300.0)])
    assert len(events) == 2
    assert [event.line_name for event in events] == ["A", "B"]  # configured order
    assert [event.direction for event in events] == ["forward", "forward"]
    assert [event.direction_label for event in events] == ["A-fwd", "B-fwd"]
    assert events[0].point_px == pytest.approx((400.0, 500.0), abs=1e-9)
    assert events[1].point_px == pytest.approx((600.0, 500.0), abs=1e-9)
    assert all(event.track_id == 1 and event.hits == 2 for event in events)


def test_multiple_lines_count_once_independent_and_recross_with_count_once_false():
    lines = [
        CountingLine("A", (0.3, 0.0), (0.3, 1.0), "A-fwd", "A-bwd"),
        CountingLine("B", (0.7, 0.0), (0.7, 1.0), "B-fwd", "B-bwd"),
    ]

    # count_once=True: each line at most once, and crossing two lines at once
    # is counted once per line.
    counter = make_counter(lines=lines, count_once_per_line=True)
    events = []
    for frame, x in enumerate([800.0, 500.0, 200.0, 800.0]):
        events.extend(observe(counter, frame, x))
    assert [(event.line_name, event.direction) for event in events] == [
        ("B", "forward"),  # 800 -> 500 crosses B at 700
        ("A", "forward"),  # 500 -> 200 crosses A at 300
    ]
    # The final 200 -> 800 move crosses both lines again but both are counted.
    assert events[0].point_px == pytest.approx((700.0, 500.0), abs=1e-9)
    assert events[1].point_px == pytest.approx((300.0, 500.0), abs=1e-9)

    # count_once=False: the same trajectory counts every crossing, including
    # both lines in a single frame.
    counter = make_counter(lines=lines, count_once_per_line=False)
    events = []
    for frame, x in enumerate([800.0, 500.0, 200.0, 800.0]):
        events.extend(observe(counter, frame, x))
    assert [(event.line_name, event.direction) for event in events] == [
        ("B", "forward"),
        ("A", "forward"),
        ("A", "backward"),
        ("B", "backward"),
    ]


# ---------------------------------------------------------------------------
# On-line anchors (zero side) and state robustness
# ---------------------------------------------------------------------------


def test_track_on_line_then_leaving_uses_last_offline_side():
    counter = make_counter(min_track_hits=1)
    # hit 1: negative side
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []
    # hit 2: anchor exactly on the line -> no count yet, side remembered as negative
    assert counter.update(1, 0.04, [make_det(1, 500.0)]) == []
    # hit 3: leaves on the positive side -> forward crossing, point = on-line anchor
    events = counter.update(2, 0.08, [make_det(1, 400.0)])
    assert len(events) == 1
    assert events[0].direction == "forward"
    assert events[0].point_px == pytest.approx((500.0, 500.0), abs=1e-9)
    assert events[0].hits == 3


def test_track_landing_on_line_then_returning_same_side_does_not_count():
    counter = make_counter(min_track_hits=1)
    for frame, x in enumerate([600.0, 500.0, 600.0, 500.0, 620.0]):
        assert observe(counter, frame, x) == []


def test_first_observation_on_line_records_no_side():
    counter = make_counter(min_track_hits=1)
    # First observation on the line (sign 0), then moving to the positive side:
    # there is no known side to cross from, so nothing counts.  The positive
    # side is now remembered, so the next move to the negative side counts.
    assert counter.update(0, 0.0, [make_det(1, 500.0)]) == []
    assert counter.update(1, 0.04, [make_det(1, 400.0)]) == []
    events = counter.update(2, 0.08, [make_det(1, 600.0)])
    assert len(events) == 1
    assert events[0].direction == "backward"
    assert events[0].hits == 3
    assert events[0].point_px == pytest.approx((500.0, 500.0), abs=1e-9)


def test_missing_frames_use_last_known_anchor():
    counter = make_counter(min_track_hits=2, count_once_per_line=True)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []  # hit 1
    # Track 1 is absent for frames 1..3; an empty frame does not corrupt state.
    assert counter.update(1, 0.04, []) == []
    # Another track is observed while track 1 is missing.
    assert counter.update(2, 0.08, [make_det(2, 600.0)]) == []
    assert counter.update(3, 0.12, []) == []
    # Track 1 reappears on the other side: evaluated with last anchor (600, 500),
    # so the virtual segment crosses at (500, 500); hits == 2 (no hits for gaps).
    events = counter.update(4, 0.16, [make_det(1, 400.0)])
    assert len(events) == 1
    event = events[0]
    assert event.track_id == 1
    assert event.frame_index == 4
    assert event.timestamp == pytest.approx(0.16)
    assert event.hits == 2
    assert event.direction == "forward"
    assert event.point_px == pytest.approx((500.0, 500.0), abs=1e-9)
    # Track 2 crosses independently in the same frame: it was seeded once at
    # frame 2 and is seen again at frame 5, so its hits == 2.
    events = counter.update(5, 0.20, [make_det(2, 400.0)])
    assert len(events) == 1 and events[0].track_id == 2 and events[0].hits == 2


def test_missing_frames_same_side_then_cross_later():
    counter = make_counter(min_track_hits=1, count_once_per_line=True)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []
    assert counter.update(7, 0.28, []) == []
    # Reappears on the same side after a gap: no event, state just updates.
    assert counter.update(8, 0.32, [make_det(1, 580.0)]) == []
    events = counter.update(9, 0.36, [make_det(1, 400.0)])
    assert len(events) == 1
    assert events[0].hits == 3
    assert events[0].frame_index == 9
    assert events[0].timestamp == pytest.approx(0.36)


def test_gap_then_recross_with_count_once_false():
    counter = make_counter(min_track_hits=1, count_once_per_line=False)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []
    events = counter.update(1, 0.04, [make_det(1, 400.0)])
    assert [event.direction for event in events] == ["forward"]
    # Absent for three frames, then reappears on the negative side: the virtual
    # segment from the last anchor (400, 500) crosses at (500, 500).
    assert counter.update(2, 0.08, []) == []
    assert counter.update(3, 0.12, []) == []
    assert counter.update(4, 0.16, []) == []
    events = counter.update(5, 0.20, [make_det(1, 600.0)])
    assert [event.direction for event in events] == ["backward"]
    assert events[0].hits == 3
    assert events[0].frame_index == 5


def test_duplicate_track_observation_uses_first_only():
    counter = make_counter(min_track_hits=1, count_once_per_line=False)
    # Frame 0: same track id twice on opposite sides.  Only the first seeds state.
    assert counter.update(0, 0.0, [make_det(1, 600.0, 300.0), make_det(1, 400.0, 300.0)]) == []
    # Frame 1: duplicates again, first one crosses while the second is ignored.
    events = counter.update(1, 0.04, [make_det(1, 400.0, 300.0), make_det(1, 600.0, 700.0)])
    assert len(events) == 1
    assert events[0].direction == "forward"
    assert events[0].hits == 2
    assert events[0].point_px == pytest.approx((500.0, 300.0), abs=1e-9)


def test_duplicate_observation_does_not_inflate_hits():
    counter = make_counter(min_track_hits=4, count_once_per_line=True)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []  # hit 1
    # Duplicate same-side detections in one frame must count as one observation.
    assert counter.update(1, 0.04, [make_det(1, 700.0), make_det(1, 700.0)]) == []  # hit 2
    # Crossing on hit 3 -> below threshold 4, not counted.
    assert counter.update(2, 0.08, [make_det(1, 400.0)]) == []
    assert counter.update(3, 0.12, [make_det(1, 400.0)]) == []  # hit 4
    events = counter.update(4, 0.16, [make_det(1, 600.0)])  # hit 5, crossing back
    assert len(events) == 1
    assert events[0].hits == 5
    assert events[0].direction == "backward"


def test_detection_order_does_not_affect_distinct_tracks():
    def run(order):
        counter = make_counter(min_track_hits=1, count_once_per_line=False)
        seeded = {
            "a": make_det(1, 600.0, 300.0),
            "b": make_det(2, 400.0, 700.0),
        }
        counter.update(0, 0.0, [seeded[key] for key in order])
        moved = {
            "a": make_det(1, 400.0, 300.0),  # forward
            "b": make_det(2, 600.0, 700.0),  # backward
        }
        events = counter.update(1, 0.04, [moved[key] for key in order])
        return sorted(
            (event.track_id, event.direction, event.point_px, event.hits)
            for event in events
        )

    assert run(["a", "b"]) == run(["b", "a"])
    events = run(["a", "b"])
    assert events == [
        (1, "forward", (500.0, 300.0), 2),
        (2, "backward", (500.0, 700.0), 2),
    ]


# ---------------------------------------------------------------------------
# CrossingEvent.to_dict
# ---------------------------------------------------------------------------


def test_crossing_event_to_dict_exact_fields_and_json_serializable():
    counter = make_counter()
    events = cross_once(counter, 1, 600.0, 400.0, y_from=450.0, y_to=450.0)
    event = events[0]
    data = event.to_dict()
    assert set(data) == {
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
    }
    assert data["track_id"] == 1 and type(data["track_id"]) is int
    assert data["class_name"] == "car"
    assert type(data["confidence"]) is float
    assert data["line_name"] == "mid"
    assert data["direction"] == "forward"
    assert data["direction_label"] == "forward-label"
    assert data["frame_index"] == 1 and type(data["frame_index"]) is int
    assert type(data["timestamp"]) is float
    assert isinstance(data["point_px"], list) and len(data["point_px"]) == 2
    assert all(type(value) is float for value in data["point_px"])
    assert data["point_px"] == pytest.approx([500.0, 450.0])
    assert isinstance(data["point_norm"], list)
    assert all(type(value) is float for value in data["point_norm"])
    assert data["point_norm"] == pytest.approx([0.5, 0.45])
    assert isinstance(data["bbox"], list) and len(data["bbox"]) == 4
    assert all(type(value) is float for value in data["bbox"])
    assert data["bbox"] == list(event.bbox)
    assert data["hits"] == 2 and type(data["hits"]) is int
    # Round-trips through strict JSON (no numpy scalars, no NaN/Infinity).
    text = json.dumps(data, ensure_ascii=False, allow_nan=False)
    assert json.loads(text) == data
    # Coordinates are plain Python floats on the dataclass itself too.
    assert all(isinstance(value, float) for value in event.point_px)


def test_crossing_event_to_dict_on_manually_built_event():
    event = CrossingEvent(
        track_id=5,
        class_name="truck",
        confidence=0.5,
        line_name="L",
        direction="backward",
        direction_label="驶离",
        frame_index=9,
        timestamp=1.25,
        point_px=(10.5, 20.5),
        point_norm=(0.1, 0.2),
        bbox=(1.0, 2.0, 3.0, 4.0),
        hits=7,
    )
    assert event.to_dict()["point_px"] == [10.5, 20.5]
    assert event.to_dict()["bbox"] == [1.0, 2.0, 3.0, 4.0]
    assert json.loads(json.dumps(event.to_dict()))["direction"] == "backward"


# ---------------------------------------------------------------------------
# Config-object coercion and validation
# ---------------------------------------------------------------------------


def test_accepts_config_line_and_polygon_objects():
    from trafficlens.config import LineConfig, PolygonConfig

    line_cfg = LineConfig("mainline", (0.5, 0.0), (0.5, 1.0), "驶近", "驶离")
    roi_cfg = PolygonConfig(
        "carriageway", [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)]
    )
    counter = LineCrossingCounter(
        W, H, [line_cfg], [roi_cfg], min_track_hits=1, count_once_per_line=True
    )
    assert isinstance(counter.lines[0], CountingLine)
    assert counter.lines[0].forward_label == "驶近"
    assert isinstance(counter.zones[0], Zone)
    events = cross_once(counter, 1, 600.0, 400.0, y_from=500.0, y_to=500.0)
    assert len(events) == 1
    assert events[0].line_name == "mainline"
    assert events[0].direction_label == "驶近"
    # A crossing at y = 100 is outside the ROI.
    counter2 = LineCrossingCounter(
        W, H, [line_cfg], [roi_cfg], min_track_hits=1, count_once_per_line=True
    )
    assert cross_once(counter2, 1, 600.0, 400.0, y_from=100.0, y_to=100.0) == []


def test_accepts_mapping_and_single_line_convenience():
    counter = LineCrossingCounter(
        W,
        H,
        [{"name": "m", "start": (0.5, 0.0), "end": (0.5, 1.0), "forward_label": "F", "backward_label": "B"}],
        min_track_hits=1,
    )
    events = cross_once(counter, 1, 600.0, 400.0)
    assert events[0].line_name == "m" and events[0].direction_label == "F"

    # A single CountingLine object (not wrapped in a list) is accepted too.
    counter2 = LineCrossingCounter(W, H, vertical_line(), min_track_hits=1)
    assert len(cross_once(counter2, 1, 600.0, 400.0)) == 1


def test_accepts_single_raw_polygon_for_zones():
    # A bare normalized polygon (not wrapped in a list) is accepted as one ROI.
    counter = LineCrossingCounter(
        W,
        H,
        [vertical_line()],
        [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        min_track_hits=1,
    )
    assert len(counter.zones) == 1
    events = cross_once(counter, 1, 600.0, 400.0, y_from=500.0, y_to=500.0)
    assert len(events) == 1
    counter2 = LineCrossingCounter(
        W,
        H,
        [vertical_line()],
        [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
        min_track_hits=1,
    )
    assert cross_once(counter2, 1, 600.0, 400.0, y_from=100.0, y_to=100.0) == []


def test_counter_without_lines_returns_no_events():
    counter = LineCrossingCounter(W, H, [], min_track_hits=1)
    assert counter.update(0, 0.0, [make_det(1, 600.0)]) == []
    assert counter.update(1, 0.04, [make_det(1, 400.0)]) == []


def test_validation_errors():
    with pytest.raises(ValueError):
        CountingLine("", (0.5, 0.0), (0.5, 1.0))
    with pytest.raises(ValueError):
        CountingLine("bad", (1.5, 0.0), (0.5, 1.0))
    with pytest.raises(ValueError):
        CountingLine("same", (0.5, 0.5), (0.5, 0.5))
    with pytest.raises(ValueError):
        Zone("short", [(0.1, 0.1), (0.2, 0.2)])
    with pytest.raises(ValueError):
        Zone("bad", [(0.1, 0.1), (1.2, 0.2), (0.2, 0.2)])
    with pytest.raises(ValueError):
        LineCrossingCounter(0, H, [vertical_line()])
    with pytest.raises(ValueError):
        LineCrossingCounter(W, H, [vertical_line()], min_track_hits=0)
    with pytest.raises(ValueError):
        LineCrossingCounter(W, H, [vertical_line("dup"), vertical_line("dup", x_norm=0.4)])
    with pytest.raises(ValueError):
        vertical_line().signed_side("not-a-point", W, H)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Detection(1, "car", 0.9, (0.0, 0.0, 1.0))  # bad bbox arity


def test_validation_does_not_reject_edge_coordinates():
    # Combined corner-to-corner line and full-frame-ish ROI are valid normalized geometry.
    line = CountingLine("corner", (0.0, 0.0), (1.0, 1.0))
    zone = Zone("all", [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    counter = LineCrossingCounter(W, H, [line], [zone], min_track_hits=1)
    events = cross_once(counter, 1, 700.0, 300.0, y_from=300.0, y_to=700.0)
    assert len(events) == 1
    assert events[0].point_px == pytest.approx((500.0, 500.0), abs=1e-9)
    assert math.isclose(events[0].point_norm[0], 0.5, abs_tol=1e-12)
