"""Synthetic tests for TrafficLens visualisation.

These tests deliberately use lightweight duck-typed stand-ins for
``Detection`` / ``CrossingEvent`` so the visual layer is verified in isolation
from the counting core.  The annotator accepts both objects and mappings.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

import trafficlens.visualize as visualize
from trafficlens.config import AnalysisConfig
from trafficlens.visualize import (
    CLASS_COLORS,
    FrameAnnotator,
    class_color,
    preview_frame,
)

W, H = 1280, 720
_UNSET = object()

DEFAULT_LINE = {
    "name": "mainline",
    "start": [0.18, 0.82],
    "end": [1.0, 0.76],
    "forward_label": "驶近",
    "backward_label": "驶离",
}
DEFAULT_POLYGON = {
    "name": "carriageway",
    "points": [
        [0.20, 0.32],
        [0.65, 0.32],
        [1.0, 0.62],
        [1.0, 1.0],
        [0.25, 1.0],
        [0.20, 0.80],
    ],
}


@dataclass
class FakeDetection:
    track_id: int | None
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]


@dataclass
class FakeEvent:
    track_id: int
    class_name: str
    confidence: float
    line_name: str
    direction: str
    direction_label: str
    frame_index: int
    timestamp: float
    point_px: tuple[float, float]
    point_norm: tuple[float, float]
    bbox: tuple[float, float, float, float]
    hits: int


def make_config(
    *,
    lines: list | None = None,
    polygons: list | object = _UNSET,
    use_roi: bool = True,
    show_roi: bool = True,
    show_trails: bool = True,
) -> AnalysisConfig:
    if lines is None:
        lines = [dict(DEFAULT_LINE)]
    if polygons is _UNSET:
        polygons = [dict(DEFAULT_POLYGON)]
    data = {
        "source": "synthetic.mp4",
        "model": "yolo11n.pt",
        "tracker": "bytetrack.yaml",
        "conf": 0.25,
        "iou": 0.5,
        "imgsz": 640,
        "device": "cpu",
        "counting": {
            "lines": lines,
            "polygons": polygons,
            "use_roi": use_roi,
            "min_track_hits": 3,
            "count_once_per_line": True,
        },
        "analytics": {
            "flow_window_sec": 10.0,
            "occupancy_thresholds": [0.06, 0.14],
            "occupancy_scale": 0.25,
        },
        "output": {
            "dir": "outputs/run",
            "save_video": True,
            "show_trails": show_trails,
            "show_roi": show_roi,
        },
    }
    return AnalysisConfig.from_dict(data)


def make_frame(width: int = W, height: int = H) -> np.ndarray:
    """Deterministic synthetic road-ish frame (BGR uint8)."""
    yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    img = np.empty((height, width, 3), dtype=np.float32)
    img[..., 0] = 45.0 + 55.0 * yy + 25.0 * xx
    img[..., 1] = 70.0 + 80.0 * yy + 10.0 * xx
    img[..., 2] = 95.0 + 70.0 * yy + 30.0 * xx
    return np.clip(img, 0, 255).astype(np.uint8)


def norm_px(x: float, y: float, width: int = W, height: int = H) -> tuple[int, int]:
    return (int(round(x * (width - 1))), int(round(y * (height - 1))))


def make_event(
    *,
    track_id: int = 12,
    class_name: str = "car",
    frame_index: int = 10,
    timestamp: float = 0.4,
    point: tuple[float, float] = (470.0, 596.0),
    direction: str = "forward",
    direction_label: str = "驶近",
) -> FakeEvent:
    return FakeEvent(
        track_id=track_id,
        class_name=class_name,
        confidence=0.86,
        line_name="mainline",
        direction=direction,
        direction_label=direction_label,
        frame_index=frame_index,
        timestamp=timestamp,
        point_px=point,
        point_norm=(point[0] / W, point[1] / H),
        bbox=(point[0] - 40, point[1] - 50, point[0] + 40, point[1]),
        hits=5,
    )


def two_detections() -> list[FakeDetection]:
    return [
        FakeDetection(12, "car", 0.86, (400.0, 420.0, 520.0, 520.0)),
        FakeDetection(5, "truck", 0.71, (700.0, 430.0, 860.0, 530.0)),
    ]


def draw_default(ann: FrameAnnotator, frame: np.ndarray, **overrides) -> np.ndarray:
    kwargs = dict(
        frame_index=10,
        timestamp=0.4,
        fps=8.4,
        total=12,
        counts_by_class={"car": 8, "motorcycle": 1, "bus": 0, "truck": 3},
        occupancy=0.043,
        crossed_track_ids=None,
    )
    kwargs.update(overrides)
    detections = kwargs.pop("detections", [])
    events = kwargs.pop("events", [])
    return ann.draw(frame, detections, events, **kwargs)


@pytest.fixture(scope="module")
def frame() -> np.ndarray:
    return make_frame()


# ---------------------------------------------------------------------------
# preview_frame
# ---------------------------------------------------------------------------


def test_preview_shape_dtype_and_no_mutation(frame):
    original = frame.copy()
    out = preview_frame(frame, make_config())
    assert isinstance(out, np.ndarray)
    assert out.shape == frame.shape == (H, W, 3)
    assert out.dtype == np.uint8
    assert out is not frame
    assert np.array_equal(frame, original), "preview_frame must not modify its input"
    # Something was drawn.
    assert not np.array_equal(out, frame)


def test_preview_draws_counting_line_pixels(frame):
    config = make_config(polygons=[], use_roi=False)
    out = preview_frame(frame, config)
    # Point on the line at t=0.12 (away from arrow labels / legend).
    x = 0.18 + (1.0 - 0.18) * 0.12
    y = 0.82 + (0.76 - 0.82) * 0.12
    px, py = norm_px(x, y)
    region = out[py - 4 : py + 5, px - 4 : px + 5]
    original = frame[py - 4 : py + 5, px - 4 : px + 5]
    changed = np.any(region != original, axis=2)
    assert changed.any(), "counting line pixels were not drawn"
    # The line is bright signal yellow (BGR), so the brightest changed pixel
    # must be much brighter than the mid-tone background.
    bright = region[changed].max(axis=1)
    assert int(bright.max()) >= 180
    # The sky region between HUD panels and above the ROI stays untouched.
    assert np.array_equal(out[70:120, 600:700], frame[70:120, 600:700])


def test_preview_roi_translucent_only_when_enabled(frame):
    inside = norm_px(0.85, 0.92)  # inside the carriageway polygon, below the line
    px, py = inside

    with_roi = preview_frame(frame, make_config(use_roi=True))
    without_roi = preview_frame(frame, make_config(use_roi=False))

    patch_with = with_roi[py - 5 : py + 6, px - 5 : px + 6]
    patch_without = without_roi[py - 5 : py + 6, px - 5 : px + 6]
    patch_orig = frame[py - 5 : py + 6, px - 5 : px + 6]

    assert np.array_equal(patch_without, patch_orig), "ROI must not be drawn when use_roi=False"
    assert not np.array_equal(patch_with, patch_orig)
    # Translucent, not an opaque flat fill: the alpha blend keeps some of the
    # underlying frame contrast in this patch.
    assert patch_with.std() > 0.5
    blended_expected = (0.8 * patch_orig.astype(np.float32) + 0.2 * np.array([70, 190, 110])).astype(np.uint8)
    assert np.abs(patch_with.astype(np.int16) - blended_expected.astype(np.int16)).max() <= 2


def test_preview_arrow_directions(frame):
    # Horizontal line: forward (negative -> positive side) is downward.
    config = make_config(
        lines=[{"name": "cross", "start": [0.2, 0.5], "end": [0.8, 0.5], "forward_label": "IN", "backward_label": "OUT"}],
        polygons=[],
        use_roi=False,
    )
    out = preview_frame(frame, config)

    def yellow_count(region: np.ndarray) -> int:
        b, g, r = region[..., 0].astype(int), region[..., 1].astype(int), region[..., 2].astype(int)
        return int(((r > 180) & (g > 160) & (b < 120)).sum())

    def orange_count(region: np.ndarray) -> int:
        b, g, r = region[..., 0].astype(int), region[..., 1].astype(int), region[..., 2].astype(int)
        return int(((r > 180) & (g > 110) & (g < 235) & (b < 150)).sum())

    # Forward arrow base at t=0.72, pointing downward (positive y), length 48px.
    # x = (0.2 + 0.6 * 0.72) * (W - 1) ≈ 808.
    fwd_region = out[365:430, 782:842]
    assert yellow_count(fwd_region) > 20, "FWD arrow should point to the positive (lower) side"
    # Backward arrow base at t=0.28, pointing upward.  x ≈ 470.
    bwd_region = out[285:350, 444:504]
    assert orange_count(bwd_region) > 15, "BWD arrow should point to the negative (upper) side"


def test_preview_handles_empty_geometry(frame):
    config = make_config(lines=[], polygons=[], use_roi=False)
    original = frame.copy()
    out = preview_frame(frame, config)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert np.array_equal(frame, original)
    assert not np.array_equal(out, frame)  # title/legend still rendered


def test_preview_deterministic(frame):
    config = make_config()
    a = preview_frame(frame, config)
    b = preview_frame(frame.copy(), config)
    assert np.array_equal(a, b)


def test_preview_uses_ascii_labels(monkeypatch, frame):
    texts: list[str] = []
    real_put_text = visualize.cv2.putText

    def spy(img, text, *args, **kwargs):
        texts.append(str(text))
        return real_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(visualize.cv2, "putText", spy)
    preview_frame(frame, make_config())
    assert texts, "preview should draw text"
    assert all(t.isascii() for t in texts), f"non-ASCII video text: {[t for t in texts if not t.isascii()]}"
    assert "TrafficLens" in texts
    assert "LEGEND" in texts
    assert "FWD" in texts and "BWD" in texts
    assert "mainline" in texts
    assert any("ROI ON" in t for t in texts)
    assert not any("驶近" in t or "驶离" in t for t in texts)


# ---------------------------------------------------------------------------
# FrameAnnotator
# ---------------------------------------------------------------------------


def test_annotator_empty_inputs_shape_dtype_and_no_mutation(frame):
    config = make_config()
    annotator = FrameAnnotator(W, H, config)
    original = frame.copy()
    out = annotator.draw(
        frame,
        [],
        [],
        frame_index=0,
        timestamp=0.0,
        fps=0.0,
        total=0,
        counts_by_class={},
        occupancy=0.0,
    )
    assert out.shape == frame.shape == (H, W, 3)
    assert out.dtype == np.uint8
    assert out is not frame
    assert np.array_equal(frame, original), "FrameAnnotator.draw must not modify its input"
    assert not np.array_equal(out, frame)


def test_annotator_does_not_mutate_with_detections_and_events(frame):
    config = make_config()
    annotator = FrameAnnotator(W, H, config)
    original = frame.copy()
    event = make_event()
    annotator.draw(
        frame,
        two_detections(),
        [event],
        frame_index=10,
        timestamp=0.4,
        fps=8.4,
        total=12,
        counts_by_class={"car": 8, "motorcycle": 1, "bus": 0, "truck": 3},
        occupancy=0.043,
        crossed_track_ids={12},
    )
    assert np.array_equal(frame, original)


def test_annotator_draws_boxes_with_class_colours(frame):
    config = make_config()
    annotator = FrameAnnotator(W, H, config)
    base = draw_default(FrameAnnotator(W, H, config), frame)
    dets = two_detections()
    with_boxes = draw_default(annotator, frame, detections=dets)

    # The box border region must change relative to the no-detection frame.
    region = with_boxes[415:530, 395:530]
    base_region = base[415:530, 395:530]
    assert int(np.any(region != base_region, axis=2).sum()) > 100

    # Car class colour appears on the box outline (allowing AA tolerance).
    car_bgr = np.array(CLASS_COLORS["car"], dtype=np.int16)
    diff = np.abs(region.astype(np.int16) - car_bgr).max(axis=2)
    assert int((diff <= 12).sum()) > 20, "car box should use the car class colour"

    # The road area away from the boxes/ROI top should be untouched by boxes.
    assert np.array_equal(with_boxes[70:120, 600:700], base[70:120, 600:700])


def test_annotator_handles_multiple_resolutions_and_geometry_change(frame):
    config = make_config()
    small = make_frame(640, 360)
    out = FrameAnnotator(640, 360, config).draw(
        small,
        [FakeDetection(1, "car", 0.5, (100, 100, 220, 200))],
        [],
        frame_index=3,
        timestamp=0.12,
        fps=5.0,
        total=1,
        counts_by_class={"car": 1},
        occupancy=0.05,
    )
    assert out.shape == small.shape == (360, 640, 3)
    assert out.dtype == np.uint8

    # A frame with a different size than the constructor still renders into
    # the input frame's geometry (static layers rebuilt lazily).
    other = FrameAnnotator(W, H, config).draw(
        make_frame(800, 450), [], [], frame_index=0, timestamp=0.0, fps=0.0, total=0,
        counts_by_class={}, occupancy=0.0,
    )
    assert other.shape == (450, 800, 3)


def test_annotator_hud_in_corners_and_road_untouched(frame):
    config = make_config()
    a = draw_default(
        FrameAnnotator(W, H, config), frame,
        frame_index=0, timestamp=0.0, fps=2.0, total=0, counts_by_class={}, occupancy=0.0,
    )
    b = draw_default(
        FrameAnnotator(W, H, config), frame,
        frame_index=300, timestamp=12.5, fps=9.5, total=42,
        counts_by_class={"car": 30, "motorcycle": 2, "bus": 1, "truck": 9}, occupancy=0.12,
    )
    diff = np.any(a != b, axis=2)
    # Left HUD (total, classes, time) changed.
    assert int(diff[:230, :300].sum()) > 200
    # Right HUD (occupancy, FPS, frame) changed.
    assert int(diff[:230, W - 330 :].sum()) > 200
    # Sky/road between the HUD panels stays identical (HUD does not cover it).
    assert not diff[60:150, 520:760].any()
    # Road below the HUD and away from the line is untouched with no dets.
    assert not diff[240:400, 400:900].any()


def test_annotator_labels_ascii_and_event_overlay(monkeypatch, frame):
    texts: list[str] = []
    real_put_text = visualize.cv2.putText

    def spy(img, text, *args, **kwargs):
        texts.append(str(text))
        return real_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(visualize.cv2, "putText", spy)
    config = make_config()
    annotator = FrameAnnotator(W, H, config)
    event = make_event()
    annotator.draw(
        frame,
        two_detections(),
        [event],
        frame_index=10,
        timestamp=0.4,
        fps=8.4,
        total=12,
        counts_by_class={"car": 8, "motorcycle": 1, "bus": 0, "truck": 3},
        occupancy=0.12,
        crossed_track_ids={12},
    )
    assert texts
    assert all(t.isascii() for t in texts), f"non-ASCII video text: {[t for t in texts if not t.isascii()]}"

    # Box labels: "car #12 0.86" (+ "[C]" for counted tracks), truck unmarked.
    assert "car #12 0.86 [C]" in texts
    assert "truck #5 0.71" in texts
    # Recent crossing highlight.
    assert sum("COUNT #12" in t for t in texts) >= 2
    assert "car #12 0.86" not in texts  # the counted car carries the badge
    # HUD and line labels.
    assert "TrafficLens" in texts
    assert "TOTAL COUNT" in texts
    assert "PROCESS FPS" in texts
    assert "OCCUPANCY (2D BBOX AREA)" in texts
    assert "12.0%" in texts
    assert "8.4" in texts
    assert "SLOW" in texts  # 12% occupancy is in [6%, 14%) -> SLOW
    assert "FWD" in texts and "BWD" in texts


def test_annotator_event_highlight_expires(frame):
    config = make_config()
    base = FrameAnnotator(W, H, config)
    with_event = FrameAnnotator(W, H, config)
    dets = two_detections()
    event = make_event(timestamp=1.0, frame_index=25)

    common = dict(fps=8.0, total=0, counts_by_class={}, occupancy=0.05, crossed_track_ids=set())

    b1 = base.draw(frame, dets, [], frame_index=25, timestamp=1.0, **common)
    e1 = with_event.draw(frame, dets, [event], frame_index=25, timestamp=1.0, **common)
    assert not np.array_equal(b1, e1), "crossing event should be highlighted on the current frame"

    # 1.2 s later the highlight is still visible.
    b2 = base.draw(frame, dets, [], frame_index=55, timestamp=2.2, **common)
    e2 = with_event.draw(frame, dets, [], frame_index=55, timestamp=2.2, **common)
    assert not np.array_equal(b2, e2)

    # After the overlay duration (1.8 s) the annotator is identical again.
    b3 = base.draw(frame, dets, [], frame_index=80, timestamp=3.2, **common)
    e3 = with_event.draw(frame, dets, [], frame_index=80, timestamp=3.2, **common)
    assert np.array_equal(b3, e3), "expired event overlay should leave no residue"


def test_annotator_event_marker_and_toast_shape(frame):
    config = make_config()
    annotator = FrameAnnotator(W, H, config)
    dets = two_detections()
    event = make_event(point=(640.0, 400.0))
    base = draw_default(FrameAnnotator(W, H, config), frame, detections=dets, crossed_track_ids=set())
    out = draw_default(annotator, frame, detections=dets, events=[event], crossed_track_ids=set())
    diff = np.any(base != out, axis=2)
    # Toast at the top centre, marker around the crossing point, and the
    # highlighted box outline.
    assert diff[0:70, 450:830].sum() > 50
    assert diff[370:430, 610:670].sum() > 20
    # Box highlight (outer glow) around the car box.
    assert diff[415:430, 396:525].sum() > 5
    # Road far from those areas is unchanged.
    assert not diff[250:350, 350:550].any()


def test_annotator_trails_toggle(frame):
    dets_frame0 = [FakeDetection(1, "car", 0.8, (300.0, 300.0, 360.0, 380.0))]
    dets_frame1 = [FakeDetection(1, "car", 0.8, (420.0, 300.0, 480.0, 380.0))]
    kwargs = dict(fps=5.0, total=0, counts_by_class={}, occupancy=0.05, crossed_track_ids=None)

    trails_on = FrameAnnotator(W, H, make_config(show_trails=True))
    trails_off = FrameAnnotator(W, H, make_config(show_trails=False))
    trails_on.draw(frame, dets_frame0, [], frame_index=0, timestamp=0.0, **kwargs)
    trails_off.draw(frame, dets_frame0, [], frame_index=0, timestamp=0.0, **kwargs)
    on = trails_on.draw(frame, dets_frame1, [], frame_index=1, timestamp=0.04, **kwargs)
    off = trails_off.draw(frame, dets_frame1, [], frame_index=1, timestamp=0.04, **kwargs)

    # The trail runs between the old anchor (330, 380) and new anchor (450, 380),
    # outside both boxes.  Sample that gap.
    region_on = on[372:388, 372:408]
    region_off = off[372:388, 372:408]
    assert not np.array_equal(region_on, region_off), "show_trails=True should draw a motion trail"

    # With trails disabled, the same gap must equal a no-detection baseline
    # (ROI fill and static geometry only).
    baseline = draw_default(
        FrameAnnotator(W, H, make_config(show_trails=False)), frame,
        frame_index=1, timestamp=0.04, fps=5.0, total=0, counts_by_class={}, occupancy=0.05,
    )
    assert np.array_equal(region_off, baseline[372:388, 372:408])


def test_annotator_crossed_badge_changes_label(frame):
    config = make_config()
    dets = [FakeDetection(7, "car", 0.90, (450.0, 450.0, 560.0, 550.0))]
    plain = draw_default(FrameAnnotator(W, H, config), frame, detections=dets, crossed_track_ids=set())
    counted = draw_default(FrameAnnotator(W, H, config), frame, detections=dets, crossed_track_ids={7})
    # Label pill changes because of the "[C]" badge.
    diff = np.any(plain != counted, axis=2)
    assert diff[400:460, 440:620].sum() > 20


def test_annotator_accepts_dicts(frame):
    config = make_config()
    det = {
        "track_id": 3,
        "class_name": "car",
        "confidence": 0.66,
        "xyxy": [500.0, 450.0, 600.0, 550.0],
    }
    event = {
        "track_id": 3,
        "class_name": "car",
        "confidence": 0.66,
        "line_name": "mainline",
        "direction": "backward",
        "direction_label": "驶离",
        "frame_index": 4,
        "timestamp": 0.16,
        "point_px": (550.0, 590.0),
        "point_norm": (550.0 / W, 590.0 / H),
        "bbox": (500.0, 450.0, 600.0, 550.0),
        "hits": 4,
    }
    kwargs = dict(frame_index=4, timestamp=0.16, fps=6.0, total=1,
                  counts_by_class={"car": 1}, occupancy=0.06, crossed_track_ids={3})
    base = FrameAnnotator(W, H, config).draw(frame, [], [], **kwargs)
    out = FrameAnnotator(W, H, config).draw(frame, [det], [event], **kwargs)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(base, out)


def test_annotator_survives_bad_inputs(frame):
    config = make_config()
    annotator = FrameAnnotator(W, H, config)
    detections = [
        {"track_id": 1, "class_name": "car", "confidence": 0.5, "xyxy": (500.0, 500.0, 500.0, 600.0)},
        {"track_id": 2, "class_name": "car", "confidence": 0.5, "xyxy": (float("nan"), 0.0, 10.0, 10.0)},
        {"track_id": None, "class_name": "weird_class", "confidence": 0.3, "xyxy": (-50.0, 600.0, 40.0, 700.0)},
        {"track_id": 3, "class_name": "car", "confidence": 0.3, "xyxy": (2000.0, 2000.0, 2100.0, 2100.0)},
        {"class_name": "car"},
        {},
    ]
    events = [
        {"track_id": 9, "class_name": "car", "line_name": "mainline", "direction": "forward",
         "frame_index": 1, "timestamp": 0.04},
        {"track_id": 10, "class_name": "car", "line_name": "mainline", "direction": "backward",
         "point_px": (float("inf"), 20.0), "frame_index": 2, "timestamp": 0.08, "direction_label": "驶离"},
        None,
    ]
    out = annotator.draw(
        frame, detections, events, frame_index=2, timestamp=0.08, fps=float("nan"),
        total=None, counts_by_class={"car": 2, "unknown": "3"}, occupancy=2.5,
        crossed_track_ids={1, "bad", None},
    )
    assert out.shape == frame.shape and out.dtype == np.uint8
    # Extreme occupancy is clamped, NaN fps shows "--" instead of crashing.
    assert np.isfinite(out).all()


def test_annotator_deterministic_with_fresh_instances(frame):
    config = make_config()
    dets = two_detections()
    event = make_event()
    sequence = [
        (frame, [], [], 0, 0.0),
        (frame, dets[:1], [], 1, 0.04),
        (frame, dets, [event], 2, 0.08),
        (frame, dets[1:], [], 3, 0.12),
    ]
    outputs = []
    for _ in range(2):
        annotator = FrameAnnotator(W, H, config)
        frames = []
        for img, d, e, idx, ts in sequence:
            frames.append(
                annotator.draw(
                    img, d, e, frame_index=idx, timestamp=ts, fps=7.0, total=len(e),
                    counts_by_class={"car": 2, "truck": 1, "bus": 0, "motorcycle": 0},
                    occupancy=0.07, crossed_track_ids={12},
                )
            )
        outputs.append(frames)
    for i, (a, b) in enumerate(zip(*outputs)):
        assert np.array_equal(a, b), f"frame {i} is not deterministic"


def test_class_colours_are_distinct_and_stable():
    core = [CLASS_COLORS[name] for name in ("car", "motorcycle", "bus", "truck")]
    assert len(set(core)) == 4
    assert class_color("car") == CLASS_COLORS["car"]
    assert class_color("unseen-vehicle") == class_color("unseen-vehicle")
    assert all(len(str(c)) and c for c in class_color("unseen-vehicle"))
