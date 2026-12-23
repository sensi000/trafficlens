"""Tests for video/CSV/JSON helpers and pipeline utilities."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from trafficlens.media import (
    EVENT_FIELDS,
    WINDOW_FIELDS,
    VideoWriter,
    event_rows,
    probe_video,
    window_rows,
    write_csv,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "data" / "demo" / "highway_demo.mp4"


def test_probe_demo_clip() -> None:
    if not DEMO.exists():
        pytest.skip("demo clip is not present")
    info = probe_video(DEMO)
    assert info.width == 1280
    assert info.height == 720
    assert info.fps == pytest.approx(25.0, abs=0.01)
    assert info.frame_count >= 749
    assert info.duration_sec == pytest.approx(30.0, abs=0.1)


def test_probe_missing_video(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe_video(tmp_path / "missing.mp4")


def test_video_writer_h264_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "toy.mp4"
    fps = 25.0
    width, height, frames = 320, 240, 30
    writer = VideoWriter(path, width, height, fps, crf=26)
    assert writer.mode in {"ffmpeg", "opencv"}
    for index in range(frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :, 2] = index * 7
        frame[60:120, 60:200] = (0, 200, 255)
        cv2.putText(
            frame,
            f"F{index}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        writer.write(frame)
    writer.close()
    assert path.exists() and path.stat().st_size > 1000
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        assert frame.shape[:2] == (height, width)
        count += 1
    cap.release()
    assert count == frames
    info = probe_video(path)
    assert info.width == width and info.height == height
    assert info.fps == pytest.approx(fps, abs=0.1)


def test_video_writer_resizes_wrong_shape(tmp_path: Path) -> None:
    path = tmp_path / "resize.mp4"
    writer = VideoWriter(path, 320, 240, 10.0, crf=30)
    writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.close()
    info = probe_video(path)
    assert (info.width, info.height) == (320, 240)


def test_csv_and_json_helpers(tmp_path: Path) -> None:
    event = {
        "track_id": 7,
        "class_name": "car",
        "confidence": 0.91,
        "line_name": "mainline",
        "direction": "forward",
        "direction_label": "驶近",
        "frame_index": 120,
        "timestamp": 4.8,
        "point_px": [640.0, 570.0],
        "point_norm": [0.5, 0.79],
        "bbox": [600.0, 450.0, 700.0, 590.0],
        "hits": 9,
    }
    rows = event_rows([event])
    assert rows[0]["point_x"] == 640.0
    assert rows[0]["point_norm_y"] == 0.79
    assert rows[0]["x1"] == 600.0
    csv_path = tmp_path / "events.csv"
    write_csv(csv_path, rows, fieldnames=EVENT_FIELDS)
    raw = csv_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")  # UTF-8-SIG for Excel
    text = raw.decode("utf-8-sig")
    assert "track_id,class_name,confidence" in text
    assert "驶近" in text

    window = {
        "index": 0,
        "start_sec": 0.0,
        "end_sec": 10.0,
        "count": 8,
        "flow_per_min": 48.0,
        "occupancy_mean": 0.062,
        "level": "smooth",
        "level_label": "畅通",
        "by_class": {"car": 8},
    }
    wrows = window_rows([window])
    assert wrows[0]["count"] == 8
    assert "by_class" not in wrows[0]
    write_csv(tmp_path / "windows.csv", wrows, fieldnames=WINDOW_FIELDS)
    assert "flow_per_min" in (tmp_path / "windows.csv").read_text(encoding="utf-8-sig")

    data = {"a": 1, "中文": "值"}
    write_json(tmp_path / "out.json", data)
    loaded = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert loaded == data


def test_empty_csv_still_has_header(tmp_path: Path) -> None:
    path = tmp_path / "empty.csv"
    write_csv(path, [], fieldnames=EVENT_FIELDS)
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    assert lines == [",".join(EVENT_FIELDS)]
