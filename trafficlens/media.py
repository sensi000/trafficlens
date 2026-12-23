"""Video and artifact I/O helpers for TrafficLens."""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2

EVENT_FIELDS: tuple[str, ...] = (
    "track_id",
    "class_name",
    "confidence",
    "line_name",
    "direction",
    "direction_label",
    "frame_index",
    "timestamp",
    "point_x",
    "point_y",
    "point_norm_x",
    "point_norm_y",
    "x1",
    "y1",
    "x2",
    "y2",
    "hits",
)

WINDOW_FIELDS: tuple[str, ...] = (
    "index",
    "start_sec",
    "end_sec",
    "count",
    "flow_per_min",
    "occupancy_mean",
    "level",
    "level_label",
)


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "duration_sec": self.duration_sec,
        }


def probe_video(path: str | Path) -> VideoInfo:
    """Read basic metadata with OpenCV and validate that the video is decodable."""
    video_path = Path(path)
    if not video_path.exists():
        raise FileNotFoundError(f"video not found: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    finally:
        cap.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid video dimensions ({width}x{height}): {video_path}")
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    duration = frame_count / fps if frame_count > 0 else 0.0
    return VideoInfo(
        path=str(video_path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_sec=duration,
    )


def _find_ffmpeg() -> str | None:
    """Return a usable ffmpeg executable, preferring the pip-installed binary."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return str(exe)
    except Exception:
        pass
    return shutil.which("ffmpeg")


class VideoWriter:
    """Write BGR frames to a browser-friendly H.264 MP4.

    The bundled ``imageio-ffmpeg`` binary is preferred (libx264, yuv420p,
    faststart). If it is unavailable, fall back to OpenCV's mp4v writer so the
    pipeline still produces a file on minimal installations.
    """

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        crf: int = 24,
        prefer_ffmpeg: bool = True,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("video width/height must be positive")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video fps must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.crf = int(crf)
        self._frames_written = 0
        self._closed = False
        self._mode = "opencv"
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None

        if prefer_ffmpeg:
            ffmpeg = _find_ffmpeg()
            if ffmpeg:
                try:
                    self._start_ffmpeg(ffmpeg)
                    self._mode = "ffmpeg"
                    return
                except Exception:
                    self._mode = "opencv"
        self._start_opencv()

    def _start_ffmpeg(self, ffmpeg: str) -> None:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.6f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.path),
        ]
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=creationflags,
        )

    def _start_opencv(self) -> None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (self.width, self.height))
        if not writer.isOpened():
            raise RuntimeError(f"could not open output video writer: {self.path}")
        self._cv_writer = writer

    @property
    def mode(self) -> str:
        return self._mode

    def write(self, frame: Any) -> None:
        if self._closed:
            raise RuntimeError("cannot write to a closed VideoWriter")
        if frame is None:
            raise ValueError("frame is None")
        if getattr(frame, "shape", None) is None or len(frame.shape) != 3:
            raise ValueError("frame must be a BGR image with shape (H, W, 3)")
        if frame.shape[0] != self.height or frame.shape[1] != self.width:
            import numpy as np  # local import keeps module import light

            frame = cv2.resize(
                np.asarray(frame), (self.width, self.height), interpolation=cv2.INTER_LINEAR
            )
        if self._mode == "ffmpeg":
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError) as exc:
                err = self._ffmpeg_stderr()
                raise RuntimeError(f"ffmpeg failed while writing {self.path}: {err}") from exc
        else:
            assert self._cv_writer is not None
            self._cv_writer.write(frame)
        self._frames_written += 1

    def _ffmpeg_stderr(self) -> str:
        if self._proc is not None and self._proc.stderr is not None:
            try:
                return self._proc.stderr.read().decode("utf-8", errors="replace")[-2000:]
            except Exception:
                return ""
        return ""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._mode == "ffmpeg":
            proc = self._proc
            if proc is None:
                return
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                returncode = proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"ffmpeg timed out while finalizing {self.path}")
            stderr = ""
            if proc.stderr is not None:
                stderr = proc.stderr.read().decode("utf-8", errors="replace")
            if returncode != 0 and self._frames_written > 0:
                raise RuntimeError(
                    f"ffmpeg exited with code {returncode} for {self.path}: {stderr[-1000:]}"
                )
        else:
            if self._cv_writer is not None:
                self._cv_writer.release()

    @property
    def frames_written(self) -> int:
        return self._frames_written

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    fieldnames: Sequence[str] | None = None,
) -> None:
    """Write rows to a UTF-8-SIG CSV (Excel-friendly); always emit a header."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    materialized = list(rows)
    if fieldnames is None:
        fieldnames = list(materialized[0].keys()) if materialized else []
    fieldnames = list(fieldnames)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in materialized:
            writer.writerow(row)


def write_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def event_rows(events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flatten event dictionaries into CSV-friendly rows."""
    rows: list[dict[str, Any]] = []
    for event in events:
        point = event.get("point", event.get("point_px", (0.0, 0.0)))
        point_norm = event.get("point_norm", event.get("point_norm_px", (0.0, 0.0)))
        bbox = event.get("bbox", (0.0, 0.0, 0.0, 0.0))
        rows.append(
            {
                "track_id": event.get("track_id"),
                "class_name": event.get("class_name"),
                "confidence": event.get("confidence"),
                "line_name": event.get("line_name"),
                "direction": event.get("direction"),
                "direction_label": event.get("direction_label"),
                "frame_index": event.get("frame_index"),
                "timestamp": event.get("timestamp"),
                "point_x": point[0] if point is not None else None,
                "point_y": point[1] if point is not None else None,
                "point_norm_x": point_norm[0] if point_norm is not None else None,
                "point_norm_y": point_norm[1] if point_norm is not None else None,
                "x1": bbox[0] if bbox is not None else None,
                "y1": bbox[1] if bbox is not None else None,
                "x2": bbox[2] if bbox is not None else None,
                "y2": bbox[3] if bbox is not None else None,
                "hits": event.get("hits"),
            }
        )
    return rows


def window_rows(windows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for window in windows:
        rows.append(
            {
                "index": window.get("index"),
                "start_sec": window.get("start_sec"),
                "end_sec": window.get("end_sec"),
                "count": window.get("count"),
                "flow_per_min": window.get("flow_per_min"),
                "occupancy_mean": window.get("occupancy_mean"),
                "level": window.get("level"),
                "level_label": window.get("level_label"),
            }
        )
    return rows
