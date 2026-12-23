"""End-to-end TrafficLens video analysis pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cv2
import numpy as np

from .analytics import OccupancyMeter, build_summary, build_windows
from .config import AnalysisConfig
from .counter import CountingLine, CrossingEvent, Detection, LineCrossingCounter, Zone
from .media import (
    EVENT_FIELDS,
    WINDOW_FIELDS,
    VideoInfo,
    VideoWriter,
    event_rows,
    probe_video,
    window_rows,
    write_csv,
    write_json,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:  # The visual module is owned by app-dev; keep the pipeline usable without it.
    from .visualize import FrameAnnotator as _FrameAnnotator
except Exception:  # pragma: no cover - fallback is exercised only if module is absent
    _FrameAnnotator = None  # type: ignore[assignment]

ProgressCallback = Callable[[int, int], None]


@dataclass
class RunResult:
    """In-memory result returned by :func:`analyze_video`."""

    output_dir: str
    summary: dict[str, Any]
    events: list[dict[str, Any]]
    windows: list[dict[str, Any]]
    annotated_video: str | None
    events_csv: str | None
    windows_csv: str | None
    summary_json: str | None
    elapsed_sec: float

    @property
    def total(self) -> int:
        try:
            return int(self.summary["counts"]["total"])
        except (KeyError, TypeError, ValueError):
            return 0

    @property
    def peak_flow_per_min(self) -> float:
        try:
            return float(self.summary["flow"]["peak_per_min"])
        except (KeyError, TypeError, ValueError):
            return 0.0

    @property
    def processing_fps(self) -> float:
        try:
            return float(self.summary["run"]["processing_fps"])
        except (KeyError, TypeError, ValueError):
            return 0.0


# ---------------------------------------------------------------------------
# Path / model helpers
# ---------------------------------------------------------------------------


def resolve_source(source: str) -> Path:
    """Resolve a local video path from the CWD first, then the project root."""
    if not source:
        raise ValueError("config.source is empty; provide a video path")
    path = Path(source).expanduser()
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    candidate = PROJECT_ROOT / path
    if candidate.exists():
        return candidate.resolve()
    return path.resolve()


def resolve_model(model: str) -> str:
    """Use a local weight file when present; otherwise let Ultralytics download it."""
    if not model:
        return "yolo11n.pt"
    path = Path(model).expanduser()
    if path.exists():
        return str(path.resolve())
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return str(candidate.resolve())
    return model


def resolve_tracker(tracker: str) -> str:
    """Resolve a custom tracker YAML path while leaving built-in names intact."""
    tracker = tracker or "bytetrack.yaml"
    path = Path(tracker).expanduser()
    if path.exists():
        return str(path.resolve())
    if not path.is_absolute():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            return str(candidate.resolve())
    return tracker


def _class_name_map(names: Any) -> dict[int, str]:
    if isinstance(names, Mapping):
        return {int(key): str(value) for key, value in names.items()}
    if isinstance(names, (list, tuple)):
        return {index: str(value) for index, value in enumerate(names)}
    return {}


def _resolve_device(device: str) -> str:
    """Treat 'auto' or an empty value as CUDA-when-available, CPU otherwise."""
    device = str(device or "cpu").strip()
    if device.lower() in {"auto", ""}:
        try:
            import torch

            return "0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return device


# ---------------------------------------------------------------------------
# Fallback annotator (used only when trafficlens.visualize is unavailable)
# ---------------------------------------------------------------------------


class _FallbackAnnotator:
    COLORS = {
        "car": (0, 200, 255),
        "motorcycle": (255, 160, 0),
        "bus": (80, 220, 80),
        "truck": (255, 80, 160),
    }

    def __init__(self, width: int, height: int, config: AnalysisConfig) -> None:
        self.width = width
        self.height = height
        self.config = config

    def _px(self, point: Sequence[float]) -> tuple[int, int]:
        return (int(round(point[0] * self.width)), int(round(point[1] * self.height)))

    def draw(
        self,
        frame: np.ndarray,
        detections: Sequence[Detection],
        events: Sequence[CrossingEvent],
        *,
        frame_index: int,
        timestamp: float,
        fps: float,
        total: int,
        counts_by_class: Mapping[str, int],
        occupancy: float,
        crossed_track_ids: set[int] | None = None,
    ) -> np.ndarray:
        canvas = frame.copy()
        overlay = canvas.copy()
        if self.config.counting.use_roi:
            for zone in self.config.counting.polygons:
                pts = np.array([self._px(p) for p in zone.points], dtype=np.int32)
                cv2.fillPoly(overlay, [pts], (90, 150, 255))
        canvas = cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0)

        if self.config.counting.use_roi:
            for zone in self.config.counting.polygons:
                pts = np.array([self._px(p) for p in zone.points], dtype=np.int32)
                cv2.polylines(canvas, [pts], True, (90, 150, 255), 2, cv2.LINE_AA)

        for line in self.config.counting.lines:
            p1 = self._px(line.start)
            p2 = self._px(line.end)
            cv2.line(canvas, p1, p2, (0, 255, 255), 4, cv2.LINE_AA)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            cv2.arrowedLine(canvas, p1, p2, (0, 200, 255), 2, cv2.LINE_AA, tipLength=0.04)
            cv2.putText(
                canvas,
                f"{line.name}: {line.forward_label} / {line.backward_label}",
                (max(8, mid[0] - 120), max(24, mid[1] - 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det.xyxy]
            color = self.COLORS.get(det.class_name, (0, 255, 0))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            label = f"{det.class_name} #{det.track_id} {det.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            ty = max(0, y1 - th - 8)
            cv2.rectangle(canvas, (x1, ty), (x1 + tw + 8, ty + th + 8), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 4, ty + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 20, 20),
                1,
                cv2.LINE_AA,
            )

        for event in events:
            ex, ey = [int(round(v)) for v in event.point_px]
            cv2.circle(canvas, (ex, ey), 15, (0, 255, 0), 3, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"COUNT #{event.track_id}",
                (max(8, ex - 60), max(30, ey - 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # HUD
        lines = [
            "TrafficLens",
            f"t={timestamp:6.2f}s  frame={frame_index}  proc={fps:4.1f} fps",
            f"total={total}  " + "  ".join(
                f"{name}={counts_by_class.get(name, 0)}" for name in self.config.classes
            ),
            f"occupancy(2D box proxy)={occupancy * 100:5.2f}%",
        ]
        x0, y0 = 18, 18
        box_w = 560
        box_h = 24 + 22 * len(lines)
        panel = canvas.copy()
        cv2.rectangle(panel, (x0, y0), (x0 + box_w, y0 + box_h), (12, 16, 24), -1)
        canvas = cv2.addWeighted(panel, 0.72, canvas, 0.28, 0)
        for row, text in enumerate(lines):
            cv2.putText(
                canvas,
                text,
                (x0 + 12, y0 + 26 + row * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 if row else 0.7,
                (0, 255, 255) if row == 0 else (240, 240, 240),
                2 if row == 0 else 1,
                cv2.LINE_AA,
            )
        return canvas


class _AnnotatorWrapper:
    """Adapt FrameAnnotator's constructor when it is available."""

    def __init__(self, width: int, height: int, config: AnalysisConfig) -> None:
        self._impl: Any
        try:
            if _FrameAnnotator is not None:
                self._impl = _FrameAnnotator(width, height, config)
            else:
                self._impl = _FallbackAnnotator(width, height, config)
        except Exception:
            self._impl = _FallbackAnnotator(width, height, config)

    @property
    def backend(self) -> str:
        return type(self._impl).__name__

    def draw(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return self._impl.draw(*args, **kwargs)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def analyze_video(
    config: AnalysisConfig,
    output_dir: str | Path | None = None,
    progress_callback: ProgressCallback | None = None,
    write_video: bool | None = None,
) -> RunResult:
    """Run detection, tracking, counting and analytics on a local video.

    Parameters
    ----------
    config:
        Validated :class:`~trafficlens.config.AnalysisConfig`.
    output_dir:
        Overrides ``config.output.dir``. Relative paths resolve against the CWD.
    progress_callback:
        Called as ``callback(processed_frames, total_frames)`` after every frame.
        ``total_frames`` is 0 when the container does not report a frame count.
    write_video:
        Overrides ``config.output.save_video`` for this run.
    """
    started = time.perf_counter()
    if not isinstance(config, AnalysisConfig):
        raise TypeError("config must be an AnalysisConfig")
    if not config.counting.lines:
        raise ValueError("at least one counting line is required")

    source_path = resolve_source(config.source)
    info: VideoInfo = probe_video(source_path)
    out_path = Path(output_dir if output_dir is not None else config.output.dir).expanduser()
    if not out_path.is_absolute():
        out_path = Path.cwd() / out_path
    out_path.mkdir(parents=True, exist_ok=True)
    should_write_video = config.output.save_video if write_video is None else bool(write_video)
    device = _resolve_device(config.device)

    # Heavy imports are local so that config/counter tests do not require torch.
    from ultralytics import YOLO

    model_path = resolve_model(config.model)
    model = YOLO(model_path)
    name_by_id = _class_name_map(getattr(model, "names", {}))
    id_by_name = {name: class_id for class_id, name in name_by_id.items()}
    missing = [name for name in config.classes if name not in id_by_name]
    if missing:
        available = sorted(
            name for name in id_by_name if name in {"car", "motorcycle", "bus", "truck"}
        )
        raise ValueError(
            f"model does not contain configured classes {missing}; "
            f"available vehicle classes: {available}"
        )
    class_ids = [id_by_name[name] for name in config.classes]
    tracker = resolve_tracker(config.tracker)

    lines = [
        CountingLine(
            line.name,
            line.start,
            line.end,
            forward_label=line.forward_label,
            backward_label=line.backward_label,
        )
        for line in config.counting.lines
    ]
    zones = [
        Zone(zone.name, zone.points) for zone in config.active_polygons
    ]
    roi_enabled = bool(zones)
    counter = LineCrossingCounter(
        width=info.width,
        height=info.height,
        lines=lines,
        zones=zones,
        min_track_hits=config.counting.min_track_hits,
        count_once_per_line=config.counting.count_once_per_line,
    )
    meter = OccupancyMeter(
        width=info.width,
        height=info.height,
        zones=zones,
        scale=config.analytics.occupancy_scale,
    )
    annotator = _AnnotatorWrapper(info.width, info.height, config)

    video_path = out_path / "annotated.mp4" if should_write_video else None
    writer = (
        VideoWriter(video_path, info.width, info.height, info.fps) if video_path else None
    )

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        if writer is not None:
            writer.close()
        raise ValueError(f"cannot open video: {source_path}")

    events: list[dict[str, Any]] = []
    occupancy_samples: list[tuple[float, float]] = []
    counts_by_class: dict[str, int] = {name: 0 for name in config.classes}
    total_count = 0
    crossed_ids: set[int] = set()
    processed = 0
    total_frames = info.frame_count if info.frame_count > 0 else 0
    loop_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_index = processed
            timestamp = frame_index / info.fps

            results = model.track(
                frame,
                persist=True,
                tracker=tracker,
                classes=class_ids,
                conf=config.conf,
                iou=config.iou,
                imgsz=config.imgsz,
                device=device,
                verbose=False,
            )
            detections: list[Detection] = []
            if results:
                boxes = results[0].boxes
                if boxes is not None and len(boxes) > 0:
                    ids = getattr(boxes, "id", None)
                    if ids is not None:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy()
                        clss = boxes.cls.cpu().numpy()
                        id_values = ids.cpu().numpy().reshape(-1)
                        for idx in range(len(xyxy)):
                            class_id = int(round(float(clss[idx])))
                            class_name = name_by_id.get(class_id)
                            if class_name is None or class_name not in counts_by_class:
                                continue
                            detections.append(
                                Detection(
                                    track_id=int(round(float(id_values[idx]))),
                                    class_name=class_name,
                                    confidence=float(confs[idx]),
                                    xyxy=tuple(float(v) for v in xyxy[idx]),  # type: ignore[arg-type]
                                )
                            )

            frame_events = counter.update(
                frame_index=frame_index,
                timestamp=timestamp,
                detections=detections,
            )
            for event in frame_events:
                events.append(event.to_dict())
                counts_by_class[event.class_name] = counts_by_class.get(event.class_name, 0) + 1
                total_count += 1
                crossed_ids.add(event.track_id)

            occupancy = meter.update(detections)
            occupancy_samples.append((timestamp, float(occupancy)))
            processed += 1

            if writer is not None:
                elapsed_loop = max(time.perf_counter() - loop_start, 1e-6)
                current_fps = processed / elapsed_loop
                annotated = annotator.draw(
                    frame,
                    detections,
                    frame_events,
                    frame_index=frame_index,
                    timestamp=timestamp,
                    fps=float(current_fps),
                    total=total_count,
                    counts_by_class=counts_by_class,
                    occupancy=float(occupancy),
                    crossed_track_ids=crossed_ids,
                )
                if annotated is None:
                    annotated = frame
                writer.write(annotated)

            if progress_callback is not None:
                progress_callback(processed, total_frames)
    finally:
        cap.release()
        if writer is not None:
            writer.close()

    if processed == 0:
        raise ValueError(f"no frames could be decoded from: {source_path}")

    processing_sec = max(time.perf_counter() - loop_start, 1e-6)
    duration_sec = processed / info.fps
    video_meta = info.to_dict()
    video_meta["path"] = str(config.source)
    video_meta["resolved_path"] = str(source_path)
    run_meta = {
        "model": config.model,
        "model_path": model_path,
        "tracker": tracker,
        "conf": config.conf,
        "iou": config.iou,
        "imgsz": config.imgsz,
        "device": device,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "processing_sec": round(processing_sec, 3),
        "processing_fps": round(processed / processing_sec, 2),
        "frames_processed": processed,
        "annotator": annotator.backend,
    }
    try:
        import torch

        run_meta["torch_version"] = torch.__version__
        run_meta["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        pass
    try:
        import ultralytics

        run_meta["ultralytics_version"] = ultralytics.__version__
    except Exception:
        pass

    window_sec = config.analytics.flow_window_sec
    thresholds = tuple(config.analytics.occupancy_thresholds)
    windows = build_windows(
        events=events,
        duration_sec=duration_sec,
        window_sec=window_sec,
        occupancy_samples=occupancy_samples,
        thresholds=thresholds,
        class_labels=config.class_labels,
    )
    line_meta = [
        {
            "name": line.name,
            "forward_label": line.forward_label,
            "backward_label": line.backward_label,
        }
        for line in lines
    ]
    summary = build_summary(
        events=events,
        windows=windows,
        occupancy_samples=occupancy_samples,
        video_meta=video_meta,
        run_meta=run_meta,
        line_meta=line_meta,
        class_names=config.classes,
        class_labels=config.class_labels,
        duration_sec=duration_sec,
        thresholds=thresholds,
        window_sec=window_sec,
        roi_enabled=roi_enabled,
        min_track_hits=config.counting.min_track_hits,
        count_once_per_line=config.counting.count_once_per_line,
    )

    # Expose the per-frame occupancy curve to the dashboard (downsampled for
    # very long videos so summary.json stays small).
    if isinstance(summary.get("occupancy"), dict) and "samples" not in summary["occupancy"]:
        samples = occupancy_samples
        max_points = 5000
        if len(samples) > max_points:
            step = int(np.ceil(len(samples) / max_points))
            samples = samples[::step]
            if samples and samples[-1][0] < occupancy_samples[-1][0]:
                samples = list(samples) + [occupancy_samples[-1]]
        summary["occupancy"]["samples"] = [
            [round(float(t), 4), round(float(ratio), 6)] for t, ratio in samples
        ]

    # Persist artifacts.
    artifacts: dict[str, str] = {}
    config_yaml = out_path / "config.yaml"
    config.to_yaml(config_yaml)
    artifacts["config_yaml"] = config_yaml.name
    events_csv: Path | None = None
    windows_csv: Path | None = None
    summary_json: Path | None = None
    annotated_video: Path | None = video_path if video_path and video_path.exists() else None

    if annotated_video is not None:
        artifacts["annotated_video"] = annotated_video.name
    if config.output.save_events:
        events_csv = out_path / "events.csv"
        write_csv(events_csv, event_rows(events), fieldnames=EVENT_FIELDS)
        artifacts["events_csv"] = events_csv.name
    if config.output.save_windows:
        windows_csv = out_path / "windows.csv"
        write_csv(windows_csv, window_rows(windows), fieldnames=WINDOW_FIELDS)
        artifacts["windows_csv"] = windows_csv.name
    if config.output.save_summary:
        summary_json = out_path / "summary.json"
        artifacts["summary_json"] = summary_json.name
    summary["artifacts"] = artifacts
    # Keep the in-memory artifact paths aligned with the returned object.
    if summary_json is not None:
        write_json(summary_json, summary)

    elapsed_sec = time.perf_counter() - started
    return RunResult(
        output_dir=str(out_path),
        summary=summary,
        events=events,
        windows=windows,
        annotated_video=str(annotated_video) if annotated_video else None,
        events_csv=str(events_csv) if events_csv else None,
        windows_csv=str(windows_csv) if windows_csv else None,
        summary_json=str(summary_json) if summary_json else None,
        elapsed_sec=elapsed_sec,
    )
