"""Command-line interface for TrafficLens.

Examples
--------
    python -m trafficlens analyze --config configs/highway_demo.yaml
    python -m trafficlens analyze -c configs/highway_demo.yaml --device cuda:0 --no-video
    python -m trafficlens info
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .config import AnalysisConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = "configs/highway_demo.yaml"


def _configure_stdio() -> None:
    """Use UTF-8 for Chinese output on Windows terminals and when redirected."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def _resolve_config_path(path: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.exists():
        return candidate.resolve()
    if not candidate.is_absolute():
        rooted = PROJECT_ROOT / candidate
        if rooted.exists():
            return rooted.resolve()
    return candidate


def _print_summary(result: Any) -> None:
    summary = result.summary
    counts = summary.get("counts", {})
    flow = summary.get("flow", {})
    occupancy = summary.get("occupancy", {})
    congestion = summary.get("congestion", {})
    run = summary.get("run", {})
    video = summary.get("video", {})
    labels = counts.get("class_labels", {})

    print("=" * 72)
    print(
        f"Video: {video.get('width')}x{video.get('height')} @ {video.get('fps')} fps, "
        f"{run.get('frames_processed')} frames processed, {video.get('duration_sec')} s"
    )
    print(
        f"Model: {run.get('model')} | tracker: {run.get('tracker')} | device: {run.get('device')} | "
        f"conf: {run.get('conf')} | imgsz: {run.get('imgsz')}"
    )
    print(
        f"Processing: {run.get('processing_fps')} fps ({run.get('processing_sec')} s), "
        f"total wall time {result.elapsed_sec:.2f} s"
    )
    print("-" * 72)
    print(
        f"TOTAL COUNT: {counts.get('total', 0)} vehicles  "
        f"(forward={counts.get('by_direction', {}).get('forward', 0)}, "
        f"backward={counts.get('by_direction', {}).get('backward', 0)})"
    )
    by_line = counts.get("by_line", {})
    if len(by_line) > 1:
        print("NOTE: multiple counting lines -> line totals count a vehicle once per line.")
    for name, line in by_line.items():
        print(f"  line {name}: total={line.get('total', 0)}")
        print(
            f"    {line.get('forward_label', 'forward')} (forward) = {line.get('forward', 0)} | "
            f"{line.get('backward_label', 'backward')} (backward) = {line.get('backward', 0)}"
        )
        line_classes = line.get("by_class", {})
        print(
            "    by class: "
            + ", ".join(
                f"{labels.get(cls, cls)}={line_classes.get(cls, 0)}"
                for cls in line_classes
            )
        )
    print(
        "By class: "
        + ", ".join(
            f"{labels.get(cls, cls)}={value}" for cls, value in counts.get("by_class", {}).items()
        )
    )
    peak = flow.get("peak_window") or {}
    print(
        f"Flow: average={flow.get('avg_per_min')} veh/min, peak={flow.get('peak_per_min')} veh/min "
        f"in window {peak.get('index')} ({peak.get('start_sec')}-{peak.get('end_sec')} s)"
    )
    print(
        f"Occupancy (2D bbox-union proxy): mean={float(occupancy.get('mean', 0.0)) * 100:.2f}% "
        f"peak={float(occupancy.get('peak', 0.0)) * 100:.2f}% | "
        f"overall congestion: {congestion.get('overall_label', congestion.get('overall'))}"
    )
    print(f"Output directory: {result.output_dir}")
    for label, key in (
        ("Annotated video", "annotated_video"),
        ("Events CSV", "events_csv"),
        ("Windows CSV", "windows_csv"),
        ("Summary JSON", "summary_json"),
    ):
        value = getattr(result, key)
        if value:
            print(f"  {label}: {value}")
    print("=" * 72)


def _info() -> int:
    print(f"TrafficLens {__version__}")
    print(f"Project root: {PROJECT_ROOT}")
    try:
        import ultralytics

        print(f"ultralytics: {ultralytics.__version__}")
    except Exception as exc:  # pragma: no cover
        print(f"ultralytics: not available ({exc})")
    try:
        import torch

        print(
            f"torch: {torch.__version__} | cuda available: {torch.cuda.is_available()}"
            + (f" | {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "")
        )
    except Exception as exc:  # pragma: no cover
        print(f"torch: not available ({exc})")
    for name in ("yolo11n.pt", "yolo11s.pt"):
        path = PROJECT_ROOT / name
        print(f"weights {name}: {'found' if path.exists() else 'missing'} ({path})")
    demo = PROJECT_ROOT / "data/demo/highway_demo.mp4"
    print(f"demo clip: {'found' if demo.exists() else 'missing'} ({demo})")
    print(f"default config: {'found' if (PROJECT_ROOT / DEFAULT_CONFIG).exists() else 'missing'}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trafficlens",
        description="TrafficLens - YOLO vehicle counting and traffic-flow analytics",
    )
    parser.add_argument(
        "--version", action="version", version=f"TrafficLens {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="run video analysis")
    analyze.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CONFIG,
        help=f"YAML config path (default: {DEFAULT_CONFIG})",
    )
    analyze.add_argument("-s", "--source", help="video path (overrides config.source)")
    analyze.add_argument("-o", "--output", help="output directory (overrides config.output.dir)")
    analyze.add_argument("-m", "--model", help="YOLO weight path/name (overrides config.model)")
    analyze.add_argument("--tracker", help="tracker YAML name/path (overrides config.tracker)")
    analyze.add_argument("--conf", type=float, help="confidence threshold (overrides config.conf)")
    analyze.add_argument("--iou", type=float, help="NMS IoU threshold (overrides config.iou)")
    analyze.add_argument("--imgsz", type=int, help="inference image size (overrides config.imgsz)")
    analyze.add_argument(
        "--device", help="cpu, cuda:0, 0, or auto (overrides config.device)"
    )
    analyze.add_argument("--no-video", action="store_true", help="skip annotated video output")
    analyze.add_argument("-q", "--quiet", action="store_true", help="suppress progress messages")
    analyze.add_argument("--json", action="store_true", help="print summary JSON at the end")
    analyze.add_argument("--debug", action="store_true", help="show traceback on errors")

    sub.add_parser("info", help="show environment, weights and demo status")
    return parser


def _run_analyze(args: argparse.Namespace) -> int:
    config_path = _resolve_config_path(args.config)
    config = AnalysisConfig.from_yaml(config_path)
    if args.source:
        config.source = args.source
    if args.model:
        config.model = args.model
    if args.tracker:
        config.tracker = args.tracker
    if args.conf is not None:
        config.conf = args.conf
    if args.iou is not None:
        config.iou = args.iou
    if args.imgsz is not None:
        config.imgsz = args.imgsz
    if args.device:
        config.device = args.device
    # Re-validate scalar fields that were mutated after construction.
    config.__post_init__()

    from .media import probe_video
    from .pipeline import analyze_video, resolve_source

    source = resolve_source(config.source)
    info = probe_video(source)
    if not args.quiet:
        print(f"TrafficLens {__version__}")
        print(f"Config : {config_path}")
        print(f"Source : {source}")
        print(
            f"Video  : {info.width}x{info.height}, {info.fps:g} fps, "
            f"{info.frame_count} frames, {info.duration_sec:.2f} s"
        )
        print(
            f"Run    : model={config.model}, tracker={config.tracker}, device={config.device}, "
            f"conf={config.conf}, iou={config.iou}, imgsz={config.imgsz}"
        )
        print("Starting detection + tracking + counting ...")

    progress_state = {"next": 10}

    def _progress(processed: int, total: int) -> None:
        if args.quiet:
            return
        if total > 0:
            pct = min(100, int(processed * 100 / total))
            while pct >= progress_state["next"]:
                print(f"  progress {progress_state['next']:3d}% ({processed}/{total} frames)")
                progress_state["next"] += 10
        elif processed % 100 == 0:
            print(f"  processed {processed} frames")

    result = analyze_video(
        config,
        output_dir=args.output,
        progress_callback=_progress,
        write_video=False if args.no_video else None,
    )
    _print_summary(result)
    if args.json:
        print(json.dumps(result.summary, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "info":
            return _info()
        if args.command == "analyze":
            return _run_analyze(args)
        parser.print_help()
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        if getattr(args, "debug", False):
            traceback.print_exc()
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
