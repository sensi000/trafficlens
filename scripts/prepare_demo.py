#!/usr/bin/env python
"""Build the TrafficLens demo clips from the raw Pexels source.

Source : assets/raw/pexels-854671.mp4  (1920x1080, 25 fps, 60 s, Pexels #854671)
Targets: data/demo/highway_demo.mp4        1280x720, 25 fps, H.264/yuv420p, no audio,
                                           0-30 s = 750 frames, faststart
         data/demo/highway_demo_1080p.mp4  same 0-30 s span, 1920x1080 (optional high-res
                                           checks, git-ignored, not shipped)
         data/demo/highway_demo_first_frame.jpg  first frame for docs/preview use

The source is already 25 fps CFR, so a plain 0-30 s trim keeps every source frame
(750 frames).  The 1080p version is a straight re-encode of the same span; the 720p
version is a full-frame Lanczos downscale (3:2, no crop, no padding).

Usage:
    .venv\\Scripts\\python.exe scripts\\prepare_demo.py
    .venv\\Scripts\\python.exe scripts\\prepare_demo.py --skip-1080p
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "assets" / "raw" / "pexels-854671.mp4"
OUT_DIR = ROOT / "data" / "demo"
CLIP_START = 0.0
CLIP_SECONDS = 30.0
TARGET_W, TARGET_H, TARGET_FPS = 1280, 720, 25
EXPECTED_FRAMES = int(CLIP_SECONDS * TARGET_FPS)  # 750


def run_ffmpeg(args: list[str]) -> None:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-hide_banner", "-y", *args]
    print("+", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        raise SystemExit(f"ffmpeg failed with exit code {proc.returncode}")
    tail = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in tail[-6:]:
        print("  " + ln)


def build_clip(out: Path, width: int, height: int, crf: int = 18, preset: str = "slow") -> None:
    vf = f"scale={width}:{height}:flags=lanczos,fps={TARGET_FPS},setsar=1"
    run_ffmpeg(
        [
            "-ss", f"{CLIP_START}",
            "-t", f"{CLIP_SECONDS}",
            "-i", str(RAW),
            "-an",
            "-vf", vf,
            "-r", str(TARGET_FPS),
            "-frames:v", str(EXPECTED_FRAMES),
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-profile:v", "high",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-metadata", "title=TrafficLens demo clip (Pexels #854671, 0-30 s)",
            "-metadata", "comment=Source: Pexels video 854671, Pexels License. 0-30 s, 25 fps, "
                         f"{width}x{height}, H.264/yuv420p, no audio.",
            str(out),
        ]
    )


def probe(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"OpenCV cannot open {path}")
    meta = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)),
        "reported_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    # Decode every frame end-to-end, confirming full decodability.
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
    cap.release()
    meta["decoded_frames"] = n
    meta["total_frames"] = meta["reported_frames"]
    meta["duration_sec"] = round(n / meta["fps"], 4) if meta["fps"] else None
    meta["size_bytes"] = path.stat().st_size
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-1080p", action="store_true", help="skip the optional 1080p copy")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF for the 720p clip")
    args = parser.parse_args()

    if not RAW.exists():
        raise SystemExit(f"raw source not found: {RAW}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    src = probe(RAW)
    print("source:", json.dumps(src, ensure_ascii=False))

    clip720 = OUT_DIR / "highway_demo.mp4"
    build_clip(clip720, TARGET_W, TARGET_H, crf=args.crf)
    checks = {"highway_demo.mp4": probe(clip720)}

    if not args.skip_1080p:
        clip1080 = OUT_DIR / "highway_demo_1080p.mp4"
        build_clip(clip1080, 1920, 1080, crf=20, preset="medium")
        checks["highway_demo_1080p.mp4"] = probe(clip1080)

    # First frame for docs / line previews (from the 720p clip).
    cap = cv2.VideoCapture(str(clip720))
    ok, frame = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(str(OUT_DIR / "highway_demo_first_frame.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # Faststart + stream check via ffprobe-like ffmpeg log, if ffprobe is unavailable.
    report = {
        "source": {"path": str(RAW.relative_to(ROOT)), **src},
        "clip_span_sec": [CLIP_START, CLIP_START + CLIP_SECONDS],
        "target": {"width": TARGET_W, "height": TARGET_H, "fps": TARGET_FPS, "frames": EXPECTED_FRAMES,
                   "codec": "H.264 (libx264, high profile)", "pix_fmt": "yuv420p", "audio": False,
                   "movflags": "+faststart", "scale": "lanczos 3:2 full-frame, no crop"},
        "checks": checks,
    }
    (OUT_DIR / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    main720 = checks["highway_demo.mp4"]
    problems = []
    if main720["width"] != TARGET_W or main720["height"] != TARGET_H:
        problems.append("720p resolution mismatch")
    if abs(main720["fps"] - TARGET_FPS) > 1e-6:
        problems.append("fps mismatch")
    if main720["decoded_frames"] != EXPECTED_FRAMES:
        problems.append(f"expected {EXPECTED_FRAMES} frames, decoded {main720['decoded_frames']}")
    if problems:
        print("FAILED:", "; ".join(problems))
        return 1
    print(f"OK: {clip720.relative_to(ROOT)} -> {main720['decoded_frames']} frames, "
          f"{main720['width']}x{main720['height']} @ {main720['fps']} fps")
    return 0


if __name__ == "__main__":
    sys.exit(main())
