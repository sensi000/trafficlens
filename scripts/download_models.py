#!/usr/bin/env python3
"""Download YOLO11 weights and (optionally) the Pexels source video.

Weights are not committed to Git. The Hugging Face mirror is tried first
because GitHub release downloads can be very slow in some networks. Files are
checked against known SHA-256 hashes before being moved into place.

Examples:
    python scripts/download_models.py
    python scripts/download_models.py --models yolo11n.pt
    python scripts/download_models.py --source-video
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODELS: dict[str, dict[str, object]] = {
    "yolo11n.pt": {
        "size": 5_613_764,
        "sha256": "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
        "urls": [
            "https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11n.pt",
            "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
        ],
    },
    "yolo11s.pt": {
        "size": 19_313_732,
        "sha256": "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5",
        "urls": [
            "https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11s.pt",
            "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt",
        ],
    },
}

SOURCE_VIDEO = {
    "path": "assets/raw/pexels-854671.mp4",
    "url": "https://videos.pexels.com/video-files/854671/854671-hd_1920_1080_25fps.mp4",
    "size": 35_662_657,
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_size: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  GET {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "TrafficLens/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        total = int(response.headers.get("Content-Length", "0") or 0)
        with tempfile.NamedTemporaryFile(delete=False, dir=dest.parent, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
            done = 0
            last_report = 0
            try:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    tmp.write(chunk)
                    done += len(chunk)
                    if done - last_report >= 4 * 1024 * 1024 or (total and done == total):
                        pct = f" ({done * 100 / total:.0f}%)" if total else ""
                        print(f"    {done / 1024 / 1024:.1f} MiB{pct}", flush=True)
                        last_report = done
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
    if expected_size and tmp_path.stat().st_size != expected_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"size mismatch for {url}: got {tmp_path.stat().st_size}, expected {expected_size}"
        )
    tmp_path.replace(dest)
    print(f"  saved {dest}")


def install_model(name: str) -> bool:
    spec = MODELS[name]
    dest = ROOT / name
    if dest.exists():
        digest = sha256_of(dest)
        if digest == spec["sha256"]:
            print(f"{name}: already present and verified ({dest})")
            return True
        print(f"{name}: existing file hash mismatch, re-downloading")
    for url in spec["urls"]:  # type: ignore[union-attr]
        try:
            download(str(url), dest, int(spec["size"]))  # type: ignore[arg-type]
            digest = sha256_of(dest)
            if digest != spec["sha256"]:
                dest.unlink(missing_ok=True)
                raise RuntimeError("sha256 mismatch after download")
            print(f"{name}: verified sha256 {digest[:16]}...")
            return True
        except Exception as exc:
            print(f"  failed: {exc}", file=sys.stderr)
    return False


def install_source() -> bool:
    dest = ROOT / SOURCE_VIDEO["path"]
    if dest.exists() and dest.stat().st_size == SOURCE_VIDEO["size"]:
        print(f"source video: already present ({dest})")
        return True
    try:
        download(SOURCE_VIDEO["url"], dest, SOURCE_VIDEO["size"])
        print(f"source video: saved {dest}")
        return True
    except Exception as exc:
        print(f"source video download failed: {exc}", file=sys.stderr)
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        nargs="+",
        choices=sorted(MODELS),
        default=["yolo11n.pt", "yolo11s.pt"],
        help="weights to download (default: both)",
    )
    parser.add_argument(
        "--source-video",
        action="store_true",
        help="also download the 60 s Pexels source clip",
    )
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    ok = True
    for name in args.models:
        if not install_model(name):
            ok = False
    if args.source_video:
        ok = install_source() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
