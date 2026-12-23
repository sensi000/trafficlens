"""Smoke tests for the command-line interface."""

from __future__ import annotations

from pathlib import Path

import pytest

from trafficlens import __version__
from trafficlens.cli import main

ROOT = Path(__file__).resolve().parents[1]


def test_info_prints_environment(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["info"])
    captured = capsys.readouterr()
    assert code == 0
    assert f"TrafficLens {__version__}" in captured.out
    assert "ultralytics:" in captured.out
    assert "weights yolo11n.pt:" in captured.out
    assert "demo clip:" in captured.out


def test_version_flag() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0


def test_missing_source_returns_error(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "analyze",
            "--config",
            str(ROOT / "configs" / "highway_demo.yaml"),
            "--source",
            str(ROOT / "assets" / "does-not-exist.mp4"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "ERROR" in captured.err
    assert "not found" in captured.err.lower()


def test_invalid_override_is_rejected(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "analyze",
            "--config",
            str(ROOT / "configs" / "highway_demo.yaml"),
            "--conf",
            "0",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "conf" in captured.err.lower()
