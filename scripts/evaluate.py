#!/usr/bin/env python
"""TrafficLens evaluation harness: GT matching, metrics, ablations and tables.

What it does
------------
* Loads the manual ground truth ``docs/evaluation/ground_truth.csv`` and the
  demo config ``configs/highway_demo.yaml``.
* Runs ``trafficlens.pipeline.analyze_video`` on ``data/demo/highway_demo.mp4``
  (same 30 s clip, same line/ROI) for the baseline and five single-variable
  ablations, sequentially, on CPU, with ``output.save_video: false`` so that
  the measured FPS is pure detection/tracking/counting (no video encoding).
* Matches predicted events to GT events (same class and
  ``|dt| <= --tolerance`` seconds; nearest unmatched pair first, ties broken by
  earlier GT/prediction time).  Also reports class-agnostic matching and a
  stricter ``--strict-tolerance`` (0.6 s) as robustness diagnostics.
* Writes per-run raw artifacts to ``outputs/eval/<run_id>/`` and updates
  ``docs/evaluation/{results,ablation,errors}.csv`` + ``metrics.json``.
* Can also score an existing run directory without re-running inference
  (``--score-only outputs/demo``) and build a low-cost 3 s smoke test
  (``--smoke``).

Run names (static config snapshots in ``configs/eval/``):
    baseline     yolo11n, conf 0.25, bytetrack, imgsz 640
    yolo11s      model yolo11n -> yolo11s
    conf_0.15    conf 0.25 -> 0.15
    conf_0.40    conf 0.25 -> 0.40
    botsort      tracker bytetrack -> botsort
    imgsz_480    imgsz 640 -> 480

Usage:
    .venv\\Scripts\\python.exe scripts\\evaluate.py --write-configs
    .venv\\Scripts\\python.exe scripts\\evaluate.py --smoke
    .venv\\Scripts\\python.exe scripts\\evaluate.py --all
    .venv\\Scripts\\python.exe scripts\\evaluate.py --runs baseline,conf_0.15
    .venv\\Scripts\\python.exe scripts\\evaluate.py --score-only outputs/demo --label reference_main_demo --wall-sec 170.43
    .venv\\Scripts\\python.exe scripts\\evaluate.py --aggregate
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BASE_CONFIG = ROOT / "configs" / "highway_demo.yaml"
EVAL_CONFIG_DIR = ROOT / "configs" / "eval"
GT_CSV = ROOT / "docs" / "evaluation" / "ground_truth.csv"
EVAL_DOC_DIR = ROOT / "docs" / "evaluation"
RESULTS_CSV = EVAL_DOC_DIR / "results.csv"
ABLATION_CSV = EVAL_DOC_DIR / "ablation.csv"
ERRORS_CSV = EVAL_DOC_DIR / "errors.csv"
METRICS_JSON = EVAL_DOC_DIR / "metrics.json"
RUNS_ROOT = ROOT / "outputs" / "eval"
SMOKE_CLIP = ROOT / "assets" / "preview" / "eval" / "smoke_3s.mp4"

DEFAULT_TOLERANCE = 2.0
DEFAULT_STRICT_TOLERANCE = 0.6
LINE_NAME = "mainline"
FORWARD_DIRECTION = "forward"
CLASSES = ["car", "motorcycle", "bus", "truck"]

# Single-variable ablation specs.  Order is the execution / table order.
RUN_SPECS: list[dict[str, Any]] = [
    {
        "name": "baseline",
        "kind": "baseline",
        "overrides": {},
        "variable": "",
        "value": "",
        "baseline_value": "",
        "notes": "Default config (yolo11n, conf 0.25, bytetrack, imgsz 640, CPU); save_video=false so FPS excludes video encoding.",
    },
    {
        "name": "yolo11s",
        "kind": "ablation",
        "overrides": {"model": "yolo11s.pt"},
        "variable": "model",
        "value": "yolo11s.pt",
        "baseline_value": "yolo11n.pt",
        "notes": "Single-variable ablation: model yolo11n.pt -> yolo11s.pt (all else baseline).",
    },
    {
        "name": "conf_0.15",
        "kind": "ablation",
        "overrides": {"conf": 0.15},
        "variable": "conf",
        "value": 0.15,
        "baseline_value": 0.25,
        "notes": "Single-variable ablation: conf 0.25 -> 0.15 (all else baseline).",
    },
    {
        "name": "conf_0.40",
        "kind": "ablation",
        "overrides": {"conf": 0.40},
        "variable": "conf",
        "value": 0.40,
        "baseline_value": 0.25,
        "notes": "Single-variable ablation: conf 0.25 -> 0.40 (all else baseline).",
    },
    {
        "name": "botsort",
        "kind": "ablation",
        "overrides": {"tracker": "botsort.yaml"},
        "variable": "tracker",
        "value": "botsort.yaml",
        "baseline_value": "bytetrack.yaml",
        "notes": "Single-variable ablation: tracker bytetrack.yaml -> botsort.yaml (all else baseline).",
    },
    {
        "name": "imgsz_480",
        "kind": "ablation",
        "overrides": {"imgsz": 480},
        "variable": "imgsz",
        "value": 480,
        "baseline_value": 640,
        "notes": "Single-variable ablation: imgsz 640 -> 480 (all else baseline). imgsz 720 was considered but skipped to stay within the CPU budget.",
    },
]
RUN_ORDER = [spec["name"] for spec in RUN_SPECS]
SPEC_BY_NAME = {spec["name"]: spec for spec in RUN_SPECS}
REFERENCE_ORDER = ["reference_main_demo"]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def rel(path: Path | str) -> str:
    """Path relative to the project root when possible (POSIX-style)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except Exception:
        return str(p)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in columns})


def load_metrics() -> dict[str, Any]:
    if METRICS_JSON.exists():
        try:
            return json.loads(METRICS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"schema_version": 1, "runs": [], "reference_runs": {}, "history": []}


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------


def load_gt() -> list[dict[str, Any]]:
    if not GT_CSV.exists():
        raise SystemExit(f"ground truth not found: {GT_CSV}")
    rows: list[dict[str, Any]] = []
    for raw in read_csv_rows(GT_CSV):
        try:
            t = float(raw["approx_time_sec"])
        except Exception as exc:
            raise SystemExit(f"bad GT time in {GT_CSV}: {raw!r}") from exc
        cls = (raw.get("vehicle_class") or "").strip()
        if cls not in CLASSES:
            raise SystemExit(f"unexpected GT class {cls!r} in {raw.get('gt_id')!r}")
        rows.append(
            {
                "gt_id": raw["gt_id"].strip(),
                "time": t,
                "vehicle_class": cls,
                "lane": raw.get("lane", ""),
                "color": raw.get("color", ""),
                "vehicle_desc": raw.get("vehicle_desc", ""),
                "notes": raw.get("notes", ""),
            }
        )
    rows.sort(key=lambda r: (r["time"], r["gt_id"]))
    return rows


def gt_summary(gt: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_class = {c: sum(1 for g in gt if g["vehicle_class"] == c) for c in CLASSES}
    return {
        "path": rel(GT_CSV),
        "sha256": sha256_file(GT_CSV) if GT_CSV.exists() else "",
        "written_at": datetime.fromtimestamp(GT_CSV.stat().st_mtime).astimezone().isoformat(timespec="seconds") if GT_CSV.exists() else "",
        "total": len(gt),
        "by_class": by_class,
    }


# ---------------------------------------------------------------------------
# Config snapshots
# ---------------------------------------------------------------------------


def load_base_config_dict() -> dict[str, Any]:
    data = yaml.safe_load(BASE_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"bad base config: {BASE_CONFIG}")
    return data


def write_configs() -> list[Path]:
    """Generate static full config snapshots in configs/eval/ from the base."""
    from trafficlens.config import AnalysisConfig

    base_cfg = AnalysisConfig.from_yaml(BASE_CONFIG)
    base = base_cfg.to_dict()
    EVAL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for spec in RUN_SPECS:
        data = copy.deepcopy(base)
        for key, value in spec["overrides"].items():
            if key not in {"model", "conf", "tracker", "imgsz"}:
                raise SystemExit(f"unsupported override key for {spec['name']}: {key}")
            data[key] = value
        data["output"]["save_video"] = False
        data["output"]["dir"] = "outputs/eval"
        path = EVAL_CONFIG_DIR / f"{spec['name']}.yaml"
        header = [
            f"# TrafficLens evaluation config: {spec['name']}",
            "# Generated from configs/highway_demo.yaml by scripts/evaluate.py --write-configs.",
            "# Line/ROI/classes/analytics/source are identical to the demo config; only the",
            "# single ablation variable below and output.save_video differ.",
        ]
        if spec["overrides"]:
            header.append(f"# Overrides vs baseline: {json.dumps(spec['overrides'], ensure_ascii=False)}")
        else:
            header.append("# Baseline: no overrides.")
        header.append("# output.save_video: false -> FPS excludes annotated-video encoding.")
        text = "\n".join(header) + "\n" + yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
        path.write_text(text, encoding="utf-8")
        written.append(path)
        print(f"wrote {rel(path)}")
    return written


def verify_config_matches_base(spec: Mapping[str, Any]) -> None:
    """Fail loudly if a static eval config drifted from base + declared overrides."""
    from trafficlens.config import AnalysisConfig

    static_path = EVAL_CONFIG_DIR / f"{spec['name']}.yaml"
    if not static_path.exists():
        raise SystemExit(f"missing eval config {rel(static_path)}; run --write-configs first")
    static_cfg = AnalysisConfig.from_yaml(static_path)
    expected = AnalysisConfig.from_yaml(BASE_CONFIG).to_dict()
    for key, value in spec["overrides"].items():
        if key not in {"model", "conf", "tracker", "imgsz"}:
            raise SystemExit(f"unsupported override key {key!r} in spec {spec['name']!r}")
        expected[key] = value
    expected["output"]["save_video"] = False
    expected["output"]["dir"] = "outputs/eval"
    actual = static_cfg.to_dict()
    if actual != expected:
        diffs = []
        for key in sorted(set(actual) | set(expected)):
            if actual.get(key) != expected.get(key):
                diffs.append(key)
        raise SystemExit(
            f"eval config {rel(static_path)} does not match base config + overrides "
            f"(differs in: {', '.join(diffs)}). Re-run --write-configs after updating the base config."
        )


# ---------------------------------------------------------------------------
# Event handling and matching
# ---------------------------------------------------------------------------


def normalise_gt_events(gt_rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "key": g["gt_id"],
            "timestamp": float(g["time"]),
            "class_name": g["vehicle_class"],
            "vehicle_class": g["vehicle_class"],
            "gt_id": g["gt_id"],
            "lane": g.get("lane", ""),
            "color": g.get("color", ""),
            "vehicle_desc": g.get("vehicle_desc", ""),
            "notes": g.get("notes", ""),
        }
        for g in gt_rows
    ]


def normalise_pred_events(events: Iterable[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep mainline forward events only; return (events, ignored_count)."""
    kept: list[dict[str, Any]] = []
    ignored = 0
    for e in events:
        line = str(e.get("line_name", LINE_NAME))
        direction = str(e.get("direction", FORWARD_DIRECTION))
        if line != LINE_NAME or direction != FORWARD_DIRECTION:
            ignored += 1
            continue
        # RunResult.events (CrossingEvent.to_dict) use point_px/point_norm/bbox;
        # events.csv uses point_x/point_y/x1..y2.  Accept both shapes.
        point = e.get("point_px")
        if point is None:
            point = (e.get("point_x", 0.0), e.get("point_y", 0.0))
        bbox = e.get("bbox")
        if bbox is None:
            bbox = (e.get("x1", 0.0), e.get("y1", 0.0), e.get("x2", 0.0), e.get("y2", 0.0))
        kept.append(
            {
                "key": f"track_{e.get('track_id')}_{e.get('frame_index')}",
                "track_id": int(e.get("track_id", -1)),
                "timestamp": float(e.get("timestamp", 0.0)),
                "frame_index": int(e.get("frame_index", -1)),
                "class_name": str(e.get("class_name", "")),
                "confidence": float(e.get("confidence", 0.0)),
                "line_name": line,
                "direction": direction,
                "direction_label": str(e.get("direction_label", "")),
                "point_px": (float(point[0]), float(point[1])),
                "bbox": (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                "hits": int(e.get("hits", 0)),
            }
        )
    kept.sort(key=lambda e: (e["timestamp"], e["track_id"]))
    return kept, ignored


def match_events(
    pred: Sequence[Mapping[str, Any]],
    gt: Sequence[Mapping[str, Any]],
    tolerance: float,
    *,
    class_aware: bool = True,
) -> dict[str, Any]:
    """Greedy nearest-time one-to-one matching.

    Candidate pairs are (pred, gt) with optionally equal class and
    ``|pred.timestamp - gt.timestamp| <= tolerance``.  Pairs are sorted by
    (abs time difference, gt time, pred time, gt index, pred index); the first
    pair whose two endpoints are still free wins.  This realises "nearest
    unmatched, tie-break by time".
    """
    candidates: list[tuple[float, float, float, int, int]] = []
    for pi, p in enumerate(pred):
        for gi, g in enumerate(gt):
            if class_aware and p["class_name"] != g["class_name"]:
                continue
            dt = abs(p["timestamp"] - g["timestamp"])
            if dt <= tolerance + 1e-9:
                candidates.append((dt, g["timestamp"], p["timestamp"], gi, pi))
    candidates.sort()
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    matches: list[dict[str, Any]] = []
    for dt, gt_t, pred_t, gi, pi in candidates:
        if gi in used_gt or pi in used_pred:
            continue
        used_gt.add(gi)
        used_pred.add(pi)
        matches.append(
            {
                "gt_idx": gi,
                "pred_idx": pi,
                "gt_id": gt[gi].get("gt_id", gt[gi].get("key", "")),
                "pred_key": pred[pi].get("key", ""),
                "gt_class": gt[gi]["class_name"],
                "pred_class": pred[pi]["class_name"],
                "gt_time": gt[gi]["timestamp"],
                "pred_time": pred[pi]["timestamp"],
                "dt": dt,
            }
        )
    fn = [i for i in range(len(gt)) if i not in used_gt]
    fp = [i for i in range(len(pred)) if i not in used_pred]
    return {"matches": matches, "fn": fn, "fp": fp}


def _prf(matched: int, fp: int, fn: int) -> dict[str, Any]:
    tp = matched
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "matched": matched,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _window_counts(times: Iterable[float], duration: float = 30.0, window: float = 10.0) -> list[int]:
    n = max(1, int(math.ceil(duration / window - 1e-9)))
    counts = [0] * n
    for t in times:
        idx = min(max(int(t // window), 0), n - 1)
        counts[idx] += 1
    return counts


def evaluate_predictions(
    pred: Sequence[Mapping[str, Any]],
    gt: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    strict_tolerance: float = DEFAULT_STRICT_TOLERANCE,
    duration: float = 30.0,
    summary_windows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute count / class / event metrics for one run."""
    gt_total = len(gt)
    pred_total = len(pred)
    count_error = pred_total - gt_total
    abs_error = abs(count_error)
    rel_error = abs_error / gt_total if gt_total else 0.0

    tolerant = {
        "class_aware": match_events(pred, gt, tolerance, class_aware=True),
        "class_agnostic": match_events(pred, gt, tolerance, class_aware=False),
        "class_aware_strict": match_events(pred, gt, strict_tolerance, class_aware=True),
        "class_agnostic_strict": match_events(pred, gt, strict_tolerance, class_aware=False),
    }
    t2 = {
        "class_aware": _prf(len(tolerant["class_aware"]["matches"]), len(tolerant["class_aware"]["fp"]), len(tolerant["class_aware"]["fn"])),
        "class_agnostic": _prf(len(tolerant["class_agnostic"]["matches"]), len(tolerant["class_agnostic"]["fp"]), len(tolerant["class_agnostic"]["fn"])),
        "class_aware_0.6s": _prf(len(tolerant["class_aware_strict"]["matches"]), len(tolerant["class_aware_strict"]["fp"]), len(tolerant["class_aware_strict"]["fn"])),
        "class_agnostic_0.6s": _prf(len(tolerant["class_agnostic_strict"]["matches"]), len(tolerant["class_agnostic_strict"]["fp"]), len(tolerant["class_agnostic_strict"]["fn"])),
    }
    ag_matches = tolerant["class_agnostic"]["matches"]
    ag_class_agree = sum(1 for m in ag_matches if m["gt_class"] == m["pred_class"])
    class_agreement = (ag_class_agree / len(ag_matches)) if ag_matches else None

    per_class: dict[str, dict[str, Any]] = {}
    for c in CLASSES:
        g = sum(1 for x in gt if x["class_name"] == c)
        p = sum(1 for x in pred if x["class_name"] == c)
        per_class[c] = {"gt": g, "pred": p, "error": p - g}

    window_gt = _window_counts([g["timestamp"] for g in gt], duration)
    window_pred = _window_counts([p["timestamp"] for p in pred], duration)
    win = {
        "gt": window_gt,
        "pred": window_pred,
        "summary": [int(w.get("count", 0)) for w in (summary_windows or [])],
    }

    return {
        "tolerance_sec": float(tolerance),
        "strict_tolerance_sec": float(strict_tolerance),
        "class_aware": t2["class_aware"],
        "class_agnostic": t2["class_agnostic"],
        "class_aware_0.6s": t2["class_aware_0.6s"],
        "class_agnostic_0.6s": t2["class_agnostic_0.6s"],
        "class_agreement_on_agnostic_matches": None if class_agreement is None else round(class_agreement, 4),
        "count": {
            "gt_total": gt_total,
            "pred_total": pred_total,
            "count_error": count_error,
            "abs_error": abs_error,
            "rel_error": round(rel_error, 4),
            "rel_error_pct": round(rel_error * 100.0, 2),
            "accuracy_pct": round((1.0 - abs_error / gt_total) * 100.0, 2) if gt_total else None,
        },
        "per_class": per_class,
        "windows": win,
        "matches_class_aware": tolerant["class_aware"]["matches"],
        "matches_class_agnostic": tolerant["class_agnostic"]["matches"],
        "fn_class_aware": [gt[i].get("gt_id", gt[i].get("key", "")) for i in tolerant["class_aware"]["fn"]],
        "fp_class_aware": [pred[i].get("key", "") for i in tolerant["class_aware"]["fp"]],
        "fn_class_agnostic": [gt[i].get("gt_id", gt[i].get("key", "")) for i in tolerant["class_agnostic"]["fn"]],
        "fp_class_agnostic": [pred[i].get("key", "") for i in tolerant["class_agnostic"]["fp"]],
    }


def build_error_rows(
    run_id: str,
    run_name: str,
    pred: Sequence[Mapping[str, Any]],
    gt: Sequence[Mapping[str, Any]],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> list[dict[str, Any]]:
    """Event-level mismatches (strict class-aware), annotated with class-confusion hints."""
    aware = match_events(pred, gt, tolerance, class_aware=True)
    agnostic = match_events(pred, gt, tolerance, class_aware=False)
    ag_gt_to_pred = {m["gt_idx"]: m["pred_idx"] for m in agnostic["matches"]}
    ag_pred_to_gt = {m["pred_idx"]: m["gt_idx"] for m in agnostic["matches"]}
    aware_matched_gt = {m["gt_idx"] for m in aware["matches"]}
    aware_matched_pred = {m["pred_idx"] for m in aware["matches"]}

    rows: list[dict[str, Any]] = []
    for gi in aware["fn"]:
        g = gt[gi]
        pi = ag_gt_to_pred.get(gi)
        partner = None
        if pi is not None and pi not in aware_matched_pred:
            p = pred[pi]
            partner = p
            detail = (
                f"class mismatch: same vehicle predicted as '{p['class_name']}' at "
                f"{p['timestamp']:.2f}s (dt={abs(p['timestamp'] - g['timestamp']):.2f}s)"
            )
        else:
            detail = f"no prediction within {tolerance:g}s"
        rows.append(
            {
                "run_id": run_id,
                "run_name": run_name,
                "error_type": "FN",
                "gt_id": g.get("gt_id", ""),
                "gt_class": g["class_name"],
                "gt_time_sec": round(g["timestamp"], 3),
                "pred_track_id": partner["track_id"] if partner else "",
                "pred_class": partner["class_name"] if partner else "",
                "pred_time_sec": round(partner["timestamp"], 3) if partner else "",
                "abs_time_diff_sec": round(abs(partner["timestamp"] - g["timestamp"]), 3) if partner else "",
                "detail": detail,
            }
        )
    for pi in aware["fp"]:
        p = pred[pi]
        gi = ag_pred_to_gt.get(pi)
        partner_gt = None
        if gi is not None and gi not in aware_matched_gt:
            partner_gt = gt[gi]
            detail = (
                f"class mismatch: GT {partner_gt.get('gt_id', '')} is '{partner_gt['class_name']}' "
                f"at {partner_gt['timestamp']:.2f}s (dt={abs(p['timestamp'] - partner_gt['timestamp']):.2f}s)"
            )
        else:
            detail = f"spurious prediction: no GT within {tolerance:g}s"
        rows.append(
            {
                "run_id": run_id,
                "run_name": run_name,
                "error_type": "FP",
                "gt_id": partner_gt.get("gt_id", "") if partner_gt else "",
                "gt_class": partner_gt["class_name"] if partner_gt else "",
                "gt_time_sec": round(partner_gt["timestamp"], 3) if partner_gt else "",
                "pred_track_id": p["track_id"],
                "pred_class": p["class_name"],
                "pred_time_sec": round(p["timestamp"], 3),
                "abs_time_diff_sec": round(abs(p["timestamp"] - partner_gt["timestamp"]), 3) if partner_gt else "",
                "detail": detail,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Run records
# ---------------------------------------------------------------------------


def build_run_record(
    *,
    run_id: str,
    run_name: str,
    kind: str,
    spec: Mapping[str, Any] | None,
    pred: Sequence[Mapping[str, Any]],
    gt: Sequence[Mapping[str, Any]],
    ignored_events: int,
    summary: Mapping[str, Any],
    wall_sec: float,
    output_dir: str,
    config_path: str,
    tolerance: float,
    strict_tolerance: float,
    notes: str,
) -> dict[str, Any]:
    run_meta = summary.get("run", {}) or {}
    video_meta = summary.get("video", {}) or {}
    duration = float(video_meta.get("duration_sec", 30.0) or 30.0)
    metrics = evaluate_predictions(
        pred,
        gt,
        tolerance=tolerance,
        strict_tolerance=strict_tolerance,
        duration=duration,
        summary_windows=summary.get("windows", []),
    )
    errors = build_error_rows(run_id, run_name, pred, gt, tolerance=tolerance)
    spec_overrides = dict(spec["overrides"]) if spec else {}
    record: dict[str, Any] = {
        "run_id": run_id,
        "run_name": run_name,
        "kind": kind,
        "spec": {
            "overrides": spec_overrides,
            "variable": spec.get("variable", "") if spec else "",
            "value": spec.get("value", "") if spec else "",
            "baseline_value": spec.get("baseline_value", "") if spec else "",
        },
        "model": run_meta.get("model", ""),
        "conf": run_meta.get("conf", ""),
        "iou": run_meta.get("iou", ""),
        "tracker": run_meta.get("tracker", ""),
        "imgsz": run_meta.get("imgsz", ""),
        "device": run_meta.get("device", ""),
        "save_video": bool(summary.get("artifacts", {}).get("annotated_video")),
        "frames": int(run_meta.get("frames_processed", video_meta.get("frame_count", 0)) or 0),
        "duration_sec": duration,
        "processing_sec": run_meta.get("processing_sec"),
        "processing_fps": run_meta.get("processing_fps"),
        "wall_sec": round(float(wall_sec), 3) if wall_sec is not None else None,
        "output_dir": output_dir,
        "config_path": config_path,
        "config_snapshot": f"{output_dir}/config.yaml",
        "artifacts": dict(summary.get("artifacts", {}) or {}),
        "ignored_events": int(ignored_events),
        "gt_total": metrics["count"]["gt_total"],
        "pred_total": metrics["count"]["pred_total"],
        "metrics": metrics,
        "errors": errors,
        "event_list": event_list_of(pred),
        "gt_list": [
            {
                "gt_id": g.get("gt_id", ""),
                "vehicle_class": g["class_name"],
                "approx_time_sec": round(g["timestamp"], 3),
                "lane": g.get("lane", ""),
                "vehicle_desc": g.get("vehicle_desc", ""),
            }
            for g in gt
        ],
        "notes": notes,
        "scored_at": now_iso(),
    }
    return record


# ---------------------------------------------------------------------------
# Table builders
# ---------------------------------------------------------------------------


def _fmt_num(value: Any, digits: int = 3) -> Any:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return round(value, digits)
    return value


def _flatten_common(rec: Mapping[str, Any]) -> dict[str, Any]:
    m = rec["metrics"]
    c = m["count"]
    pc = m["per_class"]
    w = m["windows"]
    aware = m["class_aware"]
    agn = m["class_agnostic"]
    aware06 = m["class_aware_0.6s"]
    agn06 = m["class_agnostic_0.6s"]
    row: dict[str, Any] = {
        "run_id": rec["run_id"],
        "run_name": rec["run_name"],
        "kind": rec["kind"],
        "model": rec["model"],
        "conf": rec["conf"],
        "tracker": rec["tracker"],
        "imgsz": rec["imgsz"],
        "device": rec["device"],
        "save_video": rec["save_video"],
        "frames": rec["frames"],
        "gt_total": c["gt_total"],
        "pred_total": c["pred_total"],
        "count_error": c["count_error"],
        "abs_error": c["abs_error"],
        "rel_error_pct": c["rel_error_pct"],
        "count_accuracy_pct": c["accuracy_pct"],
        "class_aware_matched": aware["matched"],
        "class_aware_fp": aware["fp"],
        "class_aware_fn": aware["fn"],
        "class_aware_precision": aware["precision"],
        "class_aware_recall": aware["recall"],
        "class_aware_f1": aware["f1"],
        "class_agnostic_matched": agn["matched"],
        "class_agnostic_fp": agn["fp"],
        "class_agnostic_fn": agn["fn"],
        "class_aware_matched_0.6s": aware06["matched"],
        "class_aware_fp_0.6s": aware06["fp"],
        "class_aware_fn_0.6s": aware06["fn"],
        "class_agnostic_matched_0.6s": agn06["matched"],
        "class_agnostic_fp_0.6s": agn06["fp"],
        "class_agnostic_fn_0.6s": agn06["fn"],
        "class_agreement_pct": "" if m.get("class_agreement_on_agnostic_matches") is None else round(m["class_agreement_on_agnostic_matches"] * 100.0, 2),
    }
    for cls in CLASSES:
        row[f"gt_{cls}"] = pc[cls]["gt"]
        row[f"pred_{cls}"] = pc[cls]["pred"]
        row[f"err_{cls}"] = pc[cls]["error"]
    for i in range(3):
        row[f"gt_w{i * 10}_{(i + 1) * 10}"] = w["gt"][i] if i < len(w["gt"]) else 0
        row[f"pred_w{i * 10}_{(i + 1) * 10}"] = w["pred"][i] if i < len(w["pred"]) else 0
    row.update(
        {
            "processing_sec": _fmt_num(rec.get("processing_sec"), 3),
            "processing_fps": _fmt_num(rec.get("processing_fps"), 3),
            "wall_sec": _fmt_num(rec.get("wall_sec"), 3),
            "output_dir": rec["output_dir"],
            "config_path": rec.get("config_path", ""),
            "ignored_events": rec.get("ignored_events", 0),
            "notes": rec.get("notes", ""),
        }
    )
    return row


RESULTS_COLUMNS = [
    "run_id", "run_name", "kind", "model", "conf", "tracker", "imgsz", "device", "save_video",
    "frames", "gt_total", "pred_total", "count_error", "abs_error", "rel_error_pct",
    "count_accuracy_pct", "class_aware_matched", "class_aware_fp", "class_aware_fn",
    "class_aware_precision", "class_aware_recall", "class_aware_f1",
    "class_agnostic_matched", "class_agnostic_fp", "class_agnostic_fn",
    "class_aware_matched_0.6s", "class_aware_fp_0.6s", "class_aware_fn_0.6s",
    "class_agnostic_matched_0.6s", "class_agnostic_fp_0.6s", "class_agnostic_fn_0.6s",
    "class_agreement_pct",
    "gt_car", "pred_car", "err_car", "gt_motorcycle", "pred_motorcycle", "err_motorcycle",
    "gt_bus", "pred_bus", "err_bus", "gt_truck", "pred_truck", "err_truck",
    "gt_w0_10", "pred_w0_10", "gt_w10_20", "pred_w10_20", "gt_w20_30", "pred_w20_30",
    "processing_sec", "processing_fps", "wall_sec", "output_dir", "config_path",
    "ignored_events", "notes",
]

ABLATION_COLUMNS = [
    "run_id", "run_name", "ablation", "variable", "value", "baseline_value",
    "model", "conf", "tracker", "imgsz", "device", "save_video", "frames",
    "gt_total", "pred_total", "count_error", "abs_error", "rel_error_pct", "count_accuracy_pct",
    "delta_pred_total_vs_baseline", "delta_count_error_vs_baseline",
    "class_aware_matched", "class_aware_fp", "class_aware_fn",
    "class_agnostic_matched", "class_agnostic_fp", "class_agnostic_fn",
    "class_aware_matched_0.6s", "class_agnostic_matched_0.6s",
    "gt_car", "pred_car", "err_car", "gt_motorcycle", "pred_motorcycle", "err_motorcycle",
    "gt_bus", "pred_bus", "err_bus", "gt_truck", "pred_truck", "err_truck",
    "processing_sec", "processing_fps", "wall_sec",
    "delta_processing_fps_pct_vs_baseline",
    "output_dir", "config_path", "notes",
]

ERROR_COLUMNS = [
    "run_id", "run_name", "error_type", "gt_id", "gt_class", "gt_time_sec",
    "pred_track_id", "pred_class", "pred_time_sec", "abs_time_diff_sec", "detail",
]


def event_list_of(pred: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "track_id": p.get("track_id"),
            "class_name": p["class_name"],
            "confidence": round(float(p.get("confidence", 0.0)), 4),
            "frame_index": p.get("frame_index"),
            "timestamp": round(p["timestamp"], 3),
            "point_px": [round(v, 2) for v in p.get("point_px", (0, 0))],
            "bbox": [round(v, 2) for v in p.get("bbox", (0, 0, 0, 0))],
            "hits": p.get("hits"),
        }
        for p in pred
    ]


def refresh_event_lists(metrics: dict[str, Any]) -> None:
    """Re-read outputs/eval/<run>/events.csv so event_list carries full point/bbox data.

    RunResult.events uses point_px/bbox while events.csv uses point_x/point_y/x1..y2;
    this keeps metrics.json consistent with the authoritative raw CSV even for runs
    produced by an earlier version of the harness.
    """
    records = list(metrics.get("runs", [])) + list((metrics.get("reference_runs") or {}).values())
    for rec in records:
        out_rel = rec.get("output_dir")
        if not out_rel:
            continue
        run_dir = ROOT / out_rel
        if not (run_dir / "events.csv").exists() or not (run_dir / "summary.json").exists():
            continue
        try:
            events, _summary, _ = read_run_dir(run_dir)
            pred, ignored = normalise_pred_events(events)
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[eval] warning: cannot refresh event list for {out_rel}: {exc}", file=sys.stderr)
            continue
        rec["event_list"] = event_list_of(pred)
        rec["ignored_events"] = ignored
        if rec.get("kind") in {"baseline", "ablation"}:
            target = run_dir / "metrics.json"
            try:
                target.write_text(json.dumps(rec, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
            except Exception:
                pass


def _ordered_runs(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    runs = list(metrics.get("runs", []))
    order = {name: i for i, name in enumerate(RUN_ORDER)}
    runs.sort(key=lambda r: (order.get(r.get("run_name", ""), 999), r.get("run_id", "")))
    return runs


def _reference_rows(metrics: Mapping[str, Any]) -> list[dict[str, Any]]:
    refs = metrics.get("reference_runs", {}) or {}
    rows = []
    for name in REFERENCE_ORDER:
        if name in refs:
            rows.append(refs[name])
    return rows


def write_tables(metrics: Mapping[str, Any]) -> None:
    runs = _ordered_runs(metrics)
    refs = _reference_rows(metrics)

    # results.csv: all six runs + the reference main demo (with annotated video).
    result_rows = [_flatten_common(r) for r in runs] + [_flatten_common(r) for r in refs]
    write_csv_rows(RESULTS_CSV, result_rows, RESULTS_COLUMNS)

    # ablation.csv: baseline + five single-variable ablations, deltas vs baseline.
    baseline = next((r for r in runs if r["run_name"] == "baseline"), None)
    ablation_rows: list[dict[str, Any]] = []
    for r in runs:
        m = r["metrics"]
        row = _flatten_common(r)
        row["ablation"] = "baseline" if r["kind"] == "baseline" else (r["spec"].get("variable") or "ablation")
        row["variable"] = r["spec"].get("variable", "")
        row["value"] = r["spec"].get("value", "")
        row["baseline_value"] = r["spec"].get("baseline_value", "")
        if baseline is not None:
            base_m = baseline["metrics"]
            row["delta_pred_total_vs_baseline"] = m["count"]["pred_total"] - base_m["count"]["pred_total"]
            row["delta_count_error_vs_baseline"] = m["count"]["count_error"] - base_m["count"]["count_error"]
            base_fps = baseline.get("processing_fps") or 0
            fps = r.get("processing_fps") or 0
            row["delta_processing_fps_pct_vs_baseline"] = round((fps - base_fps) / base_fps * 100.0, 2) if base_fps else ""
        else:
            row["delta_pred_total_vs_baseline"] = ""
            row["delta_count_error_vs_baseline"] = ""
            row["delta_processing_fps_pct_vs_baseline"] = ""
        ablation_rows.append(row)
    write_csv_rows(ABLATION_CSV, ablation_rows, ABLATION_COLUMNS)

    # errors.csv: event-level mismatches for every run + reference.
    error_rows: list[dict[str, Any]] = []
    for r in list(runs) + list(refs):
        for err in r.get("errors", []):
            error_rows.append(err)
    write_csv_rows(ERRORS_CSV, error_rows, ERROR_COLUMNS)

    # metrics.json: full detail, rebuilt from the in-memory record.
    out = dict(metrics)
    out["schema_version"] = 1
    out["generated_at"] = now_iso()
    out["file_sha256"] = {
        "ground_truth": sha256_file(GT_CSV) if GT_CSV.exists() else "",
        "base_config": sha256_file(BASE_CONFIG) if BASE_CONFIG.exists() else "",
        "highway_demo": sha256_file(ROOT / "data" / "demo" / "highway_demo.mp4")
        if (ROOT / "data" / "demo" / "highway_demo.mp4").exists()
        else "",
    }
    out["outputs"] = {
        "results_csv": rel(RESULTS_CSV),
        "ablation_csv": rel(ABLATION_CSV),
        "errors_csv": rel(ERRORS_CSV),
        "metrics_json": rel(METRICS_JSON),
    }
    METRICS_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# ---------------------------------------------------------------------------
# Inference runs
# ---------------------------------------------------------------------------


def _source_path_for_config(config_path: Path) -> Path:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    src = Path(str(cfg.get("source", "")))
    return src if src.is_absolute() else (ROOT / src)


def run_spec(spec: Mapping[str, Any], *, tolerance: float, strict_tolerance: float) -> dict[str, Any]:
    from trafficlens.config import AnalysisConfig
    from trafficlens.pipeline import analyze_video

    verify_config_matches_base(spec)
    cfg = AnalysisConfig.from_yaml(EVAL_CONFIG_DIR / f"{spec['name']}.yaml")
    base_cfg = AnalysisConfig.from_yaml(BASE_CONFIG)
    gt = normalise_gt_events(load_gt())
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = spec["name"]
    run_id = f"{stamp}_{run_name}"
    rel_out = f"outputs/eval/{run_id}"
    out_abs = ROOT / rel_out
    out_abs.mkdir(parents=True, exist_ok=True)

    # Resolve relative source against the project root while keeping the recorded
    # config's source string unchanged; pipeline.resolve_source already falls
    # back to the project root.
    cfg.output.save_video = False
    cfg.output.dir = rel_out  # written into the run's config.yaml snapshot

    print(
        f"[eval] start {run_name} at {datetime.now():%H:%M:%S} "
        f"(model={cfg.model}, conf={cfg.conf}, tracker={cfg.tracker}, imgsz={cfg.imgsz}, "
        f"save_video={cfg.output.save_video}, out={rel_out})",
        flush=True,
    )
    t0 = time.perf_counter()
    result = analyze_video(cfg, output_dir=out_abs)
    wall_sec = time.perf_counter() - t0
    pred, ignored = normalise_pred_events(result.events)
    notes = spec["notes"]
    if ignored:
        notes += f" Ignored {ignored} non-mainline/backward event(s)."
    record = build_run_record(
        run_id=run_id,
        run_name=run_name,
        kind=spec["kind"],
        spec=spec,
        pred=pred,
        gt=gt,
        ignored_events=ignored,
        summary=result.summary,
        wall_sec=wall_sec,
        output_dir=rel_out,
        config_path=rel(EVAL_CONFIG_DIR / f"{spec['name']}.yaml"),
        tolerance=tolerance,
        strict_tolerance=strict_tolerance,
        notes=notes,
    )
    # Durability: metrics snapshot inside the run directory.
    (out_abs / "metrics.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"[eval] done {run_name}: pred={record['pred_total']} gt={record['gt_total']} "
        f"count_error={record['metrics']['count']['count_error']} "
        f"class_aware matched={record['metrics']['class_aware']['matched']} "
        f"fp={record['metrics']['class_aware']['fp']} fn={record['metrics']['class_aware']['fn']} "
        f"fps={record['processing_fps']} processing={record['processing_sec']}s wall={record['wall_sec']}s",
        flush=True,
    )
    return record


def add_run_and_write(record: Mapping[str, Any]) -> None:
    metrics = load_metrics()
    runs = [r for r in metrics.get("runs", []) if r.get("run_name") != record["run_name"]]
    old = [r for r in metrics.get("runs", []) if r.get("run_name") == record["run_name"]]
    history = list(metrics.get("history", []))
    for o in old:
        history.append(
            {
                "run_id": o.get("run_id"),
                "run_name": o.get("run_name"),
                "kind": o.get("kind"),
                "output_dir": o.get("output_dir"),
                "pred_total": o.get("pred_total"),
                "processing_fps": o.get("processing_fps"),
                "superseded_at": now_iso(),
            }
        )
    runs.append(dict(record))
    order = {name: i for i, name in enumerate(RUN_ORDER)}
    runs.sort(key=lambda r: (order.get(r.get("run_name", ""), 999), r.get("run_id", "")))
    metrics["runs"] = runs
    metrics["history"] = history
    metrics.setdefault("reference_runs", {})
    metrics["gt"] = gt_summary(load_gt())
    metrics["protocol"] = {
        "line_name": LINE_NAME,
        "direction": FORWARD_DIRECTION,
        "tolerance_sec": record["metrics"]["tolerance_sec"],
        "strict_tolerance_sec": record["metrics"]["strict_tolerance_sec"],
        "matching": "greedy nearest-time one-to-one; candidates sorted by (|dt|, gt_time, pred_time); "
                    "class-aware = same class required; class-agnostic = class ignored (diagnostic)",
        "count_metric": "pred_total - gt_total (primary); class-aware FN/FP for event-level analysis",
        "duration_sec": 30.0,
        "gt": "manual, independent; see docs/evaluation/README.md",
    }
    metrics["clip"] = {
        "path": "data/demo/highway_demo.mp4",
        "resolution": "1280x720",
        "fps": 25.0,
        "frames": 750,
        "duration_sec": 30.0,
        "config": rel(BASE_CONFIG),
    }
    metrics["reference_order"] = REFERENCE_ORDER
    metrics["summary"] = build_summary_block(metrics)
    write_tables(metrics)


def build_summary_block(metrics: Mapping[str, Any]) -> dict[str, Any]:
    runs = _ordered_runs(metrics)
    block: dict[str, Any] = {}
    baseline = next((r for r in runs if r["run_name"] == "baseline"), None)
    if baseline is not None:
        m = baseline["metrics"]
        block["baseline"] = {
            "run_id": baseline["run_id"],
            "pred_total": baseline["pred_total"],
            "gt_total": baseline["gt_total"],
            "count_error": m["count"]["count_error"],
            "count_accuracy_pct": m["count"]["accuracy_pct"],
            "class_aware_matched": m["class_aware"]["matched"],
            "class_aware_fp": m["class_aware"]["fp"],
            "class_aware_fn": m["class_aware"]["fn"],
            "class_agnostic_matched": m["class_agnostic"]["matched"],
            "processing_fps": baseline.get("processing_fps"),
            "processing_sec": baseline.get("processing_sec"),
        }
    # "Best" ablation: most class-aware matches, then lowest abs count error, then fastest.
    candidates = [r for r in runs if r["kind"] == "ablation"]
    if candidates:
        best = sorted(
            candidates,
            key=lambda r: (
                -r["metrics"]["class_aware"]["matched"],
                r["metrics"]["count"]["abs_error"],
                -(r.get("processing_fps") or 0.0),
            ),
        )[0]
        block["best_ablation"] = {
            "run_name": best["run_name"],
            "criterion": "class_aware matched desc, abs count error asc, processing_fps desc",
            "class_aware_matched": best["metrics"]["class_aware"]["matched"],
            "abs_error": best["metrics"]["count"]["abs_error"],
            "processing_fps": best.get("processing_fps"),
        }
    block["ablation_runs"] = [
        {
            "run_name": r["run_name"],
            "variable": r["spec"].get("variable", ""),
            "value": r["spec"].get("value", ""),
            "pred_total": r["pred_total"],
            "abs_error": r["metrics"]["count"]["abs_error"],
            "class_aware_matched": r["metrics"]["class_aware"]["matched"],
            "class_aware_fp": r["metrics"]["class_aware"]["fp"],
            "class_aware_fn": r["metrics"]["class_aware"]["fn"],
            "processing_fps": r.get("processing_fps"),
        }
        for r in runs
        if r["kind"] == "ablation"
    ]
    block["notes"] = [
        "All six runs use save_video=false on CPU, sequentially, on the same 30 s clip and line/ROI; FPS excludes annotated-video encoding.",
        "Reference main demo (outputs/demo) was run by the Lead with annotated video enabled; it is included in results.csv as kind=reference_video and is not part of the six-run ablation.",
        "Strict class-aware matching requires the same class within tolerance; the Suzuki Vitara at ~16.65 s is labeled car in GT but predicted truck by yolo11n, which produces 1 FN + 1 FP while the total count is correct.",
    ]
    return block


# ---------------------------------------------------------------------------
# Score an existing run directory (no inference)
# ---------------------------------------------------------------------------


def read_run_dir(run_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    events_csv = run_dir / "events.csv"
    summary_json = run_dir / "summary.json"
    if not events_csv.exists() or not summary_json.exists():
        raise SystemExit(f"{run_dir} must contain events.csv and summary.json")
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    events: list[dict[str, Any]] = []
    for raw in read_csv_rows(events_csv):
        row: dict[str, Any] = dict(raw)
        for key in ("confidence", "timestamp", "point_x", "point_y", "point_norm_x", "point_norm_y",
                    "x1", "y1", "x2", "y2"):
            if key in row and row[key] != "":
                row[key] = float(row[key])
        for key in ("track_id", "frame_index", "hits"):
            if key in row and row[key] != "":
                row[key] = int(float(row[key]))
        events.append(row)
    return events, summary, []


def score_existing(
    run_dir: Path,
    label: str,
    *,
    notes: str,
    wall_sec: float | None,
    tolerance: float,
    strict_tolerance: float,
) -> dict[str, Any]:
    events, summary, _ = read_run_dir(run_dir)
    pred, ignored = normalise_pred_events(events)
    gt = normalise_gt_events(load_gt())
    video_meta = summary.get("video", {})
    duration = float(video_meta.get("duration_sec", 30.0) or 30.0)
    config_snapshot = run_dir / "config.yaml"
    record = build_run_record(
        run_id=label,
        run_name=label,
        kind="reference_video" if summary.get("artifacts", {}).get("annotated_video") else "reference",
        spec=None,
        pred=pred,
        gt=gt,
        ignored_events=ignored,
        summary=summary,
        wall_sec=wall_sec if wall_sec is not None else 0.0,
        output_dir=rel(run_dir),
        config_path=rel(config_snapshot) if config_snapshot.exists() else "",
        tolerance=tolerance,
        strict_tolerance=strict_tolerance,
        notes=notes,
    )
    print(
        f"[eval] scored {rel(run_dir)} as {label}: pred={record['pred_total']} gt={record['gt_total']} "
        f"class_aware matched={record['metrics']['class_aware']['matched']} "
        f"fp={record['metrics']['class_aware']['fp']} fn={record['metrics']['class_aware']['fn']} "
        f"fps={record['processing_fps']}",
        flush=True,
    )
    return record


def add_reference_and_write(record: Mapping[str, Any], *, name: str) -> None:
    metrics = load_metrics()
    refs = dict(metrics.get("reference_runs", {}) or {})
    refs[name] = dict(record)
    metrics["reference_runs"] = refs
    if (metrics.get("runs") or []) and "gt" not in metrics:
        metrics["gt"] = gt_summary(load_gt())
    if not metrics.get("runs") and "protocol" not in metrics:
        metrics["gt"] = gt_summary(load_gt())
        metrics["protocol"] = {
            "line_name": LINE_NAME,
            "direction": FORWARD_DIRECTION,
            "tolerance_sec": tolerance_of(record),
            "strict_tolerance_sec": record["metrics"]["strict_tolerance_sec"],
            "matching": "greedy nearest-time one-to-one; class-aware primary, class-agnostic diagnostic",
            "count_metric": "pred_total - gt_total (primary); class-aware FN/FP for event-level analysis",
            "duration_sec": 30.0,
        }
    metrics["summary"] = build_summary_block(metrics)
    write_tables(metrics)


def tolerance_of(record: Mapping[str, Any]) -> float:
    try:
        return float(record["metrics"]["tolerance_sec"])
    except Exception:
        return DEFAULT_TOLERANCE


# ---------------------------------------------------------------------------
# Smoke test on a short clip
# ---------------------------------------------------------------------------


def make_smoke_clip(seconds: float) -> Path:
    src = ROOT / "data" / "demo" / "highway_demo.mp4"
    SMOKE_CLIP.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            exe, "-hide_banner", "-y", "-ss", "0", "-t", f"{seconds}", "-i", str(src),
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(SMOKE_CLIP),
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if proc.returncode == 0 and SMOKE_CLIP.exists():
            return SMOKE_CLIP
    except Exception:
        pass
    import cv2

    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(SMOKE_CLIP), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = int(round(seconds * fps))
    for _ in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    cap.release()
    writer.release()
    return SMOKE_CLIP


def run_smoke(seconds: float, *, tolerance: float, strict_tolerance: float) -> None:
    from trafficlens.config import AnalysisConfig
    from trafficlens.pipeline import analyze_video

    smoke_clip = make_smoke_clip(seconds)
    cfg = AnalysisConfig.from_yaml(BASE_CONFIG)
    cfg.source = str(smoke_clip)
    cfg.output.save_video = False
    rel_out = "outputs/eval/sanity"
    cfg.output.dir = rel_out
    out_abs = ROOT / rel_out
    out_abs.mkdir(parents=True, exist_ok=True)
    print(f"[eval] smoke: {seconds:g}s clip {rel(smoke_clip)} -> {rel_out} (save_video=false)", flush=True)
    t0 = time.perf_counter()
    result = analyze_video(cfg, output_dir=out_abs)
    wall = time.perf_counter() - t0
    pred, ignored = normalise_pred_events(result.events)
    gt_all = normalise_gt_events(load_gt())
    gt = [g for g in gt_all if g["timestamp"] < float(seconds) - 1e-9]
    record = build_run_record(
        run_id="sanity_smoke",
        run_name="sanity_smoke",
        kind="sanity",
        spec=None,
        pred=pred,
        gt=gt,
        ignored_events=ignored,
        summary=result.summary,
        wall_sec=wall,
        output_dir=rel_out,
        config_path=rel(BASE_CONFIG),
        tolerance=tolerance,
        strict_tolerance=strict_tolerance,
        notes=f"Smoke test on the first {seconds:g}s of data/demo/highway_demo.mp4 with the baseline config; "
              f"GT filtered to t<{seconds:g}s (not part of results.csv).",
    )
    (out_abs / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(
        f"[eval] smoke done: pred={record['pred_total']} gt(t<{seconds:g}s)={record['gt_total']} "
        f"class_aware matched={record['metrics']['class_aware']['matched']} "
        f"fp={record['metrics']['class_aware']['fp']} fn={record['metrics']['class_aware']['fn']} "
        f"fps={record['processing_fps']} processing={record['processing_sec']}s wall={record['wall_sec']}s",
        flush=True,
    )
    metrics = load_metrics()
    refs = dict(metrics.get("reference_runs", {}) or {})
    refs["sanity"] = record
    metrics["reference_runs"] = refs
    if not metrics.get("runs"):
        metrics["gt"] = gt_summary(load_gt())
        metrics["protocol"] = {
            "line_name": LINE_NAME,
            "direction": FORWARD_DIRECTION,
            "tolerance_sec": tolerance,
            "strict_tolerance_sec": strict_tolerance,
            "matching": "greedy nearest-time one-to-one; class-aware primary, class-agnostic diagnostic",
            "count_metric": "pred_total - gt_total (primary); class-aware FN/FP for event-level analysis",
            "duration_sec": 30.0,
            "gt": "manual, independent; see docs/evaluation/README.md",
        }
        metrics.setdefault("reference_order", REFERENCE_ORDER)
    metrics["summary"] = build_summary_block(metrics)
    write_tables(metrics)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--write-configs", action="store_true", help="(re)generate configs/eval/*.yaml from the base config and exit")
    mode.add_argument("--all", action="store_true", help="run baseline + 5 ablations sequentially (default when no mode is given)")
    mode.add_argument("--runs", default="", help="comma-separated run names (baseline,yolo11s,conf_0.15,conf_0.40,botsort,imgsz_480)")
    mode.add_argument("--smoke", action="store_true", help="low-cost smoke test on the first 3 s of the clip (writes outputs/eval/sanity)")
    mode.add_argument("--score-only", default="", help="score an existing run directory (events.csv + summary.json) without inference")
    mode.add_argument("--aggregate", action="store_true", help="rebuild docs/evaluation tables from metrics.json")
    mode.add_argument("--list-runs", action="store_true", help="list run names and exit")
    ap.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE, help="matching tolerance in seconds (default 2.0)")
    ap.add_argument("--strict-tolerance", type=float, default=DEFAULT_STRICT_TOLERANCE, help="secondary stricter tolerance (default 0.6)")
    ap.add_argument("--label", default="reference_main_demo", help="run label for --score-only (default reference_main_demo)")
    ap.add_argument("--notes", default="", help="notes for --score-only")
    ap.add_argument("--wall-sec", type=float, default=None, help="wall time for --score-only (not stored in summary.json)")
    ap.add_argument("--smoke-seconds", type=float, default=3.0, help="smoke clip length in seconds (default 3)")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_runs:
        for spec in RUN_SPECS:
            print(f"{spec['name']:12s} kind={spec['kind']:8s} overrides={spec['overrides'] or '{}'}")
        return 0

    if args.write_configs:
        write_configs()
        return 0

    if args.score_only:
        target = Path(args.score_only)
        if not target.is_absolute():
            target = ROOT / target
        notes = args.notes or (
            "Lead's main demo run with annotated video enabled (save_video=true); "
            "used as the baseline + annotated-video reference; not part of the six-run no-video ablation."
        )
        record = score_existing(
            target, args.label, notes=notes, wall_sec=args.wall_sec,
            tolerance=args.tolerance, strict_tolerance=args.strict_tolerance,
        )
        add_reference_and_write(record, name=args.label)
        print(f"[eval] reference '{args.label}' recorded; tables updated in {rel(EVAL_DOC_DIR)}")
        return 0

    if args.aggregate:
        metrics = load_metrics()
        if not metrics.get("runs") and not metrics.get("reference_runs"):
            raise SystemExit("metrics.json has no runs; run the evaluation first")
        refresh_event_lists(metrics)
        metrics["gt"] = gt_summary(load_gt())
        metrics["summary"] = build_summary_block(metrics)
        write_tables(metrics)
        print(f"[eval] tables rebuilt from {rel(METRICS_JSON)}")
        return 0

    if args.smoke:
        run_smoke(args.smoke_seconds, tolerance=args.tolerance, strict_tolerance=args.strict_tolerance)
        return 0

    # --all / --runs (default: --all)
    requested = RUN_ORDER if (args.all or not args.runs) else [n.strip() for n in args.runs.split(",") if n.strip()]
    unknown = [n for n in requested if n not in SPEC_BY_NAME]
    if unknown:
        raise SystemExit(f"unknown run name(s): {unknown}; choose from {RUN_ORDER}")
    if not (EVAL_CONFIG_DIR / "baseline.yaml").exists():
        write_configs()
    start = time.perf_counter()
    for name in requested:
        spec = SPEC_BY_NAME[name]
        record = run_spec(spec, tolerance=args.tolerance, strict_tolerance=args.strict_tolerance)
        add_run_and_write(record)
    elapsed = time.perf_counter() - start
    print(f"[eval] finished {len(requested)} run(s) in {elapsed / 60.0:.1f} min; tables in {rel(EVAL_DOC_DIR)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
