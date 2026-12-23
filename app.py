"""TrafficLens · 智能车流计数与分析 — Streamlit 仪表盘.

运行方式（项目根目录）::

    .venv\\Scripts\\streamlit.exe run app.py --server.headless true --server.port 8501

功能概览
--------
* 侧边栏：数据源（内置演示视频 / 上传视频）、模型与跟踪参数、计数线端点、
  ROI / 轨迹开关、运行按钮。
* 主区：KPI 卡片、标注视频、下载按钮、分时流量 / 车型分布 / 占用率图表、
  分时明细表、越线事件表。
* ``?autorun=1``：使用内置演示视频和当前默认配置自动分析一次，结果保存在
  ``st.session_state`` 中；同一会话内不会重复触发，之后侧边栏控件仍可正常使用。
* 所有分析输出写入 ``outputs/dashboard/<YYYYmmdd-HHMMSS>/``；上传的视频保存在
  ``outputs/dashboard/uploads/``。

本文件只依赖 :func:`trafficlens.pipeline.analyze_video` 的公开契约，并且不会在
import 时执行任何分析。
"""

from __future__ import annotations

import hashlib
import html
import io
import math
import re
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from trafficlens.config import (
    AnalysisConfig,
    AnalyticsConfig,
    CountingConfig,
    LineConfig,
    OutputConfig,
)
from trafficlens.visualize import preview_frame

# The pipeline pulls in torch/ultralytics only when analyze_video is called, so
# importing it here is cheap; any import problem is surfaced gracefully instead
# of crashing the whole page.
try:  # pragma: no cover - exercised through the running app
    from trafficlens.pipeline import analyze_video as _analyze_video

    _PIPELINE_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover
    _analyze_video = None  # type: ignore[assignment]
    _PIPELINE_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DEMO_VIDEO = PROJECT_ROOT / "data" / "demo" / "highway_demo.mp4"
DEMO_CONFIG = PROJECT_ROOT / "configs" / "highway_demo.yaml"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "dashboard"
UPLOAD_DIR = OUTPUT_ROOT / "uploads"
PREVIEW_DIR = OUTPUT_ROOT / "_preview_not_used"

SOURCE_DEMO = "内置演示视频"
SOURCE_UPLOAD = "上传视频"
MODEL_OPTIONS = ["yolo11n.pt", "yolo11s.pt"]
TRACKER_OPTIONS = ["bytetrack.yaml", "botsort.yaml"]
IMGSZ_OPTIONS = [480, 640]
FLOW_WINDOW_OPTIONS = [5, 10, 15]
DEVICE_OPTIONS = ["auto", "cpu"]
ALLOWED_VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

DEFAULT_LINE_START = (0.18, 0.82)
DEFAULT_LINE_END = (1.0, 0.76)
DEFAULT_LINE_NAME = "mainline"
DEFAULT_FORWARD_LABEL = "驶近"
DEFAULT_BACKWARD_LABEL = "驶离"

FALLBACK_CONFIG: dict[str, Any] = {
    "source": "data/demo/highway_demo.mp4",
    "model": "yolo11n.pt",
    "tracker": "bytetrack.yaml",
    "conf": 0.25,
    "iou": 0.5,
    "imgsz": 640,
    "device": "cpu",
    "classes": ["car", "motorcycle", "bus", "truck"],
    "class_labels": {"car": "小汽车", "motorcycle": "摩托车", "bus": "客车", "truck": "货车"},
    "counting": {
        "lines": [
            {
                "name": DEFAULT_LINE_NAME,
                "start": list(DEFAULT_LINE_START),
                "end": list(DEFAULT_LINE_END),
                "forward_label": DEFAULT_FORWARD_LABEL,
                "backward_label": DEFAULT_BACKWARD_LABEL,
            }
        ],
        "polygons": [
            {
                "name": "carriageway",
                "points": [
                    [0.20, 0.32],
                    [0.65, 0.32],
                    [1.00, 0.62],
                    [1.00, 1.00],
                    [0.25, 1.00],
                    [0.20, 0.80],
                ],
            }
        ],
        "use_roi": True,
        "min_track_hits": 3,
        "count_once_per_line": True,
    },
    "analytics": {
        "flow_window_sec": 10.0,
        "occupancy_thresholds": [0.06, 0.14],
        "occupancy_scale": 0.25,
    },
    "output": {
        "dir": "outputs/demo",
        "save_video": True,
        "save_events": True,
        "save_summary": True,
        "save_windows": True,
        "show_trails": True,
        "show_roi": True,
    },
}

CLASS_HEX = {
    "car": "#f59e0b",
    "motorcycle": "#0ea5e9",
    "bus": "#22c55e",
    "truck": "#d946ef",
}
FALLBACK_HEX = ["#6366f1", "#14b8a6", "#f97316", "#84cc16", "#ec4899", "#64748b", "#0ea5e9"]
LEVEL_HEX = {"smooth": "#16a34a", "slow": "#f59e0b", "congested": "#dc2626"}
LEVEL_LABELS = {"smooth": "畅通", "slow": "缓行", "congested": "拥堵"}
LEVEL_EMOJI = {"smooth": "🟢", "slow": "🟠", "congested": "🔴"}
CHART_FONT = "Microsoft YaHei, PingFang SC, Noto Sans SC, 'Segoe UI', sans-serif"

# ---------------------------------------------------------------------------
# Page config + CSS
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="TrafficLens · 智能车流计数与分析",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CSS = """
<style>
:root {
  --tl-navy: #0b1f3a;
  --tl-ink: #0f172a;
  --tl-muted: #64748b;
  --tl-soft: #7b8aa0;
  --tl-line: #e6edf6;
  --tl-card: #ffffff;
  --tl-teal: #0d9488;
  --tl-amber: #f59e0b;
  --tl-red: #dc2626;
  --tl-blue: #2563eb;
  --tl-green: #16a34a;
  --tl-violet: #7c3aed;
}
html, body, .stApp, .stApp button, .stApp input, .stApp textarea, .stApp select {
  font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", "Helvetica Neue", Arial, sans-serif;
}
.stApp {
  background:
    radial-gradient(1100px 440px at 100% -8%, rgba(37, 99, 235, .10), transparent 60%),
    radial-gradient(900px 460px at -10% 8%, rgba(13, 148, 136, .10), transparent 55%),
    linear-gradient(180deg, #f6f9fd 0%, #eef3f9 100%);
}
[data-testid="stHeader"] { background: transparent; height: 2.1rem; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stDecoration"] { display: none; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.05rem; padding-bottom: 2.4rem; max-width: 1480px; }

/* ---------------- Sidebar ---------------- */
section[data-testid="stSidebar"] {
  background: #ffffff;
  border-right: 1px solid var(--tl-line);
  box-shadow: 12px 0 32px -28px rgba(15, 23, 42, .45);
  width: 338px !important; min-width: 338px !important; max-width: 338px !important;
}
section[data-testid="stSidebar"] > div { background: #ffffff; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 0.2rem 1.02rem 1.6rem 1.02rem;
}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.52rem; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { margin-bottom: -0.2rem; }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  font-size: 12.5px; font-weight: 600; color: #334155; line-height: 1.3;
}
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { font-size: 11.5px; color: #8a99ad; }
section[data-testid="stSidebar"] [data-testid="stSlider"] { padding-top: 0.1rem; padding-bottom: 0; }
section[data-testid="stSidebar"] [data-testid="stRadio"] label p { font-size: 12.5px; }
section[data-testid="stSidebar"] [data-testid="stSelectbox"] label p { font-size: 12.5px; }
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
section[data-testid="stSidebar"] [data-testid="stFileUploader"] { margin-top: 0; }

.tl-brand {
  position: relative; overflow: hidden; display: flex; gap: 11px; align-items: center;
  background: linear-gradient(135deg, #07182f 0%, #0b2646 55%, #0d3a4b 100%);
  border-radius: 17px; padding: 13px 14px; margin: 2px 0 2px;
  box-shadow: 0 16px 30px -20px rgba(8, 25, 50, .85);
}
.tl-brand::after {
  content: ""; position: absolute; width: 130px; height: 130px; border-radius: 50%;
  right: -42px; top: -58px;
  background: radial-gradient(circle, rgba(45, 212, 191, .45), transparent 65%);
}
.tl-brand-mark {
  width: 38px; height: 38px; border-radius: 12px; flex: 0 0 38px;
  background: linear-gradient(135deg, #fde68a, #f59e0b); color: #0b1f3a;
  font-weight: 900; font-size: 15px; letter-spacing: .4px;
  display: flex; align-items: center; justify-content: center;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, .35);
}
.tl-brand-name { font-size: 18px; font-weight: 800; color: #fff; line-height: 1.15; letter-spacing: .3px; }
.tl-brand-sub { font-size: 11.5px; color: #b6cbe2; margin-top: 3px; }
.tl-brand-meta {
  display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 2px;
}
.tl-brand-meta span {
  font-size: 10.5px; font-weight: 600; color: #64748b; background: #f4f7fb;
  border: 1px solid #e6edf6; border-radius: 999px; padding: 3px 8px;
}
.tl-side-label {
  display: flex; align-items: center; gap: 7px; margin: 13px 0 1px;
  font-size: 12.5px; font-weight: 800; color: #0f172a; letter-spacing: .3px;
}
.tl-side-label .num {
  display: inline-flex; width: 20px; height: 20px; border-radius: 7px;
  background: #ecfdf5; color: #0d9488; font-size: 10.5px; font-weight: 800;
  align-items: center; justify-content: center;
}
.tl-side-note {
  font-size: 11.5px; line-height: 1.65; color: #64748b; background: #f8fafc;
  border: 1px solid #edf2f8; border-radius: 11px; padding: 8px 10px;
}
.tl-side-note b { color: #0f172a; }
.tl-side-hint { font-size: 11px; line-height: 1.55; color: #8a99ad; margin: 0 1px; }
.tl-side-warn {
  font-size: 12px; line-height: 1.6; color: #9a3412; background: #fff7ed;
  border: 1px solid #fed7aa; border-left: 4px solid #f97316; border-radius: 10px;
  padding: 8px 10px;
}
.tl-side-info {
  font-size: 12px; line-height: 1.6; color: #075985; background: #f0f9ff;
  border: 1px solid #bae6fd; border-left: 4px solid #0ea5e9; border-radius: 10px;
  padding: 8px 10px;
}

/* ---------------- Hero ---------------- */
.tl-hero {
  position: relative; overflow: hidden; display: flex; flex-wrap: wrap;
  justify-content: space-between; align-items: center; gap: 20px;
  background:
    radial-gradient(820px 280px at 92% -30%, rgba(45, 212, 191, .38), transparent 62%),
    radial-gradient(620px 300px at 8% 125%, rgba(245, 158, 11, .22), transparent 62%),
    linear-gradient(118deg, #07172e 0%, #0b2647 48%, #0d3b4f 100%);
  border-radius: 24px; padding: 24px 28px; color: #f8fafc;
  box-shadow: 0 22px 44px -26px rgba(8, 25, 50, .7);
}
.tl-hero::after {
  content: ""; position: absolute; inset: 0; pointer-events: none;
  background-image:
    linear-gradient(rgba(255, 255, 255, .045) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255, 255, 255, .045) 1px, transparent 1px);
  background-size: 44px 44px;
  -webkit-mask-image: linear-gradient(90deg, transparent 0%, #000 72%);
  mask-image: linear-gradient(90deg, transparent 0%, #000 72%);
}
.tl-hero > * { position: relative; z-index: 1; }
.tl-hero-main { flex: 1 1 520px; min-width: 0; }
.tl-eyebrow {
  font-size: 10.5px; font-weight: 800; letter-spacing: 1.7px; text-transform: uppercase;
  color: #7dd3fc;
}
.tl-hero h1 {
  font-size: 29px; line-height: 1.28; font-weight: 800; color: #ffffff;
  margin: 7px 0 8px; letter-spacing: .2px;
}
.tl-hero h1 .tl-dot-sep { color: #fbbf24; margin: 0 2px; }
.tl-hero p { margin: 0; font-size: 14px; line-height: 1.65; color: #cbd5e1; max-width: 720px; }
.tl-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 13px; }
.tl-chip {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 11.5px; font-weight: 600; color: #dbeafe;
  background: rgba(255, 255, 255, .075); border: 1px solid rgba(255, 255, 255, .15);
  border-radius: 999px; padding: 4px 10px;
}
.tl-chip::before { content: ""; width: 5px; height: 5px; border-radius: 50%; background: #2dd4bf; }
.tl-hero-panel {
  display: grid; grid-template-columns: repeat(2, minmax(118px, 1fr)); gap: 9px;
  flex: 0 1 330px;
}
.tl-hero-kpi {
  background: rgba(255, 255, 255, .07); border: 1px solid rgba(255, 255, 255, .14);
  border-radius: 13px; padding: 9px 12px; backdrop-filter: blur(6px);
}
.tl-hero-kpi b { display: block; font-size: 14px; font-weight: 800; color: #f8fafc; letter-spacing: .2px; }
.tl-hero-kpi span { display: block; font-size: 10.5px; color: #a9c1da; margin-top: 3px; line-height: 1.4; }
.tl-hero-live {
  flex: 0 1 372px; background: rgba(255, 255, 255, .075);
  border: 1px solid rgba(255, 255, 255, .15); border-radius: 17px;
  padding: 13px 15px; backdrop-filter: blur(6px);
}
.tl-hero-live-title {
  display: flex; align-items: center; gap: 7px;
  font-size: 11px; font-weight: 700; letter-spacing: .6px; color: #a9c1da;
}
.tl-pulse {
  width: 7px; height: 7px; border-radius: 50%; background: #34d399;
  box-shadow: 0 0 0 4px rgba(52, 211, 153, .16);
}
.tl-hero-live-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 10px; }
.tl-hero-live-grid b {
  display: block; font-size: 22px; font-weight: 800; line-height: 1.15; color: #fff;
  font-variant-numeric: tabular-nums; letter-spacing: -.2px;
}
.tl-hero-live-grid b.state-smooth { color: #86efac; }
.tl-hero-live-grid b.state-slow { color: #fcd34d; }
.tl-hero-live-grid b.state-congested { color: #fca5a5; }
.tl-hero-live-grid span { display: block; font-size: 10.5px; color: #a9c1da; margin-top: 3px; line-height: 1.4; }

/* ---------------- Sections / cards ---------------- */
.tl-sec {
  display: flex; align-items: flex-end; justify-content: space-between; gap: 16px;
  margin: 22px 2px 11px;
}
.tl-sec h2 { font-size: 20px; font-weight: 800; color: #0f172a; margin: 3px 0 0; letter-spacing: .2px; line-height: 1.3; }
.tl-sec .tl-eyebrow { color: #0d9488; }
.tl-sec-note { font-size: 12px; color: #7b8aa0; padding-bottom: 3px; text-align: right; line-height: 1.5; }

.tl-kpi-grid { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; }
.tl-kpi {
  position: relative; overflow: hidden; min-width: 0;
  background: #ffffff; border: 1px solid var(--tl-line); border-radius: 16px;
  padding: 13px 14px 12px 17px; box-shadow: 0 12px 30px -24px rgba(15, 23, 42, .45);
}
.tl-kpi::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
  background: var(--tone, #2563eb);
}
.tl-tone-blue { --tone: #2563eb; --tone-soft: #eff6ff; }
.tl-tone-teal { --tone: #0d9488; --tone-soft: #ecfdf5; }
.tl-tone-amber { --tone: #f59e0b; --tone-soft: #fffbeb; }
.tl-tone-violet { --tone: #7c3aed; --tone-soft: #f5f3ff; }
.tl-tone-green { --tone: #16a34a; --tone-soft: #f0fdf4; }
.tl-tone-red { --tone: #dc2626; --tone-soft: #fef2f2; }
.tl-kpi-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
.tl-kpi-label { font-size: 12px; font-weight: 700; color: #64748b; letter-spacing: .2px; white-space: nowrap; }
.tl-kpi-icon {
  width: 25px; height: 25px; border-radius: 9px; flex: 0 0 25px;
  background: var(--tone-soft); color: var(--tone);
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 13px; font-weight: 800;
}
.tl-kpi-value {
  font-size: 27px; line-height: 1.15; font-weight: 800; color: #0f172a;
  margin-top: 7px; letter-spacing: -.4px; white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.tl-kpi-unit { font-size: 12px; font-weight: 600; color: #7b8aa0; margin-left: 4px; letter-spacing: 0; }
.tl-kpi-sub { font-size: 11.5px; color: #7b8aa0; margin-top: 6px; line-height: 1.45; }
.tl-kpi-value .tl-pos { color: #0d9488; }
.tl-kpi-value .tl-neg { color: #d97706; }
.tl-kpi-value .tl-slash { color: #cbd5e1; font-weight: 500; margin: 0 4px; }

.tl-meta { display: flex; flex-wrap: wrap; gap: 7px; align-items: center; margin: 0 0 12px; }
.tl-meta-pill {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: 11.5px; color: #475569; background: #ffffff; border: 1px solid var(--tl-line);
  border-radius: 999px; padding: 5px 11px;
  box-shadow: 0 8px 18px -16px rgba(15, 23, 42, .45);
}
.tl-meta-pill b { color: #0f172a; font-weight: 700; }
.tl-meta-pill code, .tl-meta-code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 10.5px; color: #0f766e; background: #ecfdf5; border: 1px solid #ccfbf1;
  padding: 1px 6px; border-radius: 6px; word-break: break-all;
}

.tl-side-card {
  background: #ffffff; border: 1px solid var(--tl-line); border-radius: 18px;
  padding: 16px 17px 14px; box-shadow: 0 14px 34px -28px rgba(15, 23, 42, .45);
}
.tl-card-title { font-size: 14.5px; font-weight: 800; color: #0f172a; letter-spacing: .2px; }
.tl-card-note { font-size: 11.5px; color: #8a99ad; margin-top: 3px; line-height: 1.5; }
.tl-card-head {
  display: flex; align-items: baseline; justify-content: space-between; gap: 10px;
  margin: 2px 2px 2px;
}
.tl-card-head .tl-card-note { margin-top: 0; text-align: right; }
.tl-config-list { margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }
.tl-config-row {
  display: flex; justify-content: space-between; gap: 12px; align-items: baseline;
  font-size: 12px; line-height: 1.55; color: #334155;
  padding-bottom: 6px; border-bottom: 1px dashed #eef2f7;
}
.tl-config-row:last-child { border-bottom: none; padding-bottom: 0; }
.tl-config-row span:first-child { color: #7b8aa0; flex: 0 0 auto; }
.tl-config-row span:last-child { text-align: right; font-weight: 600; word-break: break-word; }
.tl-flow { margin-top: 10px; display: flex; flex-direction: column; gap: 8px; }
.tl-flow-item { display: flex; gap: 9px; align-items: flex-start; }
.tl-flow-num {
  flex: 0 0 22px; width: 22px; height: 22px; border-radius: 8px;
  background: #ecfdf5; color: #0d9488; font-size: 11px; font-weight: 800;
  display: inline-flex; align-items: center; justify-content: center; margin-top: 1px;
}
.tl-flow-text { font-size: 12px; line-height: 1.65; color: #475569; }
.tl-flow-text b { color: #0f172a; font-weight: 700; }

.tl-callout {
  display: flex; gap: 9px; align-items: flex-start; margin-top: 9px;
  background: #f0f9ff; border: 1px solid #dbeafe; border-left: 4px solid #0ea5e9;
  color: #334155; font-size: 12px; line-height: 1.7; border-radius: 12px; padding: 9px 12px;
}
.tl-callout b { color: #0c4a6e; }
.tl-callout .tl-callout-mark { font-size: 13px; line-height: 1.5; flex: 0 0 auto; }
.tl-empty {
  background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 14px;
  padding: 26px 18px; text-align: center; color: #64748b; font-size: 13px; line-height: 1.7;
}
.tl-inline-note { font-size: 11.5px; color: #8a99ad; margin-top: 4px; line-height: 1.55; }
.tl-subhead {
  display: flex; align-items: center; gap: 8px; margin: 16px 2px 7px;
  font-size: 14.5px; font-weight: 800; color: #0f172a;
}
.tl-subhead::before {
  content: ""; width: 4px; height: 14px; border-radius: 2px; background: #0d9488; display: inline-block;
}
.tl-footer {
  margin-top: 26px; padding-top: 13px; border-top: 1px solid #e2e8f0;
  display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
  font-size: 11.5px; color: #8a99ad; line-height: 1.6;
}
.tl-run-hint { font-size: 12.5px; color: #64748b; line-height: 1.6; }
.tl-error-title { font-weight: 800; }

/* ---------------- Streamlit widgets ---------------- */
.stButton > button, [data-testid="stBaseButton-secondary"] {
  border-radius: 11px; font-weight: 700; font-size: 13px;
}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #0d9488 0%, #0f766e 55%, #0e7490 100%) !important;
  border: none !important; color: #ffffff !important;
  box-shadow: 0 14px 24px -14px rgba(13, 148, 136, .75) !important;
  border-radius: 12px !important; font-weight: 800 !important;
  padding: 0.58rem 1rem !important;
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.07); }
.stButton > button[kind="primary"]:disabled, button[data-testid="stBaseButton-primary"]:disabled {
  background: #cbd5e1 !important; color: #ffffff !important; box-shadow: none !important; opacity: .9;
}
.stDownloadButton button {
  border-radius: 11px !important; font-weight: 600 !important; font-size: 12.5px !important;
  border: 1px solid #dbe5f0 !important; background: #f8fafc !important; color: #0f172a !important;
  padding: 0.42rem 0.7rem !important; min-height: 2.2rem;
}
.stDownloadButton button:hover { border-color: #0d9488 !important; color: #0f766e !important; background: #f0fdfa !important; }
.stDownloadButton button[kind="primary"], .stDownloadButton button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #0f172a, #1e3a5f) !important; color: #ffffff !important; border: none !important;
}
.stDownloadButton button[kind="primary"]:hover, .stDownloadButton button[data-testid="stBaseButton-primary"]:hover {
  background: linear-gradient(135deg, #0f172a, #134e4a) !important; color: #ffffff !important;
}

[data-testid="stVideo"] video { border-radius: 12px; }
.st-key-tl_video_card {
  background: #0b1220; border-radius: 18px; padding: 10px;
  box-shadow: 0 20px 42px -28px rgba(2, 6, 23, .75);
  border: 1px solid #1e293b;
}
.st-key-tl_downloads {
  background: #ffffff; border: 1px solid var(--tl-line); border-radius: 18px;
  padding: 15px 15px 13px; box-shadow: 0 14px 34px -28px rgba(15, 23, 42, .45);
}
.st-key-tl_downloads [data-testid="stVerticalBlock"] { gap: 0.45rem; }
.st-key-tl_card_flow, .st-key-tl_card_class, .st-key-tl_card_occupancy {
  background: #ffffff; border: 1px solid var(--tl-line); border-radius: 18px;
  padding: 13px 15px 9px; box-shadow: 0 14px 34px -28px rgba(15, 23, 42, .45);
}
.st-key-tl_card_flow [data-testid="stVerticalBlock"],
.st-key-tl_card_class [data-testid="stVerticalBlock"],
.st-key-tl_card_occupancy [data-testid="stVerticalBlock"] { gap: 0.35rem; }
.st-key-tl_video [data-testid="stVerticalBlock"] { gap: 0.7rem; }
.st-key-tl_charts [data-testid="stVerticalBlock"] { gap: 0.7rem; }
.st-key-tl_events [data-testid="stVerticalBlock"] { gap: 0.7rem; }
.st-key-tl_kpis [data-testid="stVerticalBlock"] { gap: 0.45rem; }

.st-key-tl_landing_preview img {
  border-radius: 16px;
  border: 1px solid var(--tl-line);
  box-shadow: 0 20px 44px -32px rgba(15, 23, 42, .6);
}
.st-key-tl_landing_preview [data-testid="stImage"] { border-radius: 16px; overflow: hidden; }

[data-testid="stDataFrame"] {
  border: 1px solid var(--tl-line); border-radius: 14px; overflow: hidden; background: #ffffff;
  box-shadow: 0 14px 34px -30px rgba(15, 23, 42, .4);
}
[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stProgress"] > div > div > div { border-radius: 999px; }
[data-testid="stCaptionContainer"] { color: #7b8aa0; font-size: 12px; line-height: 1.6; }

.tl-download-meta { margin-top: 6px; }
.tl-artifact-chips { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
.tl-artifact-chip {
  font-size: 10.5px; font-weight: 600; color: #475569; background: #f8fafc;
  border: 1px solid #e6edf6; border-radius: 7px; padding: 2px 7px;
}
.tl-artifact-chip b { color: #0f172a; font-weight: 700; }

@media (max-width: 1550px) {
  .tl-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 1100px) {
  .tl-hero { padding: 20px 20px; }
  .tl-hero h1 { font-size: 24px; }
  .tl-hero-live { flex-basis: 100%; }
  .tl-sec { flex-direction: column; align-items: flex-start; gap: 2px; }
  .tl-sec-note { text-align: left; }
}
@media (max-width: 820px) {
  .tl-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .tl-hero-panel { flex-basis: 100%; }
}
</style>
"""

st.markdown(_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------

def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return int(default)


def _fmt_num(value: Any, digits: int = 1) -> str:
    number = _as_float(value, 0.0)
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return f"{number:.{digits}f}"


def _fmt_sec(value: Any) -> str:
    number = _as_float(value, 0.0)
    if abs(number - round(number)) < 1e-9:
        return str(int(round(number)))
    return f"{number:.1f}"


def _fmt_clock(seconds: Any) -> str:
    t = max(0.0, _as_float(seconds, 0.0))
    total_cs = int(round(t * 100))
    cs = total_cs % 100
    sec = (total_cs // 100) % 60
    minutes = (total_cs // 6000) % 60
    hours = total_cs // 360000
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}.{cs:02d}"
    return f"{minutes:02d}:{sec:02d}.{cs:02d}"


def _fmt_size(num_bytes: Any) -> str:
    size = _as_float(num_bytes, 0.0)
    if size <= 0:
        return "0 B"
    if size < 1024:
        return f"{int(size)} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _relative_path(path: Any) -> str:
    if not path:
        return "—"
    try:
        resolved = Path(str(path)).resolve()
        try:
            return resolved.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            return str(resolved)
    except Exception:
        return str(path)


def _file_size(path: Any) -> int:
    if not path:
        return 0
    try:
        return int(Path(str(path)).stat().st_size)
    except OSError:
        return 0


def _model_label(value: str) -> str:
    return {"yolo11n.pt": "YOLO11n · 轻量快速", "yolo11s.pt": "YOLO11s · 精度优先"}.get(value, value)


def _tracker_label(value: str) -> str:
    return {"bytetrack.yaml": "ByteTrack", "botsort.yaml": "BoT-SORT"}.get(value, value)


def _imgsz_label(value: Any) -> str:
    return f"{value} px"


def _flow_window_label(value: Any) -> str:
    return f"{value} 秒"


def _device_label(value: str) -> str:
    # Compact label for the selectbox; the longer explanation lives in its help text.
    return {"auto": "自动", "cpu": "仅 CPU"}.get(value, value)


def _device_long_label(value: str) -> str:
    return {"auto": "自动（GPU 优先）", "cpu": "仅 CPU"}.get(value, value)


# ---------------------------------------------------------------------------
# Config loading / defaults / session state
# ---------------------------------------------------------------------------

def _load_base_config() -> AnalysisConfig:
    """Load configs/highway_demo.yaml, falling back to built-in defaults."""
    if DEMO_CONFIG.is_file():
        try:
            return AnalysisConfig.from_yaml(DEMO_CONFIG)
        except Exception:
            pass
    try:
        return AnalysisConfig.from_dict(FALLBACK_CONFIG)
    except Exception:
        return AnalysisConfig()


def _defaults_for_base(base: AnalysisConfig) -> dict[str, Any]:
    first_line = base.counting.lines[0] if base.counting.lines else None
    start = first_line.start if first_line else DEFAULT_LINE_START
    end = first_line.end if first_line else DEFAULT_LINE_END
    flow_window = base.analytics.flow_window_sec
    flow_window = int(flow_window) if float(flow_window).is_integer() else 10
    if flow_window not in FLOW_WINDOW_OPTIONS:
        flow_window = 10
    conf = min(0.70, max(0.10, round(float(base.conf), 2)))
    return {
        "tl_source_mode": SOURCE_DEMO,
        "tl_model": base.model if base.model in MODEL_OPTIONS else MODEL_OPTIONS[0],
        "tl_conf": conf,
        "tl_tracker": base.tracker if base.tracker in TRACKER_OPTIONS else "bytetrack.yaml",
        "tl_imgsz": int(base.imgsz) if int(base.imgsz) in IMGSZ_OPTIONS else 640,
        "tl_flow_window": flow_window,
        "tl_sx": float(start[0]),
        "tl_sy": float(start[1]),
        "tl_ex": float(end[0]),
        "tl_ey": float(end[1]),
        "tl_roi": bool(base.counting.use_roi and base.counting.polygons),
        "tl_trails": bool(base.output.show_trails),
        "tl_device": "auto",
    }


def _ensure_defaults(base: AnalysisConfig) -> dict[str, Any]:
    defaults = st.session_state.get("_tl_defaults")
    if isinstance(defaults, dict) and defaults:
        return defaults
    defaults = _defaults_for_base(base)
    st.session_state["_tl_defaults"] = defaults
    return defaults


def _reset_defaults_callback() -> None:
    defaults = st.session_state.get("_tl_defaults") or {}
    for key, value in defaults.items():
        st.session_state[key] = value


def _demo_callback() -> None:
    _reset_defaults_callback()
    st.session_state["_tl_pending_demo"] = True


def _clear_result_callback() -> None:
    for key in ("tl_result", "tl_error", "_tl_bundle_cache", "_tl_file_cache"):
        st.session_state.pop(key, None)


def _dismiss_error_callback() -> None:
    st.session_state.pop("tl_error", None)


# Widget helpers: omit the default argument when the key already lives in
# session_state so callbacks can pre-set values without duplication warnings.
def _s_radio(key: str, label: str, options: list[str], default: str, **kwargs: Any) -> str:
    kwargs.setdefault("key", key)
    if key in st.session_state:
        return st.radio(label, options, **kwargs)
    index = options.index(default) if default in options else 0
    return st.radio(label, options, index=index, **kwargs)


def _s_select(key: str, label: str, options: list[Any], default: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("key", key)
    if key in st.session_state:
        return st.selectbox(label, options, **kwargs)
    index = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=index, **kwargs)


def _s_slider(key: str, label: str, min_value: float, max_value: float, default: float,
              step: float, fmt: str | None = None, **kwargs: Any) -> float:
    # Streamlit 1.65's st.slider keyword is ``format`` (not ``fmt``).
    kwargs.setdefault("key", key)
    if fmt:
        kwargs["format"] = fmt
    if key in st.session_state:
        return st.slider(label, min_value, max_value, step=step, **kwargs)
    return st.slider(label, min_value, max_value, value=default, step=step, **kwargs)


def _s_toggle(key: str, label: str, default: bool, **kwargs: Any) -> bool:
    kwargs.setdefault("key", key)
    if key in st.session_state:
        return st.toggle(label, **kwargs)
    return st.toggle(label, value=default, **kwargs)


# ---------------------------------------------------------------------------
# Data / file helpers
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=8)
def _first_frame_cached(path: str, mtime_ns: int, size: int) -> np.ndarray | None:
    """Read the first decodable frame of a local video (cached by file stat)."""
    try:
        capture = cv2.VideoCapture(path)
        if not capture.isOpened():
            capture.release()
            return None
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return None
        return frame
    except Exception:
        return None


def _read_first_frame(path: str | Path | None) -> np.ndarray | None:
    if not path:
        return None
    try:
        resolved = Path(str(path)).resolve()
        stat = resolved.stat()
    except OSError:
        return None
    return _first_frame_cached(str(resolved), int(stat.st_mtime_ns), int(stat.st_size))


def _save_upload(uploaded: Any) -> tuple[str | None, str | None]:
    """Persist an uploaded video under outputs/dashboard/uploads/ safely.

    Returns ``(problem, saved_path)``.  The filename is reduced to an ASCII
    slug plus a content hash so arbitrary upload names can never escape the
    upload directory or collide.
    """
    try:
        raw = uploaded.getvalue()
        if not raw:
            return "上传的文件为空，请重新选择视频。", None
        original_name = str(getattr(uploaded, "name", "") or "")
        suffix = Path(original_name).suffix.lower()
        if suffix not in ALLOWED_VIDEO_SUFFIXES:
            suffix = ".mp4"
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem).strip("._-")[:40] or "video"
        digest = hashlib.sha1(raw).hexdigest()[:12]
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        destination = UPLOAD_DIR / f"upload_{digest}_{stem}{suffix}"
        if not destination.is_file() or destination.stat().st_size != len(raw):
            destination.write_bytes(raw)
        return None, str(destination.resolve())
    except Exception as exc:
        return f"保存上传文件失败：{type(exc).__name__}: {exc}", None


def _next_output_dir() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = OUTPUT_ROOT / stamp
    suffix = 2
    while candidate.exists():
        candidate = OUTPUT_ROOT / f"{stamp}-{suffix}"
        suffix += 1
    return candidate


def _get_bytes(path: Any) -> bytes | None:
    """Read an artifact into memory with a small per-session cache."""
    if not path:
        return None
    try:
        resolved = Path(str(path)).resolve()
        stat = resolved.stat()
    except OSError:
        return None
    if stat.st_size <= 0:
        return None
    cache_key = f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}"
    cache = st.session_state.setdefault("_tl_file_cache", {})
    if cache_key in cache:
        return cache[cache_key]
    try:
        data = resolved.read_bytes()
    except OSError:
        return None
    if len(cache) > 30:
        cache.clear()
    cache[cache_key] = data
    return data


def _bundle_bytes(result: Mapping[str, Any]) -> bytes | None:
    """Build (and cache) a ZIP with every artifact of the current run."""
    key = str(result.get("output_dir") or "")
    if not key:
        return None
    cache = st.session_state.setdefault("_tl_bundle_cache", {})
    if key in cache:
        return cache[key]
    files = [
        ("annotated.mp4", result.get("annotated_video")),
        ("events.csv", result.get("events_csv")),
        ("windows.csv", result.get("windows_csv")),
        ("summary.json", result.get("summary_json")),
        ("config.yaml", result.get("config_yaml")),
    ]
    buffer = io.BytesIO()
    added = 0
    try:
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            for arcname, path in files:
                data = _get_bytes(path)
                if data:
                    archive.writestr(arcname, data)
                    added += 1
    except Exception:
        return None
    if not added:
        return None
    bundle = buffer.getvalue()
    if len(cache) > 6:
        cache.clear()
    cache[key] = bundle
    return bundle


def _resolve_artifact(value: Any, output_dir: Any, fallback_name: str | None = None) -> str | None:
    candidates: list[Path] = []
    out_dir = Path(str(output_dir)) if output_dir else None
    if value:
        path = Path(str(value))
        if path.is_absolute():
            candidates.append(path)
        else:
            candidates.append(PROJECT_ROOT / path)
            candidates.append(Path.cwd() / path)
            if out_dir is not None:
                candidates.append(out_dir / path)
                candidates.append(out_dir / path.name)
    if out_dir is not None and fallback_name:
        candidates.append(out_dir / fallback_name)
    for candidate in candidates:
        try:
            if candidate.is_file() and candidate.stat().st_size > 0:
                return str(candidate.resolve())
        except OSError:
            continue
    return None


def _serialize_event(event: Any) -> dict[str, Any] | None:
    if isinstance(event, Mapping):
        return dict(event)
    to_dict = getattr(event, "to_dict", None)
    if callable(to_dict):
        try:
            return dict(to_dict())
        except Exception:
            return None
    return None


def _pack_result(result: Any, *, config: AnalysisConfig, source_label: str) -> dict[str, Any]:
    """Convert a RunResult into a plain, session-state-friendly dict."""
    output_dir_raw = getattr(result, "output_dir", None) or config.output.dir
    output_dir = str(output_dir_raw)
    summary = getattr(result, "summary", None)
    if not isinstance(summary, Mapping):
        summary = {}
    summary = dict(summary)
    artifacts = summary.get("artifacts") if isinstance(summary.get("artifacts"), Mapping) else {}

    annotated = _resolve_artifact(
        getattr(result, "annotated_video", None) or artifacts.get("annotated_video"),
        output_dir, "annotated.mp4",
    )
    events_csv = _resolve_artifact(
        getattr(result, "events_csv", None) or artifacts.get("events_csv"),
        output_dir, "events.csv",
    )
    windows_csv = _resolve_artifact(
        getattr(result, "windows_csv", None) or artifacts.get("windows_csv"),
        output_dir, "windows.csv",
    )
    summary_json = _resolve_artifact(
        getattr(result, "summary_json", None) or artifacts.get("summary_json"),
        output_dir, "summary.json",
    )
    config_yaml = _resolve_artifact(artifacts.get("config_yaml"), output_dir, "config.yaml")

    raw_events = getattr(result, "events", None)
    if raw_events is None:
        raw_events = summary.get("events") or []
    events: list[dict[str, Any]] = []
    for item in raw_events:
        serialized = _serialize_event(item)
        if serialized is not None:
            events.append(serialized)

    raw_windows = getattr(result, "windows", None)
    if raw_windows is None:
        raw_windows = summary.get("windows") or []
    windows = [dict(item) for item in raw_windows if isinstance(item, Mapping)]

    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "summary": summary,
        "events": events,
        "windows": windows,
        "annotated_video": annotated,
        "events_csv": events_csv,
        "windows_csv": windows_csv,
        "summary_json": summary_json,
        "config_yaml": config_yaml,
        "output_dir": output_dir,
        "elapsed_sec": _as_float(getattr(result, "elapsed_sec", 0.0), 0.0),
        "source_label": source_label,
        "created_at": created_at,
        "config": config.to_dict(),
        "artifact_sizes": {
            "annotated_video": _file_size(annotated),
            "events_csv": _file_size(events_csv),
            "windows_csv": _file_size(windows_csv),
            "summary_json": _file_size(summary_json),
        },
    }


def _build_config(
    base: AnalysisConfig,
    *,
    source_path: str,
    model: str,
    conf: float,
    tracker: str,
    imgsz: int,
    flow_window: int | float,
    line_start: tuple[float, float],
    line_end: tuple[float, float],
    roi_enabled: bool,
    show_trails: bool,
    device: str,
    output_dir: Any,
) -> AnalysisConfig:
    """Clone the base config and override every dashboard-controlled field."""
    cfg = base.copy()
    start = (round(float(line_start[0]), 4), round(float(line_start[1]), 4))
    end = (round(float(line_end[0]), 4), round(float(line_end[1]), 4))
    lines = list(cfg.counting.lines)
    if lines:
        first = lines[0]
        lines[0] = LineConfig(
            name=first.name,
            start=start,
            end=end,
            forward_label=first.forward_label,
            backward_label=first.backward_label,
        )
    else:
        lines = [
            LineConfig(
                name=DEFAULT_LINE_NAME,
                start=start,
                end=end,
                forward_label=DEFAULT_FORWARD_LABEL,
                backward_label=DEFAULT_BACKWARD_LABEL,
            )
        ]
    polygons = list(cfg.counting.polygons)
    effective_roi = bool(roi_enabled and polygons)
    cfg.source = str(source_path)
    cfg.model = str(model)
    cfg.conf = float(conf)
    cfg.tracker = str(tracker)
    cfg.imgsz = int(imgsz)
    cfg.device = str(device)
    cfg.counting = CountingConfig(
        lines=lines,
        polygons=polygons,
        use_roi=effective_roi,
        min_track_hits=cfg.counting.min_track_hits,
        count_once_per_line=cfg.counting.count_once_per_line,
    )
    cfg.analytics = AnalyticsConfig(
        flow_window_sec=float(flow_window),
        occupancy_thresholds=cfg.analytics.occupancy_thresholds,
        occupancy_scale=cfg.analytics.occupancy_scale,
    )
    cfg.output = OutputConfig(
        dir=str(output_dir),
        save_video=True,
        save_events=True,
        save_summary=True,
        save_windows=True,
        show_trails=bool(show_trails),
        show_roi=effective_roi,
    )
    return cfg


def _config_from_defaults(
    base: AnalysisConfig,
    defaults: Mapping[str, Any],
    *,
    source_path: str,
    output_dir: Any,
) -> AnalysisConfig:
    return _build_config(
        base,
        source_path=source_path,
        model=defaults["tl_model"],
        conf=float(defaults["tl_conf"]),
        tracker=defaults["tl_tracker"],
        imgsz=int(defaults["tl_imgsz"]),
        flow_window=defaults["tl_flow_window"],
        line_start=(float(defaults["tl_sx"]), float(defaults["tl_sy"])),
        line_end=(float(defaults["tl_ex"]), float(defaults["tl_ey"])),
        roi_enabled=bool(defaults["tl_roi"]),
        show_trails=bool(defaults["tl_trails"]),
        device=str(defaults.get("tl_device", "auto")),
        output_dir=output_dir,
    )


# ---------------------------------------------------------------------------
# HTML building blocks
# ---------------------------------------------------------------------------

def _section_html(title: str, eyebrow: str = "", note: str = "") -> str:
    eyebrow_html = f'<div class="tl-eyebrow">{_esc(eyebrow)}</div>' if eyebrow else ""
    note_html = f'<div class="tl-sec-note">{note}</div>' if note else ""
    return f'<div class="tl-sec"><div>{eyebrow_html}<h2>{_esc(title)}</h2></div>{note_html}</div>'


def _sidebar_brand_html() -> str:
    return (
        '<div class="tl-brand">'
        '<div class="tl-brand-mark">TL</div>'
        '<div><div class="tl-brand-name">TrafficLens</div>'
        '<div class="tl-brand-sub">智能车流计数与分析</div></div>'
        '</div>'
        '<div class="tl-brand-meta">'
        '<span>YOLO11</span><span>多目标跟踪</span><span>分时流量</span><span>2D 占用率</span>'
        '</div>'
    )


def _side_label(num: str, text: str) -> str:
    return f'<div class="tl-side-label"><span class="num">{_esc(num)}</span>{_esc(text)}</div>'


def _hero_html(result: Mapping[str, Any] | None = None) -> str:
    chips = "".join(
        f'<span class="tl-chip">{_esc(chip)}</span>'
        for chip in ("虚拟检测线", "ROI 区域过滤", "分时流量", "车型分布", "2D 占用率代理", "标注视频 + CSV/JSON")
    )
    live_html = ""
    if result is not None:
        summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
        counts = summary.get("counts") if isinstance(summary.get("counts"), Mapping) else {}
        flow = summary.get("flow") if isinstance(summary.get("flow"), Mapping) else {}
        congestion = summary.get("congestion") if isinstance(summary.get("congestion"), Mapping) else {}
        total = _as_int(counts.get("total"), 0)
        peak = _as_float(flow.get("peak_per_min"), 0.0)
        overall_key = str(congestion.get("overall") or "smooth")
        overall_label = str(congestion.get("overall_label") or LEVEL_LABELS.get(overall_key, "—"))
        live_html = (
            '<div class="tl-hero-live">'
            '<div class="tl-hero-live-title"><span class="tl-pulse"></span> 最近一次分析</div>'
            '<div class="tl-hero-live-grid">'
            f'<div><b>{total}</b><span>越线车辆（辆）</span></div>'
            f'<div><b>{_esc(_fmt_num(peak, 0))}</b><span>峰值流量（辆/分钟）</span></div>'
            f'<div><b class="state-{_esc(overall_key)}">{_esc(overall_label)}</b><span>整体拥堵等级</span></div>'
            '</div></div>'
        )
    else:
        live_html = (
            '<div class="tl-hero-panel">'
            '<div class="tl-hero-kpi"><b>YOLO11</b><span>检测 + 多目标跟踪</span></div>'
            '<div class="tl-hero-kpi"><b>双向计数</b><span>有限线段 + ROI 过滤</span></div>'
            '<div class="tl-hero-kpi"><b>分时分析</b><span>流量 / 车型 / 占用率</span></div>'
            '<div class="tl-hero-kpi"><b>证据链</b><span>标注视频 + CSV / JSON</span></div>'
            '</div>'
        )
    return (
        '<div class="tl-hero">'
        '<div class="tl-hero-main">'
        '<div class="tl-eyebrow">TRAFFICLENS · VIDEO TRAFFIC ANALYTICS</div>'
        '<h1>TrafficLens <span class="tl-dot-sep">·</span> 智能车流计数与分析</h1>'
        '<p>在浏览器中完成车辆检测、越线计数、分时流量与 2D 占用率分析，并导出标注视频、CSV 与 JSON 证据链。</p>'
        f'<div class="tl-chips">{chips}</div>'
        '</div>'
        f'{live_html}'
        '</div>'
    )


def _meta_html(result: Mapping[str, Any]) -> str:
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    run = summary.get("run") if isinstance(summary.get("run"), Mapping) else {}
    video = summary.get("video") if isinstance(summary.get("video"), Mapping) else {}
    source_label = result.get("source_label") or "—"
    created = result.get("created_at") or run.get("created_at") or "—"
    output_rel = _relative_path(result.get("output_dir"))
    model = run.get("model") or "—"
    tracker = run.get("tracker") or "—"
    imgsz = run.get("imgsz")
    imgsz_text = f" · imgsz {_esc(imgsz)}" if imgsz else ""
    device = run.get("device") or "—"
    fps = video.get("fps")
    fps_text = f" · {_fmt_num(fps, 1)} fps" if fps else ""
    return (
        '<div class="tl-meta">'
        f'<span class="tl-meta-pill"><b>最近分析</b> {_esc(created)}</span>'
        f'<span class="tl-meta-pill">数据源 <b>{_esc(source_label)}</b>{_esc(fps_text)}</span>'
        f'<span class="tl-meta-pill">模型 <b>{_esc(model)}</b> · {_esc(tracker)}{imgsz_text}</span>'
        f'<span class="tl-meta-pill">设备 <b>{_esc(device)}</b></span>'
        f'<span class="tl-meta-pill">输出目录 <code>{_esc(output_rel)}</code></span>'
        '</div>'
    )


def _direction_labels(summary: Mapping[str, Any]) -> tuple[str, str]:
    counts = summary.get("counts") if isinstance(summary.get("counts"), Mapping) else {}
    by_line = counts.get("by_line") if isinstance(counts.get("by_line"), Mapping) else {}
    fwd_labels: list[str] = []
    bwd_labels: list[str] = []
    for info in by_line.values():
        if isinstance(info, Mapping):
            fwd = str(info.get("forward_label") or "").strip()
            bwd = str(info.get("backward_label") or "").strip()
            if fwd:
                fwd_labels.append(fwd)
            if bwd:
                bwd_labels.append(bwd)
    counting = summary.get("counting") if isinstance(summary.get("counting"), Mapping) else {}
    if not fwd_labels:
        fwd_labels = [str(counting.get("forward_label") or "").strip() or "正向"]
    if not bwd_labels:
        bwd_labels = [str(counting.get("backward_label") or "").strip() or "反向"]
    fwd_label = fwd_labels[0] if len(set(fwd_labels)) == 1 else "正向"
    bwd_label = bwd_labels[0] if len(set(bwd_labels)) == 1 else "反向"
    return fwd_label, bwd_label


def _kpi_card(label: str, value_html: str, sub_html: str, *, tone: str = "blue",
              icon: str = "Σ", unit: str = "") -> str:
    unit_html = f'<span class="tl-kpi-unit">{_esc(unit)}</span>' if unit else ""
    return (
        f'<div class="tl-kpi tl-tone-{tone}">'
        '<div class="tl-kpi-head">'
        f'<span class="tl-kpi-label">{_esc(label)}</span>'
        f'<span class="tl-kpi-icon">{_esc(icon)}</span>'
        '</div>'
        f'<div class="tl-kpi-value">{value_html}{unit_html}</div>'
        f'<div class="tl-kpi-sub">{sub_html}</div>'
        '</div>'
    )


def _kpi_grid_html(summary: Mapping[str, Any], result: Mapping[str, Any] | None = None) -> str:
    counts = summary.get("counts") if isinstance(summary.get("counts"), Mapping) else {}
    flow = summary.get("flow") if isinstance(summary.get("flow"), Mapping) else {}
    occ = summary.get("occupancy") if isinstance(summary.get("occupancy"), Mapping) else {}
    video = summary.get("video") if isinstance(summary.get("video"), Mapping) else {}
    run = summary.get("run") if isinstance(summary.get("run"), Mapping) else {}
    congestion = summary.get("congestion") if isinstance(summary.get("congestion"), Mapping) else {}

    total = _as_int(counts.get("total"), 0)
    by_direction = counts.get("by_direction") if isinstance(counts.get("by_direction"), Mapping) else {}
    forward = _as_int(by_direction.get("forward", 0), 0)
    backward = _as_int(by_direction.get("backward", 0), 0)
    fwd_label, bwd_label = _direction_labels(summary)

    duration = _as_float(video.get("duration_sec"), 0.0)
    frames = _as_int(run.get("frames_processed"), _as_int(video.get("frame_count"), 0))
    avg_per_min = _as_float(flow.get("avg_per_min"), 0.0)
    peak_per_min = _as_float(flow.get("peak_per_min"), 0.0)
    peak_window = flow.get("peak_window") if isinstance(flow.get("peak_window"), Mapping) else None

    occ_mean = max(0.0, min(1.0, _as_float(occ.get("mean"), 0.0)))
    occ_peak = max(0.0, min(1.0, _as_float(occ.get("peak"), 0.0)))
    thresholds = occ.get("thresholds")
    if isinstance(thresholds, (list, tuple)) and len(thresholds) == 2:
        low, high = _as_float(thresholds[0], 0.06), _as_float(thresholds[1], 0.14)
    else:
        low, high = 0.06, 0.14

    overall_key = str(congestion.get("overall") or "smooth")
    overall_label = str(congestion.get("overall_label") or LEVEL_LABELS.get(overall_key, "—"))
    levels = congestion.get("levels") if isinstance(congestion.get("levels"), Mapping) else {}

    processing_fps = _as_float(run.get("processing_fps"), 0.0)
    processing_sec = _as_float(run.get("processing_sec"), 0.0)
    if processing_sec <= 0 and result is not None:
        processing_sec = _as_float(result.get("elapsed_sec"), 0.0)

    # Total
    total_sub = f"视频时长 {_fmt_num(duration, 1)} 秒 · {frames} 帧"
    if duration > 0:
        total_sub += f" · 平均 {_fmt_num(avg_per_min, 1)} 辆/分钟"
    cards = [
        _kpi_card("总计数", _esc(str(total)), _esc(total_sub), tone="blue", icon="Σ", unit="辆"),
    ]

    # Forward / backward (labels from the counting line config)
    dir_value = (
        f'<span class="tl-pos">{forward}</span>'
        '<span class="tl-slash">/</span>'
        f'<span class="tl-neg">{backward}</span>'
    )
    if (fwd_label, bwd_label) == ("正向", "反向"):
        dir_sub = "多条计数线合计（正向 / 反向）"
    else:
        dir_sub = f"{fwd_label} = 正向 · {bwd_label} = 反向"
    cards.append(
        _kpi_card("正向 / 反向", dir_value, _esc(dir_sub) + "（辆）", tone="teal", icon="⇄")
    )

    # Peak flow
    if peak_window is not None:
        peak_sub = (
            f"峰值窗口 {_fmt_sec(peak_window.get('start_sec'))}–{_fmt_sec(peak_window.get('end_sec'))} 秒"
            f"（{_as_int(peak_window.get('count'), 0)} 辆）"
        )
    else:
        peak_sub = "暂无分时窗口数据"
    cards.append(
        _kpi_card("峰值流量", _esc(_fmt_num(peak_per_min, 1)), _esc(peak_sub), tone="amber", icon="↑", unit="辆/分钟")
    )

    # Mean occupancy
    occ_sub = (
        f"峰值 {occ_peak * 100:.1f}% · 阈值 {low * 100:.0f}% / {high * 100:.0f}%"
    )
    cards.append(
        _kpi_card("平均占用率", f"{occ_mean * 100:.1f}%", _esc(occ_sub), tone="violet", icon="▦")
    )

    # Overall congestion
    cong_tone = {"smooth": "green", "slow": "amber", "congested": "red"}.get(overall_key, "green")
    level_sub = (
        f"畅通 {_as_int(levels.get('smooth', 0), 0)} · 缓行 {_as_int(levels.get('slow', 0), 0)}"
        f" · 拥堵 {_as_int(levels.get('congested', 0), 0)} 个窗口"
    )
    cards.append(
        _kpi_card("整体拥堵等级", _esc(overall_label), _esc(level_sub), tone=cong_tone, icon="●")
    )

    # Processing
    fps_text = f"{processing_fps:.1f}" if processing_fps > 0 else "—"
    proc_sub = f"耗时 {processing_sec:.1f} 秒 · {frames} 帧"
    cards.append(
        _kpi_card("处理帧率 / 耗时", _esc(fps_text), _esc(proc_sub), tone="blue", icon="↻", unit="fps")
    )
    return '<div class="tl-kpi-grid">' + "".join(cards) + "</div>"


def _kpi_placeholder_html() -> str:
    specs = [
        ("总计数", "Σ", "blue"),
        ("正向 / 反向", "⇄", "teal"),
        ("峰值流量", "↑", "amber"),
        ("平均占用率", "▦", "violet"),
        ("整体拥堵等级", "●", "green"),
        ("处理帧率 / 耗时", "↻", "blue"),
    ]
    cards = [
        _kpi_card(label, "—", "等待分析", tone=tone, icon=icon)
        for label, icon, tone in specs
    ]
    return '<div class="tl-kpi-grid">' + "".join(cards) + "</div>"


def _landing_info_html(ui: Mapping[str, Any], base: AnalysisConfig) -> str:
    roi_text = "开启" if ui.get("roi") else "关闭"
    if not base.counting.polygons:
        roi_text = "配置未定义 ROI"
    device_text = _device_long_label(str(ui.get("device") or "auto"))
    line_text = (
        f"({float(ui['sx']):.2f}, {float(ui['sy']):.2f}) → ({float(ui['ex']):.2f}, {float(ui['ey']):.2f})"
    )
    rows = [
        ("数据源", ui.get("source_label") or "—"),
        ("检测模型", f"{ui.get('model')} · {_tracker_label(str(ui.get('tracker')))} · imgsz {ui.get('imgsz')}"),
        ("置信度阈值", f"{float(ui.get('conf')):.2f}"),
        ("分时窗口", f"{ui.get('flow_window')} 秒"),
        ("计数线端点", line_text),
        ("ROI / 轨迹", f"ROI {roi_text} · 轨迹{'开启' if ui.get('trails') else '关闭'}"),
        ("推理设备", device_text),
    ]
    row_html = "".join(
        f'<div class="tl-config-row"><span>{_esc(k)}</span><span>{_esc(v)}</span></div>'
        for k, v in rows
    )
    steps = [
        ("<b>检测 + 跟踪</b>：YOLO11 识别四类道路车辆，ByteTrack / BoT-SORT 为每辆车分配轨迹 ID。"),
        ("<b>越线计数</b>：车辆锚点（检测框底边中点）穿越有限线段且位于 ROI 内才计数；同一轨迹每条线只计一次。"),
        ("<b>分时分析</b>：按固定窗口聚合流量、车型与 2D 占用率，并划分畅通 / 缓行 / 拥堵。"),
        ("<b>证据产物</b>：标注视频（H.264）、events.csv、windows.csv 与 summary.json，可在结果区直接下载。"),
    ]
    steps_html = "".join(
        f'<div class="tl-flow-item"><span class="tl-flow-num">{idx}</span>'
        f'<span class="tl-flow-text">{text}</span></div>'
        for idx, text in enumerate(steps, start=1)
    )
    return (
        '<div class="tl-side-card">'
        '<div class="tl-card-title">本次分析配置</div>'
        f'<div class="tl-config-list">{row_html}</div>'
        '</div>'
        '<div class="tl-side-card" style="margin-top:12px">'
        '<div class="tl-card-title">分析流程</div>'
        f'<div class="tl-flow">{steps_html}</div>'
        '<div class="tl-callout"><span class="tl-callout-mark">ℹ</span><span>'
        '<b>占用率口径</b>：2D 检测框并集与 ROI 的交集面积 ÷ ROI 面积（在降采样掩码上计算），'
        '是面积代理指标，不等同于物理道路占有率。'
        '</span></div>'
        '</div>'
    )


def _run_info_html(result: Mapping[str, Any]) -> str:
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    run = summary.get("run") if isinstance(summary.get("run"), Mapping) else {}
    video = summary.get("video") if isinstance(summary.get("video"), Mapping) else {}
    counting = summary.get("counting") if isinstance(summary.get("counting"), Mapping) else {}
    config = result.get("config") if isinstance(result.get("config"), Mapping) else {}
    counting_cfg = config.get("counting") if isinstance(config.get("counting"), Mapping) else {}
    analytics_cfg = config.get("analytics") if isinstance(config.get("analytics"), Mapping) else {}
    lines = counting_cfg.get("lines") if isinstance(counting_cfg.get("lines"), list) else []
    line_parts: list[str] = []
    for line in lines[:2]:
        if not isinstance(line, Mapping):
            continue
        try:
            sx, sy = line.get("start", [0.0, 0.0])
            ex, ey = line.get("end", [0.0, 0.0])
            line_parts.append(f"{line.get('name', 'line')} ({float(sx):.2f}, {float(sy):.2f}) → ({float(ex):.2f}, {float(ey):.2f})")
        except (TypeError, ValueError):
            continue
    line_text = "；".join(line_parts) if line_parts else "—"
    thresholds = analytics_cfg.get("occupancy_thresholds") or [0.06, 0.14]
    try:
        low, high = float(thresholds[0]) * 100, float(thresholds[1]) * 100
    except (TypeError, ValueError, IndexError):
        low, high = 6.0, 14.0
    roi_enabled = bool(counting.get("roi_enabled"))
    rows = [
        ("模型与跟踪", f"{run.get('model', '—')} · {run.get('tracker', '—')} · imgsz {run.get('imgsz', '—')}"),
        ("推理设备", str(run.get("device", "—"))),
        ("视频规格", f"{video.get('width', '—')}×{video.get('height', '—')} · {_fmt_num(video.get('fps'), 1)} fps · {_fmt_num(video.get('duration_sec'), 1)} 秒"),
        ("计数线", line_text),
        ("ROI / 阈值", f"ROI {'开启' if roi_enabled else '关闭'} · 占用率阈值 {low:.0f}% / {high:.0f}%"),
        ("输出目录", _relative_path(result.get("output_dir"))),
    ]
    row_html = "".join(
        f'<div class="tl-config-row"><span>{_esc(k)}</span><span>{_esc(v)}</span></div>'
        for k, v in rows
    )
    sizes = result.get("artifact_sizes") if isinstance(result.get("artifact_sizes"), Mapping) else {}
    chips = []
    for label, key in (("标注视频", "annotated_video"), ("事件 CSV", "events_csv"),
                       ("分时 CSV", "windows_csv"), ("汇总 JSON", "summary_json")):
        size = _as_int(sizes.get(key), 0)
        if size > 0:
            chips.append(f'<span class="tl-artifact-chip">{_esc(label)} <b>{_esc(_fmt_size(size))}</b></span>')
    chips_html = "".join(chips)
    return (
        '<div class="tl-download-meta">'
        '<div class="tl-card-title" style="margin-top:6px">运行参数与产物</div>'
        f'<div class="tl-config-list">{row_html}</div>'
        f'<div class="tl-artifact-chips">{chips_html}</div>'
        '</div>'
    )


def _limitations_html(summary: Mapping[str, Any]) -> str:
    occ = summary.get("occupancy") if isinstance(summary.get("occupancy"), Mapping) else {}
    thresholds = occ.get("thresholds")
    if isinstance(thresholds, (list, tuple)) and len(thresholds) == 2:
        low, high = _as_float(thresholds[0], 0.06) * 100, _as_float(thresholds[1], 0.14) * 100
    else:
        low, high = 6.0, 14.0
    return (
        '<div class="tl-callout"><span class="tl-callout-mark">ℹ</span><span>'
        '<b>指标口径与局限</b>：占用率 = 所有检测框并集与 ROI 的交集面积 ÷ ROI 面积（在降采样掩码上计算），'
        '是 2D 框面积代理指标，<b>不等同于物理道路占有率、车流密度或通行能力</b>；'
        f'拥堵等级按窗口平均占用率与场景相关阈值（{low:.0f}% / {high:.0f}%）划分，阈值是启发式参数。'
        '越线计数依赖检测与跟踪质量，遮挡、截断及低置信度目标可能漏计；'
        '调整计数线、ROI 或模型参数后请以新一次运行结果为准。'
        '</span></div>'
    )


def _footer_html() -> str:
    return (
        '<div class="tl-footer">'
        '<span>TrafficLens · 基于 Ultralytics YOLO11 的视频车流智能计数与分析系统（课程 / 个人项目，非上游官方产品）。</span>'
        '<span>输出目录：outputs/dashboard/&lt;YYYYmmdd-HHMMSS&gt; · 上传文件：outputs/dashboard/uploads/</span>'
        '</div>'
    )


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def _finalize_chart(chart: alt.TopLevelMixin) -> alt.TopLevelMixin:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            grid=True, gridColor="#eef2f7", gridDash=[3, 3], domain=False, ticks=False,
            labelColor="#64748b", titleColor="#7b8aa0", labelFontSize=11, titleFontSize=11,
            labelFont=CHART_FONT, titleFont=CHART_FONT, labelPadding=7, titlePadding=10,
        )
        .configure_legend(
            labelColor="#475569", labelFontSize=11, labelFont=CHART_FONT,
            symbolType="circle", padding=4,
        )
        .configure_text(font=CHART_FONT)
    )


def _flow_chart(df: pd.DataFrame) -> alt.TopLevelMixin:
    y_max = _as_float(df["流量"].max(), 0.0) if len(df) else 0.0
    y_top = max(10.0, math.ceil((y_max * 1.3) / 5.0) * 5.0)
    label_angle = 0 if len(df) <= 4 else -24
    domain = ["畅通", "缓行", "拥堵"]
    bar_size = 46 if len(df) <= 4 else 34
    base = alt.Chart(df).mark_bar(
        cornerRadiusTopLeft=7, cornerRadiusTopRight=7, size=bar_size,
    ).encode(
        x=alt.X("时段:N", sort=None, axis=alt.Axis(labelAngle=label_angle, labelLimit=96, title=None)),
        y=alt.Y(
            "流量:Q", title="流量（辆/分钟）",
            scale=alt.Scale(domain=[0, y_top], nice=False),
            axis=alt.Axis(format=",.0f", tickCount=5),
        ),
        color=alt.Color(
            "拥堵等级:N", title=None,
            scale=alt.Scale(domain=domain, range=["#16a34a", "#f59e0b", "#dc2626"]),
            legend=alt.Legend(orient="top", direction="horizontal", title=None, symbolType="square", symbolSize=90),
        ),
        tooltip=[
            alt.Tooltip("时段:N", title="时段"),
            alt.Tooltip("越线计数:Q", title="越线计数（辆）", format="d"),
            alt.Tooltip("流量:Q", title="流量（辆/分钟）", format=".1f"),
            alt.Tooltip("平均占用率:Q", title="平均占用率（%）", format=".1f"),
            alt.Tooltip("拥堵等级:N", title="拥堵等级"),
        ],
    )
    labels = alt.Chart(df).mark_text(
        dy=-8, fontSize=11, fontWeight="bold", color="#334155", font=CHART_FONT,
    ).encode(
        x=alt.X("时段:N", sort=None),
        y=alt.Y("流量:Q", scale=alt.Scale(domain=[0, y_top], nice=False)),
        text=alt.Text("流量:Q", format=",.0f"),
    )
    return _finalize_chart((base + labels).properties(height=250))


def _class_chart(df: pd.DataFrame) -> alt.TopLevelMixin:
    labels = [str(v) for v in df["车型"].tolist()]
    colors = [str(v) for v in df["颜色"].tolist()]
    chart = alt.Chart(df).mark_arc(
        innerRadius=60, outerRadius=100, cornerRadius=5, padAngle=0.014,
    ).encode(
        theta=alt.Theta("数量:Q", stack=True),
        order=alt.Order("数量:Q", sort="descending"),
        color=alt.Color(
            "车型:N",
            scale=alt.Scale(domain=labels, range=colors),
            legend=alt.Legend(orient="right", title=None, labelLimit=130, symbolType="circle", symbolSize=100),
        ),
        tooltip=[
            alt.Tooltip("车型:N", title="车型"),
            alt.Tooltip("数量:Q", title="越线计数（辆）", format="d"),
            alt.Tooltip("占比:Q", title="占比（%）", format=".1f"),
        ],
    ).properties(height=250)
    return (
        chart.configure_view(strokeWidth=0)
        .configure_legend(labelColor="#475569", labelFontSize=11, labelFont=CHART_FONT,
                          orient="right", title=None, symbolType="circle", padding=4)
        .configure_text(font=CHART_FONT)
    )


def _occupancy_chart(df: pd.DataFrame, thresholds: tuple[float, float], has_samples: bool) -> alt.TopLevelMixin:
    low_pct = thresholds[0] * 100.0
    high_pct = thresholds[1] * 100.0
    occ_max = _as_float(df["占用率"].max(), 0.0) if len(df) else 0.0
    y_top = max(5.0, math.ceil(max(occ_max, high_pct, 1.0) * 1.25 / 5.0) * 5.0)
    y_scale = alt.Scale(domain=[0, y_top], nice=False)

    line = alt.Chart(df).mark_line(
        color="#0d9488", strokeWidth=2.4, interpolate="monotone", clip=True,
    ).encode(
        x=alt.X("时间:Q", title="时间（秒）", axis=alt.Axis(format=".0f", tickCount=6)),
        y=alt.Y("占用率:Q", title="占用率（%）", scale=y_scale, axis=alt.Axis(format=".0f", tickCount=5)),
        tooltip=[
            alt.Tooltip("时间:Q", title="时间（秒）", format=".2f"),
            alt.Tooltip("占用率:Q", title="占用率（%）", format=".2f"),
        ],
    )
    layers: alt.Chart | alt.LayerChart = line
    if not has_samples:
        points = alt.Chart(df).mark_point(
            filled=True, size=58, color="#0d9488", opacity=1.0,
        ).encode(
            x=alt.X("时间:Q", title="时间（秒）", axis=alt.Axis(format=".0f", tickCount=6)),
            y=alt.Y("占用率:Q", scale=y_scale),
            tooltip=[
                alt.Tooltip("时间:Q", title="时间（秒）", format=".2f"),
                alt.Tooltip("占用率:Q", title="占用率（%）", format=".2f"),
            ],
        )
        layers = line + points

    rules_df = pd.DataFrame({"阈值": ["缓行阈值", "拥堵阈值"], "值": [low_pct, high_pct]})
    rules = alt.Chart(rules_df).mark_rule(strokeDash=[6, 4], strokeWidth=1.3).encode(
        y=alt.Y("值:Q", scale=y_scale),
        color=alt.Color(
            "阈值:N",
            scale=alt.Scale(domain=["缓行阈值", "拥堵阈值"], range=["#f59e0b", "#dc2626"]),
            legend=alt.Legend(orient="top", direction="horizontal", title=None, symbolType="stroke", symbolSize=140),
        ),
    )
    return _finalize_chart((rules + layers).properties(height=258))


def _window_rows(windows: list[Mapping[str, Any]] | list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, window in enumerate(windows or []):
        if not isinstance(window, Mapping):
            continue
        start = _as_float(window.get("start_sec"), 0.0)
        end = _as_float(window.get("end_sec"), start)
        count = _as_int(window.get("count"), 0)
        flow = _as_float(window.get("flow_per_min"), 0.0)
        occ = max(0.0, _as_float(window.get("occupancy_mean"), 0.0))
        level = str(window.get("level") or "")
        label = str(window.get("level_label") or LEVEL_LABELS.get(level, "—"))
        rows.append(
            {
                "序号": _as_int(window.get("index"), index) + 1,
                "start": start,
                "end": end,
                "时段": f"{_fmt_sec(start)}–{_fmt_sec(end)} 秒",
                "越线计数": count,
                "流量": round(flow, 1),
                "占用率": round(occ * 100.0, 2),
                "拥堵等级": label,
                "等级key": level,
            }
        )
    return rows


def _occupancy_rows(summary: Mapping[str, Any], window_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool, str]:
    """Return (rows, from_samples, note)."""
    occ = summary.get("occupancy") if isinstance(summary.get("occupancy"), Mapping) else {}
    samples = occ.get("samples")
    rows: list[dict[str, Any]] = []
    if isinstance(samples, (list, tuple)) and len(samples) >= 2:
        for item in samples:
            try:
                t = float(item[0])
                ratio = float(item[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(t) and math.isfinite(ratio):
                rows.append({"时间": round(max(0.0, t), 3), "占用率": round(max(0.0, min(1.0, ratio)) * 100.0, 2)})
        if len(rows) >= 2:
            rows.sort(key=lambda r: r["时间"])
            return rows, True, "逐帧 2D 占用率 · 阈值线为缓行 / 拥堵分界"
    fallback: list[dict[str, Any]] = []
    for row in window_rows:
        midpoint = (row["start"] + row["end"]) / 2.0
        fallback.append({"时间": round(midpoint, 2), "占用率": row["占用率"]})
    if fallback:
        return fallback, False, "按分时窗口平均（窗口中点）· 阈值线为缓行 / 拥堵分界"
    return [], False, ""


# ---------------------------------------------------------------------------
# Streaming run / error rendering
# ---------------------------------------------------------------------------

def _run_analysis(config: AnalysisConfig, source_label: str) -> None:
    """Execute the pipeline with a progress bar; always ends in st.rerun()."""
    st.markdown(_section_html("正在分析视频", eyebrow="RUNNING", note="请保持页面打开 · 完成后自动展示结果"), unsafe_allow_html=True)
    progress = st.progress(0.0, text="正在加载模型与视频……")
    status = st.empty()
    status.markdown(
        '<div class="tl-run-hint">正在执行车辆检测、跟踪、越线计数与标注视频渲染。'
        'CPU 推理通常需要 1–2 分钟，首次加载模型会稍慢。</div>',
        unsafe_allow_html=True,
    )
    if _analyze_video is None:
        st.session_state["tl_error"] = {
            "title": "分析引擎不可用",
            "message": _PIPELINE_IMPORT_ERROR or "trafficlens.pipeline 无法导入",
            "traceback": "",
        }
        st.rerun()
        return

    state = {"started": time.perf_counter(), "last": 0.0, "total_known": False}

    def _progress_callback(processed: Any, total: Any) -> None:
        try:
            processed_int = int(processed)
        except (TypeError, ValueError):
            return
        try:
            total_int = int(total or 0)
        except (TypeError, ValueError):
            total_int = 0
        now = time.perf_counter()
        finished = bool(total_int > 0 and processed_int >= total_int)
        if not finished and processed_int > 1 and (now - state["last"]) < 0.12:
            return
        state["last"] = now
        elapsed = now - state["started"]
        if total_int > 0:
            state["total_known"] = True
            fraction = max(0.0, min(1.0, processed_int / float(total_int)))
            progress.progress(fraction, text=f"正在逐帧分析：{processed_int} / {total_int} 帧（{fraction * 100:.0f}%）")
        else:
            progress.progress(0.0, text=f"正在逐帧分析：已处理 {processed_int} 帧（视频总帧数未知）")
        status.markdown(
            f'<div class="tl-run-hint">已用时 {elapsed:.0f} 秒 · 已处理 {processed_int} 帧 · 完成后自动展示结果</div>',
            unsafe_allow_html=True,
        )

    result: Any = None
    error: dict[str, Any] | None = None
    try:
        with st.spinner("TrafficLens 正在分析视频，请稍候……"):
            result = _analyze_video(
                config,
                output_dir=config.output.dir,
                progress_callback=_progress_callback,
                write_video=True,
            )
    except Exception as exc:
        error = {
            "title": "分析失败",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    if error is None and result is not None:
        try:
            packed = _pack_result(result, config=config, source_label=source_label)
        except Exception as exc:  # defensive: packaging must never crash the app
            error = {
                "title": "结果整理失败",
                "message": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        else:
            progress.progress(1.0, text="分析完成，正在整理结果……")
            st.session_state["tl_result"] = packed
            st.session_state.pop("tl_error", None)
            st.session_state.pop("_tl_file_cache", None)
            st.session_state.pop("_tl_bundle_cache", None)
            time.sleep(0.3)
            st.rerun()
            return

    if error is None:
        error = {"title": "分析失败", "message": "流水线没有返回结果。", "traceback": ""}
    st.session_state["tl_error"] = error
    time.sleep(0.2)
    st.rerun()


def _render_error(error: Mapping[str, Any]) -> None:
    message = str(error.get("message") or "未知错误")
    title = str(error.get("title") or "分析失败")
    st.error(f"**{title}**：{message}")
    trace_text = str(error.get("traceback") or "")
    if trace_text:
        with st.expander("查看错误详情（traceback）"):
            st.code(trace_text, language="text")
    st.button("关闭错误提示", key="tl_dismiss_error_btn", on_click=_dismiss_error_callback)


# ---------------------------------------------------------------------------
# Landing (pre-run) view
# ---------------------------------------------------------------------------

def _render_landing(
    base: AnalysisConfig,
    defaults: Mapping[str, Any],
    *,
    ui: Mapping[str, Any],
    source_path: str | None,
    source_problem: str | None,
    line_invalid: bool,
    preview_cfg: AnalysisConfig | None,
    is_upload: bool,
) -> None:
    st.markdown(
        _section_html(
            "首帧预览",
            eyebrow="SCENE PREVIEW",
            note="使用当前侧边栏参数实时绘制 · 修改计数线 / ROI 会立即刷新",
        ),
        unsafe_allow_html=True,
    )
    col_preview, col_info = st.columns([1.62, 1], gap="medium")
    with col_preview:
        if source_problem:
            is_missing_demo = (not is_upload) and (not DEMO_VIDEO.is_file())
            if is_missing_demo:
                st.markdown(
                    '<div class="tl-empty"><b>未找到内置演示视频</b><br>'
                    '期望路径：<code>data/demo/highway_demo.mp4</code>。<br>'
                    '请先运行 <code>scripts/prepare_demo.py</code> 生成演示素材，'
                    '或在左侧切换到「上传视频」上传自己的片段。</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="tl-empty"><b>暂时无法预览</b><br>{_esc(source_problem)}</div>',
                    unsafe_allow_html=True,
                )
        elif line_invalid or preview_cfg is None:
            st.markdown(
                '<div class="tl-empty"><b>计数线端点无效</b><br>'
                '起点与终点不能重合，请调整左侧「计数线端点」滑块后查看预览。</div>',
                unsafe_allow_html=True,
            )
        else:
            frame = _read_first_frame(source_path)
            if frame is None:
                st.markdown(
                    '<div class="tl-empty"><b>无法读取视频首帧</b><br>'
                    '文件可能不是有效的视频，或编码不受 OpenCV 支持。你仍可尝试开始分析，失败时会显示具体错误。</div>',
                    unsafe_allow_html=True,
                )
            else:
                try:
                    preview = preview_frame(frame, preview_cfg)
                except Exception as exc:
                    st.markdown(
                        f'<div class="tl-empty"><b>预览渲染失败</b><br>{_esc(type(exc).__name__)}: {_esc(exc)}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    with st.container(key="tl_landing_preview"):
                        st.image(preview, channels="BGR", width="stretch")
                    st.caption(
                        "首帧预览：黄色为计数线（FWD / BWD 箭头表示允许穿越方向），半透明绿色为 ROI；"
                        "标注视频中的文字使用 ASCII（如 FWD / BWD、car #12 0.86），中文方向标签见结果区 KPI。"
                    )
    with col_info:
        st.markdown(_landing_info_html(ui, base), unsafe_allow_html=True)

    with st.container(key="tl_kpi_placeholders"):
        st.markdown(_kpi_placeholder_html(), unsafe_allow_html=True)
    st.markdown(
        '<div class="tl-inline-note" style="margin-top:10px">配置完成后点击左侧「开始分析」；'
        '分析完成后本区域会替换为 KPI、标注视频、图表与事件表。</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Results view
# ---------------------------------------------------------------------------

def _download_name(result: Mapping[str, Any], suffix: str) -> str:
    stamp = Path(str(result.get("output_dir") or "")).name or "run"
    return f"trafficlens_{stamp}_{suffix}"


def _render_download_buttons(
    result: Mapping[str, Any],
    *,
    prefix: str,
    include_video: bool = True,
    include_bundle: bool = True,
) -> None:
    specs: list[tuple[str, Any, str, str, str]] = []
    if include_video:
        specs.append(("标注视频（MP4）", result.get("annotated_video"), "annotated.mp4", "video/mp4", "video"))
    specs.extend(
        [
            ("事件明细（CSV）", result.get("events_csv"), "events.csv", "text/csv", "events"),
            ("分时统计（CSV）", result.get("windows_csv"), "windows.csv", "text/csv", "windows"),
            ("汇总数据（JSON）", result.get("summary_json"), "summary.json", "application/json", "summary"),
        ]
    )
    for start in range(0, len(specs), 2):
        pair = specs[start : start + 2]
        cols = st.columns(len(pair), gap="small")
        for col, (label, path, suffix, mime, tag) in zip(cols, pair):
            with col:
                data = _get_bytes(path)
                if data is None:
                    st.button(f"{label}（不可用）", key=f"{prefix}_{tag}_missing", disabled=True, width="stretch")
                else:
                    st.download_button(
                        label,
                        data=data,
                        file_name=_download_name(result, suffix),
                        mime=mime,
                        key=f"{prefix}_{tag}",
                        width="stretch",
                        icon=":material/download:",
                    )
    if include_bundle:
        bundle = _bundle_bytes(result)
        if bundle:
            st.download_button(
                "下载全部产物（ZIP）",
                data=bundle,
                file_name=_download_name(result, "bundle.zip"),
                mime="application/zip",
                key=f"{prefix}_bundle",
                width="stretch",
                type="primary",
                icon=":material/folder_zip:",
            )


def _render_video_section(result: Mapping[str, Any]) -> None:
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    video = summary.get("video") if isinstance(summary.get("video"), Mapping) else {}
    video_path = result.get("annotated_video")
    with st.container(key="tl_video"):
        st.markdown(
            _section_html(
                "标注视频与证据下载",
                eyebrow="ANNOTATED OUTPUT",
                note="H.264 / MP4 · 浏览器直接播放 · 标注视频由流水线逐帧渲染",
            ),
            unsafe_allow_html=True,
        )
        col_video, col_side = st.columns([1.62, 1], gap="medium")
        with col_video:
            with st.container(key="tl_video_card"):
                if video_path:
                    st.video(str(video_path), format="video/mp4")
                else:
                    st.markdown(
                        '<div class="tl-empty" style="background:#111c2f;border-color:#24344e;color:#cbd5e1">'
                        '本次运行没有生成标注视频（写入开关关闭或渲染失败）。事件与统计产物仍可下载。</div>',
                        unsafe_allow_html=True,
                    )
            st.caption(
                "画面 HUD 采用 ASCII 标签：左上为 TrafficLens / 时间 / 总计数 / 分车型计数，右上为占用率、"
                "FLOW STATE 与处理 FPS；框标签形如 car #12 0.86，[C] 表示该轨迹已计数；"
                "顶部 COUNT #<track> 为最近越线高亮（约 1.8 秒）。中文方向标签（如 驶近 / 驶离）用于上方 KPI 卡片。"
            )
        with col_side:
            with st.container(key="tl_downloads"):
                st.markdown(
                    '<div class="tl-card-title">下载分析产物</div>'
                    '<div class="tl-card-note">视频、CSV 与 JSON 均来自本次运行；ZIP 包含全部产物与 config.yaml</div>',
                    unsafe_allow_html=True,
                )
                _render_download_buttons(result, prefix="dl")
                st.markdown(_run_info_html(result), unsafe_allow_html=True)


def _render_charts_section(result: Mapping[str, Any]) -> None:
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    counts = summary.get("counts") if isinstance(summary.get("counts"), Mapping) else {}
    occ_summary = summary.get("occupancy") if isinstance(summary.get("occupancy"), Mapping) else {}
    config = result.get("config") if isinstance(result.get("config"), Mapping) else {}
    analytics_cfg = config.get("analytics") if isinstance(config.get("analytics"), Mapping) else {}
    window_sec = _as_float(analytics_cfg.get("flow_window_sec"), 0.0)
    if window_sec <= 0:
        window_rows_for_sec = _window_rows(result.get("windows") or [])
        if window_rows_for_sec:
            window_sec = window_rows_for_sec[0]["end"] - window_rows_for_sec[0]["start"]
    total = _as_int(counts.get("total"), 0)

    windows = result.get("windows")
    if not isinstance(windows, list) or not windows:
        windows = summary.get("windows") if isinstance(summary.get("windows"), list) else []
    window_rows = _window_rows(windows)

    thresholds = occ_summary.get("thresholds")
    if isinstance(thresholds, (list, tuple)) and len(thresholds) == 2:
        threshold_pair = (_as_float(thresholds[0], 0.06), _as_float(thresholds[1], 0.14))
    else:
        threshold_pair = (0.06, 0.14)

    # ---- flow dataframe --------------------------------------------------
    flow_df = None
    if window_rows:
        flow_df = pd.DataFrame(
            [
                {
                    "时段": row["时段"],
                    "越线计数": row["越线计数"],
                    "流量": row["流量"],
                    "平均占用率": row["占用率"],
                    "拥堵等级": row["拥堵等级"],
                }
                for row in window_rows
            ]
        )

    # ---- class dataframe -------------------------------------------------
    class_df = None
    labels_map = counts.get("class_labels") if isinstance(counts.get("class_labels"), Mapping) else {}
    by_class = counts.get("by_class") if isinstance(counts.get("by_class"), Mapping) else {}
    class_rows: list[dict[str, Any]] = []
    seen_labels: set[str] = set()
    for index, (class_name, count_raw) in enumerate(by_class.items()):
        count = _as_int(count_raw, 0)
        if count <= 0:
            continue
        label = str(labels_map.get(class_name) or class_name)
        if label in seen_labels:
            label = f"{label}（{class_name}）"
        seen_labels.add(label)
        color = CLASS_HEX.get(str(class_name)) or FALLBACK_HEX[index % len(FALLBACK_HEX)]
        class_rows.append({"车型": label, "数量": count, "颜色": color, "类别": str(class_name)})
    if class_rows:
        total_classes = sum(row["数量"] for row in class_rows)
        for row in class_rows:
            row["占比"] = round(row["数量"] * 100.0 / total_classes, 1) if total_classes else 0.0
        class_df = pd.DataFrame(class_rows)

    # ---- occupancy dataframe --------------------------------------------
    occ_rows, occ_from_samples, occ_note = _occupancy_rows(summary, window_rows)
    occ_df = pd.DataFrame(occ_rows) if occ_rows else None

    with st.container(key="tl_charts"):
        st.markdown(
            _section_html(
                "分时流量、车型分布与占用率",
                eyebrow="ANALYTICS",
                note=f"分时窗口 {_fmt_sec(window_sec) if window_sec > 0 else '—'} 秒 · 占用率为 2D bbox 并集面积代理",
            ),
            unsafe_allow_html=True,
        )
        col_flow, col_class = st.columns([1.32, 1], gap="medium")
        with col_flow:
            with st.container(key="tl_card_flow"):
                st.markdown(
                    '<div class="tl-card-head"><div class="tl-card-title">分时流量</div>'
                    '<div class="tl-card-note">辆/分钟 · 柱色 = 拥堵等级</div></div>',
                    unsafe_allow_html=True,
                )
                if flow_df is not None and len(flow_df):
                    st.altair_chart(_flow_chart(flow_df), width="stretch", theme=None)
                    if total == 0:
                        st.markdown(
                            '<div class="tl-inline-note">当前片段未检测到越线事件，流量为 0。'
                            '可尝试降低置信度、检查 ROI 是否覆盖车辆，或调整计数线位置后重新运行。</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown('<div class="tl-empty">暂无分时窗口数据。</div>', unsafe_allow_html=True)
        with col_class:
            with st.container(key="tl_card_class"):
                st.markdown(
                    f'<div class="tl-card-head"><div class="tl-card-title">车型分布</div>'
                    f'<div class="tl-card-note">合计 {total} 辆 · 按越线计数</div></div>',
                    unsafe_allow_html=True,
                )
                if class_df is not None and len(class_df):
                    st.altair_chart(_class_chart(class_df), width="stretch", theme=None)
                else:
                    st.markdown(
                        '<div class="tl-empty" style="margin-top:6px">暂无车型分布数据。<br>'
                        '有车辆越线后，这里会按车型展示占比。</div>',
                        unsafe_allow_html=True,
                    )
        with st.container(key="tl_card_occupancy"):
            head_note = occ_note or "累加统计"
            st.markdown(
                f'<div class="tl-card-head"><div class="tl-card-title">占用率随时间变化</div>'
                f'<div class="tl-card-note">{_esc(head_note)}</div></div>',
                unsafe_allow_html=True,
            )
            if occ_df is not None and len(occ_df):
                st.altair_chart(
                    _occupancy_chart(occ_df, threshold_pair, occ_from_samples),
                    width="stretch",
                    theme=None,
                )
            else:
                st.markdown('<div class="tl-empty">暂无占用率采样数据。</div>', unsafe_allow_html=True)
            low_pct, high_pct = threshold_pair[0] * 100.0, threshold_pair[1] * 100.0
            st.markdown(
                '<div class="tl-callout"><span class="tl-callout-mark">ℹ</span><span>'
                '<b>占用率口径</b>：占用率 = 所有检测框的并集与 ROI 的交集面积 ÷ ROI 面积'
                '（在 1/occupancy_scale 降采样掩码上计算），是 <b>2D 检测框面积代理指标</b>，'
                '不等同于物理道路占有率、车流密度或通行能力；'
                f'虚线为场景相关的启发式阈值（缓行 {low_pct:.0f}% / 拥堵 {high_pct:.0f}%）。'
                '</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="tl-subhead">分时明细</div>', unsafe_allow_html=True)
        if window_rows:
            table_df = pd.DataFrame(
                [
                    {
                        "窗口": row["序号"],
                        "时间段": row["时段"],
                        "越线计数（辆）": row["越线计数"],
                        "流量（辆/分钟）": row["流量"],
                        "平均占用率（%）": row["占用率"],
                        "拥堵等级": f"{LEVEL_EMOJI.get(row['等级key'], '⚪')} {row['拥堵等级']}",
                    }
                    for row in window_rows
                ]
            )
            column_config = {
                "窗口": st.column_config.NumberColumn("窗口", format="%d", help="分时窗口序号（从 1 开始）"),
                "时间段": st.column_config.TextColumn("时间段", help="窗口的起止时间（秒）"),
                "越线计数（辆）": st.column_config.NumberColumn(format="%d"),
                "流量（辆/分钟）": st.column_config.NumberColumn(format="%.1f", help="count × 60 / 窗口实际覆盖秒数"),
                "平均占用率（%）": st.column_config.ProgressColumn(
                    "平均占用率（%）", format="%.1f", min_value=0.0, max_value=100.0,
                    help="窗口内 2D 占用率采样均值；进度条按 0–100% 显示",
                ),
                "拥堵等级": st.column_config.TextColumn("拥堵等级", help="按窗口平均占用率与阈值划分"),
            }
            kwargs: dict[str, Any] = {"hide_index": True, "width": "stretch", "column_config": column_config}
            if len(table_df) > 8:
                kwargs["height"] = 420
            st.dataframe(table_df, **kwargs)
        else:
            st.markdown('<div class="tl-empty">暂无分时统计结果。</div>', unsafe_allow_html=True)


def _events_table(events: list[Mapping[str, Any]], class_labels: Mapping[str, Any]) -> pd.DataFrame:
    ordered = sorted(
        [event for event in events if isinstance(event, Mapping)],
        key=lambda ev: (_as_float(ev.get("timestamp"), 0.0), _as_int(ev.get("track_id"), 0)),
    )
    rows = []
    for index, event in enumerate(ordered, start=1):
        class_name = str(event.get("class_name") or "—")
        label = str(class_labels.get(class_name) or class_name)
        direction = str(event.get("direction") or "")
        direction_label = str(
            event.get("direction_label")
            or {"forward": "正向", "backward": "反向"}.get(direction, direction or "—")
        )
        ts = _as_float(event.get("timestamp"), 0.0)
        point = event.get("point_px")
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            try:
                point_text = f"({float(point[0]):.0f}, {float(point[1]):.0f})"
            except (TypeError, ValueError):
                point_text = "—"
        else:
            point_text = "—"
        rows.append(
            {
                "序号": index,
                "时间点": _fmt_clock(ts),
                "时间（秒）": round(ts, 2),
                "车型": label,
                "方向": direction_label,
                "计数线": str(event.get("line_name") or "—"),
                "置信度": round(_as_float(event.get("confidence"), 0.0), 2),
                "轨迹 ID": _as_int(event.get("track_id"), 0),
                "命中帧数": _as_int(event.get("hits"), 0),
                "越线位置（像素）": point_text,
            }
        )
    return pd.DataFrame(rows)


def _render_events_section(result: Mapping[str, Any]) -> None:
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    counts = summary.get("counts") if isinstance(summary.get("counts"), Mapping) else {}
    class_labels = counts.get("class_labels") if isinstance(counts.get("class_labels"), Mapping) else {}
    events = result.get("events") if isinstance(result.get("events"), list) else []
    events = [event for event in events if isinstance(event, Mapping)]
    with st.container(key="tl_events"):
        st.markdown(
            _section_html(
                "越线事件与证据下载",
                eyebrow="EVENT LOG",
                note=f"共 {len(events)} 条越线事件 · 按时间排序 · 方向标签取自计数线配置",
            ),
            unsafe_allow_html=True,
        )
        if events:
            events_df = _events_table(events, class_labels)
            column_config = {
                "序号": st.column_config.NumberColumn("序号", format="%d"),
                "时间点": st.column_config.TextColumn("时间点", help="mm:ss.cc"),
                "时间（秒）": st.column_config.NumberColumn("时间（秒）", format="%.2f"),
                "置信度": st.column_config.NumberColumn("置信度", format="%.2f"),
                "轨迹 ID": st.column_config.NumberColumn("轨迹 ID", format="%d"),
                "命中帧数": st.column_config.NumberColumn("命中帧数", format="%d", help="该轨迹累计被观测到的帧数"),
            }
            kwargs: dict[str, Any] = {"hide_index": True, "width": "stretch", "column_config": column_config}
            if len(events_df) > 10:
                kwargs["height"] = 420
            st.dataframe(events_df, **kwargs)
        else:
            st.markdown(
                '<div class="tl-empty"><b>当前片段没有车辆越过计数线</b><br>'
                '可以尝试降低置信度阈值、关闭 ROI 过滤、把计数线移到车流更密集的位置，或检查视频前 30 秒是否确有车辆经过。</div>',
                unsafe_allow_html=True,
            )
        st.markdown('<div class="tl-subhead">导出事件数据</div>', unsafe_allow_html=True)
        _render_download_buttons(result, prefix="dl2", include_video=False, include_bundle=False)
        st.markdown(_limitations_html(summary), unsafe_allow_html=True)


def _settings_differ(result_config: Any, current: Mapping[str, Any]) -> bool:
    """True when the sidebar currently differs from the config of the last run."""
    if not isinstance(result_config, Mapping):
        return False
    try:
        analytics = result_config.get("analytics") if isinstance(result_config.get("analytics"), Mapping) else {}
        counting = result_config.get("counting") if isinstance(result_config.get("counting"), Mapping) else {}
        output = result_config.get("output") if isinstance(result_config.get("output"), Mapping) else {}
        lines = counting.get("lines") if isinstance(counting.get("lines"), list) else []
        line = lines[0] if lines and isinstance(lines[0], Mapping) else {}
        start = line.get("start") or [0.0, 0.0]
        end = line.get("end") or [0.0, 0.0]
        previous = {
            "model": str(result_config.get("model")),
            "conf": round(_as_float(result_config.get("conf"), 0.0), 2),
            "tracker": str(result_config.get("tracker")),
            "imgsz": _as_int(result_config.get("imgsz"), 0),
            "flow_window_sec": round(_as_float(analytics.get("flow_window_sec"), 0.0), 2),
            "start": [round(_as_float(start[0]), 2), round(_as_float(start[1]), 2)],
            "end": [round(_as_float(end[0]), 2), round(_as_float(end[1]), 2)],
            "roi": bool(counting.get("use_roi")),
            "trails": bool(output.get("show_trails")),
            "device": str(result_config.get("device") or "auto"),
        }
        now = {
            "model": str(current.get("model")),
            "conf": round(_as_float(current.get("conf"), 0.0), 2),
            "tracker": str(current.get("tracker")),
            "imgsz": _as_int(current.get("imgsz"), 0),
            "flow_window_sec": round(_as_float(current.get("flow_window_sec"), 0.0), 2),
            "start": [round(_as_float(v), 2) for v in current.get("start", [0.0, 0.0])],
            "end": [round(_as_float(v), 2) for v in current.get("end", [0.0, 0.0])],
            "roi": bool(current.get("roi")),
            "trails": bool(current.get("trails")),
            "device": str(current.get("device") or "auto"),
        }
    except Exception:
        return False
    return previous != now


def _render_results(result: Mapping[str, Any], current_settings: Mapping[str, Any]) -> None:
    summary = result.get("summary") if isinstance(result.get("summary"), Mapping) else {}
    with st.container(key="tl_kpis"):
        st.markdown(_meta_html(result), unsafe_allow_html=True)
        st.markdown(_kpi_grid_html(summary, result), unsafe_allow_html=True)
    if _settings_differ(result.get("config"), current_settings):
        st.info("侧边栏参数已修改；当前展示的是上一次运行的结果。点击左侧「开始分析」应用新参数。")
    _render_video_section(result)
    _render_charts_section(result)
    _render_events_section(result)
    st.markdown(_footer_html(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar + request resolution
# ---------------------------------------------------------------------------

base_config = _load_base_config()
defaults = _ensure_defaults(base_config)
has_polygons = bool(base_config.counting.polygons)

# Values collected from the sidebar widgets (also used by the landing view).
ui: dict[str, Any] = {}

with st.sidebar:
    st.markdown(_sidebar_brand_html(), unsafe_allow_html=True)
    st.markdown(_side_label("01", "视频源"), unsafe_allow_html=True)
    source_mode = _s_radio(
        "tl_source_mode", "视频来源", [SOURCE_DEMO, SOURCE_UPLOAD], defaults["tl_source_mode"],
        horizontal=True, label_visibility="collapsed",
    )

    upload_problem: str | None = None
    upload_display_name: str | None = None
    upload_saved_path: str | None = None
    if source_mode == SOURCE_DEMO:
        if DEMO_VIDEO.is_file():
            probe_frame = _read_first_frame(DEMO_VIDEO)
            if probe_frame is not None:
                spec_text = f"{probe_frame.shape[1]}×{probe_frame.shape[0]}"
            else:
                spec_text = "1280×720（首帧不可读）"
            st.markdown(
                f'<div class="tl-side-note"><b>内置演示视频</b> · <code>data/demo/highway_demo.mp4</code><br>'
                f'30 秒高速公路片段 · {spec_text} · 25 fps · Pexels #854671</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="tl-side-warn"><b>未找到内置演示视频</b>：'
                '请先运行 <code>scripts/prepare_demo.py</code>，或切换到「上传视频」。</div>',
                unsafe_allow_html=True,
            )
    else:
        uploaded = st.file_uploader(
            "上传视频文件",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            key="tl_upload",
            help="支持 MP4 / MOV / AVI / MKV / WebM；上传后保存到 outputs/dashboard/uploads/（文件名会做安全处理）。",
        )
        if uploaded is not None:
            upload_display_name = str(getattr(uploaded, "name", "") or "上传视频")
            upload_problem, upload_saved_path = _save_upload(uploaded)
            if upload_problem is None and upload_saved_path:
                size_text = _fmt_size(_file_size(upload_saved_path))
                st.markdown(
                    f'<div class="tl-side-note"><b>已上传</b> · {_esc(upload_display_name)}（{_esc(size_text)}）<br>'
                    f'<span style="word-break:break-all">{_esc(_relative_path(upload_saved_path))}</span></div>',
                    unsafe_allow_html=True,
                )
        else:
            upload_problem = "尚未选择上传视频，请在左侧上传，或切换到「内置演示视频」。"

    st.markdown(_side_label("02", "模型与跟踪"), unsafe_allow_html=True)
    model = _s_select(
        "tl_model", "检测模型", MODEL_OPTIONS, defaults["tl_model"],
        format_func=_model_label,
        help="YOLO11n 更快，YOLO11s 精度更高；权重文件位于项目根目录。",
    )
    conf = _s_slider(
        "tl_conf", "置信度阈值", 0.10, 0.70, defaults["tl_conf"], 0.01, fmt="%.2f",
        help="低于该置信度的检测会被过滤；越低越容易检出，但误检可能增加。",
    )
    col_tracker, col_imgsz = st.columns(2, gap="small")
    with col_tracker:
        tracker = _s_select(
            "tl_tracker", "跟踪器", TRACKER_OPTIONS, defaults["tl_tracker"],
            format_func=_tracker_label,
            help="ByteTrack 速度更快；BoT-SORT 利用外观特征，遮挡场景更稳但更慢。",
        )
    with col_imgsz:
        imgsz = _s_select(
            "tl_imgsz", "推理尺寸", IMGSZ_OPTIONS, defaults["tl_imgsz"],
            format_func=_imgsz_label,
            help="480 更快，640 对小目标更友好。",
        )
    col_window, col_device = st.columns(2, gap="small")
    with col_window:
        flow_window = _s_select(
            "tl_flow_window", "分时窗口", FLOW_WINDOW_OPTIONS, defaults["tl_flow_window"],
            format_func=_flow_window_label,
            help="分时流量 / 占用率统计的时间窗口长度。",
        )
    with col_device:
        device = _s_select(
            "tl_device", "推理设备", DEVICE_OPTIONS, defaults["tl_device"],
            format_func=_device_label,
            help="自动：检测到 CUDA 时使用 GPU，否则回退到 CPU；仅 CPU：强制使用 CPU。",
        )

    st.markdown(_side_label("03", "计数线与 ROI"), unsafe_allow_html=True)
    st.markdown(
        '<div class="tl-side-hint">端点使用归一化坐标（0–1，左上为原点）；'
        '画面中的黄色箭头指示正向 / 反向穿越方向。</div>',
        unsafe_allow_html=True,
    )
    col_sx, col_sy = st.columns(2, gap="small")
    with col_sx:
        sx = _s_slider("tl_sx", "起点 X", 0.0, 1.0, defaults["tl_sx"], 0.01, fmt="%.2f")
    with col_sy:
        sy = _s_slider("tl_sy", "起点 Y", 0.0, 1.0, defaults["tl_sy"], 0.01, fmt="%.2f")
    col_ex, col_ey = st.columns(2, gap="small")
    with col_ex:
        ex = _s_slider("tl_ex", "终点 X", 0.0, 1.0, defaults["tl_ex"], 0.01, fmt="%.2f")
    with col_ey:
        ey = _s_slider("tl_ey", "终点 Y", 0.0, 1.0, defaults["tl_ey"], 0.01, fmt="%.2f")
    col_roi, col_trails = st.columns(2, gap="small")
    with col_roi:
        if has_polygons:
            roi_enabled = _s_toggle(
                "tl_roi", "启用 ROI", defaults["tl_roi"],
                help="ROI 过滤：仅统计 ROI 内的越线事件，占用率也只在 ROI 内计算。",
            )
        else:
            st.toggle("启用 ROI", value=False, key="tl_roi", disabled=True,
                      help="当前配置未定义 ROI 多边形。")
            roi_enabled = False
    with col_trails:
        show_trails = _s_toggle(
            "tl_trails", "轨迹尾迹", defaults["tl_trails"],
            help="在标注视频中绘制近 28 帧的运动尾迹。",
        )

    # ---- prerequisites / source resolution -------------------------------
    line_invalid = abs(float(sx) - float(ex)) < 1e-6 and abs(float(sy) - float(ey)) < 1e-6
    source_problem: str | None = None
    source_path: str | None = None
    source_label = SOURCE_DEMO
    if source_mode == SOURCE_DEMO:
        if DEMO_VIDEO.is_file():
            source_path = str(DEMO_VIDEO)
            source_label = SOURCE_DEMO
        else:
            source_problem = (
                "未找到内置演示视频 data/demo/highway_demo.mp4。请先运行 scripts/prepare_demo.py 生成，"
                "或切换到「上传视频」。"
            )
    else:
        if upload_saved_path:
            source_path = upload_saved_path
            source_label = upload_display_name or Path(upload_saved_path).name
        else:
            source_problem = upload_problem or "尚未选择上传视频。"

    model_problem: str | None = None
    if not (PROJECT_ROOT / str(model)).is_file():
        model_problem = f"未找到模型权重 {model}（应位于项目根目录）。"
    pipeline_problem: str | None = None
    if _analyze_video is None:
        pipeline_problem = f"分析引擎不可用：{_PIPELINE_IMPORT_ERROR or 'trafficlens.pipeline 导入失败'}"
    line_problem = "计数线起点与终点不能重合，请调整端点。" if line_invalid else None

    prerequisite_problems = [
        problem
        for problem in (source_problem, pipeline_problem, model_problem, line_problem)
        if problem
    ]
    can_run = not prerequisite_problems

    # One-click demo / autorun preconditions use the default configuration.
    demo_problems: list[str] = []
    if not DEMO_VIDEO.is_file():
        demo_problems.append("未找到内置演示视频 data/demo/highway_demo.mp4")
    if _analyze_video is None:
        demo_problems.append(f"分析引擎不可用（{_PIPELINE_IMPORT_ERROR or 'pipeline 导入失败'}）")
    if not (PROJECT_ROOT / str(defaults["tl_model"])).is_file():
        demo_problems.append(f"未找到模型权重 {defaults['tl_model']}")
    demo_ready = not demo_problems

    st.markdown(_side_label("04", "运行"), unsafe_allow_html=True)
    for problem in prerequisite_problems:
        style = "tl-side-info" if (problem == upload_problem and source_mode == SOURCE_UPLOAD) else "tl-side-warn"
        st.markdown(f'<div class="{style}">{_esc(problem)}</div>', unsafe_allow_html=True)

    start_clicked = st.button(
        "▶ 开始分析", type="primary", key="tl_run_btn", width="stretch",
        disabled=not can_run,
        help="使用当前侧边栏参数运行分析；结果保存到 outputs/dashboard/<时间戳>/。",
    )
    if can_run:
        st.markdown(
            '<div class="tl-side-hint">CPU 推理约 1–2 分钟；设备选「自动」且检测到 CUDA 时会使用 GPU。'
            '输出目录：outputs/dashboard/&lt;YYYYmmdd-HHMMSS&gt;/</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="tl-side-hint">修复以上提示后即可开始分析。</div>',
            unsafe_allow_html=True,
        )
    col_reset, col_clear = st.columns(2, gap="small")
    with col_reset:
        st.button(
            "恢复默认", key="tl_reset_btn", on_click=_reset_defaults_callback, width="stretch",
            help="恢复 configs/highway_demo.yaml 的默认参数（不会删除已有结果）。",
        )
    with col_clear:
        st.button(
            "清除结果", key="tl_clear_btn", on_click=_clear_result_callback, width="stretch",
            help="清除当前会话中的分析结果与缓存。",
        )
    st.button(
        "一键演示内置视频", key="tl_demo_btn", on_click=_demo_callback, width="stretch",
        disabled=not demo_ready,
        help="恢复默认参数，用内置演示视频自动分析一次并保留结果。",
    )
    if not demo_ready:
        st.markdown(
            f'<div class="tl-side-hint">一键演示不可用：{_esc("；".join(demo_problems))}</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="tl-side-hint" style="margin-top:6px">TrafficLens v0.1 · 课程 / 个人项目，非上游官方产品。</div>',
        unsafe_allow_html=True,
    )

# Keep a snapshot of the current sidebar values for hints / preview / config.
ui = {
    "source_mode": source_mode,
    "source_label": source_label,
    "model": model,
    "conf": conf,
    "tracker": tracker,
    "imgsz": imgsz,
    "flow_window": flow_window,
    "sx": float(sx),
    "sy": float(sy),
    "ex": float(ex),
    "ey": float(ey),
    "roi": bool(roi_enabled),
    "trails": bool(show_trails),
    "device": device,
}
current_settings = {
    "model": model,
    "conf": round(float(conf), 2),
    "tracker": tracker,
    "imgsz": int(imgsz),
    "flow_window_sec": float(flow_window),
    "start": [round(float(sx), 2), round(float(sy), 2)],
    "end": [round(float(ex), 2), round(float(ey), 2)],
    "roi": bool(roi_enabled),
    "trails": bool(show_trails),
    "device": device,
}

# ---------------------------------------------------------------------------
# Request resolution: ?autorun=1 / one-click demo / sidebar button
# ---------------------------------------------------------------------------

_query_autorun = str(st.query_params.get("autorun", "") or "").strip().lower() in {"1", "true", "yes", "on"}
_pending_demo = bool(st.session_state.pop("_tl_pending_demo", False))

_autorun_problems: list[str] = []
_run_request: tuple[str, str] | None = None  # ("autorun" | "ui", source_label)
if _pending_demo:
    if demo_ready:
        st.session_state["_tl_autorun_done"] = True
        _run_request = ("autorun", "内置演示视频（一键演示）")
    else:
        st.session_state["tl_error"] = {
            "title": "无法启动一键演示",
            "message": "；".join(demo_problems),
            "traceback": "",
        }
elif _query_autorun and not st.session_state.get("_tl_autorun_done"):
    if demo_ready:
        st.session_state["_tl_autorun_done"] = True
        _run_request = ("autorun", "内置演示视频（自动运行）")
    else:
        _autorun_problems = demo_problems
elif start_clicked:
    if can_run:
        _run_request = ("ui", source_label)
    else:
        st.session_state["tl_error"] = {
            "title": "无法开始分析",
            "message": "；".join(prerequisite_problems) or "前置条件未满足",
            "traceback": "",
        }

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------

_stored_result = st.session_state.get("tl_result")
if _stored_result is not None and not isinstance(_stored_result, Mapping):
    _stored_result = None

st.markdown(_hero_html(_stored_result), unsafe_allow_html=True)

if _autorun_problems:
    st.error(
        "自动演示（?autorun=1）未启动：" + "；".join(_autorun_problems)
        + "。修复后刷新页面即可重试，或使用左侧按钮手动分析。"
    )

if _run_request is not None:
    mode, run_source_label = _run_request
    output_dir = _next_output_dir()
    try:
        if mode == "autorun":
            run_config = _config_from_defaults(
                base_config, defaults, source_path=str(DEMO_VIDEO), output_dir=output_dir,
            )
        else:
            if source_path is None:
                raise ValueError("没有可用的视频源。")
            run_config = _build_config(
                base_config,
                source_path=source_path,
                model=model,
                conf=float(conf),
                tracker=tracker,
                imgsz=int(imgsz),
                flow_window=flow_window,
                line_start=(float(sx), float(sy)),
                line_end=(float(ex), float(ey)),
                roi_enabled=bool(roi_enabled),
                show_trails=bool(show_trails),
                device=device,
                output_dir=output_dir,
            )
    except Exception as exc:
        st.session_state["tl_error"] = {
            "title": "参数无效，无法开始分析",
            "message": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
        st.rerun()
    _run_analysis(run_config, run_source_label)
    st.stop()

_error = st.session_state.get("tl_error")
if isinstance(_error, Mapping):
    _render_error(_error)

_stored_result = st.session_state.get("tl_result")
if not isinstance(_stored_result, Mapping):
    _stored_result = None

if _stored_result is not None:
    _render_results(_stored_result, current_settings)
else:
    preview_cfg: AnalysisConfig | None = None
    if not line_invalid and source_path and not (source_problem and source_mode == SOURCE_UPLOAD):
        try:
            preview_cfg = _build_config(
                base_config,
                source_path=source_path,
                model=model,
                conf=float(conf),
                tracker=tracker,
                imgsz=int(imgsz),
                flow_window=flow_window,
                line_start=(float(sx), float(sy)),
                line_end=(float(ex), float(ey)),
                roi_enabled=bool(roi_enabled),
                show_trails=bool(show_trails),
                device=device,
                output_dir=OUTPUT_ROOT / "_preview",
            )
        except Exception:
            preview_cfg = None
    _render_landing(
        base_config,
        defaults,
        ui=ui,
        source_path=source_path,
        source_problem=source_problem,
        line_invalid=line_invalid,
        preview_cfg=preview_cfg,
        is_upload=(source_mode == SOURCE_UPLOAD),
    )
