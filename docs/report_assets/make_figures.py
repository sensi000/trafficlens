#!/usr/bin/env python3
"""Generate the conceptual figures used in the TrafficLens report.

Run from the project root with the project virtual environment:

    .venv\\Scripts\\python.exe docs\\report_assets\\make_figures.py

Figures are written next to this script as 300 dpi PNG files and are designed
for a ~15.6 cm print width (font sizes are chosen so they stay readable after
scaling):

* fig_architecture.png   system architecture / data flow
* fig_count_geometry.png finite-segment crossing geometry
* fig_modules.png        module dependency diagram
* fig_eval_*.png         evaluation charts (drawn from docs/evaluation CSVs
                         once the evaluation pipeline has produced them)

The conceptual diagrams are illustrations, not measured data.  Evaluation
charts are generated from the CSV files produced by the evaluation pipeline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
DPI = 300

plt.rcParams.update(
    {
        "font.family": ["Microsoft YaHei", "Noto Sans SC", "SimHei", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.unicode_minus": False,
        "mathtext.fontset": "dejavusans",
        "savefig.dpi": DPI,
        "figure.dpi": DPI,
    }
)

INK = "#0f172a"
MUTED = "#475569"
ARROW = "#5b6b82"

STYLE = {
    "input": ("#EEF4FB", "#3F6E9E"),
    "detect": ("#FFF4E5", "#C9761D"),
    "track": ("#FFF4E5", "#C9761D"),
    "count": ("#EAF7EF", "#2F8F5B"),
    "occ": ("#EAF7EF", "#2F8F5B"),
    "annot": ("#FDEEF3", "#B84A74"),
    "agg": ("#F3ECFB", "#6B46A8"),
    "out": ("#EAF4F8", "#2A6F8C"),
    "use": ("#F4F5F7", "#5B6472"),
    "config": ("#F8FAFC", "#7C8BA1"),
}


def _box(
    ax,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    title: str,
    body: str = "",
    *,
    kind: str = "use",
    title_size: float = 9.8,
    body_size: float = 8.2,
    dashed: bool = False,
    lw: float = 1.05,
    radius: float = 0.9,
    body_y: float | None = None,
):
    fc, ec = STYLE[kind]
    patch = FancyBboxPatch(
        (x0, y0),
        x1 - x0,
        y1 - y0,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        linestyle="--" if dashed else "-",
        zorder=2,
    )
    ax.add_patch(patch)
    cx = (x0 + x1) / 2
    if title and body:
        ax.text(
            cx,
            y1 - 1.55,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            zorder=3,
        )
        by = body_y if body_y is not None else (y0 + y1) / 2 - 1.9
        ax.text(
            cx,
            by,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#334155",
            linespacing=1.42,
            zorder=3,
        )
    elif title:
        ax.text(
            cx,
            (y0 + y1) / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            zorder=3,
        )
    elif body:
        ax.text(
            cx,
            (y0 + y1) / 2,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#334155",
            linespacing=1.42,
            zorder=3,
        )
    return patch


def _arrow(
    ax,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = ARROW,
    lw: float = 1.1,
    style: str = "-|>",
    ms: float = 8.5,
    connectionstyle: str | None = None,
    linestyle: str = "-",
    zorder: float = 4,
):
    patch = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        shrinkA=0,
        shrinkB=0,
        linestyle=linestyle,
        connectionstyle=connectionstyle,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _canvas(width: float = 7.4, height: float = 5.2):
    fig = plt.figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1.5, 101.5)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# Figure 1: system architecture / data flow
# ---------------------------------------------------------------------------


def make_architecture(path: Path = HERE / "fig_architecture.png") -> Path:
    fig, ax = _canvas(7.4, 5.2)

    # Configuration banner -------------------------------------------------
    _box(
        ax,
        2,
        91.8,
        98,
        97.8,
        "",
        "配置驱动：YAML → AnalysisConfig（模型 · 跟踪器 · 计数线/ROI · 分时窗口 · 阈值）",
        kind="config",
        dashed=True,
        body_size=8.0,
        lw=0.9,
    )

    # Row 1: input / detection / tracking ---------------------------------
    y0, y1 = 76.0, 88.5
    _box(ax, 2, y0, 27, y1, "输入视频", "Pexels #854671 片段\nOpenCV 逐帧解码", kind="input", body_size=8.0)
    _box(
        ax,
        32,
        y0,
        60,
        y1,
        "YOLO11 检测",
        "yolo11n / yolo11s · COCO 4 类\nconf · iou · imgsz",
        kind="detect",
        body_size=8.0,
    )
    _box(
        ax,
        65,
        y0,
        98,
        y1,
        "ByteTrack 跟踪",
        "显式 bytetrack.yaml\npersist=True → track_id",
        kind="track",
        body_size=8.0,
    )
    _arrow(ax, (27, 82.2), (32, 82.2))
    _arrow(ax, (60, 82.2), (65, 82.2))

    # Per-frame detection stream ------------------------------------------
    _arrow(ax, (81.5, y0), (81.5, 71.0))
    _box(
        ax,
        6,
        66.0,
        98,
        71.0,
        "",
        "每帧 Detection：track_id · 车型 · 置信度 · xyxy · 锚点 = 检测框底边中点",
        kind="count",
        body_size=8.2,
        body_y=68.5,
    )

    # Row 2: per-frame geometry and rendering -----------------------------
    y0, y1 = 50.5, 63.0
    _box(
        ax,
        2,
        y0,
        36,
        y1,
        "越线计数 + ROI 过滤",
        "LineCrossingCounter\n有限线段 · 方向 · ROI · 单线去重",
        kind="count",
        body_size=8.0,
    )
    _box(
        ax,
        40,
        y0,
        68,
        y1,
        "占用率 OccupancyMeter",
        "2D 框并集 ∩ ROI ÷ ROI 面积\n逐帧采样",
        kind="occ",
        body_size=8.0,
    )
    _box(
        ax,
        72,
        y0,
        98,
        y1,
        "FrameAnnotator 渲染",
        "visualize.py\nHUD · 框 · 轨迹 · COUNT",
        kind="annot",
        body_size=8.0,
    )
    for x in (19.0, 54.0, 85.0):
        _arrow(ax, (x, 66.0), (x, y1))

    # Row 3: aggregation ----------------------------------------------------
    _box(
        ax,
        2,
        35.0,
        68,
        47.0,
        "分时聚合与汇总",
        "build_windows · build_summary\n流量 · 占用率 · 拥堵等级 · 峰值窗口",
        kind="agg",
        body_size=8.0,
    )
    _arrow(ax, (19.0, y0), (19.0, 47.0))
    _arrow(ax, (54.0, y0), (54.0, 47.0))

    # Row 4: artifacts ------------------------------------------------------
    y0, y1 = 20.0, 31.5
    _box(
        ax,
        2,
        y0,
        32,
        y1,
        "events.csv / windows.csv",
        "事件级 / 窗口级明细\nUTF-8-SIG，可用 Excel 打开",
        kind="out",
        body_size=7.8,
    )
    _box(
        ax,
        36,
        y0,
        68,
        y1,
        "summary.json / config.yaml",
        "计数 · 流量 · 占用率 · 拥堵分级\n运行元数据与产物清单",
        kind="out",
        body_size=7.8,
    )
    _box(
        ax,
        72,
        y0,
        98,
        y1,
        "annotated.mp4",
        "H.264 / yuv420p\nHUD · 检测框 · 轨迹 · COUNT",
        kind="out",
        body_size=7.8,
    )
    _arrow(ax, (17, 34.0), (17, y1))
    _arrow(ax, (50, 34.0), (50, y1))
    _arrow(ax, (85, 49.5), (85, y1))

    # Row 5: consumers ------------------------------------------------------
    y0, y1 = 6.0, 17.0
    _box(ax, 2, y0, 32, y1, "CLI", "python -m trafficlens analyze\n-c configs/highway_demo.yaml", kind="use", body_size=7.7)
    _box(ax, 36, y0, 68, y1, "Streamlit 仪表盘", "app.py：KPI · 图表 · 事件表\n参数调整 · 产物下载", kind="use", body_size=7.7)
    _box(ax, 72, y0, 98, y1, "评估与消融", "scripts/evaluate.py\n+ 人工事件真值", kind="use", body_size=7.7)
    _arrow(ax, (17, 19.8), (17, y1))
    _arrow(ax, (50, 19.8), (50, y1))
    _arrow(ax, (85, 19.8), (85, y1))

    ax.text(
        50,
        2.2,
        "注：YOLO11 检测与 ByteTrack 跟踪由 ultralytics 8.4.254 提供；其余模块为 TrafficLens 实现。",
        ha="center",
        va="center",
        fontsize=7.7,
        color=MUTED,
    )
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 2: crossing geometry
# ---------------------------------------------------------------------------


def make_count_geometry(path: Path = HERE / "fig_count_geometry.png") -> Path:
    fig, ax = _canvas(7.4, 4.9)
    ax.set_xlim(0, 10)
    ax.set_ylim(6.6, 0)  # image coordinates: origin top-left, y downwards
    ax.axis("off")

    # Frame + road ROI ------------------------------------------------------
    ax.add_patch(
        Rectangle((0.25, 0.25), 9.5, 6.1, linewidth=1.1, edgecolor="#8A97A8", facecolor="#FBFCFE", zorder=0)
    )
    road = [(3.2, 6.2), (6.8, 6.2), (9.35, 0.5), (0.65, 0.5)]
    ax.add_patch(Polygon(road, closed=True, facecolor="#E9EEF5", edgecolor="none", zorder=1))
    ax.text(8.6, 6.05, "ROI 多边形（可选）", ha="right", va="bottom", fontsize=7.9, color="#52627A")

    for x_top, x_bot in ((4.4, 2.35), (5.6, 5.25), (6.0, 7.7)):
        ax.plot([x_top, x_bot], [6.15, 0.55], color="#FFFFFF", lw=1.2, ls=(0, (5, 4)), zorder=2)
    ax.plot([5.0, 5.0], [6.15, 0.55], color="#F2C14E", lw=1.0, ls=(0, (7, 5)), zorder=2)

    # Counting line ---------------------------------------------------------
    S = (1.35, 2.15)
    E = (8.85, 2.40)
    ax.plot([S[0], E[0]], [S[1], E[1]], color="#D9480F", lw=2.6, solid_capstyle="round", zorder=6)
    ax.plot([S[0], E[0]], [S[1], E[1]], color="#FFC078", lw=0.9, zorder=7)
    ax.scatter([S[0], E[0]], [S[1], E[1]], s=26, color="#D9480F", zorder=8)
    ax.text(S[0] - 0.02, S[1] - 0.18, "S", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#B23A0A")
    ax.text(E[0] + 0.02, E[1] - 0.18, "E", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#B23A0A")
    ax.annotate(
        "",
        xy=(2.65, 2.30),
        xytext=(1.75, 2.19),
        arrowprops=dict(arrowstyle="-|>", color="#B23A0A", lw=1.0),
        zorder=9,
    )
    ax.text(1.70, 2.66, "E − S", fontsize=8.0, color="#B23A0A", ha="left")

    # Side labels (y axis is inverted: smaller y is above the line)
    ax.text(9.2, 1.55, "负侧 s < 0", fontsize=8.4, color="#1F4E79", ha="right", va="center", fontweight="bold")
    ax.text(9.2, 3.00, "正侧 s > 0", fontsize=8.4, color="#1B6E3A", ha="right", va="center", fontweight="bold")
    ax.text(0.45, 1.05, "s(P) = cross(E−S, P−S)", fontsize=8.2, color="#334155", ha="left", va="center")

    # Anchors and crossing point -------------------------------------------
    P0 = (4.65, 1.38)
    P1 = (4.95, 3.44)
    ax.add_patch(Rectangle((4.05, 0.72), 1.2, 0.66, facecolor="none", edgecolor="#64748B", lw=1.0, ls="--", zorder=5))
    ax.text(3.98, 1.05, "t−1 框", fontsize=7.4, color="#475569", ha="right", va="center")
    ax.scatter([P0[0]], [P0[1]], s=18, color="#1F4E79", zorder=10)
    ax.text(P0[0] - 0.08, P0[1] - 0.05, "P$_{t-1}$", fontsize=7.8, ha="right", va="bottom", color="#1F4E79")

    ax.add_patch(Rectangle((4.3, 2.72), 1.3, 0.72, facecolor="#FFFFFF", edgecolor="#2F8F5B", lw=1.2, zorder=5))
    ax.text(5.68, 3.38, "t 框", fontsize=7.4, color="#2F8F5B", ha="left", va="center")
    ax.scatter([P1[0]], [P1[1]], s=20, color="#2F8F5B", zorder=10)
    ax.text(P1[0] + 0.08, P1[1] + 0.06, "P$_t$（锚点）", fontsize=7.8, ha="left", va="top", color="#1B6E3A")

    ax.annotate(
        "",
        xy=(P1[0], P1[1] - 0.08),
        xytext=(P0[0], P0[1] + 0.06),
        arrowprops=dict(arrowstyle="-|>", color="#2F5D8A", lw=1.25, ls=(0, (4, 3))),
        zorder=9,
    )
    sx, sy = S
    ex, ey = E
    dx, dy = ex - sx, ey - sy
    s0 = dx * (P0[1] - sy) - dy * (P0[0] - sx)
    s1 = dx * (P1[1] - sy) - dy * (P1[0] - sx)
    t = s0 / (s0 - s1)
    Q = (P0[0] + t * (P1[0] - P0[0]), P0[1] + t * (P1[1] - P0[1]))
    ax.scatter([Q[0]], [Q[1]], s=58, marker="o", facecolor="#FFD43B", edgecolor="#B23A0A", lw=1.1, zorder=11)
    ax.annotate(
        "Q：交点（须落在线段 SE 内）",
        xy=Q,
        xytext=(6.1, 0.98),
        fontsize=7.9,
        color="#7A2E0A",
        arrowprops=dict(arrowstyle="-", color="#B23A0A", lw=0.8),
        zorder=12,
    )

    # Direction legend + notes ---------------------------------------------
    ax.text(0.45, 5.45, "forward：s$_{t-1}$ < 0 → s$_t$ > 0（负侧 → 正侧）", fontsize=8.2, color="#1B6E3A", ha="left", va="center", fontweight="bold")
    ax.text(0.45, 5.05, "backward：s$_{t-1}$ > 0 → s$_t$ < 0（正侧 → 负侧）", fontsize=8.2, color="#9A4A12", ha="left", va="center", fontweight="bold")
    ax.text(0.45, 0.62, "锚点 P = 检测框底边中点 ((x1+x2)/2, y2)；启用 ROI 时，Q 还须位于 ROI 内；同一 (track_id, 线) 默认只计一次", fontsize=7.6, color="#52627A", ha="left", va="bottom")

    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Figure 3: module dependencies
# ---------------------------------------------------------------------------


def make_modules(path: Path = HERE / "fig_modules.png") -> Path:
    """Module dependency diagram.

    Edges mirror the imports of the final modules.  Update this function if
    modules are renamed or imports change.
    """
    fig, ax = _canvas(7.4, 4.6)

    # Entry points
    y0, y1 = 78.0, 92.0
    _box(ax, 2, y0, 28, y1, "cli.py / __main__.py", "python -m trafficlens\nanalyze · info", kind="use", title_size=8.8, body_size=7.5)
    _box(ax, 32, y0, 58, y1, "app.py", "Streamlit 仪表盘\n参数 · KPI · 图表 · 下载", kind="use", title_size=8.8, body_size=7.5)
    _box(ax, 62, y0, 98, y1, "scripts/evaluate.py", "评估与消融\n调用 analyze_video", kind="use", title_size=8.8, body_size=7.5)

    # Core orchestration
    _box(
        ax,
        24,
        54,
        76,
        67,
        "pipeline.py",
        "analyze_video：逐帧编排 · 计数/占用率 · 产物写出",
        kind="detect",
        title_size=9.4,
        body_size=7.7,
    )

    # Support modules
    y0, y1 = 26.0, 40.0
    _box(ax, 1.5, y0, 19, y1, "config.py", "AnalysisConfig\n校验 · YAML", kind="input", title_size=8.8, body_size=7.3)
    _box(ax, 21.5, y0, 39, y1, "counter.py", "LineCrossingCounter\nZone · 几何", kind="count", title_size=8.8, body_size=7.3)
    _box(ax, 41.5, y0, 59, y1, "analytics.py", "OccupancyMeter\nwindows · summary", kind="agg", title_size=8.8, body_size=7.3)
    _box(ax, 61.5, y0, 79, y1, "media.py", "VideoWriter\nCSV / JSON I/O", kind="out", title_size=8.8, body_size=7.3)
    _box(ax, 81.5, y0, 98.5, y1, "visualize.py", "FrameAnnotator\npreview_frame", kind="annot", title_size=8.8, body_size=7.3)

    # Entry -> pipeline
    _arrow(ax, (15, 78.0), (34, 67.0))
    _arrow(ax, (45, 78.0), (47, 67.0))
    _arrow(ax, (80, 78.0), (60, 67.0))

    # Pipeline -> support modules
    for x in (10.2, 30.2, 50.2, 70.2, 90.0):
        _arrow(ax, (x, 54.0), (x, 40.0))

    # config.py is also imported by visualize.py (orthogonal dashed path below
    # the support row so it never crosses the explanatory text).
    ax.plot([90.0, 90.0], [26.0, 21.6], color=ARROW, lw=0.95, ls=(0, (4, 3)), zorder=4)
    ax.plot([90.0, 10.2], [21.6, 21.6], color=ARROW, lw=0.95, ls=(0, (4, 3)), zorder=4)
    _arrow(ax, (10.2, 21.6), (10.2, 26.0), color=ARROW, lw=0.95, linestyle=(0, (4, 3)), ms=8.0)
    ax.text(
        50,
        16.2,
        "visualize.py 读取 config.py（虚线）；pipeline.py 对 visualize.py 的导入可回退；CLI / app / evaluate 只调用 analyze_video。",
        ha="center",
        va="center",
        fontsize=7.1,
        color=MUTED,
    )
    ax.text(
        50,
        10.2,
        "counter.py / analytics.py / media.py 不依赖项目内其他模块；config.py 为共享数据模型。图中只画主要依赖。",
        ha="center",
        va="center",
        fontsize=7.1,
        color=MUTED,
    )
    ax.text(50, 4.5, "实线箭头：import / 调用；虚线：可选导入与跨层读取。", ha="center", va="center", fontsize=7.1, color=MUTED)
    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def make_eval_windows(path: Path = HERE / "fig_eval_windows.png") -> Path:
    """Occupancy curve + per-window counts, drawn from final demo artifacts."""
    import csv
    import json

    import numpy as np

    project = HERE.parents[1]
    summary = json.loads((project / "demo" / "results" / "summary.json").read_text(encoding="utf-8-sig"))
    windows = list(csv.DictReader((project / "demo" / "results" / "windows.csv").open(encoding="utf-8-sig")))
    gt = list(csv.DictReader((project / "docs" / "evaluation" / "ground_truth.csv").open(encoding="utf-8-sig")))
    samples = np.array(summary["occupancy"]["samples"], dtype=float)
    low, high = summary["occupancy"]["thresholds"]
    mean_occ = summary["occupancy"]["mean"]
    window_sec = float(summary["windows"][0]["end_sec"]) if summary["windows"] else 10.0

    fig = plt.figure(figsize=(7.4, 4.35), facecolor="white")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.42, left=0.095, right=0.985, top=0.965, bottom=0.095)
    ax0 = fig.add_subplot(gs[0])
    ax1 = fig.add_subplot(gs[1])

    # --- occupancy curve ---------------------------------------------------
    ax0.plot(samples[:, 0], samples[:, 1] * 100.0, color="#1F3864", lw=1.25, label="逐帧占用率（2D 框并集面积占比）")
    ax0.axhline(low * 100.0, color="#D97706", lw=1.0, ls="--", label=f"缓行阈值 {low * 100:.0f}%")
    ax0.axhline(high * 100.0, color="#DC2626", lw=1.0, ls="--", label=f"拥堵阈值 {high * 100:.0f}%")
    ax0.axhline(mean_occ * 100.0, color="#64748B", lw=0.9, ls=":", label=f"全片均值 {mean_occ * 100:.2f}%")
    centers = []
    means = []
    for item in windows:
        start, end = float(item["start_sec"]), float(item["end_sec"])
        mean = float(item["occupancy_mean"]) * 100.0
        centers.append((start + end) / 2)
        means.append(mean)
        ax0.axvspan(start, end, color="#EEF2F7" if int(item["index"]) % 2 == 0 else "#F8FAFC", zorder=0)
    ax0.scatter(centers, means, s=34, color="#B91C1C", zorder=5, label="窗口平均占用率")
    for cx, cy, item in zip(centers, means, windows):
        ax0.annotate(
            f"{cy:.2f}%",
            (cx, cy),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.0,
            color="#7F1D1D",
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.86),
        )
    ax0.set_xlim(0, samples[-1, 0] if len(samples) else 30.0)
    ax0.set_ylim(0, max(40.0, float(samples[:, 1].max()) * 100.0 + 6.0))
    ax0.set_ylabel("占用率（%）", fontsize=9.0)
    ax0.set_xlabel("视频时间（s）", fontsize=9.0)
    ax0.tick_params(labelsize=8.2)
    ax0.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax0.set_axisbelow(True)
    ax0.legend(loc="upper right", ncol=2, fontsize=7.0, frameon=False, handlelength=1.8, columnspacing=1.0)
    ax0.set_title("(a) 占用率代理随时间变化与窗口均值", fontsize=9.6, loc="left", color=INK, fontweight="bold", pad=6)

    # --- per-window counts -------------------------------------------------
    labels = [f"{float(w['start_sec']):.0f}–{float(w['end_sec']):.0f} s" for w in windows]
    x = np.arange(len(windows))
    pred_counts = [int(w["count"]) for w in windows]
    gt_counts = []
    for w in windows:
        start, end = float(w["start_sec"]), float(w["end_sec"])
        gt_counts.append(sum(1 for row in gt if start <= float(row["approx_time_sec"]) < end))
    width = 0.34
    bars_gt = ax1.bar(x - width / 2, gt_counts, width, color="#CBD5E1", edgecolor="#94A3B8", lw=0.7, label="人工真值")
    bars_pred = ax1.bar(x + width / 2, pred_counts, width, color="#3B82F6", edgecolor="#1D4ED8", lw=0.7, label="系统预测")
    for idx, item in enumerate(windows):
        ax1.text(
            x[idx] + width / 2,
            pred_counts[idx] + 0.18,
            f"{pred_counts[idx]} 辆\n{float(item['flow_per_min']):.0f} 辆/min",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#1E3A8A",
        )
        ax1.text(x[idx] - width / 2, gt_counts[idx] + 0.18, f"{gt_counts[idx]}", ha="center", va="bottom", fontsize=7.8, color="#475569")
        ax1.text(
            x[idx],
            -0.36,
            f"拥堵等级：{item['level_label']}",
            ha="center",
            va="top",
            fontsize=7.6,
            color={"smooth": "#15803D", "slow": "#B45309", "congested": "#B91C1C"}.get(item["level"], "#334155"),
            transform=ax1.get_xaxis_transform(),
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylim(0, max(pred_counts + gt_counts) + 2.6)
    ax1.set_ylabel("越线车辆数（辆）", fontsize=9.0)
    ax1.tick_params(axis="y", labelsize=8.2)
    ax1.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=False, ncol=2)
    ax1.set_title("(b) 分时计数、流量与拥堵等级（阈值 6% / 14%）", fontsize=9.6, loc="left", color=INK, fontweight="bold", pad=6)
    ax1.tick_params(axis="x", pad=16)

    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def make_dashboard_plate(path: Path = HERE / "fig_dashboard_plate.png") -> Path:
    """2x2 plate of the four Streamlit screenshots (cropped to key regions)."""
    from PIL import Image

    project = HERE.parents[1]
    shots = project / "demo" / "screenshots"

    def load_crop(name: str, box: tuple[int, int, int, int] | None = None):
        image = Image.open(shots / name).convert("RGB")
        if box is not None:
            image = image.crop(box)
        return image

    panels = [
        ("(a) 首屏：侧边栏与首帧预览", load_crop("dashboard_landing.png")),
        ("(b) 结果概览：KPI、标注视频与产物下载", load_crop("dashboard_overview.png", (0, 0, 1600, 500))),
        ("(c) 分时流量、车型分布与占用率", load_crop("dashboard_charts.png", (0, 0, 1102, 610))),
        ("(d) 越线事件表", load_crop("dashboard_events.png", (0, 0, 1102, 560))),
    ]
    # Make all panels the same size (letterboxed on white), so the plate looks
    # like a designed figure rather than four pasted screenshots.
    from PIL import ImageDraw, ImageFont

    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 34)
    except Exception:
        font = ImageFont.load_default()
    cell_w, cell_h = 1200, 760
    label_h = 54
    canvas = Image.new("RGB", (cell_w * 2 + 30, cell_h * 2 + 30), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(panels):
        image.thumbnail((cell_w, cell_h - label_h), Image.LANCZOS)
        cell_x = (index % 2) * cell_w + 15
        cell_y = (index // 2) * cell_h + 15
        x = cell_x + (cell_w - image.width) // 2
        y = cell_y + label_h + (cell_h - label_h - image.height) // 2
        canvas.paste(image, (x, y))
        draw.text((cell_x + 8, cell_y + 4), label, font=font, fill="#1F3864")
    canvas.save(path, dpi=(DPI, DPI))
    return path


def make_eval_ablation(path: Path = HERE / "fig_eval_ablation.png") -> Path:
    """Ablation chart: class-aware matches and processing fps for the 6 runs."""
    import pandas as pd

    project = HERE.parents[1]
    df = pd.read_csv(project / "docs" / "evaluation" / "ablation.csv")
    order = ["baseline", "yolo11s", "conf_0.15", "conf_0.40", "botsort", "imgsz_480"]
    df = df.set_index("run_name").loc[[n for n in order if n in set(df["run_name"])]].reset_index()
    labels = ["baseline", "yolo11s", "conf 0.15", "conf 0.40", "botsort", "imgsz 480"]
    labels = labels[: len(df)]
    matched = df["class_aware_matched"].astype(float).tolist()
    fps = df["processing_fps"].astype(float).tolist()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.4, 3.25), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.22, wspace=0.28)

    colors0 = ["#64748B" if n == "baseline" else ("#DC2626" if n == "conf_0.40" else ("#15803D" if n in {"yolo11s", "imgsz_480"} else "#3B82F6")) for n in df["run_name"]]
    bars0 = ax0.bar(range(len(df)), matched, color=colors0, width=0.62, edgecolor="white", lw=0.5)
    for bar, value in zip(bars0, matched):
        ax0.text(bar.get_x() + bar.get_width() / 2, value + 0.18, f"{int(value)}/14", ha="center", va="bottom", fontsize=8.0, color="#0f172a")
    ax0.axhline(14, color="#94A3B8", lw=0.8, ls=":")
    ax0.set_ylim(0, 15.8)
    ax0.set_xticks(range(len(labels)))
    ax0.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax0.set_ylabel("严格类别匹配数（/14）", fontsize=8.6)
    ax0.set_title("(a) 类别一致率（总计数均为 14/14）", fontsize=9.2, loc="left", fontweight="bold", color=INK, pad=5)
    ax0.tick_params(axis="y", labelsize=7.8)
    ax0.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax0.set_axisbelow(True)

    colors1 = ["#64748B" if n == "baseline" else ("#15803D" if n == "imgsz_480" else "#3B82F6") for n in df["run_name"]]
    bars1 = ax1.bar(range(len(df)), fps, color=colors1, width=0.62, edgecolor="white", lw=0.5)
    for bar, value in zip(bars1, fps):
        ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.16, f"{value:.2f}", ha="center", va="bottom", fontsize=8.0, color="#0f172a")
    ax1.axhline(fps[0], color="#64748B", lw=0.8, ls=":", label=f"基线 {fps[0]:.2f} fps")
    ax1.set_ylim(0, max(fps) * 1.25)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=7.6, rotation=18, ha="right")
    ax1.set_ylabel("处理帧率（fps，save_video=false）", fontsize=8.6)
    ax1.set_title("(b) 处理帧率", fontsize=9.2, loc="left", fontweight="bold", color=INK, pad=5)
    ax1.tick_params(axis="y", labelsize=7.8)
    ax1.grid(axis="y", color="#E5E7EB", lw=0.6)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper left", fontsize=7.0, frameon=False)

    fig.savefig(path, dpi=DPI, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["architecture", "geometry", "modules", "eval-windows", "eval-ablation", "dashboard-plate"],
        help="generate only selected figures",
    )
    args = parser.parse_args()
    todo = args.only or ["architecture", "geometry", "modules", "eval-windows", "dashboard-plate"]
    for name in todo:
        if name == "architecture":
            p = make_architecture()
        elif name == "geometry":
            p = make_count_geometry()
        elif name == "modules":
            p = make_modules()
        elif name == "eval-windows":
            p = make_eval_windows()
        elif name == "dashboard-plate":
            p = make_dashboard_plate()
        else:
            p = make_eval_ablation()
        print(f"wrote {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
