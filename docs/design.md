# TrafficLens 设计与协作契约

> 版本：v1.0（2026-12-23）  
> 说明：本文件是团队协作的接口契约，也是实验报告“系统设计”章节的素材。实现可以扩充字段，但不要破坏这里约定的公开接口。

## 1. 项目定位

**TrafficLens：基于 Ultralytics YOLO 的视频车流智能计数与分析系统**

上游项目：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0），固定版本 `8.4.254`，预训练模型 `yolo11n.pt` / `yolo11s.pt`（COCO）。

原始项目只提供“检测/跟踪/保存标注视频”的通用能力。本项目在其之上增加：

1. 虚拟检测线（可配置、可多条、双向计数）与有限线段判定；
2. 车辆轨迹关联、最小命中帧数过滤、单线去重计数；
3. 多边形 ROI 过滤（只统计道路有效区域）；
4. 车型 / 方向 / 分时流量统计、峰值窗口；
5. 2D 检测框并集面积的道路空间占用率与分时拥堵分级；
6. 事件级 CSV、窗口级 CSV、汇总 JSON、带 HUD 的标注视频；
7. CLI 与 Streamlit 交互式仪表盘；
8. 可复现的评估脚本、单元测试与实验报告。

## 2. 目录与写入范围（避免冲突）

| 路径 | 负责人 | 说明 |
|---|---|---|
| `trafficlens/config.py`, `pipeline.py`, `cli.py`, `__init__.py`, `__main__.py` | Lead | 配置、推理流水线、命令行 |
| `trafficlens/counter.py`, `analytics.py`, `tests/test_counter.py`, `tests/test_analytics.py` | cv-core | 越线计数几何、ROI、统计窗口与占用率 |
| `trafficlens/visualize.py`, `app.py`, `tests/test_visualize.py` | app-dev | 可视化、Streamlit 仪表盘 |
| `data/demo/*`, `scripts/prepare_demo.py`, `scripts/evaluate.py`, `configs/eval/*`, `docs/evaluation/*`, `outputs/eval/*` | eval-qa | 演示素材、人工标注、评估与消融 |
| `docs/experiment_report.*`, `docs/report_assets/*`, `README.md` | docs-writer | 报告、插图、README |
| `configs/highway_demo.yaml`, `requirements.txt`, `pyproject.toml`, `.gitignore`, `LICENSE` | Lead | 工程配置 |

其他人不要修改上述范围之外的文件；需要接口变更时先通知 Lead。所有命令从 `E:\bulefish\TrafficLens` 运行，Python 使用 `.venv\Scripts\python.exe`。

## 3. 环境事实

- Windows 11，Python 3.10.11，venv：`.venv`（`--system-site-packages`）
- ultralytics 8.4.254，torch 2.6.0+cpu，opencv 5.0.0，streamlit 1.65.0
- 权重：`yolo11n.pt`、`yolo11s.pt` 已放在项目根目录
- 原始示例验证：`yolo predict model=yolo11n.pt source=https://ultralytics.com/images/bus.jpg` 成功，结果见 `assets/preview/baseline_bus.jpg`
- 网络：GitHub Release 下载很慢；HF 镜像 `https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/<model>.pt` 可用
- 演示原片：`assets/raw/pexels-854671.mp4`（Pexels #854671，1920×1080，25 fps，60 s；Pexels License）

## 4. 配置模型（`trafficlens/config.py`）

```python
@dataclass
class LineConfig:
    name: str
    start: tuple[float, float]        # 归一化 (x, y)，图像左上为原点
    end: tuple[float, float]
    forward_label: str = "正向"       # 负侧 -> 正侧
    backward_label: str = "反向"      # 正侧 -> 负侧

@dataclass
class PolygonConfig:
    name: str
    points: list[tuple[float, float]] # 归一化多边形顶点

@dataclass
class CountingConfig:
    lines: list[LineConfig]
    polygons: list[PolygonConfig]
    use_roi: bool = True
    min_track_hits: int = 3
    count_once_per_line: bool = True

@dataclass
class AnalyticsConfig:
    flow_window_sec: float = 10.0
    occupancy_thresholds: tuple[float, float] = (0.08, 0.18)  # 畅通 / 缓行 / 拥堵
    occupancy_scale: float = 0.25

@dataclass
class OutputConfig:
    dir: str = "outputs/run"
    save_video: bool = True
    save_events: bool = True
    save_summary: bool = True
    save_windows: bool = True
    show_trails: bool = True
    show_roi: bool = True

@dataclass
class AnalysisConfig:
    source: str = ""
    model: str = "yolo11n.pt"
    tracker: str = "bytetrack.yaml"
    conf: float = 0.25
    iou: float = 0.5
    imgsz: int = 640
    device: str = "cpu"
    classes: list[str] = ["car", "motorcycle", "bus", "truck"]
    class_labels: dict[str, str] = {"car": "小汽车", ...}
    counting: CountingConfig
    analytics: AnalyticsConfig
    output: OutputConfig
    # from_dict / from_yaml / to_dict / to_yaml 可用
```

坐标约定：所有线、ROI、锚点在几何计算中都可使用像素坐标；配置里的线/ROI 为归一化坐标，由 counterpart 转成像素。车辆锚点 = 检测框**底边中点**。

## 5. 计数接口（`trafficlens/counter.py`，cv-core）

```python
@dataclass
class Detection:
    track_id: int
    class_name: str
    confidence: float
    xyxy: tuple[float, float, float, float]  # 像素坐标
    @property
    def anchor(self) -> tuple[float, float]: ...  # ((x1+x2)/2, y2)

class CountingLine:
    def __init__(self, name, start, end, forward_label="正向", backward_label="反向"): ...
    # start/end 为归一化坐标；可提供 to_pixel(width, height)
    def signed_side(self, point_px, width, height) -> float: ...

class Zone:
    def __init__(self, name, points): ...  # 归一化
    def contains(self, point_px, width, height) -> bool: ...

@dataclass
class CrossingEvent:
    track_id: int
    class_name: str
    confidence: float
    line_name: str
    direction: str          # "forward" | "backward"
    direction_label: str    # LineConfig 中的 forward_label / backward_label
    frame_index: int
    timestamp: float
    point_px: tuple[float, float]
    point_norm: tuple[float, float]
    bbox: tuple[float, float, float, float]
    hits: int
    def to_dict(self) -> dict: ...

class LineCrossingCounter:
    def __init__(self, width, height, lines, zones=(), min_track_hits=3,
                 count_once_per_line=True): ...
    def update(self, frame_index: int, timestamp: float,
               detections: Sequence[Detection]) -> list[CrossingEvent]: ...
```

行为要求：
- 侧符号用 `cross(end-start, point-start)`；从负到正为 `forward`，正到负为 `backward`。
- 交叉点必须位于**有限线段**内部，且（若提供 ROIs）位于任一 ROI 内。
- 轨迹需累计至少 `min_track_hits` 次观测才允许计数；首帧只记录不计数。
- `count_once_per_line=True` 时，同一 `(track_id, line_name)` 只计一次，防止抖动/倒车重复计数。
- 缺失帧不影响状态；轨迹 ID 不复用。
- 事件保留小数秒时间戳；`point_norm` 为像素点除以 (width, height)。

## 6. 统计接口（`trafficlens/analytics.py`，cv-core）

```python
class OccupancyMeter:
    def __init__(self, width, height, zones=(), scale=0.25): ...
    def update(self, detections: Sequence[Detection]) -> float: ...  # 返回 0..1
    # 2D 框并集面积 ∩ ROI 面积 / ROI 面积（ROI 为空则分母为整帧）

def build_windows(events, duration_sec, window_sec, occupancy_samples,
                  thresholds=(0.08, 0.18), class_labels=None) -> list[dict]

def build_summary(*, events, windows, occupancy_samples, video_meta, run_meta,
                  line_meta, class_names, class_labels, duration_sec,
                  thresholds, window_sec, roi_enabled) -> dict
```

`events` 为 `CrossingEvent.to_dict()` 列表；`occupancy_samples` 为 `(timestamp, ratio)` 列表。

### Summary JSON 约定（下游 UI / 报告依赖）

```json
{
  "schema_version": 1,
  "video": {"path", "width", "height", "fps", "frame_count", "duration_sec"},
  "run": {"model", "tracker", "conf", "iou", "imgsz", "device", "created_at",
          "processing_sec", "processing_fps", "frames_processed"},
  "counting": {"roi_enabled", "min_track_hits", "count_once_per_line", "forward_label", "backward_label"},
  "counts": {
    "total": 12,
    "by_class": {"car": 10, "motorcycle": 0, "bus": 1, "truck": 1},
    "class_labels": {"car": "小汽车", ...},
    "by_direction": {"forward": 12, "backward": 0},
    "by_line": {
      "mainline": {
        "total": 12, "forward": 12, "backward": 0,
        "forward_label": "驶近", "backward_label": "驶离",
        "by_class": {"car": 10, ...},
        "by_class_direction": {"car": {"forward": 10, "backward": 0}, ...}
      }
    }
  },
  "flow": {
    "avg_per_min": 24.0,
    "peak_per_min": 48.0,
    "peak_window": {"index": 0, "start_sec": 0.0, "end_sec": 10.0, "count": 8, "flow_per_min": 48.0, ...}
  },
  "occupancy": {"mean": 0.043, "peak": 0.12, "unit": "ratio", "thresholds": [0.08, 0.18],
                 "seconds_above_low": 10.0, "method": "bbox-union-area-ratio",
                 "samples": [[0.0, 0.05], [0.04, 0.06], "..."]},
  "congestion": {
    "levels": {"smooth": 2, "slow": 1, "congested": 0},
    "labels": {"smooth": "畅通", "slow": "缓行", "congested": "拥堵"},
    "overall": "smooth", "overall_label": "畅通",
    "windows": [{"index": 0, "start_sec": 0.0, "end_sec": 10.0, "count": 8,
                  "flow_per_min": 48.0, "occupancy_mean": 0.062,
                  "level": "smooth", "level_label": "畅通"}]
  },
  "windows": [ ...同上... ],
  "artifacts": {"annotated_video": "...", "events_csv": "...", "windows_csv": "...", "summary_json": "..."}
}
```

- `by_line` 至少包含配置中每条线（即使为 0）；`by_class` 包含所有配置车型（即使为 0）。
- 分时窗口：`[k*window_sec, (k+1)*window_sec)`，最后一窗截断到视频结束；`flow_per_min = count * 60 / 实际窗口覆盖秒数`。
- 拥堵分级按窗口平均占用率：`< low` 畅通，`[low, high)` 缓行，`>= high` 拥堵；整体等级按全视频平均占用率。阈值是场景相关的启发式参数，报告中必须说明。
- `peak_window` 取 `count` 最大的窗口；并列取最早。

## 7. 流水线接口（`trafficlens/pipeline.py`，Lead）

```python
@dataclass
class RunResult:
    output_dir: str
    summary: dict
    events: list[dict]
    windows: list[dict]
    annotated_video: str | None
    events_csv: str | None
    windows_csv: str | None
    summary_json: str | None
    elapsed_sec: float
    @property
    def total(self) -> int: ...

def analyze_video(config: AnalysisConfig,
                  output_dir: str | Path | None = None,
                  progress_callback: Callable[[int, int], None] | None = None,
                  write_video: bool | None = None) -> RunResult: ...
```

- 最终实现采用 OpenCV 逐帧读取 + `YOLO(model).track(frame, persist=True, tracker=..., conf=..., iou=..., imgsz=..., device=..., classes=...)`（而 **不是** 上游示例常见的 `model.track(source=video, stream=True)` 生成器）。逐帧调用是为了精确控制帧号/时间戳、逐帧采集占用率、插入自定义标注和进度回调。
- 每帧从 `results[0].boxes` 取 `xyxy/conf/cls/id`；`id is None` 的未确认轨迹跳过；只保留配置的车型。
- 逐帧调用 `LineCrossingCounter.update` 与 `OccupancyMeter.update`；将事件与占用率写入结果。
- 用 `trafficlens.visualize.FrameAnnotator` 渲染标注视频；仅当该模块不可用时退回内置最小绘制。
- 标注视频用 `media.VideoWriter` 编码为 H.264/yuv420p（`imageio-ffmpeg` 的 libx264，`+faststart`）；若 ffmpeg 不可用则退回 OpenCV `mp4v`。
- 输出目录内文件：`annotated.mp4`、`events.csv`、`windows.csv`、`summary.json`、`config.yaml`（配置快照）；summary 的 `artifacts` 存**相对输出目录的文件名**，`RunResult` 中同时提供绝对路径。
- `progress_callback(processed, total)` 每帧调用，用于 Streamlit 进度条；未知总帧数时 total 传 0。
- `device` 支持 `cpu`、`cuda:0`/`0` 以及 `auto`（有 CUDA 则用 GPU，否则 CPU）；`summary.run.device` 记录解析后的实际设备。
- 模型/视频/配置路径解析：视频与权重优先按当前工作目录查找，找不到再回退项目根目录；输出目录相对当前工作目录。
- 额外新增 `trafficlens/media.py`（视频探测、视频写入、CSV/JSON 写出、事件/窗口扁平化）与 `trafficlens/cli.py`、`__main__.py`。

## 8. 可视化接口（`trafficlens/visualize.py`，app-dev）

```python
def preview_frame(frame, config: AnalysisConfig) -> np.ndarray:
    """在首帧上画计数线、ROI、图例，用于 UI 预览。"""

class FrameAnnotator:
    def __init__(self, width: int, height: int, config: AnalysisConfig): ...
    def draw(self, frame: np.ndarray, detections: Sequence[Detection],
             events: Sequence[CrossingEvent], *, frame_index: int, timestamp: float,
             fps: float, total: int, counts_by_class: dict[str, int],
             occupancy: float, crossed_track_ids: set[int] | None = None) -> np.ndarray:
        """返回 BGR 标注帧；不能原地修改输入。

        fps 为流水线实测的**处理帧率**（不是源视频帧率）；total/counts_by_class
        为累计值；events 仅包含当前帧新事件；occupancy 为 0..1 原始比例。
        """
```

`summary["occupancy"]["samples"]` 为 `[[t, ratio], ...]`，超长视频会降采样到 ≤5000 点，
供仪表盘绘制逐帧占用率曲线；`windows` 仍用于分时统计。

渲染要求（可用于演示）：
- 检测框按车型配色、圆角或清晰描边；标签 `car #12 0.86`（可用中文车型名 + 置信度）。
- 计数线高亮，带方向箭头和 `forward_label/backward_label`；ROI 半透明填充。
- 左上/右上 HUD：`TrafficLens`、时间、当前总计数、分车型计数、占用率、FPS；不遮挡主要车辆。
- 事件发生时短暂显示 `COUNT #track` 与车型；绘制最近轨迹尾迹（可选）。
- 字体使用 OpenCV 内置字体或项目内字体；中文若无法渲染，HUD 用英文标签 + 数字，README 说明。为避免缺字，演示画面 HUD 以英文为主、报告中文解释。检测类别标签可英文。

## 9. Streamlit 仪表盘（`app.py`，app-dev）

- 页面标题与视觉风格统一（深色/浅色均可，建议自定义 CSS，专业、简洁）。
- 侧边栏：
  - 数据源：内置演示视频 `data/demo/highway_demo.mp4` 或上传视频；
  - 模型（yolo11n / yolo11s）、置信度、imgsz、tracker（ByteTrack / BoT-SORT）；
  - 计数线端点（归一化，`st.slider` 或 number_input）；ROI 开关；分时窗口；
  - “开始分析”按钮。
- 主区：
  - 顶部 KPI（总计数、正向/反向、峰值流量、平均占用率、整体拥堵等级、处理耗时/FPS）；
  - 首帧预览（画线）；分析后显示标注视频；
  - 分时流量柱状图、车型分布、占用率折线、分时明细表；
  - 事件表；下载按钮（标注视频、CSV、JSON）；最近一次运行输出目录提示。
- `?autorun=1` 时自动使用内置演示视频和当前表单的默认参数运行一次（用于截图和演示），并存入 `st.session_state`。
- `outputs/dashboard/<timestamp>/` 保存每次运行结果。
- 必须能在无 GPU（cpu）下工作；分析时显示 `st.progress` 与状态文字。
- 不得在 import 时执行分析或启动长任务；`analyze_video` 只在按钮/自动运行时调用。

## 10. 评估（eval-qa）

- 演示片段：从 `assets/raw/pexels-854671.mp4` 截取 0–30 s，缩放到 1280×720，25 fps，H.264/MP4；输出 `data/demo/highway_demo.mp4`。保留来源与许可证说明 `data/demo/README.md`。
- 同一片段的兼容 1080p 版本可选（`data/demo/highway_demo_1080p.mp4`，不提交 Git 或放 LFS，评估用）。
- 人工真值：以虚构计数线为准，逐事件记录 `track/时段/车型/方向`；至少两人独立复核或一次标注+一次复核；保存 `docs/evaluation/ground_truth.csv` 与标注方法说明。
- 评估指标：总计数误差、绝对误差、相对误差、车型计数误差、漏计/多计事件列表、处理速度（fps）、端到端耗时。注意：跟踪 ID 与人工 ID 不必一致，按事件匹配。
- 消融：至少包括模型（yolo11n vs yolo11s）、置信度阈值（如 0.20/0.25/0.35）、跟踪器（bytetrack vs botsort），以及 imgsz（480/640）中的两组；记录配置、总计数、准确率、处理 fps。
- `scripts/evaluate.py` 调用 `analyze_video`，输出 `outputs/eval/<run>/metrics.json` 与 `docs/evaluation/results.csv`；图表可由 docs-writer 基于 CSV 绘制。
- 所有数值必须来自真实运行，不得编造；误差分析要指出漏计/多计的具体视频时间点。

## 11. 文档（docs-writer）

- `README.md`：项目简介、上游贡献/扩展点、功能、架构、快速开始、配置说明、CLI、仪表盘、评估摘要、演示、目录结构、局限、许可证与素材来源。
- `docs/experiment_report.md/.docx/.pdf`：中文实验报告，含摘要、引言、技术背景、系统设计、实现、实验（环境/数据/真值/指标/结果/消融/误差分析）、演示、总结、参考文献、附录。插图放 `docs/report_assets/`。
- 引用上游文档与论文，标注数据/素材许可证；报告中的功能描述必须与最终代码一致。
- 建议 8–15 页，结构清晰、图表齐全；DOCX 与 PDF 都要有（PDF 可由 LibreOffice 导出）。
- 报告需明确：这是课程/个人项目，非上游官方产品；说明 AGPL-3.0 与 Pexels License。

## 12. 关键时间与协作

- 任何阻塞/接口变更立即用 `send_message` 通知 Lead。
- 涉及重 CPU 任务（多次视频推理）相互协调，避免并行跑多个模型导致机器卡顿；评估由 eval-qa 统一排队。
- 提交信息使用 Conventional Commits（`feat:`, `fix:`, `docs:`, `test:`, `chore:`），作者信息由 Lead 配置。
- 交付前 Lead 做最终集成测试与仓库审查。
