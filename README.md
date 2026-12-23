<div align="center">

# TrafficLens

### 基于 Ultralytics YOLO 的视频车流智能计数与分析系统

**检测 · 跟踪 · 虚拟越线计数 · ROI 过滤 · 分时流量 · 2D 占用率 · 拥堵分级 · 证据导出 · Streamlit 仪表盘**

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4.254-0B1220)](https://github.com/ultralytics/ultralytics)
[![License](https://img.shields.io/badge/License-AGPL--3.0-12B8A6)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-161%20passed-2E9E5B)](#测试)

**GitHub 仓库：** <https://github.com/sensi000/trafficlens> ｜ **上游项目：** [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

**演示：** [完整演示视频](demo/trafficlens_walkthrough.mp4) · [标注视频](demo/annotated_demo.mp4) · [实验报告 PDF](docs/experiment_report.pdf) · [实验结果](docs/evaluation/results.csv)

</div>

![TrafficLens 仪表盘总览](demo/screenshots/dashboard_overview.png)

> TrafficLens 是在开源项目 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)（固定版本 `8.4.254`）之上完成的**功能扩展项目**，不是 Ultralytics 官方产品。上游负责通用检测与跟踪；本项目补齐了面向交通场景的计数语义、统计聚合、可视化、交互界面与可复现评估。

## 目录

- [项目简介](#项目简介)
- [核心结果](#核心结果)
- [相对上游项目的扩展](#相对上游项目的扩展)
- [功能特性](#功能特性)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [配置说明](#配置说明)
- [命令行用法](#命令行用法)
- [Streamlit 仪表盘](#streamlit-仪表盘)
- [输出产物](#输出产物)
- [实验与评估](#实验与评估)
- [运行演示](#运行演示)
- [项目结构](#项目结构)
- [局限与未来工作](#局限与未来工作)
- [许可、素材与引用](#许可素材与引用)

## 项目简介

固定机位视频中的车流统计是智能交通的基础任务。通用检测/跟踪框架能输出检测框和轨迹，却不会直接给出“多少辆车越过了哪条线、在哪个时间段、车型构成如何、道路有多拥挤”。TrafficLens 把通用感知结果转化为**可解释、可复核、可导出**的交通分析：

- 输入一段交通视频与一份 YAML 配置；
- 用 YOLO11 检测 `car` / `motorcycle` / `bus` / `truck` 四类车辆，用 ByteTrack（显式指定）维持轨迹 ID；
- 以检测框**底边中点**为车辆锚点，判断轨迹是否穿越配置的**有限线段**，并用多边形 ROI 收紧有效区域；
- 统计车型、方向、10 s 分时流量、峰值窗口、2D 检测框并集面积占用率代理与拥堵等级；
- 输出带 HUD 的标注视频、事件级 CSV、窗口级 CSV、汇总 JSON 与配置快照；
- 提供 CLI 与 Streamlit 仪表盘（上传视频、调参、运行、看图、下载一条龙）。

演示素材为 Pexels 视频 **#854671** 的 0–30 s 片段（1280×720，25 fps，750 帧，14 次人工确认的越线事件）。开发与实验环境为 **纯 CPU**（Intel Core i7-14700HX，`torch 2.6.0+cpu`），因此结果在普通笔记本上也可复现。

## 核心结果

主运行配置：`yolo11n.pt`、显式 `bytetrack.yaml`、`conf=0.25`、`imgsz=640`、CPU、`save_video=true`，30 s 演示片段。

| 指标 | 结果 |
|:---|:---|
| 人工真值 | 14 次越线事件，全部为 `car` |
| 系统计数 | **14**（`car` 13、`truck` 1） |
| 计数准确率（类别无关匹配） | **14 / 14 = 100%**，0 漏计、0 多计 |
| 严格类别匹配 | 13 / 14 = 92.86%（唯一错误：t≈16.65 s 的 Suzuki Vitara 被判为 `truck`） |
| 类别错误是否可修复 | **可**：`yolo11s` 在消融中取得 14/14 类别匹配、0 FP/FN |
| 处理帧率 / 耗时 | 4.63 fps / 161.878 s（含标注视频编码）；端到端 170.43 s |
| 同配置无视频（消融基线） | 7.56 fps / 99.195 s |
| 分时计数（0–10 / 10–20 / 20–30 s） | 8 / 3 / 3，与真值完全一致 |
| 平均 / 峰值流量 | 28.0 / 48.0 辆·min⁻¹（峰值窗口 0–10 s） |
| 2D 占用率代理 | 平均 12.51%，峰值 37.12% |
| 拥堵分级（6%/14% 阈值） | 窗口：拥堵 1、缓行 2、畅通 0；整体：缓行 |
| 单元测试 | **161 passed**（`pytest -q`，约 10 s） |

> 占用率是 **2D 检测框并集面积 ∩ ROI ÷ ROI 面积** 的代理指标，不是交通工程意义上的时间占有率；6%/14% 是场景相关的启发式阈值，详见[局限与未来工作](#局限与未来工作)。

## 相对上游项目的扩展

上游 [Ultralytics](https://github.com/ultralytics/ultralytics) 已提供 YOLO 检测、`model.track` 跟踪、通用结果绘制与训练/导出能力。本项目**不修改上游源码、不重新训练权重**，而是在其之上增加：

| 维度 | 上游 Ultralytics 8.4.254 | TrafficLens 的扩展 | 主要实现 |
|:---|:---|:---|:---|
| 计数语义 | 通用轨迹 ID | 有限线段越线、双向判定、最小命中帧数、单线去重、底边中点锚点 | `trafficlens/counter.py` |
| 道路区域 | 无计数 ROI 语义 | 多边形 ROI 同时约束越线事件与占用率分母 | `counter.py`、`analytics.py` |
| 交通统计 | 不提供 | 车型/方向/分时流量、峰值窗口、占用率代理、拥堵等级 | `analytics.py` |
| 结构化产物 | 通用结果、保存视频 | `events.csv`、`windows.csv`、`summary.json`、`config.yaml` | `pipeline.py`、`media.py` |
| 标注视频 | 通用 `result.plot()` | HUD、计数线方向箭头、ROI、轨迹尾迹、`COUNT` 高亮、`[C]` 已计数标记 | `visualize.py` |
| 交互界面 | 无本项目级界面 | Streamlit 仪表盘：KPI、三类图表、事件/窗口表、产物下载、`?autorun=1` | `app.py` |
| 评估与复现 | 无 | 人工真值、6 次评估运行（1 基线 + 5 单变量消融）、误差分析、单元测试、报告 | `scripts/evaluate.py`、`docs/evaluation/` |

> 上游 `8.4.254` 的默认 tracker 是 `ultralytics-tracker.yaml`；TrafficLens 在**所有运行中显式指定 `bytetrack.yaml`**，BoT-SORT 仅作为消融对照。

## 功能特性

- **检测与跟踪**：YOLO11n/s COCO 预训练权重，过滤四类道路车辆；显式 ByteTrack，支持 `botsort.yaml` 切换。
- **越线计数**：归一化坐标定义有限线段；二维叉积侧符号 + 精确线段求交；支持多线、双向（`forward`/`backward`）与方向标签。
- **稳健性约束**：最小命中帧数 `min_track_hits`（默认 3）、同一 `(track_id, line_name)` 只计一次 `count_once_per_line`、ROI 内交点才计数；首帧不计数，锚点恰在线上会等待离侧后再判定。
- **ROI 与占用率**：多边形 ROI 同时过滤计数并限定占用率掩膜范围；占用率用降采样掩膜上检测框并集计算，兼顾速度与确定性。
- **时间窗分析**：窗口长度可配；输出每窗计数、换算流量、平均占用率、拥堵等级；计算峰值窗口（并列取最早）。
- **证据链**：逐事件记录轨迹 ID、时间、车型、方向、置信度、命中帧数、越线像素/归一化坐标；标注视频为 H.264/yuv420p，可直接在浏览器播放。
- **交互与自动化**：CLI 支持配置覆盖、无视频模式、JSON 输出；Streamlit 支持内置视频/上传视频、模型/阈值/线端点/ROI 调整、图表、下载 ZIP；支持 `?autorun=1` 复现演示。
- **工程化**：YAML 校验、路径回退、ffmpeg 缺失时回退 OpenCV `mp4v`、可视化模块缺失时回退最小绘制器、Shell 外的 Windows UTF-8 处理、模型下载 SHA-256 校验脚本、GitHub Actions 单测。

## 系统架构

![系统总体架构与数据流](docs/report_assets/fig_architecture.png)

- **逐帧解码**：OpenCV 读取帧，显式控制帧号/时间戳/进度/占用率采样；未采用上游 `model.track(source=video, stream=True)` 生成器（控制粒度不足）。
- **检测/跟踪**：`model.track(frame, persist=True, tracker=..., classes=..., conf=..., imgsz=...)`，每帧从 `boxes.id` 取轨迹 ID。
- **双路分析**：`LineCrossingCounter` 负责事件；`OccupancyMeter` 负责逐帧占用率；`analytics` 再做时间窗聚合与汇总。
- **渲染与写出**：`FrameAnnotator` 画 HUD/框/尾迹/事件；`media.VideoWriter` 用 `imageio-ffmpeg` 的 libx264 编码；CSV/JSON 由 `media` 写出。
- **消费端**：CLI、Streamlit、评估脚本复用同一个 `analyze_video` 入口。

更详细的设计见 [`docs/design.md`](docs/design.md)；算法公式与实现细节见实验报告第 4 节。

## 快速开始

### 环境

- 已验证：Windows 11 + Python 3.10.11，纯 CPU；Linux/macOS 上等价命令可用。
- 依赖：`ultralytics==8.4.254`、`streamlit==1.65.0`、`imageio-ffmpeg`、`lap`、`opencv-python` 等（见 [`requirements.txt`](requirements.txt)）。
- 不要求 GPU；如有 CUDA，可自行安装对应 PyTorch 后用 `--device cuda:0`（本仓库实验为 CPU）。
- 本机第一次运行 ByteTrack 时 `lap` 未安装会触发 Ultralytics 自动安装；`requirements.txt` 已显式包含 `lap`。

### 安装与运行

```powershell
# 1) 进入项目根目录
cd E:\bulefish\TrafficLens

# 2) 创建并激活虚拟环境（本地已有 .venv 可跳过）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3) 安装依赖
python -m pip install -r requirements.txt

# 4) 下载权重（不随仓库提交；脚本先走 HF 镜像，再回退 GitHub Release，并校验 SHA-256）
python scripts\download_models.py

# 5) 检查环境
python -m trafficlens info
```

`scripts/download_models.py` 默认下载 `yolo11n.pt` 与 `yolo11s.pt`（约 24 MB）；也可只下 `--models yolo11n.pt`。若需要从原始 60 s Pexels 视频重新生成演示片段，加 `--source-video` 后再运行 `python scripts\prepare_demo.py`。

### 一键运行主实验

```powershell
python -m trafficlens analyze -c configs\highway_demo.yaml
```

在纯 CPU（i7-14700HX）上约需 2.5–3 分钟，输出在 `outputs/demo/`；仓库的 `demo/results/` 与 `demo/annotated_demo.mp4` 是本次主运行的归档。运行日志见 [`demo/run_log.txt`](demo/run_log.txt)。

### 启动仪表盘

```powershell
.\.venv\Scripts\streamlit.exe run app.py
# 浏览器打开 http://localhost:8501
# 自动运行内置演示：http://localhost:8501/?autorun=1
```

### 测试

```powershell
python -m pytest -q
# 161 passed
```

### 运行评估与消融（可选，耗时约 15–20 分钟 CPU）

```powershell
python scripts\evaluate.py --all
```

结果写入 `docs/evaluation/`，原始运行产物在 `outputs/eval/`。

## 配置说明

主配置：[`configs/highway_demo.yaml`](configs/highway_demo.yaml)。所有线与 ROI 使用**归一化坐标** `(x, y)`（左上为原点），因此同一配置可复用于 720p 与 1080p。

```yaml
source: data/demo/highway_demo.mp4
model: yolo11n.pt
tracker: bytetrack.yaml
conf: 0.25
iou: 0.5
imgsz: 640
device: cpu
classes: [car, motorcycle, bus, truck]
class_labels:
  car: 小汽车
  motorcycle: 摩托车
  bus: 客车
  truck: 货车
counting:
  lines:
    - name: mainline
      start: [0.18, 0.82]
      end: [1.00, 0.76]
      forward_label: 驶近
      backward_label: 驶离
  polygons:
    - name: carriageway
      points: [[0.20, 0.32], [0.65, 0.32], [1.00, 0.62],
               [1.00, 1.00], [0.25, 1.00], [0.20, 0.80]]
  use_roi: true
  min_track_hits: 3
  count_once_per_line: true
analytics:
  flow_window_sec: 10.0
  occupancy_thresholds: [0.06, 0.14]   # 畅通 / 缓行 / 拥堵
  occupancy_scale: 0.25
output:
  dir: outputs/demo
  save_video: true
  save_events: true
  save_summary: true
  save_windows: true
  show_trails: true
  show_roi: true
```

| 字段 | 说明 |
|:---|:---|
| `source` / `model` / `tracker` | 视频、权重、跟踪器 YAML；视频/权重先按当前目录查找，再回退项目根目录 |
| `conf` / `iou` / `imgsz` | 检测置信度、NMS IoU、推理尺寸（`conf` 改变会影响召回与类别稳定，见消融） |
| `device` | `cpu`、`cuda:0`/`0` 或 `auto`（有 CUDA 用 GPU，否则 CPU；汇总记录解析后的实际设备） |
| `classes` / `class_labels` | 参与检测与统计的车型名称及中文标签；名称必须存在于模型 `names` |
| `counting.lines` | 可多条；每条有 `name`、`start`/`end`、`forward_label`/`backward_label` |
| `counting.polygons` / `use_roi` | 多边形 ROI；启用后越线交点与占用率只统计 ROI 内 |
| `min_track_hits` | 轨迹至少被观测多少帧后才允许计数（默认 3） |
| `count_once_per_line` | 同一轨迹对同一条线只计一次，避免抖动/倒车重复计数 |
| `flow_window_sec` | 分时窗口长度；最后一窗按实际覆盖秒数换算流量 |
| `occupancy_thresholds` | `[low, high]`：`<low` 畅通、`[low, high)` 缓行、`>=high` 拥堵；同时给出全片整体等级 |
| `occupancy_scale` | 占用率掩膜相对原图的缩放（默认 0.25，越小越快） |
| `save_*` / `show_trails` / `show_roi` | 产物写出与标注显示开关 |

方向约定：`side = cross(end - start, point - start)`；轨迹从负侧到正侧记为 `forward`（使用 `forward_label`），从正侧到负侧记为 `backward`（使用 `backward_label`）。事件记录的是**越线交点**，不是整帧框中心。

## 命令行用法

```powershell
# 主实验
python -m trafficlens analyze -c configs\highway_demo.yaml

# 覆盖输入/输出/模型/设备；跳过标注视频（更快，用于批量评估）
python -m trafficlens analyze -c configs\highway_demo.yaml `
  -s data\demo\highway_demo.mp4 -o outputs\my_run `
  --model yolo11s.pt --device cpu --no-video

# 降低置信度、增大推理尺寸
python -m trafficlens analyze -c configs\highway_demo.yaml --conf 0.15 --imgsz 720

# 终端追加完整 JSON（含 occupancy.samples）
python -m trafficlens analyze -c configs\highway_demo.yaml --json

# 检查环境/权重/演示片段
python -m trafficlens info
```

`analyze` 支持 `--config`、`--source`、`--output`、`--model`、`--tracker`、`--conf`、`--iou`、`--imgsz`、`--device`、`--no-video`、`--json`、`--quiet`、`--debug`。成功时退出码 0，参数/文件/运行错误时退出码 1 并打印原因。

## Streamlit 仪表盘

![Streamlit 仪表盘首屏](demo/screenshots/dashboard_landing.png)

- 侧边栏：内置演示/上传视频、模型（YOLO11n/s）、置信度、跟踪器（ByteTrack/BoT-SORT）、推理尺寸、分时窗口、计数线端点、ROI/轨迹开关、推理设备（自动/CPU）、运行按钮。
- 结果区：总计数、正向/反向、峰值流量、平均占用率、整体拥堵等级、处理帧率/耗时；标注视频；分时流量、车型分布、占用率曲线；分时明细与事件表；视频/CSV/JSON/ZIP 下载。
- `?autorun=1` 会用内置视频与默认参数自动运行一次（截图与演示用）；上传视频会保存到 `outputs/dashboard/uploads/`，每次运行输出到 `outputs/dashboard/<时间戳>/`。
- 分析是同步执行的（约 2–3 分钟 CPU）；界面会显示进度与阶段提示。无需在 import 时加载模型。
- 截图：[首屏](demo/screenshots/dashboard_landing.png)、[运行中](demo/screenshots/dashboard_running.png)、[KPI 与视频](demo/screenshots/dashboard_overview.png)、[图表](demo/screenshots/dashboard_charts.png)、[事件与导出](demo/screenshots/dashboard_events.png)。

> 说明：截图中的仪表盘自动运行与 CLI 主运行使用同一配置，计数/占用率结果完全一致；自动运行耗时 131.14 s（5.72 fps），CLI 主运行（含标注视频写出）为 161.878 s（4.63 fps），差异来自 CPU 负载与运行时机。性能对比以消融中关闭视频的串行基线（7.56 fps）为准。

## 输出产物

每次 `analyze` 在输出目录写出：

| 文件 | 内容 |
|:---|:---|
| `annotated.mp4` | 标注视频（H.264/yuv420p，`+faststart`；若 ffmpeg 不可用则回退 OpenCV `mp4v`）；HUD 显示时间、总计数、分车型计数、占用率、拥堵状态、处理 FPS；框带轨迹 ID/置信度/`[C]`；事件高亮 `COUNT #id` |
| `events.csv` | 事件级证据（UTF-8-SIG，17 列）：`track_id, class_name, confidence, line_name, direction, direction_label, frame_index, timestamp, point_x, point_y, point_norm_x, point_norm_y, x1, y1, x2, y2, hits` |
| `windows.csv` | 分时窗口：`index, start_sec, end_sec, count, flow_per_min, occupancy_mean, level, level_label` |
| `summary.json` | 汇总：`schema_version`、`video`、`run`、`counting`、`counts`（总计/车型/方向/逐线/车型×方向）、`flow`（平均/峰值/峰值窗口）、`occupancy`（均值/峰值/阈值/方法/逐帧采样 `samples`）、`congestion`（等级计数/整体/窗口）、`windows`、`artifacts`（相对输出目录的文件名） |
| `config.yaml` | 本次运行的配置快照 |

`summary["run"]` 记录模型、跟踪器、conf/iou/imgsz、解析后的 device、处理耗时/帧率、处理帧数、标注器实现、torch/ultralytics 版本与时间戳；`video` 记录路径、分辨率、帧率、帧数与时长。`artifacts` 为相对文件名，`RunResult` 另提供绝对路径，便于程序调用。

## 实验与评估

- 数据：Pexels #854671 的 0–30 s，1280×720，25 fps，750 帧；14 个人工真值越线事件，全部为 `car`。真值在查看流水线结果前独立标注，再通过逐帧复核修正时间；匹配容差 2.0 s，另报告 0.6 s 严窗结果。详见 [`docs/evaluation/README.md`](docs/evaluation/README.md) 与 [`ground_truth.csv`](docs/evaluation/ground_truth.csv)。
- 评估：类别无关匹配（计数正确性）与严格类别匹配（分类正确性）；事件级精确率/召回率/F1；同时报告处理耗时/FPS。实现见 [`scripts/evaluate.py`](scripts/evaluate.py)。
- 6 次评估运行 = 1 基线 + 5 个单变量变体，均在 CPU、`save_video=false`、同一片段/线/ROI 下串行执行：

| 运行 | 变体 | 模型 | conf | 跟踪器 | imgsz | 计数（预测/GT） | 严格类别一致 | 处理 fps | 处理耗时 |
|:---|:---|:---|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| 基线 | — | yolo11n | 0.25 | ByteTrack | 640 | 14/14 | 13/14 | 7.56 | 99.195 s |
| 模型 | yolo11s | yolo11n→s | 0.25 | ByteTrack | 640 | 14/14 | **14/14** | 4.64 | 161.804 s |
| 置信度↓ | conf 0.15 | yolo11n | 0.15 | ByteTrack | 640 | 14/14 | 13/14 | 6.65 | 112.828 s |
| 置信度↑ | conf 0.40 | yolo11n | 0.40 | ByteTrack | 640 | 14/14 | 12/14 | 7.13 | 105.262 s |
| 跟踪器 | BoT-SORT | yolo11n | 0.25 | BoT-SORT | 640 | 14/14 | 13/14 | 6.01 | 124.842 s |
| 推理尺寸 | imgsz 480 | yolo11n | 0.25 | ByteTrack | 480 | 14/14 | **14/14** | 9.95 | 75.386 s |
| 参考 | 含标注视频 | yolo11n | 0.25 | ByteTrack | 640 | 14/14 | 13/14 | 4.63 | 161.878 s |

所有运行计数均为 14/14（100%）。`yolo11s` 修正了 Suzuki 的类别错误，但速度约为基线的 0.61×；`imgsz 480` 同时取得 14/14 类别一致与最高速度（9.95 fps，约 1.32× 基线），说明该片段上适当降低输入尺寸可在保持计数的同时提高吞吐并稳定类别；`conf 0.40` 反而新增 gt09（Volvo XC90）被误判为 `truck`，类别一致降至 12/14；BoT-SORT 与 ByteTrack 计数/类别一致，但本次 CPU 运行慢约 20%。这些结论受单片段样本限制。完整表与逐事件误差见 [`docs/evaluation/`](docs/evaluation/)。

- 误差分析：主运行的唯一错误是 t≈16.65 s 的紫红色 Suzuki Vitara 被 yolo11n 判为 `truck`（t=16.36 s，0.527）；**yolo11s 修正了该错误**（14/14 类别匹配、0 FP/FN），但速度由 7.56 fps 降至 4.64 fps。计数仍为 14，类别无关匹配不受影响。`imgsz 480` 同样取得 14/14 类别匹配；`conf 0.40` 则把 gt09（Volvo XC90）也判成 `truck`，说明更高的置信度阈值并不必然改善类别一致性。
- 主运行的类别错误与窗口、占用率细节见实验报告第 5 节；逐事件匹配表也见该节。
- 指标局限：单片段、14 个事件、无轨迹级真值，因此不计算 MOTA/IDF1；无速度真值，不评估速度；结果不外推到夜间、雨雪、严重遮挡、多摄像头等场景。

## 运行演示

| 交付物 | 路径 |
|:---|:---|
| 完整演示视频（约 1 分钟，静音，1600×900：标题 + 30 s 标注视频 + 仪表盘 + CLI + 结果） | [`demo/trafficlens_walkthrough.mp4`](demo/trafficlens_walkthrough.mp4) |
| 30 s 原始标注视频（H.264，1280×720） | [`demo/annotated_demo.mp4`](demo/annotated_demo.mp4) |
| 主运行日志 | [`demo/run_log.txt`](demo/run_log.txt) |
| 主运行结果（summary/events/windows/config） | [`demo/results/`](demo/results/) |
| 仪表盘与标注截图 | [`demo/screenshots/`](demo/screenshots/) |
| 上游基线（官方 `bus.jpg` 示例） | [`demo/baseline/baseline_bus_prediction.jpg`](demo/baseline/baseline_bus_prediction.jpg) / [`baseline_command.txt`](demo/baseline/baseline_command.txt) |
| 实验报告 | [`docs/experiment_report.pdf`](docs/experiment_report.pdf) · [`docs/experiment_report.docx`](docs/experiment_report.docx) · [`docs/experiment_report.md`](docs/experiment_report.md) |
| 评估结果 | [`docs/evaluation/results.csv`](docs/evaluation/results.csv) · [`ablation.csv`](docs/evaluation/ablation.csv) · [`errors.csv`](docs/evaluation/errors.csv) · [`metrics.json`](docs/evaluation/metrics.json) |

上游基线验证命令：`yolo predict model=yolo11n.pt source=https://ultralytics.com/images/bus.jpg imgsz=640 conf=0.25 device=cpu project=runs/baseline name=bus`，结果为 4 persons + 1 bus，推理 223.1 ms；归档见 `demo/baseline/`。

## 项目结构

```text
TrafficLens/
├─ trafficlens/
│  ├─ config.py          # dataclass 配置、YAML 加载/校验/序列化
│  ├─ counter.py         # 锚点、有限线段、叉积、ROI、事件、LineCrossingCounter
│  ├─ analytics.py       # OccupancyMeter、分时窗口、汇总 schema、拥堵分级
│  ├─ pipeline.py        # YOLO.track 逐帧编排、标注、产物写出
│  ├─ media.py           # 视频探测、H.264 写出、CSV/JSON 序列化
│  ├─ visualize.py       # 首帧预览 + 逐帧 FrameAnnotator（HUD/框/尾迹/事件）
│  └─ cli.py / __main__.py / __init__.py
├─ app.py                # Streamlit 仪表盘入口（`streamlit run app.py`）
├─ configs/
│  ├─ highway_demo.yaml  # 主配置
│  └─ eval/              # 6 个评估配置（baseline、yolo11s、conf_0.15/0.40、botsort、imgsz_480）
├─ scripts/
│  ├─ download_models.py # 权重/原始视频下载与 SHA-256 校验
│  ├─ prepare_demo.py    # 从原始 60 s 视频生成 30 s 演示片段与校验
│  ├─ evaluate.py        # 人工真值匹配、指标、消融、错误清单
│  ├─ build_demo_reel.py # 生成演示视频（标题/标注/截图/CLI/结果）
│  └─ capture_dashboard.py # Playwright 自动截图/上传冒烟
├─ data/demo/            # 演示片段（仓库已提交）+ 来源与规格说明
├─ demo/                 # 标注视频、主运行结果、日志、截图、基线、SHA256
├─ docs/
│  ├─ design.md          # 设计与协作契约（接口、schema、行为）
│  ├─ upstream_notes.md  # 上游文档阅读与事实核验（真实 URL/版本）
│  ├─ evaluation/        # 真值、评估说明、结果表、错误清单
│  ├─ report_assets/     # 报告图（架构、计数几何、模块、评估）
│  └─ experiment_report.md / .docx / .pdf
├─ tests/                # 161 个单元/轻量集成测试
├─ requirements.txt, pyproject.toml, LICENSE, NOTICE
└─ .github/workflows/tests.yml
```

> 说明：Streamlit 入口是根目录的 `app.py`；`trafficlens/` 内不重复放置。上面的树以实际提交文件为准。

## 局限与未来工作

**局限**

- 评估只基于一段 30 s Pexels 视频和 14 个人工事件，且全部为 `car`；样本量小、场景单一，计数 100% 不能外推为所有场景的召回率。
- 占用率是 2D 检测框并集面积代理，受透视、框松紧、车型大小影响；拥堵阈值是启发式参数，未做交通工程标定。
- 唯一类别错误（紧凑型 SUV → `truck`）说明 COCO 的 car/truck 语义边界与单帧分类抖动；`yolo11s` 可修复但速度更低。
- 未实现速度估计（需要相机标定/单应性）、车道级流量、多摄像头融合、实时流式处理；未使用 GPU、未做跨场景泛化与轨迹级 MOT 指标。
- 真值为人工单次标注 + 复核，无第二标注者一致性统计；GT 时间不确定度约 ±0.2–0.3 s。

**未来工作**

1. 引入相机标定/单应性与车道几何，实现速度、车道级流量与更接近交通工程定义的时空占有率。
2. 用实例分割/多边形占用替代 2D 框代理，并在多段视频与公开基准（如 UA-DETRAC、MOT17）上评估泛化。
3. 针对 car/truck/SUV 边界做帧间类别投票、轨迹级类别累积或轻量微调，补充摩托车/客车/货车样本。
4. 支持 GPU/多线程、增量流式处理与多路视频，补充轨迹级指标（MOTA/IDF1/HOTA）与不确定性估计。

## 许可、素材与引用

- **代码许可**：本项目以 **GNU AGPL-3.0** 发布（见 [`LICENSE`](LICENSE)），因为使用了 AGPL-3.0 的 Ultralytics 与 YOLO11 权重。若需闭源商业使用，请联系 Ultralytics 获取 Enterprise License。本项目不是 Ultralytics 官方产品。
- **上游**：[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（固定 `8.4.254`）；其默认 tracker 为 `ultralytics-tracker.yaml`，本项目显式使用 `bytetrack.yaml`。上游文档/论文核验记录见 [`docs/upstream_notes.md`](docs/upstream_notes.md)。
- **模型权重**：`yolo11n.pt`、`yolo11s.pt` 为 Ultralytics COCO 预训练权重，**不随仓库提交**；请用 `scripts/download_models.py` 按 SHA-256 下载。
- **演示素材**：Pexels 视频 **#854671**（<https://www.pexels.com/video/854671/>）的 0–30 s 片段，按 [Pexels License](https://www.pexels.com/license/) 使用（可免费使用/修改，不得转售原片或暗示背书）；不属于 AGPL 覆盖范围。作者/标题因页面 403 未能可靠取得，以视频 ID 标识。详见 [`data/demo/README.md`](data/demo/README.md) 与 [`NOTICE`](NOTICE)。
- **环境**：Python 3.10.11、Ultralytics 8.4.254、PyTorch 2.6.0+cpu、OpenCV 5.0.0、Streamlit 1.65.0、imageio-ffmpeg 0.8.2、pytest 9.2.0；i7-14700HX，CPU-only，无 GPU 运行。
- **引用**：YOLO (Redmon et al., CVPR 2016)、YOLOv8/YOLO11 (Ultralytics, 2023/2024)、ByteTrack (Zhang et al., ECCV 2022)、BoT-SORT (Aharon et al., 2022) 等完整条目见实验报告“参考文献”。Ultralytics 明确未为 YOLOv8/YOLO11 发表正式论文，本项目按官方软件/文档条目引用，不虚构论文信息。

---

<div align="center">

**TrafficLens** · 课程/个人项目 · 2026-12-23

如果这个项目对你有帮助，欢迎在 GitHub 上 star ⭐；也欢迎提交 issue 讨论计数线/阈值/车型混淆等场景问题。

</div>
