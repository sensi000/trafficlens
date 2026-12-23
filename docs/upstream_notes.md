# 上游项目与相关工作资料笔记（docs-writer）

> 访问/核验日期：2026-12-23（Asia/Shanghai）  
> 用途：为 `README.md` 与 `docs/experiment_report.md` 提供可核查的事实、URL 与引用。  
> 原则：只记录实际抓取或在本机验证过的内容；抓取失败或无法核实的条目明确标注。

## 1. 上游项目身份

| 项目 | 内容 |
|---|---|
| 名称 | Ultralytics YOLO（`ultralytics/ultralytics`） |
| 仓库 | https://github.com/ultralytics/ultralytics |
| 文档 | https://docs.ultralytics.com |
| 本机固定版本 | `ultralytics==8.4.254`（`pip` 元数据：License `AGPL-3.0`，Requires-Python `>=3.8`） |
| 许可证 | GNU Affero General Public License v3.0（AGPL-3.0）；另提供商业 Enterprise License |
| 权重来源 | `yolo11n.pt`、`yolo11s.pt`（COCO 预训练，Ultralytics 发布） |
| 上游定位 | 提供检测、分割、分类、姿态、OBB、跟踪、训练/验证/预测/导出、CLI 与 Python API、Streamlit/平台等通用能力 |

### 1.1 已抓取的官方页面（按固定版本 tag 抓取，便于复现）

| 页面 | 精确 URL | 抓取结果 |
|---|---|---|
| README（v8.4.254） | https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.254/README.md | 成功 |
| LICENSE（v8.4.254） | https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.254/LICENSE | 成功（AGPL-3.0 全文） |
| YOLO11 模型文档（v8.4.254） | https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.254/docs/en/models/yolo11.md | 成功 |
| YOLOv8 模型文档（v8.4.254） | https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.254/docs/en/models/yolov8.md | 成功 |
| Track 模式文档（v8.4.254） | https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.254/docs/en/modes/track.md | 成功 |
| 配置参考（v8.4.254） | https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.254/docs/en/usage/cfg.md | 成功 |
| 在线 Predict 模式文档 | https://docs.ultralytics.com/modes/predict/ | 成功（页面为当前线上版，含 YOLO26 示例） |
| 在线 Track 模式文档 | https://docs.ultralytics.com/modes/track/ | 成功（页面为当前线上版） |
| 在线 YOLO11 文档 | https://docs.ultralytics.com/models/yolo11/ | 成功（页面为当前线上版） |
| 官方许可说明页 | https://www.ultralytics.com/license | 成功 |
| GitHub 仓库主页 | https://github.com/ultralytics/ultralytics | 成功（页面内容截断，但可确认主页结构） |

说明：v8.4.254 是 2026 年的版本，其文档/README 已宣传 YOLO26、YOLO27（预览）以及新的默认跟踪器；本项目仍按设计固定使用 YOLO11 权重与 ByteTrack，报告中按“我们使用的版本与配置”表述，不把新版本默认行为写成项目事实。

### 1.2 上游提供的关键能力（与本项目相关）

- 检测：`YOLO("yolo11n.pt")` 载入 COCO 80 类预训练权重，`model.predict(...)` / `model(...)` 返回 `Results`。
- 跟踪：`model.track(...)` 将检测器与跟踪器组合，支持 `bytetrack.yaml`、`botsort.yaml` 以及 8.4.x 新增的 `ultralytics-tracker.yaml`、`ocsort.yaml`、`deepocsort.yaml`、`fasttrack.yaml`、`tracktrack.yaml`。
- 跟踪配置：`conf`、`iou`、`imgsz`、`device`、`classes`、`tracker`、`persist`、`stream`、`save` 等；默认值在 `ultralytics/cfg/default.yaml`。
- 结果访问：`results[0].boxes` 提供 `.xyxy`、`.conf`、`.cls`、`.id`；`.id` 在未分配轨迹时为 `None`（无跟踪 ID 的帧）。
- 数据与训练生态：COCO 预训练（80 类，含 `car`、`motorcycle`、`bus`、`truck`），可继续微调；本项目未训练/微调，仅推理。
- 权重自动下载：首次使用时从 GitHub Releases 拉取；本环境 GitHub 下载很慢，改用 Hugging Face 镜像（见第 4 节）。
- 社区/商业许可：AGPL-3.0 或 Enterprise License；AGPL-3.0 要求衍生作品整体以 AGPL-3.0 开源。

### 1.3 本机验证的上游默认值（`ultralytics 8.4.254`）

- `cfg/default.yaml`：`tracker: ultralytics-tracker.yaml`（**不是 ByteTrack**）、`imgsz: 640`、`save: True`。
- `Model.track` 签名：`track(source=None, stream=False, persist=False, **kwargs)`。
- `bytetrack.yaml`（内置）参数：`track_high_thresh: 0.25`、`track_low_thresh: 0.1`、`new_track_thresh: 0.25`、`track_buffer: 30`、`match_thresh: 0.8`、`fuse_score: True`。
- `botsort.yaml`（内置）除共享参数外：`gmc_method: sparseOptFlow`、`proximity_thresh: 0.5`、`appearance_thresh: 0.8`、`with_reid: False`、`model: auto`。
- 结论：**TrafficLens 必须显式指定 `bytetrack.yaml`**（消融中同时使用 `botsort.yaml`）；不能写成“上游默认 ByteTrack”。报告统一表述为：“TrafficLens 显式指定 `bytetrack.yaml`（上游 8.4.254 的默认 tracker 为 `ultralytics-tracker.yaml`）”。

## 2. TrafficLens 实际使用的上游 API（以最终代码为准）

`trafficlens/pipeline.py`（Lead 维护）中的调用链：

```python
from ultralytics import YOLO

model = YOLO(model_path)                      # 本地 yolo11n.pt / yolo11s.pt
name_by_id = model.names                      # COCO 类别映射
class_ids = [id_by_name[name] for name in config.classes]   # car/motorcycle/bus/truck

results = model.track(
    frame,                                    # 逐帧 BGR ndarray（由 OpenCV 解码）
    persist=True,                             # 跨帧保留跟踪状态
    tracker=tracker,                          # 显式 "bytetrack.yaml" 或 "botsort.yaml"
    classes=class_ids,
    conf=config.conf,
    iou=config.iou,
    imgsz=config.imgsz,
    device=device,                            # 本机为 "cpu"
    verbose=False,
)
boxes = results[0].boxes
ids = boxes.id                                # 未确认轨迹时可能为 None
xyxy = boxes.xyxy.cpu().numpy()
confs = boxes.conf.cpu().numpy()
clss = boxes.cls.cpu().numpy()
```

- 使用 `boxes.id is None` 判断“本帧没有已分配 ID 的轨迹”，跳过未确认检测。
- 跟踪器状态由 `persist=True` 在同一 `YOLO` 实例内跨帧维护；本项目一个视频使用一个模型实例。
- 流水线**没有**使用 `model.track(source=video, stream=True)` 生成器：它用 OpenCV 逐帧读取，以便精确控制帧号、时间戳、占用率逐帧采样、标注绘制、进度回调与产物写出（详见最终代码）。这是与 `docs/design.md` 早期接口描述的一个实现差异，正式报告按最终代码描述。
- 未使用上游的 train/val/export、分割/姿态/OBB、Solutions、Platform、ReID；未修改上游源码，未重新训练权重。
- 基线实验使用上游 CLI：`yolo predict model=yolo11n.pt source=https://ultralytics.com/images/bus.jpg imgsz=640 conf=0.25 device=cpu project=runs/baseline name=bus`，输出 “640x480 4 persons, 1 bus (223.1 ms inference)”，见 `demo/baseline/baseline_command.txt` 与 `demo/baseline/baseline_bus_prediction.jpg`。

## 3. 跟踪器与相关工作（已核验的文献信息）

| 主题 | 文献 | 核验信息 |
|---|---|---|
| YOLO 原始论文 | REDMON J, DIVVALA S, GIRSHICK R, FARHADI A. You Only Look Once: Unified, Real-Time Object Detection[C]//CVPR 2016. | IEEE, 2016: 779–788. DOI: 10.1109/CVPR.2016.91；arXiv:1506.02640 |
| YOLOv8 | JOCHER G, CHAURASIA A, QIU J. Ultralytics YOLOv8[CP/OL]. 2023. | 官方 BibTeX（v8.4.254 文档），https://github.com/ultralytics/ultralytics；官方明确未发表正式论文 |
| YOLO11 | JOCHER G, QIU J. Ultralytics YOLO11[CP/OL]. 2024. | 官方 BibTeX（v8.4.254 文档），https://github.com/ultralytics/ultralytics；官方明确未发表正式论文 |
| YOLO11 架构综述（第三方） | KHANAM R, HUSSAIN M. YOLOv11: An Overview of the Key Architectural Enhancements[EB/OL]. arXiv:2410.17725, 2024. | arXiv 摘要（2024-10-23）：C3k2、SPPF、C2PSA 等；标题用 “YOLOv11”，Ultralytics 官方命名为 “YOLO11” |
| ByteTrack | ZHANG Y, SUN P, JIANG Y, et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box[C]//ECCV 2022. | Springer LNCS，2022: 1–21. DOI: 10.1007/978-3-031-20047-2_1；arXiv:2110.06864；MOT17 test：80.3 MOTA / 77.3 IDF1 / 63.1 HOTA |
| BoT-SORT | AHARON N, ORFAIG R, BOBROVSKY B-Z. BoT-SORT: Robust Associations Multi-Pedestrian Tracking[EB/OL]. arXiv:2206.14651, 2022. | arXiv 摘要（2022-06-29；v2 2022-07-07）：ByteTrack + 相机运动补偿 + 可选 ReID；MOT17：80.5 MOTA / 80.2 IDF1 / 65.0 HOTA |
| 跟踪评测（CLEAR MOT） | BERNARDIN K, STIEFELHAGEN R. Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics[J]. EURASIP Journal on Image and Video Processing, 2008, 2008: 1–10. | DOI: 10.1155/2008/246309（Crossref 核验） |
| MOT 评测基准 | MILAN A, LEAL-TAIXÉ L, REID I, ROTH S, SCHINDLER K. MOT16: A Benchmark for Multi-Object Tracking[EB/OL]. arXiv:1603.00831, 2016. | arXiv 摘要核验 |
| 车辆检测/跟踪基准 | WEN L, DU D, CAI Z, et al. UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking[EB/OL]. arXiv:1511.04136, 2015（v4 2020；CVIU 接收）. | arXiv 摘要核验；100 段真实交通视频、14 万+帧 |
| COCO 数据集 | LIN T-Y, MAIRE M, BELONGIE S, et al. Microsoft COCO: Common Objects in Context[C]//ECCV 2014. | 2014: 740–755. DOI: 10.1007/978-3-319-10602-1_48（经 ByteTrack 参考文献与公开信息核对） |
| SORT | BEWLEY A, GE Z, OTT L, RAMOS F, UPCROFT B. Simple Online and Realtime Tracking[C]//ICIP 2016. | IEEE, 2016: 3464–3468. DOI: 10.1109/ICIP.2016.7533003 |
| DeepSORT | WOJKE N, BEWLEY A, PAULUS D. Simple Online and Realtime Tracking with a Deep Association Metric[C]//ICIP 2017. | IEEE, 2017: 3645–3649. DOI: 10.1109/ICIP.2017.8296962 |

说明：

- 上述 DOI 均通过 Crossref API 或 arXiv 摘要页核对；SORT/DeepSORT/COCO 条目经 ByteTrack 的正式参考文献列表交叉核对。
- 项目**没有**重新实现 ByteTrack/BoT-SORT，也没有在 MOT17 等基准上训练或评测；引用其论文仅用于技术背景。本项目的评估是“单段真实高速视频 + 人工事件真值”的端到端计数评估，不用 MOTA/IDF1 等跟踪指标，报告中需明确区分。
- YOLO11/YOLOv8 官方明确说明没有正式论文，因此应引用官方软件条目与文档，而不是虚构论文。

## 4. 环境与数据事实（本机实测）

### 4.1 运行环境

| 项 | 值 | 来源 |
|---|---|---|
| 操作系统 | Windows 11 家庭版 中文版（10.0.26300，64 位） | `Win32_OperatingSystem` |
| CPU | Intel Core i7-14700HX，20 核 / 28 逻辑处理器，标称 2.10 GHz | `Win32_Processor` |
| 内存 | 约 15.7 GB | `Win32_ComputerSystem` |
| GPU | 无可用 CUDA（`torch.cuda.is_available()` 为 False） | torch |
| Python | 3.10.11（64 位） | `.venv\Scripts\python.exe` |
| ultralytics | 8.4.254 | 包元数据 |
| torch | 2.6.0+cpu | 包元数据 |
| OpenCV | 5.0.0 | 包元数据 |
| Streamlit | 1.65.0 | 包元数据 |
| NumPy | 2.2.6 | 包元数据 |
| matplotlib | 3.10.9 | 包元数据 |
| 中文绘图字体 | Microsoft YaHei、SimHei、Noto Sans SC、DengXian 等可用 | matplotlib 字体列表 + `C:\Windows\Fonts` |
| ffmpeg | 由 `imageio-ffmpeg` 提供（libx264 写出 H.264/yuv420p） | `trafficlens/media.py` |

### 4.2 模型权重（不提交 Git）

`.gitignore` 忽略 `*.pt`；权重由 `scripts/download_models.py` 下载并校验 SHA-256：

| 权重 | 大小（bytes） | SHA-256 |
|---|---|---|
| `yolo11n.pt` | 5,613,764 | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `yolo11s.pt` | 19,313,732 | `85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5` |

下载顺序（脚本内置）：先 Hugging Face 镜像，再 GitHub Releases：

- https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11n.pt
- https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11s.pt
- 回退：https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt（s 同理）

网络实测：GitHub Release 下载很慢；HF 镜像可用。若不手工下载，Ultralytics 首次使用会自动从 GitHub 拉取（本环境体验较慢）。

### 4.3 素材

| 项 | 值 |
|---|---|
| 原始视频 | `assets/raw/pexels-854671.mp4`（Pexels 视频 #854671） |
| 规格 | 1920×1080，25 fps，1501 帧，60.04 s，35,662,657 bytes |
| 直接下载 URL | https://videos.pexels.com/video-files/854671/854671-hd_1920_1080_25fps.mp4 |
| 演示片段 | `data/demo/highway_demo.mp4`：原片 0–30 s，压缩到 1280×720，25 fps，750 帧，H.264/yuv420p，12,648,307 bytes |
| 1080p 工作副本 | `data/demo/highway_demo_1080p.mp4`：0–30 s，1920×1080，750 帧，17,479,662 bytes（不提交 Git） |
| 预处理记录 | `data/demo/build_report.json`、`scripts/prepare_demo.py` |
| 许可 | Pexels License（允许免费使用与修改，通常无需署名；禁止出售未修改副本、暗示 Pexels 背书等，以官方页面为准） |
| 页面抓取情况 | 2026-12-23 直连 `https://www.pexels.com/license/` 与 `https://www.pexels.com/video/854671/` 均返回 HTTP 403（Cloudflare）；Wayback 抓取失败。因此**未取得视频作者名/标题**，报告与 README 只写视频编号与来源 URL，不臆测作者。 |
| 署名建议 | 虽然 Pexels License 通常不强制署名，README/报告仍注明 “Video by Pexels contributor, Pexels Video #854671, Pexels License”，并给出原页面 URL。 |

素材内容（据 `assets/preview/pexels-854671_sheet.jpg` 与抽帧）：白天德国高速公路（Autobahn）固定机位，多车道车辆迎面驶来，画面中可见小汽车、货车/厢式车、摩托车与远处车辆；这解释了为何计数线适合布设在画面中下部、车辆由远及近驶过。

## 5. 上游与项目边界（报告/README 中要讲清楚）

1. TrafficLens 是课程/个人项目，**不是** Ultralytics 官方产品；上游只提供通用检测/跟踪/保存结果能力。
2. 上游不提供：可配置虚拟计数线、双向事件计数、ROI 过滤、车型/方向/分时流量、占用率与拥堵分级、事件级/窗口级 CSV 与汇总 JSON、HUD 标注视频、Streamlit 分析仪表盘、评估脚本与人工真值协议。这些是 TrafficLens 的扩展点。
3. 项目以 AGPL-3.0 发布（因使用/链接 Ultralytics 代码与权重）；如需闭源商业使用，需要 Ultralytics Enterprise License。报告与 README 均给出该声明。
4. 项目没有使用上游的 Solutions（如 ObjectCounter/RegionCounter），以避免“只调用上游 solution”削弱自身贡献；计数、ROI、统计、占用率逻辑由本项目实现（需以最终代码为准，若引入会在此更新）。
5. 本项目未做速度估计（单目 2D 像素无法可靠换算真实速度，且未标定相机/车道）；仅在“总结与展望”中作为未来工作。占用率为 2D 检测框并集面积占比代理，不是真实道路时空占有率；拥堵阈值（如 0.06/0.14）是场景相关启发式参数，未做交通工程标定。
6. 真值来自人工逐事件标注（详见 `docs/evaluation/`），不是公开基准；评估只针对这一段 Pexels 片段，不能外推为普遍精度。

## 6. 引用格式（报告采用 GB/T 7714 风格）

- 期刊/会议：作者. 题名[C]//会议名. 出版地: 出版者, 年: 页码. DOI.
- 电子资源：作者. 题名[EB/OL]. (发布日期)[访问日期]. URL.
- 软件：作者. 名称[CP/OL]. 版本. 年[访问日期]. URL.
- 访问日期统一写 2026-12-23。
- 正文中的引用序号与 `docs/experiment_report.md` 参考文献表一一对应；不在正文引用未核验的信息。

## 7. 待 Lead 确认/后续补充

- 最终 GitHub 仓库 URL（当前占位 `https://github.com/<account>/trafficlens`）。
- 上游 `yolo track` 额外基线（Lead 若运行，补充命令与结果）。
- 截图：`demo/screenshots/` 就绪后嵌入报告与 README。
- 评估/消融/误差 CSV 与 `demo/results/summary.json` 就绪后，写入真实数值。
- 是否新增速度估计：截至本笔记更新时，按“未实现”处理；若后续加入需同步修改报告、README 与设计说明。
