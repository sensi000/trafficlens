# TrafficLens：基于 Ultralytics YOLO 的视频车流智能计数与分析系统

**实验报告**

TrafficLens 项目组

2026 年 12 月 23 日

> 课程/个人项目 · 代码仓库：https://github.com/sensi000/trafficlens · 代码以 AGPL-3.0 发布 · 演示素材来自 Pexels #854671（Pexels License）

## 摘要

固定机位视频的车流统计是智能交通的基础任务。通用检测与跟踪框架只给出检测框和轨迹，缺少交通分析所需的计数语义与统计产物。本文设计并实现 TrafficLens：一个 YAML 配置驱动、基于 Ultralytics YOLO11 与 ByteTrack 的视频车流智能计数与分析系统。系统以检测框底边中点为锚点，实现有限线段越线判定、双向计数、ROI 过滤、最小命中帧数与单线去重；按车型、方向与 10 s 窗口聚合流量；以 2D 检测框并集面积占 ROI 的比例作为空间占用率代理，并结合启发式阈值给出拥堵分级；输出事件/窗口 CSV、汇总 JSON 与带 HUD 的标注视频，并提供 CLI 与 Streamlit 仪表盘。在 30 s、1280×720、25 fps 的 Pexels 高速片段上，使用 yolo11n、显式 ByteTrack、纯 CPU：系统计数 14 辆，与人工真值 14 辆一致；严格类别匹配 13/14（一辆紧凑型 SUV 被误判为 truck）；处理帧率 4.63 fps、处理耗时 161.878 s、端到端 170.43 s。6 次评估运行（1 次基线 + 5 个单变量变体）表明 yolo11s 可修正该类别错误，但处理帧率降至 4.64 fps。文中如实讨论 2D 占用率代理、启发式阈值、单片段人工真值、无速度估计等局限。

**关键词：** 车流计数；多目标跟踪；YOLO11；ByteTrack；虚拟检测线；占用率；Streamlit

## 目录

- 1 引言
- 2 技术背景与相关工作
- 3 需求分析与系统设计
- 4 关键技术与实现
- 5 实验与结果分析
- 6 系统运行演示
- 7 总结与展望
- 参考文献
- 附录 A 目录与复现命令
- 附录 B 关键配置示例

## 1 引言

### 1.1 背景与问题

固定摄像头已广泛部署，但视频本身不直接给出车流量。人工回放计数费时且难以复现；感应线圈、雷达等专用设备精度较高，却需要施工与维护。基于视觉的自动分析可在既有摄像头上以软件方式完成检测、跟踪与统计，边际成本低。以 YOLO 为代表的单阶段检测器在精度与速度之间取得了良好平衡[1]；Ultralytics 将 YOLOv8、YOLO11 等模型的推理、跟踪与导出封装为统一接口[2,3,21]，几行代码即可在视频上运行检测与跟踪[8,9]。然而，上游提供的是通用感知能力：它不包含虚拟计数线、双向判定、ROI 过滤、分时流量、占用率、拥堵分级、事件级结构化导出与分析界面。将这些通用结果转化为可复核的交通分析，需要在本项目层面补齐几何判定、统计聚合、可视化与工程化环节，这正是 TrafficLens 的出发点。

### 1.2 目标、工作与边界

项目目标是：给定一段固定机位视频与一份 YAML 配置，在纯 CPU 环境下稳定输出可解释、可复核的车流统计。主要工作包括：（1）显式接入固定版本 ultralytics 8.4.254 的 YOLO11 与 ByteTrack，不重新训练权重；（2）以检测框底边中点为锚点，实现有限线段越线、双向判定、ROI 过滤、最小命中帧数与单线去重，并处理首帧、锚点在线、缺帧重现与同帧重复检测等边界；（3）实现分时窗口、流量/峰值、2D 占用率代理与拥堵分级，以及 HUD、轨迹与越线高亮的逐帧渲染；（4）提供 CLI、Streamlit 仪表盘、配置校验、产物封装与模型下载校验；（5）以人工事件真值、6 次运行（1 基线 + 5 单变量）消融与误差分析评估系统。

项目边界需先说明：不训练或微调检测器；不实现速度估计、车道级定位与多摄像头融合；不修改上游源码；评估限于一段公开素材与人工事件真值，结论不外推到所有场景。占用率是 2D 检测框并集面积占比的代理，不是交通工程意义上的时间占有率；拥堵阈值是场景相关的启发式参数。

## 2 技术背景与相关工作

### 2.1 目标检测与 YOLO 系列

YOLO 将目标检测建模为单次前向回归，直接在整幅图像上预测边界框与类别概率[1]。YOLOv8 采用 anchor-free 解耦检测头，并在骨干、颈部与训练策略上做了系统改进[2]；YOLO11 于 2024 年 9 月 27 日发布，官方称其在精度、速度与参数效率上进一步提升[3,4]。按官方文档的 COCO 指标，YOLO11n 在 640 输入下 mAP<sup>val</sup><sub>50-95</sub> 为 39.5、参数量 2.6 M、FLOPs 6.5 B；YOLO11s 为 47.0、9.4 M、21.6 B[4]。Ultralytics 明确说明没有为 YOLOv8/YOLO11 发表正式论文[3,4]，因此本文引用官方软件条目与文档，并参考第三方架构综述[5]，不虚构论文信息。YOLO11 的 COCO 预训练权重包含 80 类[16]，其中 `car`、`motorcycle`、`bus`、`truck` 与道路车辆相关；COCO 的类别语义较粗（`car` 覆盖轿车、掀背车与多数 SUV，`truck` 覆盖皮卡、厢式货车与部分跨界车），这一边界正是主运行（第 5.6 节）唯一类别错误的来源。本项目直接使用预训练权重，不做领域微调。

### 2.2 多目标跟踪：ByteTrack 与 BoT-SORT

tracking-by-detection 范式先逐帧检测，再在帧间关联以维持 ID。SORT[17] 用卡尔曼滤波预测位置、以 IoU 代价和匈牙利算法关联；DeepSORT[18] 引入外观嵌入。ByteTrack[6] 的关键是两阶段关联：先用高分检测匹配轨迹，再用低分检测恢复被遮挡或模糊的目标，从而减少漏检与轨迹断裂；它不含外观模型与相机运动补偿，轻量且适合固定机位。BoT-SORT[7] 在 ByteTrack 基础上加入相机运动补偿（GMC）与可选 ReID。Ultralytics 的 Track 模式支持 ByteTrack、BoT-SORT 以及 8.4.x 新增的跟踪器；在固定版本 `8.4.254` 中，默认 tracker 为 `ultralytics-tracker.yaml`[8]。本项目在所有运行中显式指定 `bytetrack.yaml`，在消融中切换为 `botsort.yaml`，避免把上游默认行为误写为项目事实。我们不在项目内实现跟踪算法，只消费 `boxes.id`；由于人工真值只记录越线事件而不提供逐帧轨迹，本文不使用 MOTA、IDF1 等轨迹级指标[13,14]，而以事件级计数指标评估端到端行为。

### 2.3 虚拟检测线、占用率代理与评估指标

虚拟检测线方法通过判定目标轨迹与设定线段的相交来统计流量。简单实现只判断“符号变化”或“是否穿过延长线”，在匝道、路肩或相邻车道容易误计；本项目要求交点位于有限线段内部，并可选要求交点位于多边形 ROI 内，从几何上收紧计数区域。交通流分析通常关注流量、车型构成、时间占有率与拥堵状态；需明确区分：交通工程中的占有率通常指检测器在时间上被车辆占据的比例，或道路时空资源使用率，而本项目没有线圈或像素级分割，采用 2D 检测框并集面积与 ROI 面积之比作为**空间占用率代理**。该代理受透视（近处车辆框更大）、检测框松紧、车型与相机高度影响，不能等同于真实时间占有率，只适合同场景内的相对比较与演示；拥堵阈值同样是与场景相关的启发式参数；真实速度需要相机标定或单应性矩阵与车道尺度，本项目未实现速度估计。评估方面，MOTChallenge 等基准以 MOTA、IDF1 等轨迹级指标衡量跟踪质量[13,14]；UA-DETRAC 面向真实交通场景的检测/跟踪评测[15]。本项目没有轨迹真值，因此采用“事件级计数 + 类别一致率 + 时间差”的评估协议（见 5.3 节），并明确不将其与 MOT 基准结果直接比较。

### 2.4 上游生态与许可证

Ultralytics 以 AGPL-3.0 与商业 Enterprise License 双许可发布[11,12]。本项目使用 `ultralytics` 包与 YOLO11 预训练权重，因此整体以 AGPL-3.0 发布，不修改上游源码；若需闭源商业使用，应联系 Ultralytics 获取 Enterprise License。本项目代码托管于 https://github.com/sensi000/trafficlens。模型权重不提交 Git，由脚本按 SHA-256 校验下载[21]；演示视频来自 Pexels #854671，按 Pexels License 使用[19,20]。本项目未在公开基准上训练或评测，引用上述工作仅用于说明技术脉络与指标选择。

## 3 需求分析与系统设计

### 3.1 需求分析

功能需求：YAML 配置模型、跟踪器、计数线、ROI、时间窗与阈值；对四类车辆检测与跟踪并输出轨迹 ID；支持多条有限线段、双向、ROI、最小命中帧数与单线去重；输出车型、方向、分时流量、峰值、2D 占用率代理与拥堵等级；产出带 HUD 的标注视频、事件/窗口 CSV、汇总 JSON 与配置快照；提供 CLI、仪表盘、真值、评估与消融。非功能需求：纯 CPU 可运行、结果确定可复现、import 不触发重计算、核心算法不依赖重型库、几何归一化适配不同分辨率、许可合规、缺少权重/视频/ffmpeg 时有明确提示或回退。

### 3.2 总体架构

系统采用“配置驱动 + 逐帧流水线 + 旁路分析 + 多端消费”的架构（图 1）。输入视频由 OpenCV 逐帧解码；YOLO11 只保留四类车辆，ByteTrack 在同一模型实例内以 `persist=True` 跨帧维护轨迹；每帧的 `Detection`（轨迹 ID、车型、置信度、xyxy、锚点）同时送入越线计数器、占用率计与标注渲染器；事件与逐帧占用率样本经窗口聚合生成流量、峰值、拥堵等级与汇总；最终写出标注视频、CSV、JSON 与配置快照，并由 CLI、Streamlit 仪表盘与评估脚本消费。流水线没有使用上游的 `model.track(source=video, stream=True)` 生成器，而是用 OpenCV 逐帧读取并调用 `model.track(frame, persist=True, ...)`，以便直接控制帧号、时间戳、逐帧占用率采样、标注绘制、进度回调与产物写出；代价是需要在项目内自行管理视频解码与写出。上游只承担检测与跟踪，其余模块均位于项目内。

![系统总体架构与数据流](report_assets/fig_architecture.png)

图 1 系统总体架构与数据流

### 3.3 配置与数据模型

配置由 `trafficlens/config.py` 的 dataclass 定义：`AnalysisConfig` 包含视频源、模型、跟踪器、置信度、IoU、推理尺寸、设备、车型集合与中文标签；`CountingConfig` 包含计数线、ROI、是否启用 ROI、最小命中帧数与单线去重；`AnalyticsConfig` 包含分时窗口、占用率阈值与掩膜缩放；`OutputConfig` 控制产物目录与保存/显示开关。所有线与 ROI 在配置中写为归一化坐标，计算时按帧宽高转换为像素，因此同一配置可用于 1280×720 与 1920×1080；加载时对空线、重合端点、越界坐标、重复名称与阈值顺序进行校验。计数事件 `CrossingEvent` 记录轨迹 ID、车型、置信度、线名、方向与方向标签、帧号、时间戳、像素/归一化交点、检测框与累计命中数；聚合层按 `docs/design.md` 约定的 schema 生成 `summary.json`（video、run、counting、counts、flow、occupancy、congestion、windows、artifacts），配置快照随结果保存，便于复现。

### 3.4 模块划分

模块划分为：`config.py`（配置模型、校验与 YAML）、`counter.py`（计数几何与 ROI）、`analytics.py`（占用率、窗口与汇总）、`media.py`（视频、CSV 与 JSON I/O）、`visualize.py`（预览与逐帧标注）、`pipeline.py`（逐帧编排与产物写出），以及入口 `cli.py`、`app.py` 与 `scripts/evaluate.py`。`pipeline.py` 依赖前五者，其中对 `visualize` 的导入包在 try/except 中，缺失时回退到内置最小绘制器；`counter.py`、`analytics.py`、`media.py` 不依赖项目内其他模块，便于独立测试；`visualize.py` 只依赖 `config`；各入口只调用 `pipeline.analyze_video` 的公开契约，保证评估与演示走同一条代码路径。模块依赖关系图见 `docs/report_assets/fig_modules.png`（为控制篇幅未在正文嵌入）。

### 3.5 相对上游项目的扩展

表 1 列出本项目在上游 8.4.254 之上新增的能力；上游负责的检测与跟踪不在表内重复。需要再次强调：上游 8.4.254 的默认 tracker 为 `ultralytics-tracker.yaml`，本项目在所有运行中显式传入 `bytetrack.yaml`，BoT-SORT 仅作消融对照。

表 1 相对上游项目的扩展

| 维度 | 上游 Ultralytics 8.4.254 提供 | TrafficLens 的扩展 | 主要实现 |
|:---|:---|:---|:---|
| 计数语义 | 通用 `model.track` 与 `boxes.id` | 有限线段越线、双向判定、最小命中帧数、单线去重、锚点定义 | `counter.py` |
| 道路区域 | 无面向计数的 ROI 语义 | 多边形 ROI 同时约束越线事件与占用率分母 | `counter.py`、`analytics.py` |
| 交通统计 | 不提供 | 车型、方向、分时流量、峰值窗口、窗口占用率 | `analytics.py` |
| 占用与拥堵 | 不提供 | 2D 检测框并集占用率代理 + 阈值分级 | `analytics.py` |
| 结构化产物 | 通用结果与保存视频 | events.csv、windows.csv、summary.json、config.yaml | `pipeline.py`、`media.py` |
| 标注视频 | 通用 `result.plot()` | HUD、计数线方向箭头、ROI、轨迹、COUNT 高亮、`[C]` 标记 | `visualize.py` |
| 交互分析 | 无本项目级界面 | Streamlit 仪表盘：KPI、三类图表、事件/窗口表、产物下载、`?autorun=1` | `app.py` |
| 评估与复现 | 无本项目评估 | 人工事件真值、6 次运行评估、误差分析、单元测试、报告 | `scripts/evaluate.py`、`docs/evaluation/` |

## 4 关键技术与实现

### 4.1 检测与跟踪接入

流水线从 `ultralytics` 导入 `YOLO`，按配置解析权重路径（优先本地文件，否则交由 Ultralytics 自动下载），并读取 `model.names` 建立类别名到 ID 的映射；若配置中的车型不在模型类别中则直接报错。随后按类别过滤调用跟踪接口：

```python
model = YOLO(model_path)
results = model.track(
    frame, persist=True, tracker=tracker, classes=class_ids,
    conf=config.conf, iou=config.iou, imgsz=config.imgsz,
    device=device, verbose=False,
)
boxes = results[0].boxes
```

其中 `tracker` 来自配置（`bytetrack.yaml`、`botsort.yaml` 或自定义路径）。实现只读取 `boxes.id` 非空的检测：若某帧没有已分配 ID 的轨迹，`boxes.id` 为 `None`，该帧不产生 `Detection`，与“未确认轨迹不计”的设计一致。`xyxy`、`conf`、`cls` 转为 NumPy 数组后逐条构造 `Detection`，锚点为 `((x1 + x2) / 2, y2)`。由于每帧传入 BGR 图像并设置 `persist=True`，跟踪状态在同一模型实例内跨帧延续；每个视频使用独立模型实例。ByteTrack 的两阶段关联可在低分检测上恢复被遮挡车辆；BoT-SORT 默认启用稀疏光流相机运动补偿且 `with_reid: False`，对固定机位并非必需，但其关联策略可能改变 ID 连续性与最终计数，因此作为消融项观察。`iou` 是 NMS 的 IoU 阈值，`conf` 是检测置信度阈值，`imgsz` 是推理输入尺寸；这些参数的默认值与语义遵循 Ultralytics 配置约定[10]；本机推理设备固定为 `cpu`。

### 4.2 越线计数几何

设计数线起点为 S、终点为 E，锚点在相邻两次观测中的位置为 P<sub>t−1</sub>、P<sub>t</sub>。定义侧符号

$$s(P) = \operatorname{cross}(E-S,\ P-S) = (E_x-S_x)(P_y-S_y) - (E_y-S_y)(P_x-S_x)$$

在图像坐标系（原点在左上、x 向右、y 向下）中，s 的符号表示点位于有向直线的哪一侧；当 s<sub>t−1</sub> 与 s<sub>t</sub> 异号时，锚点运动线段与计数线相交。交点用线性插值求得：

$$s_{t-1}\cdot s_t < 0,\qquad \lambda = \frac{s_{t-1}}{s_{t-1}-s_t},\qquad Q = P_{t-1} + \lambda(P_t-P_{t-1})$$

为使交点落在线段内部而非延长线上，还需满足

$$u = \frac{(Q-S)\cdot(E-S)}{\|E-S\|^2},\qquad 0 \leq u \leq 1$$

实现 `CountingLine.intersection` 使用与上述等价的行列式形式同时求运动参数 t 与线参数 u，并对 1e-9 量级的端点容差做钳制。方向按“从负侧进入正侧为 forward，从正侧进入负侧为 backward”定义，分别显示配置中的 `forward_label` 与 `backward_label`。图 2 给出几何示意：锚点从负侧（t−1 时刻，位于线上方）移动到正侧（t 时刻，位于线下方），Q 为交点；只有 Q 落在线段 S–E 内且位于 ROI 内才会计数。

![有限线段越线计数几何](report_assets/fig_count_geometry.png)

图 2 有限线段越线计数几何（锚点、侧符号、交点与有限线段约束）

计数器规则与 `trafficlens/counter.py` 一致：同一 `track_id` 首次出现只建立状态（记录锚点、各线侧符号与命中数 1），绝不计数；后续每帧命中数加 1，达到 `min_track_hits`（演示配置为 3）后才允许产生事件；若 `count_once_per_line=True`，同一 `(track_id, line_name)` 最多产生一次事件；锚点恰好落在线上（侧符号为 0）时不立即计数，而是保留上一次不在线上的侧符号，待轨迹离开到另一侧时再以最后在线锚点作为交点完成判定；缺帧不改变状态，轨迹重现时用“最后观测锚点 → 当前锚点”的虚拟线段判定，因此遮挡后重新出现且已越线的轨迹仍会计数一次；同一帧内同一 `track_id` 的重复检测只取第一条。事件包含亚像素交点、归一化坐标、检测框与命中数。伪代码如下：

```text
for each frame t:
  for each tracked detection d in frame t:      # boxes.id is None -> skipped
    st = tracks.get(d.track_id)
    if st is None:
      seed: hits = 1, last_anchor = anchor(d), last_signs[L] = side(anchor(d), L)
      continue
    st.hits += 1
    for each counting line L:
      s_now = side(anchor(d), L)
      if s_now == 0: continue                   # on the line: wait, keep last off-line sign
      s_prev = st.last_signs[L.name]
      if s_prev != 0 and s_now != s_prev and st.hits >= min_track_hits:
        if not (count_once_per_line and L.name in st.counted):
          Q = intersection(st.last_anchor, anchor(d), L)
          if Q is not None and Q on finite segment and (no ROI or Q in ROI):
            emit event(direction = forward if s_prev < 0 else backward, point = Q)
            st.counted.add(L.name)
      st.last_signs[L.name] = s_now
    st.last_anchor = anchor(d)
```

### 4.3 ROI 过滤与占用率

ROI 由归一化顶点构成的多边形表示，`Zone.contains` 用射线法判定点是否在多边形内（包含边界）。启用 ROI 时，越线事件只有在交点位于任一 ROI 内时才成立，占用率的分母改为 ROI 面积，分子改为检测框并集与 ROI 的交集；演示配置的 `carriageway` 多边形覆盖两条迎面车道，排除了中央分隔带、路肩与对向区域。占用率定义为

$$O_t = \frac{\left| \left( \bigcup_i B_i(t) \right) \cap R \right|}{|R|}$$

其中 B<sub>i</sub>(t) 为第 t 帧第 i 个检测框，R 为 ROI（未启用时为整帧）。实现不直接在 1280×720 上做像素级布尔运算，而是在 `occupancy_scale=0.25` 的下采样掩膜（320×180）上填充检测框并集、与 ROI 掩膜按位与，再以非零像素计数求比值；单帧开销很小，代价是轻微量化误差。若 ROI 过小以至于掩膜中无像素，则占用率为 0。占用率逐帧采样（25 fps，30 s 共 750 个样本）并写入 `summary.occupancy.samples`，供仪表盘与报告绘图。再次强调，O<sub>t</sub> 是 2D 框并集面积占比，不是交通工程中的时间占有率：近处车辆框更大、车辆间距更小、检测框含阴影或车底余量都会抬高数值；阈值由场景经验设定（默认 0.08/0.18，演示配置 0.06/0.14），未做交通工程标定。

### 4.4 分时流量与拥堵分级

将视频时长 T 按窗口 w 切分：窗口 k 覆盖 [k w, min((k+1)w, T))，最后一窗截断到视频结束；窗口计数 n<sub>k</sub> 为事件时间戳落入该半开区间的事件数，流量按实际窗口长度折算，平均流量按全片总事件数 N 与总时长 T 计算：

$$q_k = \frac{60 n_k}{\Delta t_k},\qquad q_{\mathrm{avg}} = \frac{60 N}{T}$$

峰值流量取各窗口流量的最大值；峰值窗口取计数最大的窗口，并列时取最早者。窗口占用率取该窗口内逐帧样本的算术平均：

$$\bar{O}_k = \frac{1}{|T_k|}\sum_{t \in T_k} O_t$$

拥堵等级按窗口平均占用率与阈值（θ<sub>low</sub>, θ<sub>high</sub>）判定：$\bar{O}_k < \theta_{\mathrm{low}}$ 为畅通，$\theta_{\mathrm{low}} \leq \bar{O}_k < \theta_{\mathrm{high}}$ 为缓行，$\bar{O}_k \geq \theta_{\mathrm{high}}$ 为拥堵；整体等级按全片平均占用率用同一规则判定。`seconds_above_low` 统计窗口平均占用率不低于 θ<sub>low</sub> 的窗口总时长；`congestion.levels` 统计各等级的窗口数。该分级是描述性的启发式规则，不是标准化服务水平（LOS）评价。

### 4.5 可视化、流水线与产物

`visualize.py` 提供 `preview_frame` 与 `FrameAnnotator`：前者在首帧绘制计数线、ROI、图例与 FWD/BWD 方向箭头，用于分析前预览；后者逐帧绘制按车型配色的检测框、`car #12 0.86` 形式的标签、已计数轨迹的 `[C]` 标记、计数线与垂直方向箭头、线名 pill、半透明 ROI、最近约 28 帧的运动尾迹、顶部约 1.8 s 的 `COUNT #<track>` 提示，以及左上/右上 HUD：左上显示 TrafficLens、时间、帧号、总计数与分车型计数；右上显示当前帧占用率、阈值、`FLOW STATE`、处理 FPS 与帧号。渲染在 `__init__` 中预生成静态几何图层，逐帧只叠加动态元素，且不修改输入帧。视频 HUD 采用 ASCII 文本（`FWD`/`BWD`、`car #12 0.86`、`SMOOTH`/`SLOW`/`CONGESTED`），因为 OpenCV 内置字体无法可靠渲染中文；中文方向标签（如“驶近/驶离”）用于仪表盘 KPI、CSV 与本报告。HUD 的 `FLOW STATE` 是**当前帧**占用率相对阈值的即时状态，`summary` 的 `overall` 与 `windows[].level` 则分别基于全片平均与窗口平均占用率，两者可能不同（见 5.7 节）。

`pipeline.analyze_video` 依次完成配置校验、视频探测、模型加载、计数器/占用率计/标注器构造、逐帧循环（解码、跟踪、检测提取、计数、占用率、标注写出、进度回调）、窗口与汇总构建、产物写出。`processing_sec` 只覆盖逐帧循环（含标注与视频写入），不含模型加载、视频探测与汇总/CSV/JSON 写出；端到端墙钟时间覆盖整个调用，因此第 5 节同时报告两者。`run_meta` 记录 torch/ultralytics 版本、CUDA 可用性、标注器后端与 `created_at`。

视频写出优先使用 `imageio-ffmpeg` 提供的 ffmpeg（libx264、yuv420p、`+faststart`、CRF 24），保证浏览器可直接播放；若 ffmpeg 不可用则回退到 OpenCV 的 `mp4v` 编码器。CSV 使用 UTF-8-SIG（带 BOM）以便 Excel 直接打开；JSON 使用 `ensure_ascii=False` 保留中文。`summary.occupancy.samples` 是相对 `docs/design.md` 初始 schema 的扩展：流水线将逐帧占用率降采样到至多 5000 点（保留末点）后写入，供仪表盘绘图。工程上，`requirements.txt` 固定 `ultralytics==8.4.254`；`pyproject.toml` 声明包名、入口 `trafficlens` 与 AGPL-3.0 许可；`.gitignore` 排除权重、原始素材与 `outputs/`。模型下载脚本先尝试 Hugging Face 镜像，再回退 GitHub Release，并校验文件大小与 SHA-256；演示片段由 `scripts/prepare_demo.py` 从原始素材截取 0–30 s 并缩放到 1280×720。

### 4.6 CLI 与 Streamlit 仪表盘

命令行入口为 `python -m trafficlens`，提供 `analyze`（支持 `-c`、`-s`、`-o`、`-m`、`--tracker`、`--conf`、`--iou`、`--imgsz`、`--device`、`--no-video`、`-q`、`--json`、`--debug`）与 `info`（版本、依赖、CUDA、权重与演示片段检查）；`analyze` 运行中每 10% 输出进度，结束后打印总计数、分方向/车型、峰值窗口、占用率与产物路径。Streamlit 仪表盘 `app.py` 采用宽屏布局与自定义样式，页面标题为“TrafficLens · 智能车流计数与分析”；侧边栏分为视频源、模型与跟踪、计数线与 ROI、运行四组；分析完成后主区显示六张 KPI 卡片（总计数、正向/反向、峰值流量、平均占用率、整体拥堵等级、处理帧率/耗时）、标注视频、三类 Altair 图表、分时明细表与越线事件表，并提供视频、CSV、JSON 与 ZIP 下载。访问 `?autorun=1` 会用内置演示视频与默认配置自动分析一次，结果保存在 `st.session_state`，同一会话不重复触发；输出写入 `outputs/dashboard/<YYYYmmdd-HHMMSS>/`，上传文件保存到 `outputs/dashboard/uploads/`。`app.py` 仅在按钮或 autorun 触发时调用 `analyze_video`，import 时不会启动长任务。

## 5 实验与结果分析

### 5.1 实验环境与上游基线

实验在 Windows 11 笔记本上完成，未使用 GPU：Intel Core i7-14700HX（20 核 / 28 线程，约 15.7 GB 内存），Windows 11 家庭版中文版；Python 3.10.11，ultralytics 8.4.254，torch 2.6.0+cpu，OpenCV 5.0.0，NumPy 2.2.6，Streamlit 1.65.0，matplotlib 3.10.9，imageio-ffmpeg 提供视频写出。本机配有 NVIDIA GeForce RTX 4060 Laptop GPU，但本次未安装/启用 CUDA 版 PyTorch，`torch.cuda.is_available()` 为 False，所有运行均为 CPU 推理；这是有意选择，以验证无 GPU 环境的可用性并避免设备差异导致运行不可比。模型权重为 yolo11n.pt（5,613,764 bytes，SHA-256 0ebbc80d…）与 yolo11s.pt（19,313,732 bytes，SHA-256 85a76fe8…），不提交 Git，由脚本下载并校验。

上游基线验证：按官方示例执行 `yolo predict model=yolo11n.pt source=https://ultralytics.com/images/bus.jpg imgsz=640 conf=0.25 device=cpu project=runs/baseline name=bus`，在 640×480 图像上检出 4 persons、1 bus，推理耗时 223.1 ms；命令与结果保存在 `demo/baseline/`。该实验只验证上游检测链路与本机环境，不与车流计数指标混用。

### 5.2 数据与人工真值

评估素材为 Pexels 视频 #854671 的 0–30 s 片段：原始视频 1920×1080、25 fps、1501 帧、60.04 s；`data/demo/highway_demo.mp4` 压缩为 1280×720、25 fps、750 帧、H.264/yuv420p、无音轨。视频为白天高速公路固定机位，多车道车辆迎面驶来，包含轿车、SUV、厢式车与摩托车；素材按 Pexels License 使用[19,20]。选择该片段的理由是场景清晰、车辆类型多样且包含跟车与短暂遮挡；但它不是公开基准，不能代表所有道路场景。

人工真值 `docs/evaluation/ground_truth.csv` 的初稿在查看任何流水线输出前独立完成：以 2 fps 全画幅确认场景与车辆，在 y∈[0.55, 1.00] 越线带按 25 fps 抽帧并叠加计数线、ROI 与时间码，逐帧确认车辆可见最低点越过计数线的帧号，再用 0.2 s 步长放大复核；最后用全画幅帧确认车型。纳入规则为 0≤t<30 s 内锚点由负侧到正侧、交点位于有效线段与 ROI 内的每辆车；t=0 已越线的深蓝色 BMW 与 29–30 s 仍未越线的远处车辆均被排除；片段内未观察到反向越线，也未出现“完全被遮挡仍在越线”的车辆。真值共 14 个事件，全部为 car；GT 时间不确定度约 ±0.2–0.3 s。

需要如实说明标注的独立性边界：初稿完成后，为定位复核时间段曾查看流水线事件；随后用 0.2 s 步长的全分辨率放大条带复核越线时刻并更新 GT 时间，未直接复制流水线时间戳；Suzuki 类别在全画幅复核后仍维持 car。标注为单人标注 + 复核，未做双人独立标注。几何核对发现：计数线起点 x=0.18 位于 ROI 之外，ROI 左边界在 y≈0.82 处约为 x≈0.2045，有效计数段约为 x∈[0.2045, 1.00]；两条车道越线 x 范围约 0.42–0.62 与 0.65–0.95，均在其中，x<0.2045 仅为中央分隔带/路肩，不构成漏计。真值中唯一类别争议是 gt11 的紫红色 Suzuki Vitara（紧凑型 5 门 SUV），经全画幅帧复核按 COCO 语义标为 car；该决定在查看流水线结果后保持不变。

### 5.3 评估指标与协议

主指标为计数误差：系统总计数 N<sub>pred</sub> 与真值 N<sub>gt</sub> 的差 Δ、绝对误差与相对误差，以及分车型 predicted/GT/error：

$$\Delta = N_{\mathrm{pred}} - N_{\mathrm{gt}},\qquad e_{\mathrm{abs}} = |\Delta|,\qquad e_{\mathrm{rel}} = \frac{e_{\mathrm{abs}}}{N_{\mathrm{gt}}}$$

事件级评估采用一对一贪心匹配：优先要求类别相同且 |t<sub>pred</sub>−t<sub>gt</sub>|≤2.0 s，在所有可行配对中取时间差最小者，每个 GT/预测事件最多使用一次；未匹配 GT 记为漏计（FN），未匹配预测记为多计（FP）。为区分“计数错误”与“分类错误”，另做类别无关匹配（忽略类别，仅按时间窗匹配）并统计类别一致率；同时报告 0.6 s 更严时间窗下的匹配结果。精确率、召回率与 F1 定义为

$$P = \frac{TP}{TP+FP},\qquad R = \frac{TP}{TP+FN},\qquad F1 = \frac{2PR}{P+R}$$

本项目没有逐帧轨迹真值，不计算 MOTA、IDF1 等轨迹级指标；事件级计数与类别指标更符合任务目标，也便于人工复核。速度指标使用 `summary.run.processing_sec` 与 `processing_fps`（帧数/处理秒数），并另记端到端墙钟时间；消融运行关闭标注视频写出，因此其 FPS 不含视频编码开销，不能与主运行的 4.63 fps 直接比较。评估运行共 6 次：1 次基线（yolo11n / conf 0.25 / ByteTrack / imgsz 640）与 5 个单变量变体（yolo11s、conf 0.15、conf 0.40、botsort、imgsz 480）；全部 `device=cpu`、`save_video=false`、同一片段与同一线/ROI，串行执行。主运行（`save_video=true`）作为单独的参考行，不计入这 6 次运行。`imgsz 720` 原任务列为可选，受 CPU 预算限制未运行。

### 5.4 主实验结果

主运行使用 `configs/highway_demo.yaml`：yolo11n、显式 ByteTrack、conf 0.25、iou 0.5、imgsz 640、CPU；启用 ROI 与单线去重，min_track_hits=3；窗口 10 s；占用率阈值 6%/14%；`save_video=true`。750 帧全部处理，处理耗时 161.878 s，处理帧率 4.63 fps，端到端墙钟 170.43 s（含模型加载、视频探测与产物写出）。结果保存在 `demo/results/` 与 `demo/annotated_demo.mp4`。计数与类别结果：总计数 14，与真值 14 一致；系统预测 13 car + 1 truck，真值为 14 car，分车型差值为 car −1、truck +1、motorcycle/bus 0/0，forward/backward 为 14/0。类别无关匹配下 14/14 全部配对（0 漏计、0 多计），类别一致率 13/14 = 92.86%；严格类别匹配下 TP=13、FP=1、FN=1，精确率、召回率与 F1 均为 0.9286。0.6 s 更严时间窗下结果与 2.0 s 相同（类别无关 14/14、严格 13/1/1），说明匹配未依赖 2.0 s 的宽容差。13 个类别一致事件的时间差绝对值均不超过 0.08 s，14 个匹配对的平均绝对时间差为 0.047 s；唯一类别错误 gt11 的预测时间为 16.36 s、GT 时间为 16.65 s，时间差 −0.29 s。

### 5.5 消融实验

按 5.3 节的设置串行运行 6 次（1 基线 + 5 个单变量变体），全部关闭标注视频写出；主运行保留标注视频，作为参考行单列。结果见表 2。

表 2 消融运行结果（6 次运行 = 1 基线 + 5 个单变量变体；均 CPU、save_video=false、同一 30 s 片段与同一线/ROI）

| 运行 | 变量（基线 → 变体） | 预测/真值 | 严格类别匹配 TP/FP/FN | 类别一致率 | 处理 fps | 处理耗时/s | 相对基线 fps |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| baseline | —（yolo11n / 0.25 / ByteTrack / 640） | 14/14 | 13/1/1 | 92.86% | 7.56 | 99.195 | — |
| yolo11s | model：yolo11n → yolo11s | 14/14 | 14/0/0 | 100.00% | 4.64 | 161.804 | −38.6% |
| conf_0.15 | conf：0.25 → 0.15 | 14/14 | 13/1/1 | 92.86% | 6.65 | 112.828 | −12.0% |
| conf_0.40 | conf：0.25 → 0.40 | 14/14 | 12/2/2 | 85.71% | 7.13 | 105.262 | −5.7% |
| botsort | tracker：ByteTrack → BoT-SORT | 14/14 | 13/1/1 | 92.86% | 6.01 | 124.842 | −20.5% |
| imgsz_480 | imgsz：640 → 480 | 14/14 | 14/0/0 | 100.00% | 9.95 | 75.386 | +31.6% |

注：6 次运行的类别无关匹配均为 14/14（0 FP、0 FN），三个窗口计数均为 8/3/3；主运行（含标注视频）为 14/14、13/1/1、4.63 fps、161.878 s，作为参考行不计入这 6 次运行；完整字段见 `docs/evaluation/ablation.csv`。

6 次运行的总计数与类别无关匹配均为 14/14，差异集中在类别一致率与处理帧率。yolo11s 将严格类别匹配从 13/14 提升到 14/14（0 FP/FN），即修正了 Suzuki 的 truck 误判，但处理帧率从 7.56 降至 4.64 fps（−38.6%），代价约四成吞吐；yolo11n 仍是轻量默认。imgsz 480 是本片段最快（9.95 fps，+31.6%）且类别 14/14 的设置；更小输入在别的场景可能损失远处小目标，因此不能据此断言 480 普遍优于 640。conf 0.40 保持计数 14，却把严格类别匹配降到 12/14（85.71%）：gt09 的 Volvo XC90 与 gt11 的 Suzuki Vitara 都被判为 truck；提高置信度阈值过滤了中等置信度的正确 car 判断，使 SUV 更易落入 truck，因此该阈值不可取。conf 0.15 与基线一样为 13/14，帧率 6.65 fps；如 5.8 节所述，单次运行的 FPS 受 CPU 负载影响（主运行与仪表盘运行 4.63 vs 5.72 fps 即为约 20% 的运行间波动），10% 以内的差异不宜过度解读，而 yolo11s（−38.6%）、imgsz 480（+31.6%）与 botsort（−20.5%）的幅度与方向更可信。botsort 与基线同为 14/14、13/14，但处理帧率降至 6.01 fps（−20.5%），其相机运动补偿对固定机位没有带来计数收益，默认选用 ByteTrack 合理。

### 5.6 误差分析

对主运行（yolo11n / conf 0.25）而言，严格类别匹配下只有一处错误（`docs/evaluation/errors.csv` 中主运行对应行）：gt11（紫红色 Suzuki Vitara，GT 时间 16.65 s，GT 类别 car）被系统在 16.36 s 判为 truck（track 86，置信度 0.527，时间差 −0.29 s）。因此严格指标产生 1 个 FN（gt11）与 1 个 FP（该 truck 预测），但总计数仍为 14；类别无关匹配仍把它与 gt11 正确配对。`errors.csv` 汇总了所有评估运行中的事件级错误（共 12 行：baseline、conf_0.15、conf_0.40、botsort 与主运行；yolo11s 与 imgsz_480 无错误，故无对应行），例如 conf 0.40 的两个类别错误也记录在其中；本节聚焦主运行。根因是 COCO 的 car/truck 语义边界：紧凑型 SUV/跨界车在外观上介于乘用车与轻型商用/厢式车之间，模型在中等置信度下给出了 truck 类别。GT 在查看结果前依据全画幅帧将其标为 car，并未为迎合模型而改动标签；该事件也解释了为何类别一致率（92.86%）低于计数准确率（100%）。

模型在个别帧上会把红色 SUV/跨界车瞬时标为 truck：主运行 frame 24（t≈0.96 s）中，右侧红色 Nissan Qashqai 被标为 `truck #23 0.46`，但该帧总计数为 2、`COUNT #1` 与 `COUNT #4`，该瞬时标签未形成计入事件（events.csv 中无 track 23 的 truck 事件）；真正计入的是 t=16.36 s 的 track 86（gt11）。这说明单帧类别抖动与实际计数事件需分开看：本项目按越线时刻的类别记事件，越线瞬间的类别抖动才会产生类别错误。除类别错误外，未发现漏计或多计：类别无关匹配 14/14（0 FP、0 FN），未重复计数，反向为 0；t=0 已过线的 BMW 与 29–30 s 未越线的远处车辆均未计入。但 14 个事件、单一场景下的“零漏计/零多计”不能外推到遮挡、夜间、雨雪或摩托车/客车密集场景。

### 5.7 分时流量与占用率分析

图 3 给出 3 个 10 s 窗口的计数、流量、平均占用率与拥堵等级。0–10 s 是峰值窗口：8 辆车在 10 s 内越线，流量 48 辆/min，多车同时入画使窗口平均占用率达到 18.26%，按 6%/14% 阈值判为拥堵；10–20 s 与 20–30 s 各 3 辆，流量 18 辆/min，平均占用率分别为 10.21% 与 9.05%，均为缓行。全片平均流量 28.0 辆/min，平均占用率 12.51%，整体等级为缓行；峰值占用率 37.12% 出现在起步阶段多车同时入画的时刻。图 3(a) 显示逐帧占用率随车辆驶入/驶出剧烈波动，窗口均值只是其平滑概括；图 3(b) 显示预测计数与人工真值在三个窗口均一致（8/3/3）。

![分时计数、流量、占用率与拥堵等级](report_assets/fig_eval_windows.png)

图 3 30 s 主运行的分时计数、流量、占用率代理与拥堵等级

关于阈值，需要如实说明：演示配置采用 0.06/0.14，低于默认的 0.08/0.18；在本片段上两套阈值给出的等级完全相同（窗口 0 的 18.26% 均不低于 0.18，窗口 1/2 的 10.21%、9.05% 均落在 [0.08, 0.18)，整体 12.51% 落在 [0.08, 0.18)），因此该片段的等级结论对这两组阈值不敏感。但这不证明阈值跨场景稳健：占用率是 2D 框面积代理，近处车辆多、拍摄角度低或车型较大时整体占用率会偏高。另需区分 HUD 的即时状态与汇总的窗口/整体等级：主运行 frame 0 的逐帧占用率为 31.3%、frame 24 为 34.8%，HUD 均显示 `CONGESTED`；而全片平均占用率 12.51% 对应的整体等级是“缓行”。二者口径不同，不应混用。

### 5.8 讨论与有效性威胁

主要有效性威胁：（1）样本量小——仅 30 s、14 个事件且全为 car，未覆盖摩托车/客车/货车、夜间、雨雪、拥堵与严重遮挡；（2）真值来源——单人标注 + 复核，未做双人独立标注与一致性统计，GT 时间有 ±0.2–0.3 s 不确定度，SUV 与 truck 的语义边界存在主观性；（3）匹配与参数——2.0 s 容差较宽但 0.6 s 严窗结果不变，13 个类别一致事件的时间差均 ≤0.08 s；阈值、`min_track_hits`、ROI 与计数线均按此片段配置，存在同片段调参风险，本文不做阈值搜索；（4）硬件与指标——仅 CPU 单次运行，未评估 GPU、并发与长时流式；无轨迹级真值，未算 MOTA/IDF1，无速度真值，无多片段泛化；（5）占用率是 2D 代理，不是时间占有率或道路饱和度，不能用于跨场景绝对拥堵判断。上述限制不影响“该片段上计数准确、类别存在一处可解释混淆、系统可复现运行”的结论，但限制了外推范围。

## 6 系统运行演示

### 6.1 环境准备与命令行运行

复现环境为项目根目录下的 `.venv`（Python 3.10.11），依赖安装、权重下载与信息检查命令如下。模型权重不提交 Git（`.gitignore` 忽略 `*.pt`）；下载脚本先尝试 Hugging Face 镜像，再回退 GitHub Release，并校验 SHA-256。演示片段 `data/demo/highway_demo.mp4` 已随仓库提供。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv\Scripts\python.exe -m trafficlens info
.\.venv\Scripts\python.exe -m trafficlens analyze -c configs\highway_demo.yaml
```

主运行日志见 `demo/run_log.txt`；命令结束会打印总计数、分方向/车型、峰值窗口、占用率、整体拥堵等级与产物路径。主运行的关键输出为：总计数 14（forward 14 / backward 0；小汽车 13、货车 1），平均流量 28.0 辆/min、峰值 48.0 辆/min（窗口 0–10 s），占用率均值 12.51%、峰值 37.12%，整体“缓行”。`-o` 可指定输出目录，`--no-video` 可跳过标注视频，`--json` 可在终端追加完整 JSON。

### 6.2 Streamlit 仪表盘

仪表盘启动命令为 `.\.venv\Scripts\streamlit.exe run app.py`（默认 8501 端口）。图 4 为四张截图组成的拼图：首屏（侧边栏与首帧预览）、结果概览（KPI、标注视频与下载）、分时流量/车型分布/占用率图表、越线事件表。首屏展示视频源（内置演示或上传）、模型与跟踪参数、计数线端点、ROI/轨迹开关与运行按钮；分析完成后主区替换为六张 KPI 卡片、标注视频与产物下载、三类 Altair 图表、分时明细与事件表。访问 `?autorun=1` 会自动使用内置演示视频与默认配置运行一次，结果保存在 `st.session_state`，同一会话不重复触发；输出写入 `outputs/dashboard/<时间戳>/`。

![Streamlit 仪表盘截图拼图](report_assets/fig_dashboard_plate.png)

图 4 Streamlit 仪表盘：首屏、结果概览、图表与事件表

仪表盘自动运行（`outputs/dashboard/20261223-132044/`）与 CLI 主运行使用同一配置，计数、窗口与占用率完全一致（均 14 辆、8/3/3、12.51%、一处类别错误），但耗时不同：该次仪表盘运行的处理耗时为 131.14 s、5.72 fps，截图 KPI 显示 5.7 fps / 131.1 s；CLI 主运行为 161.878 s、4.63 fps（含标注视频）。两者是不同时刻的两次独立运行，差异来自 CPU 负载波动；报告以 CLI 主运行（`demo/results/summary.json`）作为权威主结果，消融的 FPS 比较则使用统一关闭视频写出的受控运行。这不是矛盾数据，而是同一实现的运行间方差。

### 6.3 标注视频与 HUD 说明

`demo/annotated_demo.mp4` 是主运行生成的标注视频（H.264/yuv420p，可直接在浏览器播放）；另有一段精选讲解视频 `demo/trafficlens_walkthrough.mp4`（1600×900，69 s，无声），按“标题 → 完整 30 s 标注视频 → 仪表盘截图 → CLI → 结果摘要”的顺序汇编，原始标注视频与截图仍分别保存在 `demo/annotated_demo.mp4` 与 `demo/screenshots/`。关键帧截图保存在 `demo/screenshots/annotated_count_event.png`、`annotated_start.png` 等文件中。以 frame 24（t≈0.96 s）为例：左上 HUD 显示总计数 2 与分车型计数，右上 HUD 显示当前占用率 34.8%、阈值 6%/14%、`FLOW STATE CONGESTED`、处理 FPS 4.4 与帧号；两辆车（track 1 与 track 4）的检测框带有 `[C]` 已计数标记，顶部出现 `COUNT #1 car | mainline FWD` 与 `COUNT #4 car | mainline FWD` 提示，计数线附近的圆圈标记越线交点。该帧的 `truck #23 0.46` 是红色 SUV 的瞬时类别标签，未成为计入事件（见 5.6 节）。视频叠加文字统一使用 ASCII（`FWD`/`BWD`、英文类别名），中文方向标签与图表保留在仪表盘、CSV 与报告中，这是 OpenCV 内置字体无法可靠渲染中文的工程折中。

### 6.4 复现步骤与测试

复现顺序为：`scripts/prepare_demo.py` 从原始素材生成演示片段（仓库已提供时可跳过）；`python -m trafficlens analyze -c configs\highway_demo.yaml` 复现主运行；`scripts/evaluate.py --all` 串行运行 1 次基线与 5 个单变量变体并更新 `docs/evaluation/` 下的 CSV/JSON；`python -m pytest -q` 运行单元测试。评估协议、真值标注说明与结果表见 `docs/evaluation/README.md`；主运行日志见 `demo/run_log.txt`。单元测试共 161 项，全部通过（`.venv\Scripts\python.exe -m pytest -q`，约 13.3 s）。

## 7 总结与展望

### 7.1 工作总结

本文围绕“把通用检测/跟踪能力转化为可复核的车流分析”这一目标，设计并实现了 TrafficLens。系统以统一配置驱动，显式使用 ByteTrack 与 YOLO11，在检测框底边中点上实现有限线段越线计数、ROI 过滤、最小命中帧数与单线去重，并将事件按车型、方向与时间窗聚合为流量、占用率代理与拥堵等级；同时产出标注视频、CSV、JSON 与配置快照，提供 CLI 与 Streamlit 仪表盘。在 30 s 高速片段上，系统总计数与 14 个人工真值事件完全一致，严格类别匹配 13/14，唯一错误是一辆紧凑型 SUV 被误判为 truck；处理帧率 4.63 fps（CPU，含标注视频编码），端到端 170.43 s。项目还给出了 6 次评估运行、事件级误差分析、单元测试与可复现说明。

### 7.2 局限与未来工作

局限已见 5.8 节：占用率为 2D 代理；阈值为启发式；单片段 14 事件、单人标注；无速度、车道级、多摄像头与流式；仅 CPU 单次运行。未来工作：（1）引入相机标定/单应性与车道几何，实现速度、车道级流量与更接近交通工程定义的时空占有率；（2）用实例分割或多边形占用替代 2D 框代理，并在多段视频、公开基准（UA-DETRAC、MOT17）与人工双人标注上评估泛化；（3）针对 car/truck/SUV 边界做帧间类别投票、轨迹级类别累积或轻量微调，补充摩托车/客车/货车样本；（4）支持 GPU/多线程、流式与多路视频，并扩展到轨迹级指标（MOTA/IDF1/HOTA）与不确定性估计。

## 参考文献

[1] REDMON J, DIVVALA S, GIRSHICK R, et al. You Only Look Once: Unified, Real-Time Object Detection[C]//Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR). 2016: 779–788. DOI: 10.1109/CVPR.2016.91.

[2] JOCHER G, CHAURASIA A, QIU J. Ultralytics YOLOv8[CP/OL]. (2023)[2026-12-23]. https://github.com/ultralytics/ultralytics.

[3] JOCHER G, QIU J. Ultralytics YOLO11[CP/OL]. (2024)[2026-12-23]. https://github.com/ultralytics/ultralytics.

[4] Ultralytics. YOLO11 Models, Benchmarks and Usage Examples[EB/OL]. [2026-12-23]. https://docs.ultralytics.com/models/yolo11/.

[5] KHANAM R, HUSSAIN M. YOLOv11: An Overview of the Key Architectural Enhancements[EB/OL]. arXiv:2410.17725, 2024[2026-12-23]. https://arxiv.org/abs/2410.17725.

[6] ZHANG Y, SUN P, JIANG Y, et al. ByteTrack: Multi-Object Tracking by Associating Every Detection Box[C]//Computer Vision – ECCV 2022. Cham: Springer, 2022: 1–21. DOI: 10.1007/978-3-031-20047-2_1.

[7] AHARON N, ORFAIG R, BOBROVSKY B Z. BoT-SORT: Robust Associations Multi-Pedestrian Tracking[EB/OL]. arXiv:2206.14651, 2022[2026-12-23]. https://arxiv.org/abs/2206.14651.

[8] Ultralytics. Multi-Object Tracking with Ultralytics YOLO[EB/OL]. [2026-12-23]. https://docs.ultralytics.com/modes/track/.

[9] Ultralytics. Model Prediction with Ultralytics YOLO[EB/OL]. [2026-12-23]. https://docs.ultralytics.com/modes/predict/.

[10] Ultralytics. Configuration[EB/OL]. [2026-12-23]. https://docs.ultralytics.com/usage/cfg/.

[11] Ultralytics. GNU Affero General Public License v3.0 (LICENSE)[EB/OL]. [2026-12-23]. https://github.com/ultralytics/ultralytics/blob/main/LICENSE.

[12] Ultralytics. License Ultralytics YOLO[EB/OL]. [2026-12-23]. https://www.ultralytics.com/license.

[13] BERNARDIN K, STIEFELHAGEN R. Evaluating Multiple Object Tracking Performance: The CLEAR MOT Metrics[J]. EURASIP Journal on Image and Video Processing, 2008, 2008: 1–10. DOI: 10.1155/2008/246309.

[14] MILAN A, LEAL-TAIXÉ L, REID I, et al. MOT16: A Benchmark for Multi-Object Tracking[EB/OL]. arXiv:1603.00831, 2016[2026-12-23]. https://arxiv.org/abs/1603.00831.

[15] WEN L, DU D, CAI Z, et al. UA-DETRAC: A New Benchmark and Protocol for Multi-Object Detection and Tracking[EB/OL]. arXiv:1511.04136, 2015[2026-12-23]. https://arxiv.org/abs/1511.04136.

[16] LIN T Y, MAIRE M, BELONGIE S, et al. Microsoft COCO: Common Objects in Context[C]//Computer Vision – ECCV 2014. Cham: Springer, 2014: 740–755. DOI: 10.1007/978-3-319-10602-1_48.

[17] BEWLEY A, GE Z, OTT L, et al. Simple Online and Realtime Tracking[C]//2016 IEEE International Conference on Image Processing (ICIP). 2016: 3464–3468. DOI: 10.1109/ICIP.2016.7533003.

[18] WOJKE N, BEWLEY A, PAULUS D. Simple Online and Realtime Tracking with a Deep Association Metric[C]//2017 IEEE International Conference on Image Processing (ICIP). 2017: 3645–3649. DOI: 10.1109/ICIP.2017.8296962.

[19] Pexels. Free Stock Photo & Video License[EB/OL]. [2026-12-23]. https://www.pexels.com/license/.

[20] Pexels. Video #854671[EB/OL]. [2026-12-23]. https://www.pexels.com/video/854671/.

[21] Ultralytics. Ultralytics YOLO: Object Detection, Instance Segmentation, Pose Estimation, Tracking[EB/OL]. [2026-12-23]. https://github.com/ultralytics/ultralytics.

## 附录 A 目录与复现命令

```text
TrafficLens/
├─ trafficlens/        # config / counter / analytics / media / pipeline / visualize / cli
├─ app.py              # Streamlit 仪表盘
├─ configs/            # highway_demo.yaml 与 eval/ 配置快照
├─ data/demo/          # 30 s 演示片段与预处理记录
├─ demo/               # 基线、主运行结果、截图、标注视频、讲解视频、日志
├─ docs/               # 设计、评估、报告、上游笔记、report_assets
├─ scripts/            # prepare_demo / download_models / evaluate / capture_dashboard
├─ tests/              # pytest 单元测试
├─ assets/raw/、outputs/  # 原始素材与运行工作目录（不提交 Git）
└─ requirements.txt / pyproject.toml / LICENSE / README.md
```

代码仓库：https://github.com/sensi000/trafficlens 。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv\Scripts\python.exe -m trafficlens analyze -c configs\highway_demo.yaml
.\.venv\Scripts\streamlit.exe run app.py
.\.venv\Scripts\python.exe scripts\evaluate.py --all
.\.venv\Scripts\python.exe -m pytest -q
```

## 附录 B 关键配置示例

演示配置 `configs/highway_demo.yaml` 的关键字段如下（完整文件以仓库为准；`configs/eval/*.yaml` 为评估时的完整快照；`events.csv` 共 17 列、`windows.csv` 共 8 列，字段定义见 `scripts/evaluate.py` 与 `docs/evaluation/README.md`）：

```yaml
source: data/demo/highway_demo.mp4
model: yolo11n.pt
tracker: bytetrack.yaml
conf: 0.25
iou: 0.5
imgsz: 640
device: cpu
classes: [car, motorcycle, bus, truck]
counting:
  lines:
    - name: mainline
      start: [0.18, 0.82]
      end: [1.00, 0.76]
      forward_label: 驶近
      backward_label: 驶离
  use_roi: true
  min_track_hits: 3
  count_once_per_line: true
analytics:
  flow_window_sec: 10.0
  occupancy_thresholds: [0.06, 0.14]
  occupancy_scale: 0.25
```
