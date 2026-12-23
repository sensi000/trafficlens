# TrafficLens 评估方法与人工真值说明

本目录保存 30 s 演示片段的**独立人工真值**、评估协议、机器可读结果与误差分析。
所有数字均来自本项目在真实运行中的输出；人工真值由独立人工标注得到，车辆枚举与类别判定先于查看流水线结果完成，
越线时刻的复核过程见 §2 末尾“独立性与复核记录”。

## 1. 数据与计数线

| 项目 | 值 |
|---|---|
| 源素材 | `assets/raw/pexels-854671.mp4`（Pexels #854671，1920×1080，25 fps，60 s，Pexels License） |
| 评估片段 | `data/demo/highway_demo.mp4`，0–30 s，1280×720，25 fps，750 帧，H.264/yuv420p，无音轨 |
| 高清备份 | `data/demo/highway_demo_1080p.mp4`（同 0–30 s，1920×1080；不随仓库提交） |
| 计数线 | `mainline`：`(0.18, 0.82) → (1.00, 0.76)`（归一化坐标，图像左上为原点） |
| ROI | `carriageway` 多边形：`(0.20,0.32) (0.65,0.32) (1.00,0.62) (1.00,1.00) (0.25,1.00) (0.20,0.80)`；`use_roi: true` |
| 方向 | 负侧 → 正侧为 forward（“驶近”）；车辆均从画面上方驶向镜头，越线方向为 forward |

几何要点（已用叠加预览确认，见 `assets/preview/eval/`）：

- 计数线在 y≈0.76–0.82 之间横贯两条迎面车道。车辆在画面中**下方**越线，越线时整车仍清晰可见。
- 线本身从 x=0.18 起，但 ROI 左边界在 y≈0.82 处约为 x≈0.2045，因此**有效计数段约为 x∈[0.2045, 1.00]**。
  两车道在越线处的 x 范围约为左车道 0.42–0.62、右车道 0.65–0.95，均完整落在有效线段与 ROI 内；
  x<0.2045 的部分仅为中央分隔带/路肩，不构成漏计。该结论需写入报告。
- 车辆锚点按系统定义取检测框**底边中点**。人工标注时以车辆可见的**最低点（前保险杠下缘/轮胎触地）**
  作为“底边中点”的人工对应物。注：YOLO 的检测框底边有时会包含车底阴影/余量，可能比人工看到的轮胎触地
  早 0.1–0.4 s 越线；这不影响事件计数，且完全落在 2.0 s 的匹配容差内（见 §4 的对照）。GT 时间因此保留
  0.1 s 量级，并视为“近似越线时刻”。

## 2. 人工真值标注流程（独立完成）

真值文件：`ground_truth.csv`。人工标注独立完成：车辆枚举、车道/类别判定与粗略越线时刻在查看流水线输出前确定；
之后仅依据全分辨率放大帧复核越线时刻与类别（见 §2 末尾“独立性与复核记录”），不复制检测/跟踪结果。

1. **全片概览**：以 2 fps 抽帧（带计数线、ROI、时间码）浏览 0–30 s，确认场景、车道、车辆类型与大致车流。
2. **越线带 25 fps 精查**：将 y∈[0.55, 1.00] 的“越线带”按 25 fps 抽帧，2 s 一组（50 帧/张）排成
   contact sheet；带内叠加计数线、ROI 边界与时间码。逐帧确认每辆车可见最低点越过计数线的**帧号**，
   再以 0.2–0.5 s 步长放大复核（`assets/preview/eval/zoom/`、`assets/preview/eval/bandstacks/`）。
3. **全画幅上下文**：对每辆车用全画幅帧确认车型/类别（`assets/preview/eval/f*.jpg`、`frame200_full.jpg` 等），
   避免只凭局部越线带误判车型。
4. **纳入/排除规则**（在 30 s 片段的播放区间内、以配置线/ROI 为准）：
   - **纳入**：在 0 ≤ t < 30 s 内，锚点从计数线负侧移动到正侧、且交点位于有效线段与 ROI 内的每辆车，记 1 次。
     人工锚点 = 车辆可见最低点；只计一次（`count_once_per_line` 精神）。
   - **排除（t=0 已过线）**：t=0 时已位于正侧的车辆不计。片段第 0 帧底部中央的深蓝色 BMW 已越过计数线
     （其检测框底部/锚点低于线），明确排除。它约在片段开始前越线。
   - **排除（t=30 前未越线）**：29–30 s 仍在线负侧的车辆不计。片段结尾（29–30 s）可见多辆远处来车，
     但最靠近的一辆在 t=29.92 s 时最低点仍高于 y≈0.55，未越线；全部排除。
   - 反向（正侧→负侧）穿越在片段内未观察到；画面中所有车辆均为驶近方向。
   - 遮挡：片段内无“被完全遮挡仍在越线”的车辆；有两组车辆前后相距很近（gt05/gt06 相隔约 0.4 s；
     gt01/gt02/gt03 连续），但均在越线带中可独立分辨。gt05 与 gt06 分属右/左车道，无相互遮挡。
5. **类别判定**（COCO 四类：car / motorcycle / bus / truck）：
   - 全部 14 辆均为轿车、掀背车或 SUV（car）；无摩托车、客车、货车。
   - 需特别说明的类别判定：**gt11 的紫红色 Suzuki Vitara（紧凑型 5 门 SUV）**，以及 **gt09 的深蓝色 Volvo XC90（SUV）**。
     全画幅帧（gt11：帧 409–425；gt09：帧 320–345）可见二者均为乘用 SUV（Suzuki 中网/车顶行李架/5 门承载式车身；
     Volvo 中网/SUV 车身），按 COCO 语义为 **car**，不是 truck。若检测器将其判为 truck，应记为**类别错误**
     （除非更改标签体系；本项目不调 GT 去迎合流水线）。
6. **时间不确定度**：人工越线时刻约 ±0.2–0.3 s（0.1 s 抽帧 + 0.2 s 放大复核）；匹配容差 2.0 s 远大于此。

### 真值摘要（0–30 s，mainline）

| 类别 | 数量 |
|---|---|
| car | 14 |
| motorcycle | 0 |
| bus | 0 |
| truck | 0 |
| **合计** | **14** |

事件列表见 `ground_truth.csv`。按 10 s 窗口：0–10 s 共 8 辆（gt01–gt08），10–20 s 共 3 辆（gt09–gt11），
20–30 s 共 3 辆（gt12–gt14）。

| gt_id | 越线时刻 (s) | 类别 | 车道 | 车辆（人工判读） |
|---|---|---|---|---|
| gt01 | 0.30 | car | 左 | 红色 Audi A3 掀背 |
| gt02 | 0.88 | car | 右 | 白色 Vauxhall/Opel Astra 掀背 |
| gt03 | 1.55 | car | 左 | 黑色 Audi A4 轿车 |
| gt04 | 2.30 | car | 左 | 灰色 VW 掀背/MPV |
| gt05 | 3.05 | car | 右 | 红色 Nissan Qashqai 跨界 |
| gt06 | 3.45 | car | 左 | 黑色紧凑型 MPV/掀背 |
| gt07 | 7.10 | car | 左 | 深蓝/灰色 VW Golf 掀背 |
| gt08 | 9.70 | car | 右 | 白色 BMW 1 系掀背 |
| gt09 | 13.60 | car | 左 | 深蓝色 Volvo XC90 SUV |
| gt10 | 15.40 | car | 右 | 深灰/黑色 Citroën DS3 |
| gt11 | 16.65 | car | 左 | 紫红色 Suzuki Vitara 紧凑 SUV（类别判定见 §2 第 5 条） |
| gt12 | 23.10 | car | 左 | 银色 Audi A4 轿车 |
| gt13 | 24.00 | car | 右 | 银色 Peugeot 307/308 掀背 |
| gt14 | 26.50 | car | 右 | 蓝色 VW Polo 掀背 |

> **独立性与复核记录（如实说明）**：14 辆车的枚举、车道/类别判定与粗略越线时刻是在查看流水线
> `events.csv` 之前，用 2 fps 全画幅 + 5/10 fps 越线带 + 25 fps 精查表独立完成的。随后与流水线事件
> 对比时发现：手工读表时把计数线在 tile 中的行位置看低，导致越线时刻估计系统性偏晚约 0.2–0.4 s；
> 另有 Suzuki 类别分歧。于是对每辆车用 0.2 s 步长的全分辨率放大条带重新读取“可见最低点接触线”的
> 时刻（见 `assets/preview/eval/zoom/`），并据此更新 GT 时间；**未直接复制流水线时间戳**。
> `events.csv` 仅用于“定位需要复核的时间段”，Suzuki 的类别经全画幅帧复核后维持 car。
> 由于匹配容差为 2.0 s，上述时间复核不影响任何匹配结论；与 baseline 的唯一实质分歧是 Suzuki 的类别
> （conf_0.40 额外出现的 Volvo 类别问题见 §4.2）。
>
> 文件指纹：`ground_truth.csv` 写于 2026-12-23 13:17 +08:00，
> SHA-256 `092f581fdcbefac1257ae213083ebc19ce196e7cbdb924ce8fff9f787c281a10`。
> 标注工具（临时脚本）位于 `assets/preview/eval/`：`gt_sheets.py`、`bandline_stacks.py`、
> `viz_line.py`；它们是标注辅助，不参与评估流水线。

## 3. 评估协议

- 流水线入口：`trafficlens.pipeline.analyze_video`（`docs/design.md` §7），默认输入
  `data/demo/highway_demo.mp4`、配置 `configs/highway_demo.yaml`。
- 事件匹配（严格主指标）：要求**同类别**且 `|pred_time − gt_time| ≤ 2.0 s`（可配置）。
  在所有可行配对中按“时间差最小”贪心匹配；如时间差并列则按时间更早者优先。每个 GT/预测事件最多匹配一次。
  未匹配 GT = 漏计（FN）；未匹配预测 = 多计（FP）。
- 计数指标（任务书要求的主指标）：`count_error = predicted − GT`、`abs_error = |predicted − GT|`、
  `relative_error = abs_error / GT`、分车型 predicted/GT/error；以及事件级 FN/FP 列表。
- 诊断指标（不改变主指标）：
  - **count-only / class-agnostic**：忽略类别、仅按 2.0 s 时间窗匹配，用来区分“计数错误”与“分类错误”；
  - **类别一致率**：在 class-agnostic 匹配对中类别相同的比例。
- 速度指标：`summary.run.processing_sec`（仅推理循环）与 `processing_fps`（帧数/processing_sec）；
  另记录脚本墙钟时间。消融/基线设置 `output.save_video: false`，故 **FPS 不包含标注视频编码开销**；
  含标注视频编码的速度对照直接使用 Lead 的主演示运行 `outputs/demo/`（`save_video=true`，`reference_video` 参考行），
  **未重复运行 30 s 基线**。6 次评估运行全部 `device: cpu`、串行执行，避免相互抢占。
- 每个运行写入独立目录 `outputs/eval/<run_id>/`（`summary.json`、`events.csv`、`windows.csv`、`config.yaml`，
  可选 `annotated.mp4`；评估脚本另写 `metrics.json`）；`run_id` 含本地时间戳（`YYYYMMDD-HHMMSS`），便于复现。
  配置快照在 `configs/eval/`。

### 3.1 运行清单与静态配置

`configs/eval/*.yaml` 是由基线配置 `configs/highway_demo.yaml` 自动生成的**完整配置快照**
（`scripts/evaluate.py --write-configs`），只改一个变量或仅把 `output.save_video` 置为 false；
`evaluate.py` 每次运行前都会断言快照 = 基线 + 声明的 overrides，防止配置漂移。

| run_name | 变量 | 基线 | 变体 | 配置文件 |
|---|---|---|---|---|
| `baseline` | — | yolo11n.pt / conf 0.25 / bytetrack.yaml / imgsz 640 | 同左 | `configs/eval/baseline.yaml` |
| `yolo11s` | model | yolo11n.pt | yolo11s.pt | `configs/eval/yolo11s.yaml` |
| `conf_0.15` | conf | 0.25 | 0.15 | `configs/eval/conf_0.15.yaml` |
| `conf_0.40` | conf | 0.25 | 0.40 | `configs/eval/conf_0.40.yaml` |
| `botsort` | tracker | bytetrack.yaml | botsort.yaml | `configs/eval/botsort.yaml` |
| `imgsz_480` | imgsz | 640 | 480 | `configs/eval/imgsz_480.yaml` |

- **6 次运行 = 基线 + 5 组单变量消融**，均 `device: cpu`、`save_video: false`、同一 30 s 片段、
  同一 line/ROI/classes/analytics，**串行**执行（2026-12-23 13:24–13:35，共约 11.5 min）；
  每次使用新的时间戳目录 `outputs/eval/<YYYYMMDD-HHMMSS>_<run_name>/`，内含
  `summary.json`、`events.csv`、`windows.csv`、`config.yaml`（管线写出）与 `metrics.json`（评估脚本写出）。
- `imgsz 720` 原任务列为可选；考虑 CPU 预算与 6 次串行时长，本次**未跑**，在报告“局限”中说明。
- 参考行 `reference_main_demo` 直接读取 Lead 的主演示运行 `outputs/demo/`（`save_video=true`，含标注视频编码），
  用于对比“含/不含视频编码”的速度与被报告引用的主结果；它**不属于** 6 次消融。
- 冒烟测试（3 s 片段、基线配置）：预测 4 / GT(t<3 s) 4，4/4 匹配；processing 10.26 s、7.31 fps、墙钟 18.30 s；
  原始输出在 `outputs/eval/sanity/`（`--smoke` 可重现）。该测试只验证接口/匹配逻辑，不计入结果表。

## 4. 结果（6 次评估运行：基线 + 5 组单变量消融，CPU，`save_video=false`）

人工真值：14 辆，全部 car；10 s 窗口 8/3/3。6 次运行全部 `pred_total = 14`、`GT = 14`、
`count_error = 0`、`abs_error = 0`、`rel_error = 0.0%`，**总计数准确率 100%**；
class-agnostic 匹配全部 14/14；分时窗口全部 8/3/3。所有 14 个物理车辆均被检测并计数一次，
在**计数意义**下无漏计、无多计、无重复；`errors.csv` 中的 FN/FP 全部来自类别错配（见 §4.2）。

### 4.1 主表（`docs/evaluation/results.csv` / `ablation.csv`）

| run | 变量=变体 | pred/GT 总数 | count 误差 | car pred/GT | truck pred/GT | class-aware 匹配 (FP/FN) | class-aware 0.6 s | class-agnostic | processing (s) | FPS | wall (s) | ΔFPS vs baseline |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | — | 14/14 | 0 | 13/14 | 1/0 | 13 (1/1) | 13 | 14/14 | 99.195 | 7.56 | 107.392 | 0.00% |
| yolo11s | model=yolo11s.pt | 14/14 | 0 | 14/14 | 0/0 | **14 (0/0)** | 14 | 14/14 | 161.804 | 4.64 | 162.131 | −38.62% |
| conf_0.15 | conf=0.15 | 14/14 | 0 | 13/14 | 1/0 | 13 (1/1) | 13 | 14/14 | 112.828 | 6.65 | 113.138 | −12.04% |
| conf_0.40 | conf=0.40 | 14/14 | 0 | 12/14 | 2/0 | 12 (2/2) | 12 | 14/14 | 105.262 | 7.13 | 105.742 | −5.69% |
| botsort | tracker=botsort.yaml | 14/14 | 0 | 13/14 | 1/0 | 13 (1/1) | 13 | 14/14 | 124.842 | 6.01 | 125.104 | −20.50% |
| imgsz_480 | imgsz=480 | 14/14 | 0 | 14/14 | 0/0 | **14 (0/0)** | 14 | 14/14 | 75.386 | 9.95 | 75.635 | +31.61% |
| *reference_main_demo*（参考，含视频编码） | default + `save_video=true` | 14/14 | 0 | 13/14 | 1/0 | 13 (1/1) | 13 | 14/14 | 161.878 | 4.63 | 170.43 | 不适用 |

- 表中 class-aware 使用 2.0 s 容差；`FP/FN` 指 class-aware 下的事件级多计/漏计。`class-agnostic` 为忽略类别的 2.0 s 匹配诊断。
  `motorcycle`、`bus` 在所有运行中 GT/pred 均为 0；`car + truck = 14`。
- **2.0 s 与 0.6 s 两种容差的匹配结果完全一致**：所有已匹配事件的时间差 ≤ 0.29 s（Suzuki，16.36 s vs GT 16.65 s），
  其余 ≤ 0.08 s（Volvo，13.52 s vs GT 13.60 s）；无事件接近 2.0 s 或 0.6 s 边界。因此结论对时间容差不敏感。
- `reference_main_demo` 即 Lead 的主演示运行 `outputs/demo/`（`save_video=true`），仅作“含标注视频编码”的速度/结果参考，
  **不计入 6 次消融**；`ablation.csv` 只含前 6 行。
- 原始输出：`outputs/eval/20261223-132402_baseline/`、`20261223-132549_yolo11s/`、`20261223-132832_conf_0.15/`、
  `20261223-133025_conf_0.40/`、`20261223-133211_botsort/`、`20261223-133416_imgsz_480/`（各含
  `summary.json`、`events.csv`、`windows.csv`、`config.yaml`、`metrics.json`）；日志 `outputs/eval/batch_20261223-132400.log`。

### 4.2 逐事件误差与原因分析（`docs/evaluation/errors.csv`，共 12 行）

| run | 误差 | 事件与时间 | 说明 |
|---|---|---|---|
| baseline / conf_0.15 / botsort / reference | 1 FN + 1 FP | gt11：GT car@16.65 s；pred **truck**@16.36 s（track 86/79/83） | 同一辆 Suzuki Vitara（SUV）被 yolo11n 判为 truck，dt=0.29 s；总计数不受影响 |
| conf_0.40 | 额外 1 FN + 1 FP | gt09：GT car@13.60 s；pred **truck**@13.52 s（track 51） | 同一辆 Volvo XC90（SUV）在 conf 0.40 下变为 truck；总计数不受影响 |
| yolo11s | 无 | — | 两辆 SUV 均判为 car（Volvo 0.87、Suzuki 0.83），class-aware 14/14 |
| imgsz_480 | 无 | — | 两辆 SUV 均判为 car（Volvo 0.59、Suzuki 0.53），class-aware 14/14 |

**根因（由两次运行的事件推断，非直接读取原始候选框）**：yolo11n 对 SUV 很可能同时产生 `car` 与 `truck` 两个竞争假设，
且 `truck` 的置信度略高；conf 0.25 时跟踪器选到了 `car`，conf 0.40 时 `car` 候选被阈值滤掉而只剩 `truck`：

| 车辆 | 基线（conf 0.25）观测 | 观测到的 car / truck 事件置信度 | conf 0.40 后观测 |
|---|---|---|---|
| gt09 Volvo XC90 | car @13.52 s，0.4467 | car 0.4467（baseline）/ truck 0.4513（conf 0.40） | truck 0.4513 事件保留，car 事件消失 → 类别错误 |
| gt11 Suzuki Vitara | truck @16.36 s，0.5265 | truck 0.5265（baseline、conf 0.15、conf 0.40 均同）；未观测到 car 事件 | 仍为 truck 0.5265 |

注：置信度 0.4513 > 0.4467，与“conf 0.40 下只剩 truck”一致；但候选框级别的原始输出未在评估中落盘，
因此这里用“推断”表述，不把它当作已直接验证的检测器内部行为。

因此 **conf 0.40 并未减少任何多计（本片段本来就没有多计），反而把 Volvo 的 car 假设过滤掉，使 class-aware 从 13 降到 12**；
SUV→truck 的错误假设置信度反而更高，靠“提高置信度阈值”无法修正类别混淆。相比之下，更大的模型（yolo11s）或更小的输入尺寸（imgsz 480）
在本片段上都把两辆 SUV 判为 car。Suzuki 的 GT 类别经人工全画幅复核维持 car，**未为迎合流水线而修改 GT**；
conf_0.40 的 Volvo 同理。

**基线与全部预测事件对照（时间单位 s）**：

| gt_id | GT 时刻 | GT 类别 | baseline 预测时刻 | baseline 类别 | Δt | yolo11s 类别 | imgsz_480 类别 |
|---|---|---|---|---|---|---|---|
| gt01 | 0.30 | car | 0.32 | car | +0.02 | car | car |
| gt02 | 0.88 | car | 0.92 | car | +0.04 | car | car |
| gt03 | 1.55 | car | 1.56 | car | +0.01 | car | car |
| gt04 | 2.30 | car | 2.32 | car | +0.02 | car | car |
| gt05 | 3.05 | car | 3.04 | car | −0.01 | car | car |
| gt06 | 3.45 | car | 3.48 | car | +0.03 | car | car |
| gt07 | 7.10 | car | 7.12 | car | +0.02 | car | car |
| gt08 | 9.70 | car | 9.64 | car | −0.06 | car | car |
| gt09 | 13.60 | car | 13.52 | car | −0.08 | car | car |
| gt10 | 15.40 | car | 15.44 | car | +0.04 | car | car |
| gt11 | 16.65 | car | 16.36 | **truck** | −0.29 | car | car |
| gt12 | 23.10 | car | 23.08 | car | −0.02 | car | car |
| gt13 | 24.00 | car | 24.00 | car | 0.00 | car | car |
| gt14 | 26.50 | car | 26.48 | car | −0.02 | car | car |

其他运行的预测时刻与 baseline 差异 ≤0.04 s（botsort 末事件 26.44；yolo11s 23.12），不影响匹配。
yolo11n 的“truck 误判”集中在两辆 SUV，且与置信度阈值/模型/输入尺寸相关；所有运行的**计数级**漏计/多计均为 0，
`errors.csv` 中的 12 行 FN/FP 全部是**类别错配**（6 组 FN/FP 对，其中 conf_0.40 有 2 对）。

### 4.3 速度与开销

- 6 次运行（不含视频编码）：baseline 99.195 s / 7.56 fps；yolo11s 161.804 s / 4.64 fps（相对 baseline
  FPS −38.62%，processing 时长 ×1.63）；conf_0.15 112.828 s / 6.65 fps（−12.04%）；conf_0.40 105.262 s / 7.13 fps（−5.69%）；
  botsort 124.842 s / 6.01 fps（−20.50%）；imgsz_480 75.386 s / 9.95 fps（**+31.61%，最快**）。
- 含标注视频编码的参考运行：161.878 s / 4.63 fps（wall 170.43 s），相对无视频 baseline：
  processing +62.68 s（+63.2%）、FPS −38.8%。即在该 CPU 上，720p 标注视频的绘制与 x264 编码约占三分之一以上吞吐，
  因此消融表使用 `save_video=false` 的纯推理 FPS，避免把编码开销混入模型/参数对比。
- **FPS 波动**：同一默认配置在 Dashboard autorun 中测得 processing 131.14 s / 5.72 fps（含视频编码），
  而 CLI 主演示为 161.878 s / 4.63 fps；CPU 共享环境下 FPS 存在约 ±20% 的运行间波动。
  因此 FPS 的绝对值仅作本机参考，消融之间应看相对趋势；计数/类别结论不受影响。
- 墙钟时间 ≈ processing + 模型加载/初始化（约 0.1–8 s）；脚本中全部 6 次运行于 13:24:02–13:35:32 完成，共约 11.5 min。

### 4.4 结论（供报告引用）

1. **总计数（主指标）**：6 次运行全部 14/14（count error 0，相对误差 0%），分时 8/3/3 与 GT 完全一致；
   事件级 class-agnostic 匹配 14/14。说明在本演示片段上，虚拟线 + ByteTrack/BoT-SORT + 计数模块能准确完成“每车计一次”。
2. **默认配置（yolo11n / conf 0.25 / bytetrack / 640 / CPU）**：总计数 14/14；严格 class-aware 13/14（P=R=F1=0.9286），
   唯一错误是把 Suzuki Vitara 判为 truck（16.36 s vs GT 16.65 s）；处理 99.195 s（7.56 fps）。
3. **类别正确性**：yolo11s 与 imgsz 480 均达到 class-aware 14/14；yolo11s 以 4.64 fps（−38.62%）换取类别修正；
   imgsz 480 在本片段上同时做到 14/14 与 9.95 fps（+31.61%），是本次消融中准确率/速度折中最好的配置。
   conf 0.40 反而把 class-aware 降到 12/14（Volvo 与 Suzuki 均判 truck）；降低 conf 到 0.15 与 baseline 相同（13/14）。
   BoT-SORT 与 ByteTrack 计数结果相同（均 14/14，class-aware 13/14），但 BoT-SORT 慢约 20.5%。
4. **默认配置取舍**：保持 yolo11n 作为默认可在 CPU 上获得 7.56 fps、总计数 100% 的结果；其局限是 SUV 的
   car/truck 类别混淆，报告应同时给出 count-level 与 class-aware 两组数字，并点明 16.36–16.65 s 的 Suzuki 事件。
   若应用更看重类别正确性，可选用 yolo11s 或 imgsz 480，但需注意本结论仅来自单片段 14 个事件。
5. **消融解读限制**：本片段仅 14 个事件且全部为 car、车辆较近且分辨率高；yolo11s 与 imgsz 480 的 14/14 不能外推到
   小目标/远景/摩托车/货车/夜间场景。`imgsz 720` 未跑；每个配置仅 1 次运行；FPS 存在 ±20% 的 CPU 波动。
   1 个事件的差异即对应 7.1 个百分点的 class-aware 准确率，因此应结合事件级错误表阅读。

### 4.5 文件清单与校验

| 文件 | 内容 |
|---|---|
| `docs/evaluation/ground_truth.csv` | 14 条人工真值（SHA-256 `092f581fdcbefac1257ae213083ebc19ce196e7cbdb924ce8fff9f787c281a10`） |
| `docs/evaluation/results.csv` | 7 行 = 6 次评估运行 + 1 行 `reference_main_demo`（57 列：run/参数/设备/save_video/总数/count 误差/class-aware/class-agnostic/0.6 s 稳健性/分车型/分时窗口/processing/fps/wall/output_dir/notes 等） |
| `docs/evaluation/ablation.csv` | 6 行 = 基线 + 5 组消融，含变量、取值、相对 baseline 的计数与 FPS 差值 |
| `docs/evaluation/errors.csv` | 12 行 = 6 组 FN/FP 对（baseline 2、conf_0.15 2、conf_0.40 4、botsort 2、reference 2；yolo11s、imgsz_480 为 0），每行含 GT/预测类别、时刻、真实 track_id、Δt 与原因 |
| `docs/evaluation/metrics.json` | 机器可读全量结果：6 次 runs + reference（主演示、sanity）+ GT 指纹 + 协议 + 汇总 + 每次运行的完整事件列表/匹配对/错误列表 |
| `configs/eval/*.yaml` | 6 个静态完整配置快照 |
| `outputs/eval/<run_id>/`、`outputs/eval/sanity/`、`outputs/eval/batch_*.log` | 原始运行产物与日志 |

`metrics.json` 交叉校验：`runs` 6 条、`reference_runs` 2 条（`reference_main_demo`、`sanity`）；GT 的 SHA-256 与
`ground_truth.csv` 实际文件一致；`results.csv` 每行的 GT/pred/误差与 `metrics.json` 一致。

> 版本库说明：`outputs/`（含 `outputs/eval/<run_id>/` 原始产物与 `outputs/demo/` 主演示）被 `.gitignore` 忽略，
> 公开仓库只提交 `docs/evaluation/` 下的真值/结果表/metrics.json、`configs/eval/` 静态配置与 `scripts/evaluate.py`；
> 原始运行目录保留在本地。`data/demo/highway_demo_1080p.mp4` 同样被忽略（见 `data/demo/README.md`）。
> 若需完全复现，按 §5 命令重跑即可得到新的时间戳目录与等价表格。

## 5. 复现命令

```powershell
# 1) 生成演示片段（已提交的 clip 可直接使用）
.venv\Scripts\python.exe scripts\prepare_demo.py

# 2) 基线 + 5 组单变量消融（共 6 次运行，串行）并刷新 results/ablation/errors/metrics
.venv\Scripts\python.exe scripts\evaluate.py --all

# 3) 只跑指定配置，或重建表格
.venv\Scripts\python.exe scripts\evaluate.py --runs baseline
.venv\Scripts\python.exe scripts\evaluate.py --aggregate

# 4) 不重新推理，直接对已有运行目录打分（主演示参考行即由此生成）
.venv\Scripts\python.exe scripts\evaluate.py --score-only outputs/demo --label reference_main_demo --wall-sec 170.43

# 5) 3 s 低开销冒烟测试
.venv\Scripts\python.exe scripts\evaluate.py --smoke
```

> 说明：`--all` 每次都会新建带时间戳的 `outputs/eval/<run_id>/` 并替换 `docs/evaluation/metrics.json` 中同名 run 的当前记录
> （旧记录保留在 `history` 字段；旧目录不删除）。本目录当前记录的 6 次运行及 `outputs/demo` 参考行均为 2026-12-23
> 的真实运行结果，除非需要复现，否则不必重跑。
