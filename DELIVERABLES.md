# TrafficLens 交付清单

> 课程/个人项目 · 2026-12-23 · 基于 [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics) `8.4.254` 的功能扩展

## 1. 项目地址与基础信息

| 项目 | 内容 |
|:---|:---|
| **GitHub 仓库（public）** | <https://github.com/sensi000/trafficlens> |
| 上游开源项目 | [ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)（AGPL-3.0） |
| 项目定位 | 在 YOLO11 + ByteTrack 之上扩展虚拟越线计数、ROI 过滤、分时流量、2D 占用率代理、拥堵分级、证据导出与 Streamlit 仪表盘 |
| 代码许可 | GNU AGPL-3.0（见 `LICENSE` 与 `NOTICE`）；演示片段来自 Pexels #854671（Pexels License） |
| 硬件/环境 | Intel i7-14700HX；纯 CPU；Python 3.10.11、PyTorch 2.6.0+cpu、Ultralytics 8.4.254、OpenCV 5.0.0、Streamlit 1.65.0 |

## 2. 提交物索引

| 要求 | 交付物 | 位置 |
|:---|:---|:---|
| GitHub 项目地址 | 公开仓库 | <https://github.com/sensi000/trafficlens> |
| 代码 | 完整可运行项目（检测/计数/统计/可视化/CLI/仪表盘/测试/评估） | 仓库根目录；入口见 README |
| 运行演示 | 约 69 s 演示片（标题 + 30 s 标注视频 + 仪表盘 + CLI + 结果） | `demo/trafficlens_walkthrough.mp4` |
| 运行演示 | 30 s 原始标注视频（H.264，1280×720） | `demo/annotated_demo.mp4` |
| 运行演示 | 仪表盘与标注截图（首屏、运行中、KPI/视频、图表、事件、标注帧、首帧预览） | `demo/screenshots/` |
| 运行演示 | CLI 主运行日志 | `demo/run_log.txt` |
| 运行演示 | 主运行结果（summary / events / windows / config） | `demo/results/` |
| 实验报告 | PDF（15 页，推荐阅读） | `docs/experiment_report.pdf` |
| 实验报告 | DOCX（可编辑） | `docs/experiment_report.docx` |
| 实验报告 | Markdown 源 | `docs/experiment_report.md` |
| 实验报告 | 报告插图与生成脚本 | `docs/report_assets/` |
| 评估证据 | 人工真值、评估说明、6 次运行结果、消融表、错误清单、指标 JSON | `docs/evaluation/` |
| 上游阅读记录 | Ultralytics 文档/论文/许可证核验与基线记录 | `docs/upstream_notes.md`、`demo/baseline/` |

## 3. 主实验结果（30 s 演示片段，14 个人工真值事件）

- 配置：`yolo11n.pt`、显式 `bytetrack.yaml`、`conf=0.25`、`imgsz=640`、CPU、`save_video=true`。
- 计数：**14 / 14（100%）**，类别无关匹配 0 FP / 0 FN；分时 8 / 3 / 3 与真值一致。
- 严格类别匹配：13 / 14 = 92.86%；唯一错误为 t≈16.65 s 的 Suzuki Vitara 被判为 `truck`（t=16.36 s，0.527）。
- 处理速度：4.63 fps、161.878 s（含标注视频编码）；端到端墙钟 170.43 s；同配置无视频基线 7.56 fps / 99.195 s。
- 流量：平均 28.0 辆/min、峰值 48.0 辆/min（0–10 s）。
- 占用率代理：平均 12.51%、峰值 37.12%；窗口 18.26% / 10.21% / 9.05%；整体拥堵等级“缓行”。
- 消融（6 次运行 = 1 基线 + 5 单变量）：`yolo11s` 与 `imgsz 480` 均达到 14/14 类别匹配；`yolo11s` 4.64 fps、`imgsz 480` 9.95 fps；`conf 0.40` 类别一致降至 12/14；BoT-SORT 6.01 fps。详见 `docs/evaluation/results.csv` 与报告 §5.5。

## 4. 验证记录

| 检查 | 结果 |
|:---|:---|
| 上游原始示例（`yolo predict` on `bus.jpg`） | 成功：4 persons + 1 bus，223.1 ms；归档 `demo/baseline/` |
| 单元/轻量集成测试 | `pytest -q` → **161 passed**（约 10 s） |
| CLI 主运行 | 成功，750 帧 / 30 s，产物齐全 |
| Streamlit 仪表盘 `?autorun=1` | 成功，KPI 与产物一致（131.14 s / 5.72 fps，与 CLI 计数/占用率完全一致） |
| Streamlit 上传路径 | 成功：3 s 片段（4 辆车）→ 总计数 4、无异常、产物齐全 |
| 评估与消融 | 6 次串行运行完成（基线 + 5 变体），结果与错误清单已归档 |
| 权重下载脚本 | SHA-256 校验通过（`yolo11n.pt`、`yolo11s.pt`） |
| 素材与许可 | Pexels #854671 使用说明、AGPL-3.0、NOTICE 已记录 |

## 5. 一键复现

```powershell
cd TrafficLens
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv\Scripts\python.exe -m trafficlens analyze -c configs\highway_demo.yaml
.\.venv\Scripts\streamlit.exe run app.py
.\.venv\Scripts\python.exe -m pytest -q
```

权重不随仓库提交；详细说明见 `README.md`。复现评估运行 `python scripts\evaluate.py --all`（CPU 约 11–15 分钟，原始输出在 `outputs/eval/`，汇总表会更新 `docs/evaluation/`）。

## 6. 备注

- 本仓库是课程/个人项目，不是 Ultralytics 官方产品；未修改上游源码，未重新训练权重。
- 报告中的运动计数、类别混淆、2D 占用率代理、启发式阈值、单片段评估等限制均已在正文中如实说明；没有速度估计与轨迹级 MOT 指标。
- 权重文件 `*.pt`、原始 60 s 素材 `assets/raw/`、虚拟环境 `.venv/` 与运行时输出 `outputs/` 均由 `.gitignore` 排除；演示片段与最终产物已提交。
- 演示素材作者/标题因 Pexels 页面 403 未能可靠获取，按视频 ID 与 URL 标注；Pexels License 不等于 AGPL，详见 `NOTICE` 与 `data/demo/README.md`。
