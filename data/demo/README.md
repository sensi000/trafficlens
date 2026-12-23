# TrafficLens 演示片段（Demo clip）

## 来源与许可

- **来源**：Pexels 视频 **#854671** — <https://www.pexels.com/video/854671/>
- **许可证**：Pexels License（<https://www.pexels.com/license/>）。可免费用于商业/非商业项目，
  允许修改（裁剪、缩放、重编码）；不得将原片作为独立素材转售、不得暗示 Pexels 或作者背书。
  本项目仅将裁剪后的片段用于车流计数演示与课程实验报告，并在报告中注明来源。
- **作者/标题**：标注时 Pexels 页面向自动抓取返回 HTTP 403，未能可靠取得作者与标题；
  因此以 **Pexels 视频 ID 854671 + URL** 标识素材，不臆造作者信息。
- **原始文件**：`assets/raw/pexels-854671.mp4`（1920×1080，25 fps，约 60.04 s，1501 帧，含 AAC 音轨；
  git-ignored，不随仓库提交）。

## 交付片段

| 文件 | 规格 | 用途 | 是否提交 |
|---|---|---|---|
| `highway_demo.mp4` | 1280×720，25 fps，750 帧（0–30 s），H.264 High / yuv420p，无音轨，`+faststart` | 演示、评估、Streamlit 内置输入 | 是 |
| `highway_demo_1080p.mp4` | 1920×1080，25 fps，750 帧（0–30 s），H.264 High / yuv420p，无音轨，`+faststart` | 可选高分辨率检查（非评估主输入） | 否（`.gitignore`：`data/demo/*_1080p.mp4`） |
| `highway_demo_first_frame.jpg` | 720p 首帧 | 预览/文档 | 是 |
| `build_report.json` | 生成与解码校验报告（OpenCV 逐帧解码计数） | 可复现性 | 是 |

- **片段区间**：源视频 0–30 s（源本身 25 fps CFR；按 `-ss 0 -t 30 -frames:v 750` 精确保留 750 帧，
  **不丢帧、不补帧**）。
- **缩放/裁剪**：1920×1080 → 1280×720，3:2 全画幅 Lanczos 缩放，**不裁剪、不加黑边**（`scale=1280:720:flags=lanczos,setsar=1`）。
  计数线/ROI 均以归一化坐标定义，因此 720p 与 1080p 版本几何完全一致。
- **编码**：`libx264 -preset slow -crf 18 -profile:v high -pix_fmt yuv420p`，`-an` 去音轨，
  `-movflags +faststart`（moov 前置，便于网页播放）；1080p 版为 `-preset medium -crf 20`。
- **校验（OpenCV，`scripts/prepare_demo.py` 实测）**：

| 文件 | 分辨率 | fps | 容器帧数 | 逐帧解码 | 时长 | 大小 |
|---|---|---|---|---|---|---|
| `highway_demo.mp4` | 1280×720 | 25.0 | 750 | 750/750 成功 | 30.0 s | 12,648,307 B |
| `highway_demo_1080p.mp4` | 1920×1080 | 25.0 | 750 | 750/750 成功 | 30.0 s | 17,479,662 B |

  SHA-256：`highway_demo.mp4` = `f129deb1b56d2732b97492154ed903e0611e582933a300f8d3d229ed9d221d63`。

## 重新生成

```powershell
.venv\Scripts\python.exe scripts\prepare_demo.py            # 720p + 1080p + 首帧 + 校验
.venv\Scripts\python.exe scripts\prepare_demo.py --skip-1080p
```

脚本使用 `imageio-ffmpeg` 自带的 ffmpeg 可执行文件（无需系统 PATH 中的 ffmpeg），
并使用 OpenCV 对输出做逐帧解码校验；任何分辨率/帧率/帧数不符都会以非零退出码失败。

## 与评估的关系

- `configs/highway_demo.yaml` 的 `source` 指向 `data/demo/highway_demo.mp4`；计数线 `mainline`
  与 ROI `carriageway` 均定义在归一化坐标下，适用于这两个分辨率版本。
- 人工真值、匹配容差与评估协议见 [`docs/evaluation/README.md`](../../docs/evaluation/README.md)
  与 [`docs/evaluation/ground_truth.csv`](../../docs/evaluation/ground_truth.csv)。

## 画面内容说明

片段为一条双向分隔高速公路的迎面车流（相机位于跨线桥/路侧高处，镜头固定）：画面右侧两条车道
为迎面驶来的车辆，车辆从画面上方远处驶向下方镜头；30 s 内共 **14 辆**车越过配置的 `mainline`
（全部为 car，无摩托车/客车/货车；详见真值文件）。场景无夜间、雨雪或明显运动模糊，适合作为
交通计数演示与消融对比。
