#!/usr/bin/env python3
"""Build the TrafficLens walkthrough reel (silent, 1600x900, 25 fps H.264).

The reel combines a title card, the full 30 s annotated demo video, dashboard
screenshots, a CLI terminal card and a results summary. It is a convenience
deliverable; the raw artifacts (annotated video, screenshots, CSVs, JSON and
report) remain the primary evidence.

Usage:
    python scripts/build_demo_reel.py
    python scripts/build_demo_reel.py --out demo/trafficlens_walkthrough.mp4
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
W, H, FPS = 1600, 900, 25

NAVY = (11, 18, 32)
TEAL = (18, 184, 166)
TEAL_LIGHT = (84, 227, 208)
AMBER = (255, 176, 32)
CORAL = (255, 93, 108)
WHITE = (238, 246, 252)
MUTED = (154, 172, 190)
PANEL = (18, 29, 44)
FONT_BODY = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"
FONT_MONO = r"C:\Windows\Fonts\consola.ttf"

_font_cache: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    path = {"body": FONT_BODY, "bold": FONT_BOLD, "mono": FONT_MONO}[kind]
    key = (path, size)
    if key not in _font_cache:
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


def has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def rounded_mask(size: tuple[int, int], radius: int) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=255)
    return mask


def base_canvas() -> Image.Image:
    """Dark brand background with grid, glow and vignette."""
    y = np.linspace(0, 1, H)[:, None]
    top = np.array([10, 17, 30], dtype=np.float32)
    bottom = np.array([10, 36, 42], dtype=np.float32)
    arr = (top[None, None, :] * (1 - y[:, :, None]) + bottom[None, None, :] * y[:, :, None])
    arr = np.repeat(arr, W, axis=1)
    # subtle horizontal grid
    for gy in range(0, H, 80):
        arr[gy, :, :] = arr[gy, :, :] + 5
    canvas = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([1120, -280, 1900, 360], fill=(18, 184, 166, 75))
    gd.ellipse([-260, 560, 520, 1250], fill=(255, 176, 32, 38))
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    canvas.alpha_composite(glow)
    return canvas


def add_header(canvas: Image.Image, eyebrow: str, title: str, page: str) -> None:
    d = ImageDraw.Draw(canvas)
    d.text((84, 58), eyebrow.upper(), font=font("bold", 20), fill=TEAL_LIGHT)
    d.text((84, 88), title, font=font("bold", 46), fill=WHITE)
    tw = d.textlength(title, font=font("bold", 46))
    d.rectangle([84, 152, 84 + int(tw), 156], fill=TEAL)
    d.text((W - 84, 62), page, font=font("mono", 22), fill=MUTED, anchor="ra")


def add_footer(canvas: Image.Image, page: int) -> None:
    d = ImageDraw.Draw(canvas)
    d.text(
        (84, H - 48),
        "TrafficLens · 基于 Ultralytics YOLO 的视频车流智能计数与分析系统",
        font=font("body", 18),
        fill=(132, 152, 172),
    )
    d.text((W - 84, H - 48), f"{page:02d}", font=font("mono", 20), fill=(132, 152, 172), anchor="ra")


def paste_card(
    canvas: Image.Image,
    image_path: Path,
    box: tuple[int, int, int, int],
    *,
    radius: int = 18,
    shadow: bool = True,
    border: tuple[int, int, int, int] = (255, 255, 255, 34),
) -> None:
    src = Image.open(image_path).convert("RGB")
    bw, bh = box[2] - box[0], box[3] - box[1]
    scale = min(bw / src.width, bh / src.height)
    size = (max(1, int(round(src.width * scale))), max(1, int(round(src.height * scale))))
    src = src.resize(size, Image.LANCZOS).convert("RGBA")
    src.putalpha(rounded_mask(size, radius))
    x = box[0] + (bw - size[0]) // 2
    y = box[1] + (bh - size[1]) // 2
    if shadow:
        sh = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).rounded_rectangle(
            [x + 4, y + 14, x + size[0] - 4, y + size[1] + 14], radius=radius, fill=(0, 0, 0, 170)
        )
        sh = sh.filter(ImageFilter.GaussianBlur(26))
        canvas.alpha_composite(sh)
    canvas.alpha_composite(src, (x, y))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle([x, y, x + size[0] - 1, y + size[1] - 1], radius=radius, outline=border, width=2)


def chip(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, *, fill=(18, 184, 166), text_fill=WHITE) -> int:
    f = font("body", 24)
    tw = draw.textlength(text, font=f)
    w = int(tw) + 44
    draw.rounded_rectangle([x, y, x + w, y + 52], radius=26, fill=fill)
    draw.text((x + 22, y + 11), text, font=f, fill=text_fill)
    return x + w + 16


# ---------------------------------------------------------------------------
# Individual slides
# ---------------------------------------------------------------------------


def slide_title() -> Image.Image:
    c = base_canvas()
    d = ImageDraw.Draw(c)
    d.text((84, 116), "TRAFFICLENS  ·  VIDEO TRAFFIC ANALYTICS", font=font("bold", 24), fill=TEAL_LIGHT)
    d.text((80, 180), "TrafficLens", font=font("bold", 132), fill=WHITE)
    d.text((86, 350), "基于 Ultralytics YOLO 的视频车流", font=font("bold", 54), fill=WHITE)
    d.text((86, 420), "智能计数与分析系统", font=font("bold", 54), fill=TEAL_LIGHT)
    d.text(
        (90, 516),
        "在原项目检测与跟踪能力之上，扩展虚拟越线计数、ROI 过滤、分时流量、",
        font=font("body", 28),
        fill=(205, 220, 233),
    )
    d.text(
        (90, 558),
        "道路占用率、拥堵分级、证据导出与 Streamlit 交互仪表盘。",
        font=font("body", 28),
        fill=(205, 220, 233),
    )
    x = 88
    for label in ["YOLO11n 检测", "ByteTrack 跟踪", "越线计数", "ROI 过滤", "分时流量", "2D 占用率"]:
        x = chip(d, x, 642, label, fill=(22, 44, 58), text_fill=TEAL_LIGHT)
    d.text((90, 790), "运行演示  ·  2026-12-23", font=font("bold", 26), fill=AMBER)
    d.text(
        (90, 830),
        "演示素材：Pexels #854671（0–30 s，1280×720，25 fps）   |   默认配置：yolo11n / ByteTrack / CPU",
        font=font("body", 20),
        fill=MUTED,
    )
    d.text((W - 84, 116), "01 / 08", font=font("mono", 22), fill=MUTED, anchor="ra")
    return c


def slide_section() -> Image.Image:
    c = base_canvas()
    d = ImageDraw.Draw(c)
    d.text((84, 100), "01  /  ANNOTATED OUTPUT", font=font("bold", 22), fill=TEAL_LIGHT)
    d.text((84, 190), "标注视频", font=font("bold", 96), fill=WHITE)
    d.text((90, 340), "YOLO11 检测  →  ByteTrack 跟踪  →  越线计数  →  逐帧 HUD", font=font("body", 34), fill=(210, 226, 238))
    d.text(
        (90, 420),
        "30 秒演示片段：共 14 次越线事件；画面实时显示车型、轨迹、计数线、\nROI、占用率与拥堵状态。",
        font=font("body", 28),
        fill=MUTED,
        spacing=14,
    )
    x = 88
    for label in ["检测框与轨迹", "事件高亮 COUNT #id", "分车型计数", "占用率 / 拥堵状态"]:
        x = chip(d, x, 560, label, fill=(20, 42, 56), text_fill=TEAL_LIGHT)
    d.text((W - 84, 100), "02 / 08", font=font("mono", 22), fill=MUTED, anchor="ra")
    add_footer(c, 2)
    return c


def slide_landing() -> Image.Image:
    c = base_canvas()
    add_header(
        c,
        "02 / interactive dashboard",
        "Streamlit 仪表盘：参数配置与首帧预览",
        "03 / 08",
    )
    paste_card(c, ROOT / "demo/screenshots/dashboard_landing.png", (84, 188, 1516, 836), radius=16)
    add_footer(c, 3)
    return c


def slide_overview() -> Image.Image:
    c = base_canvas()
    add_header(
        c,
        "03 / one-click analysis",
        "一键分析：KPI、标注视频与证据下载",
        "04 / 08",
    )
    paste_card(c, ROOT / "demo/screenshots/dashboard_overview.png", (84, 188, 1516, 836), radius=16)
    add_footer(c, 4)
    return c


def slide_charts() -> Image.Image:
    c = base_canvas()
    add_header(c, "04 / analytics", "分时流量、车型分布与占用率", "05 / 08")
    d = ImageDraw.Draw(c)
    points = [
        ("8 / 3 / 3", "三个 10 s 窗口越线事件"),
        ("48 辆/分钟", "峰值流量（窗口 0–10 s）"),
        ("12.51%", "全片平均 2D 框面积占用率"),
        ("缓行", "按 6% / 14% 启发式阈值分级"),
    ]
    y = 220
    for value, label in points:
        d.rounded_rectangle([84, y, 470, y + 138], radius=16, fill=(17, 29, 43), outline=(34, 55, 70), width=2)
        d.rectangle([84, y + 22, 90, y + 116], fill=TEAL)
        d.text((112, y + 20), value, font=font("bold", 38), fill=WHITE)
        d.text((112, y + 82), label, font=font("body", 21), fill=MUTED)
        y += 154
    paste_card(c, ROOT / "demo/screenshots/dashboard_charts.png", (506, 190, 1520, 842), radius=14)
    add_footer(c, 5)
    return c


def slide_events() -> Image.Image:
    c = base_canvas()
    add_header(c, "05 / evidence", "越线事件明细与数据导出", "06 / 08")
    d = ImageDraw.Draw(c)
    d.text(
        (84, 196),
        "14 条事件逐条记录轨迹 ID、\n时间、车型、方向、置信度、\n命中帧数与越线像素坐标。",
        font=font("body", 24),
        fill=(206, 221, 234),
        spacing=12,
    )
    rows = [
        ("events.csv", "事件级证据，17 列"),
        ("windows.csv", "分时流量与占用率"),
        ("summary.json", "计数 / 流量 / 占用率 / 运行元数据"),
        ("annotated.mp4", "H.264 标注视频（浏览器可播）"),
    ]
    y = 340
    for name, desc in rows:
        d.rounded_rectangle([84, y, 452, y + 86], radius=12, fill=(17, 29, 43), outline=(34, 55, 70), width=2)
        d.text((102, y + 12), name, font=font("mono", 22), fill=TEAL_LIGHT)
        d.text((102, y + 48), desc, font=font("body", 19), fill=MUTED)
        y += 98
    paste_card(c, ROOT / "demo/screenshots/dashboard_events.png", (486, 188, 1524, 842), radius=14)
    add_footer(c, 6)
    return c


def slide_cli() -> Image.Image:
    c = base_canvas()
    add_header(c, "06 / command line", "命令行一键复现", "07 / 08")
    d = ImageDraw.Draw(c)
    d.rounded_rectangle([84, 188, 1516, 836], radius=18, fill=(8, 14, 22), outline=(38, 58, 72), width=2)
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([112 + i * 26, 212, 126 + i * 26, 226], fill=color)
    d.text((230, 204), "PowerShell  ·  E:\\bulefish\\TrafficLens", font=font("mono", 18), fill=(123, 142, 160))
    lines = [
        ("$ python -m trafficlens analyze --config configs/highway_demo.yaml", "prompt"),
        ("TrafficLens 0.1.0", "dim"),
        ("Video  : 1280x720, 25 fps, 750 frames, 30.00 s", "text"),
        ("Run    : model=yolo11n.pt, tracker=bytetrack.yaml, device=cpu, conf=0.25, imgsz=640", "text"),
        ("  progress 100% (750/750 frames)", "dim"),
        ("Processing: 4.63 fps (161.878 s), total wall time 170.43 s", "text"),
        ("TOTAL COUNT: 14 vehicles  (forward=14, backward=0)", "highlight"),
        ("By class: 小汽车=13, 摩托车=0, 客车=0, 货车=1", "text"),
        ("Flow: average=28.0 veh/min, peak=48.0 veh/min in window 0 (0.0-10.0 s)", "text"),
        ("Occupancy (2D bbox-union proxy): mean=12.51% peak=37.12% | overall congestion: 缓行", "text"),
        ("Outputs -> annotated.mp4 / events.csv / windows.csv / summary.json", "dim"),
    ]
    y = 258
    for text, style in lines:
        use_mono = not has_cjk(text)
        f = font("mono", 25) if use_mono else font("body", 24)
        if style == "prompt":
            d.text((116, y), text, font=f, fill=(126, 231, 140))
        elif style == "highlight":
            d.text((116, y), text, font=f, fill=AMBER)
        elif style == "dim":
            d.text((116, y), text, font=f, fill=(126, 145, 163))
        else:
            d.text((116, y), text, font=f, fill=(220, 232, 242))
        y += 50
    d.text(
        (116, 790),
        "日志：demo/run_log.txt   |  产物：demo/annotated_demo.mp4、demo/results/*",
        font=font("body", 20),
        fill=(120, 140, 158),
    )
    add_footer(c, 7)
    return c


def slide_summary() -> Image.Image:
    c = base_canvas()
    d = ImageDraw.Draw(c)
    d.text((84, 74), "07  /  RESULTS & EVALUATION", font=font("bold", 22), fill=TEAL_LIGHT)
    d.text((84, 108), "结果与评估", font=font("bold", 52), fill=WHITE)
    d.text((W - 84, 90), "08 / 08", font=font("mono", 22), fill=MUTED, anchor="ra")

    kpis = [
        ("14", "越线事件总数", "人工真值 14，计数 14/14（100%）"),
        ("13 / 14", "类别匹配", "唯一错误：Suzuki Vitara 判为 truck"),
        ("4.63 fps", "CPU 处理速度", "750 帧 / 161.878 s（含标注视频编码）"),
        ("28 / 48", "平均 / 峰值流量", "辆·分钟⁻¹，峰值窗口 0–10 s"),
        ("12.51%", "平均占用率", "2D 检测框并集面积代理指标"),
        ("缓行", "整体拥堵等级", "分时：拥堵 1 / 缓行 2 / 畅通 0 窗"),
    ]
    x0, y0, cw, ch, gap = 84, 206, 458, 220, 24
    for i, (value, label, note) in enumerate(kpis):
        col, row = i % 3, i // 3
        x = x0 + col * (cw + gap)
        y = y0 + row * (ch + 24)
        d.rounded_rectangle([x, y, x + cw, y + ch], radius=18, fill=(17, 29, 43), outline=(34, 55, 70), width=2)
        d.rectangle([x + 24, y + 26, x + 30, y + 82], fill=TEAL)
        d.text((x + 50, y + 22), value, font=font("bold", 58), fill=WHITE)
        d.text((x + 50, y + 104), label, font=font("bold", 24), fill=TEAL_LIGHT)
        d.text((x + 50, y + 146), note, font=font("body", 18), fill=MUTED)
        if len(note) > 26:
            pass
    d.rounded_rectangle([84, 712, 1516, 812], radius=16, fill=(21, 36, 48), outline=(44, 74, 86), width=2)
    d.text(
        (112, 730),
        "扩展点：虚拟计数线 + ROI → 轨迹级越线去重 → 分时流量 / 2D 占用率 / 拥堵分级 → 事件与视频证据 → CLI + Streamlit。",
        font=font("body", 22),
        fill=(214, 228, 238),
    )
    d.text(
        (112, 770),
        "上游：Ultralytics 8.4.254（AGPL-3.0）· 素材：Pexels #854671（Pexels License）· 完整评估见实验报告。",
        font=font("body", 19),
        fill=MUTED,
    )
    d.text((84, H - 48), "TrafficLens  ·  运行演示结束", font=font("bold", 18), fill=(132, 152, 172))
    d.text((W - 84, H - 48), "2026-12-23", font=font("mono", 20), fill=(132, 152, 172), anchor="ra")
    return c


# ---------------------------------------------------------------------------
# Video assembly
# ---------------------------------------------------------------------------


def write_frames(proc: subprocess.Popen[bytes], image: Image.Image, seconds: float, size: tuple[int, int] = (W, H)) -> None:
    frame = image.convert("RGB")
    if frame.size != size:
        frame = frame.resize(size, Image.LANCZOS)
    raw = frame.tobytes()
    for _ in range(int(round(seconds * FPS))):
        proc.stdin.write(raw)  # type: ignore[union-attr]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(ROOT / "demo/trafficlens_walkthrough.mp4"))
    parser.add_argument("--preview", action="store_true", help="only write slide preview PNGs")
    args = parser.parse_args(argv)

    slides = {
        "01_title": slide_title(),
        "02_section": slide_section(),
        "03_landing": slide_landing(),
        "04_overview": slide_overview(),
        "05_charts": slide_charts(),
        "06_events": slide_events(),
        "07_cli": slide_cli(),
        "08_summary": slide_summary(),
    }
    preview_dir = ROOT / "assets/preview/reel"
    preview_dir.mkdir(parents=True, exist_ok=True)
    for name, image in slides.items():
        image.convert("RGB").save(preview_dir / f"{name}.jpg", quality=92)
    print("slides written to", preview_dir)
    if args.preview:
        return 0

    annotated = ROOT / "demo/annotated_demo.mp4"
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        write_frames(proc, slides["01_title"], 5.0)
        write_frames(proc, slides["02_section"], 2.5)
        cap = cv2.VideoCapture(str(annotated))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open annotated video: {annotated}")
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_LANCZOS4)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # Small semi-transparent tag, bottom-left, so viewers know this is the raw output.
            overlay = Image.fromarray(rgb).convert("RGBA")
            od = ImageDraw.Draw(overlay, "RGBA")
            od.rounded_rectangle([34, H - 64, 560, H - 22], radius=21, fill=(8, 14, 22, 190))
            od.text((52, H - 58), "annotated output  ·  yolo11n + ByteTrack  ·  30 s", font=font("mono", 19), fill=(238, 246, 252, 245))
            proc.stdin.write(overlay.convert("RGB").tobytes())
            count += 1
        cap.release()
        write_frames(proc, slides["03_landing"], 4.5)
        write_frames(proc, slides["04_overview"], 4.5)
        write_frames(proc, slides["05_charts"], 5.0)
        write_frames(proc, slides["06_events"], 5.0)
        write_frames(proc, slides["07_cli"], 5.5)
        write_frames(proc, slides["08_summary"], 7.0)
        proc.stdin.close()
        rc = proc.wait(timeout=300)
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed ({rc}): {err[-1500:]}")
        print(f"wrote {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MiB), {count} annotated frames")
    finally:
        if proc.poll() is None:
            proc.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
