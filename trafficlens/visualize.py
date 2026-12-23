"""Rendering helpers for TrafficLens.

Two public entry points:

* :func:`preview_frame` – draws counting lines, ROI and a legend on a single
  frame (used by the Streamlit dashboard before a run).
* :class:`FrameAnnotator` – stateful, per-frame renderer used by the pipeline
  to build the annotated video.  It draws detection boxes, class-coloured
  labels, counting lines with direction arrows, a translucent ROI, recent
  crossing highlights ("COUNT #track") and a compact HUD.

Design notes
------------
* Video overlay text is **ASCII only** (``FWD``/``BWD``, ``car #12 0.86``).
  OpenCV's built-in Hershey fonts cannot render CJK glyphs, and using a
  bundled CJK font would make the pure-OpenCV pipeline slower and less
  portable.  The Streamlit UI, report and tables are Chinese; on-video labels
  use the English COCO class names.  Configured Chinese direction labels
  (``驶近``/``驶离``) are shown as ``FWD``/``BWD`` on the video and the exact
  labels are used by the dashboard's KPI cards.
* Rendered frames are always BGR ``uint8`` and never modify the input array.
  For standard 3-channel BGR input the output shape equals the input shape.
* The annotator pre-renders static geometry (ROI fill, ROI border, counting
  lines, arrows and their labels) once in ``__init__`` so per-frame cost is
  dominated by drawing boxes/HUD rather than re-rasterising the scene.
"""

from __future__ import annotations

import math
import zlib
from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .config import AnalysisConfig, PolygonConfig

__all__ = ["FrameAnnotator", "preview_frame", "class_color", "CLASS_COLORS"]

# ---------------------------------------------------------------------------
# Palette (BGR, OpenCV order)
# ---------------------------------------------------------------------------

CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "car": (0, 165, 255),          # orange  #FFA500
    "motorcycle": (255, 120, 0),   # azure   #0078FF
    "bus": (90, 220, 90),          # green   #5ADC5A
    "truck": (200, 80, 255),       # violet  #FF50C8
}
_FALLBACK_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 236, 255),
    (255, 210, 0),
    (255, 120, 220),
    (120, 255, 210),
    (80, 160, 255),
    (220, 220, 220),
    (255, 160, 120),
)
_LINE_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 238, 255),      # signal yellow
    (255, 222, 0),      # cyan
    (255, 130, 220),    # pink
    (130, 255, 200),    # mint
)
_ROI_FILL = (70, 190, 110)
_ROI_BORDER = (110, 235, 150)
_ROI_ALPHA = 0.20
_EVENT_COLOR = (70, 80, 255)       # red-orange highlight for crossing events
_BWD_COLOR = (60, 170, 255)        # orange, used for backward arrows
_DARK = (14, 18, 26)
_TEXT_LIGHT = (246, 248, 252)
_TEXT_MUTED = (176, 190, 210)
_PANEL_BG = (13, 20, 32)
_PANEL_BORDER = (74, 94, 120)
_SWATCH_BORDER = (235, 240, 248)
_STATE_COLORS = {
    "smooth": (130, 235, 150),
    "slow": (90, 200, 255),
    "congested": (110, 110, 255),
}
_FONT = cv2.FONT_HERSHEY_SIMPLEX
_OVERLAY_DEFAULT_SEC = 1.8


def class_color(class_name: str) -> tuple[int, int, int]:
    """Return a deterministic BGR colour for a class name."""
    known = CLASS_COLORS.get(str(class_name))
    if known is not None:
        return known
    digest = zlib.crc32(str(class_name).encode("utf-8"))
    return _FALLBACK_COLORS[digest % len(_FALLBACK_COLORS)]


# ---------------------------------------------------------------------------
# Small value / geometry helpers
# ---------------------------------------------------------------------------

def _is_ascii(text: str) -> bool:
    return bool(text) and all(32 <= ord(ch) <= 126 for ch in text)


def _ascii(text: Any, fallback: str) -> str:
    """Return *text* when it is printable ASCII, else *fallback*."""
    value = str(text) if text is not None else ""
    return value if _is_ascii(value) else fallback


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _field(obj: Any, *names: str, default: Any = None) -> Any:
    """Read the first present field from a mapping or an object."""
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj and obj[name] is not None:
                return obj[name]
        for name in names:
            if name in obj:
                return obj[name]
        return default
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            if value is not None:
                return value
    return default


def _px(point: Sequence[float], width: int, height: int) -> tuple[int, int]:
    """Normalised point -> clamped pixel coordinate (x in [0, w-1])."""
    x = _safe_float(point[0], 0.0)
    y = _safe_float(point[1], 0.0)
    px = int(round(x * (width - 1)))
    py = int(round(y * (height - 1)))
    return (max(0, min(width - 1, px)), max(0, min(height - 1, py)))


def _locate(point: Sequence[float], width: int, height: int) -> tuple[int, int]:
    """Clamp an arbitrary pixel point into the frame."""
    return (
        max(0, min(width - 1, int(round(_safe_float(point[0], 0.0))))),
        max(0, min(height - 1, int(round(_safe_float(point[1], 0.0))))),
    )


def _fmt_time(seconds: Any) -> str:
    t = _safe_float(seconds, 0.0)
    if t < 0:
        t = 0.0
    total_cs = int(round(t * 100))
    cs = total_cs % 100
    sec = (total_cs // 100) % 60
    minutes = (total_cs // 6000) % 60
    hours = total_cs // 360000
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}.{cs:02d}"
    return f"{minutes:02d}:{sec:02d}.{cs:02d}"


def _hud_scale(width: int) -> float:
    return max(0.55, min(1.20, float(width) / 1280.0))


def _mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    """Convert a 2-D boolean mask into a 3-channel uint8 mask for cv2.copyTo."""
    return np.repeat((mask.astype(np.uint8) * 255)[:, :, None], 3, axis=2)


def _prepare_frame(frame: np.ndarray) -> np.ndarray:
    """Validate a frame and return a uint8 BGR view/array (without copying)."""
    if not isinstance(frame, np.ndarray):
        raise TypeError("frame must be a numpy.ndarray")
    if frame.size == 0 or frame.ndim < 2:
        raise ValueError("frame must be a non-empty image")
    arr = frame
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    elif arr.ndim == 3:
        if arr.shape[2] == 1:
            arr = cv2.cvtColor(arr[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif arr.shape[2] == 4:
            arr = arr[:, :, :3]
        elif arr.shape[2] != 3:
            raise ValueError(f"unsupported frame channel count: {arr.shape[2]}")
    else:
        raise ValueError(f"unsupported frame shape: {frame.shape}")
    return arr


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------

def _measure(text: str, scale: float, thickness: int = 1) -> tuple[int, int, int]:
    """Return (width, total_height, baseline) for text in the Hershey font."""
    (tw, th), base = cv2.getTextSize(str(text), _FONT, float(scale), int(thickness))
    return int(tw), int(th) + int(base), int(base)


def _draw_text(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    scale: float,
    thickness: int = 1,
    *,
    outline: tuple[int, int, int] | None = None,
    outline_extra: int = 2,
) -> tuple[int, int, int, int]:
    """Draw text with the top-left corner of its box at (x, y).

    Returns the drawn bounding box ``(x0, y0, x1, y1)`` (x1/y1 exclusive).
    """
    tw, th, base = _measure(text, scale, thickness)
    h, w = img.shape[:2]
    x = max(0, min(max(0, w - tw), int(x)))
    y = max(0, min(max(0, h - th), int(y)))
    baseline = y + (th - base)
    if outline is not None:
        cv2.putText(
            img, str(text), (x, baseline), _FONT, float(scale), outline,
            int(thickness + outline_extra), cv2.LINE_AA,
        )
    cv2.putText(
        img, str(text), (x, baseline), _FONT, float(scale), color,
        int(thickness), cv2.LINE_AA,
    )
    return (x, y, x + tw, y + th)


def _rounded_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int = 1,
    radius: int = 6,
    *,
    fill: bool = False,
) -> None:
    """Rounded rectangle; thickness < 0 (or fill=True) fills the shape."""
    h, w = img.shape[:2]
    x0, x1 = sorted((int(x0), int(x1)))
    y0, y1 = sorted((int(y0), int(y1)))
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w - 1, x1)
    y1 = min(h - 1, y1)
    if x1 < x0 or y1 < y0:
        return
    filling = fill or thickness < 0
    r = max(0, min(int(radius), (x1 - x0) // 2, (y1 - y0) // 2))
    if r <= 0:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1 if filling else int(thickness), cv2.LINE_AA)
        return
    if filling:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1, cv2.LINE_AA)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
        return
    t = int(thickness)
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, t, cv2.LINE_AA)
    cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, t, cv2.LINE_AA)
    cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, t, cv2.LINE_AA)
    cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, t, cv2.LINE_AA)
    cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, t, cv2.LINE_AA)


def _alpha_panel(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    alpha: float,
    radius: int,
) -> None:
    """Blend a rounded translucent panel into ``img`` in place."""
    h, w = img.shape[:2]
    x0 = max(0, int(x0))
    y0 = max(0, int(y0))
    x1 = min(w, int(x1))
    y1 = min(h, int(y1))
    if x1 <= x0 or y1 <= y0:
        return
    region = img[y0:y1, x0:x1]
    overlay = region.copy()
    _rounded_rect(overlay, 0, 0, x1 - x0 - 1, y1 - y0 - 1, color, -1, radius, fill=True)
    blended = cv2.addWeighted(overlay, float(alpha), region, 1.0 - float(alpha), 0.0)
    img[y0:y1, x0:x1] = blended


def _pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    *,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int],
    scale: float,
    thickness: int = 1,
    border: tuple[int, int, int] | None = None,
    border_thickness: int = 1,
    pad_x: int = 7,
    pad_y: int = 4,
    radius: int = 5,
    align: str = "left",
    anchor: str = "top",
) -> tuple[int, int, int, int]:
    """Draw a rounded text pill. ``align``: left|center|right; ``anchor``: top|middle|bottom."""
    tw, th, _ = _measure(text, scale, thickness)
    w = tw + 2 * pad_x
    h = th + 2 * pad_y
    img_h, img_w = img.shape[:2]
    if align == "center":
        x0 = int(round(x - w / 2.0))
    elif align == "right":
        x0 = int(x - w)
    else:
        x0 = int(x)
    if anchor == "middle":
        y0 = int(round(y - h / 2.0))
    elif anchor == "bottom":
        y0 = int(y - h)
    else:
        y0 = int(y)
    if w <= img_w:
        x0 = max(0, min(img_w - w, x0))
    else:
        x0 = 0
    if h <= img_h:
        y0 = max(0, min(img_h - h, y0))
    else:
        y0 = 0
    if bg is not None:
        _rounded_rect(img, x0, y0, x0 + w - 1, y0 + h - 1, bg, -1, radius, fill=True)
    if border is not None:
        _rounded_rect(img, x0, y0, x0 + w - 1, y0 + h - 1, border, border_thickness, radius)
    _draw_text(img, text, x0 + pad_x, y0 + pad_y, fg, scale, thickness)
    return (x0, y0, x0 + w, y0 + h)


def _arrow(
    img: np.ndarray,
    start: tuple[float, float],
    direction: tuple[float, float],
    length: float,
    color: tuple[int, int, int],
    scale: float,
) -> tuple[float, float]:
    """Draw a contrast-outlined arrow; returns the tip position."""
    sx, sy = start
    dx, dy = direction
    tip = (sx + dx * length, sy + dy * length)
    p1 = (int(round(sx)), int(round(sy)))
    p2 = (int(round(tip[0])), int(round(tip[1])))
    thickness = max(2, int(round(3.0 * scale)))
    cv2.arrowedLine(img, p1, p2, _DARK, thickness + 3, cv2.LINE_AA, 0, 0.34)
    cv2.arrowedLine(img, p1, p2, color, thickness, cv2.LINE_AA, 0, 0.34)
    return tip


def _flow_tag(
    img: np.ndarray,
    text: str,
    tip: tuple[float, float],
    normal: tuple[float, float],
    color: tuple[int, int, int],
    scale: float,
) -> None:
    """Draw a direction label just beyond an arrow tip."""
    fscale = max(0.34, 0.46 * scale)
    pad_x = max(5, int(round(7 * scale)))
    pad_y = max(2, int(round(4 * scale)))
    gap = max(4, int(round(7 * scale)))
    nx, ny = normal
    if abs(nx) >= abs(ny):
        if nx < 0:
            _pill(img, text, int(round(tip[0] - gap)), int(round(tip[1])),
                  bg=(16, 22, 34), fg=color, scale=fscale, border=color,
                  pad_x=pad_x, pad_y=pad_y, radius=max(3, int(round(5 * scale))),
                  align="right", anchor="middle")
        else:
            _pill(img, text, int(round(tip[0] + gap)), int(round(tip[1])),
                  bg=(16, 22, 34), fg=color, scale=fscale, border=color,
                  pad_x=pad_x, pad_y=pad_y, radius=max(3, int(round(5 * scale))),
                  align="left", anchor="middle")
    else:
        if ny < 0:
            _pill(img, text, int(round(tip[0])), int(round(tip[1] - gap)),
                  bg=(16, 22, 34), fg=color, scale=fscale, border=color,
                  pad_x=pad_x, pad_y=pad_y, radius=max(3, int(round(5 * scale))),
                  align="center", anchor="bottom")
        else:
            _pill(img, text, int(round(tip[0])), int(round(tip[1] + gap)),
                  bg=(16, 22, 34), fg=color, scale=fscale, border=color,
                  pad_x=pad_x, pad_y=pad_y, radius=max(3, int(round(5 * scale))),
                  align="center", anchor="top")


def _draw_counting_lines(
    img: np.ndarray,
    config: AnalysisConfig,
    width: int,
    height: int,
    scale: float,
) -> None:
    """Draw all configured counting lines with forward/backward arrows."""
    for index, line in enumerate(config.counting.lines):
        color = _LINE_PALETTE[index % len(_LINE_PALETTE)]
        p0 = _px(line.start, width, height)
        p1 = _px(line.end, width, height)
        vx = float(p1[0] - p0[0])
        vy = float(p1[1] - p0[1])
        length = math.hypot(vx, vy)
        if length < 2.0:
            continue
        ux, uy = vx / length, vy / length
        # Forward crossing = negative side -> positive side.  side(p) =
        # cross(end-start, p-start); the unit normal (-uy, ux) points to the
        # positive side, i.e. the direction a "forward" vehicle moves.
        nx, ny = -uy, ux
        thick = max(2, int(round(3.0 * scale)))
        cv2.line(img, p0, p1, _DARK, thick + 4, cv2.LINE_AA)
        cv2.line(img, p0, p1, color, thick, cv2.LINE_AA)

        # Endpoint handles.
        r = max(3, int(round(5.0 * scale)))
        for point in (p0, p1):
            cv2.circle(img, point, r + 2, _DARK, -1, cv2.LINE_AA)
            cv2.circle(img, point, r, color, -1, cv2.LINE_AA)
            cv2.circle(img, point, max(1, r - 2), _DARK, -1, cv2.LINE_AA)

        arrow_len = max(22.0, 48.0 * scale)
        fwd_text = _ascii(line.forward_label, "FWD")
        bwd_text = _ascii(line.backward_label, "BWD")

        # Forward arrow: base at 72% of the line, pointing to the positive
        # side.  Arrows sit off-centre (28% / 72%) so the busy middle of the
        # carriageway stays readable for boxes and crossing highlights.
        fx = p0[0] + vx * 0.72
        fy = p0[1] + vy * 0.72
        tip_f = _arrow(img, (fx, fy), (nx, ny), arrow_len, color, scale)
        _flow_tag(img, fwd_text, tip_f, (nx, ny), color, scale)

        # Backward arrow: base at 28% of the line, pointing to the negative side.
        bx = p0[0] + vx * 0.28
        by = p0[1] + vy * 0.28
        tip_b = _arrow(img, (bx, by), (-nx, -ny), arrow_len * 0.9, _BWD_COLOR, scale)
        _flow_tag(img, bwd_text, tip_b, (-nx, -ny), _BWD_COLOR, scale)

        # Line name tag near the start, on the negative side (usually the
        # shoulder), away from the main crossing area.
        mx = p0[0] + vx * 0.08 - nx * (22.0 * scale)
        my = p0[1] + vy * 0.08 - ny * (22.0 * scale)
        _pill(
            img,
            _ascii(line.name, "line"),
            int(round(mx)),
            int(round(my)),
            bg=(16, 22, 34),
            fg=_TEXT_LIGHT,
            scale=max(0.32, 0.42 * scale),
            border=color,
            pad_x=max(4, int(round(6 * scale))),
            pad_y=max(2, int(round(3 * scale))),
            radius=max(3, int(round(5 * scale))),
            align="center",
            anchor="middle",
        )


def _draw_roi_borders(
    img: np.ndarray,
    polygons: Sequence[PolygonConfig],
    width: int,
    height: int,
    scale: float,
) -> None:
    thickness = max(2, int(round(2.0 * scale)))
    for polygon in polygons:
        pts = np.array([_px(p, width, height) for p in polygon.points], dtype=np.int32)
        if len(pts) < 3:
            continue
        cv2.polylines(img, [pts], True, _DARK, thickness + 2, cv2.LINE_AA)
        cv2.polylines(img, [pts], True, _ROI_BORDER, thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# preview_frame
# ---------------------------------------------------------------------------

def _preview_overlays(
    img: np.ndarray,
    config: AnalysisConfig,
    width: int,
    height: int,
) -> None:
    """Title bar + legend for the dashboard preview (top-left, compact)."""
    s = _hud_scale(width)
    margin = max(8, int(round(12 * s)))
    pad_x = max(8, int(round(12 * s)))
    pad_y = max(6, int(round(8 * s)))
    radius = max(6, int(round(10 * s)))
    roi_shown = bool(config.counting.use_roi and config.counting.polygons)

    # ---- title panel -----------------------------------------------------
    title = "TrafficLens"
    subtitle = "COUNTING LINE & ROI PREVIEW  |  ROI " + ("ON" if roi_shown else "OFF")
    f_title = max(0.52, 0.72 * s)
    f_sub = max(0.30, 0.38 * s)
    title_w, title_h, _ = _measure(title, f_title, 2)
    sub_w, sub_h, _ = _measure(subtitle, f_sub, 1)
    accent_w = max(3, int(round(5 * s)))
    accent_gap = max(5, int(round(8 * s)))
    inner_w = max(title_w + accent_w + accent_gap, sub_w)
    panel_w = inner_w + 2 * pad_x
    panel_h = pad_y + title_h + max(3, int(round(4 * s))) + sub_h + pad_y
    x0, y0 = margin, margin
    x1, y1 = x0 + panel_w, y0 + panel_h
    _alpha_panel(img, x0, y0, x1, y1, _PANEL_BG, 0.84, radius)
    _rounded_rect(img, x0, y0, x1 - 1, y1 - 1, _PANEL_BORDER, 1, radius)
    ty = y0 + pad_y
    _rounded_rect(img, x0 + pad_x, ty + max(1, int(round(2 * s))),
                  x0 + pad_x + accent_w - 1, ty + title_h - 2,
                  _LINE_PALETTE[0], -1, max(1, accent_w // 2), fill=True)
    _draw_text(img, title, x0 + pad_x + accent_w + accent_gap, ty, _TEXT_LIGHT, f_title, 2)
    _draw_text(img, subtitle, x0 + pad_x, ty + title_h + max(3, int(round(4 * s))),
               _TEXT_MUTED, f_sub, 1)

    # ---- legend panel ----------------------------------------------------
    f_head = max(0.30, 0.38 * s)
    f_row = max(0.32, 0.43 * s)
    row_h = max(12, int(round(17 * s)))
    swatch = max(7, int(round(10 * s)))
    row_gap = max(5, int(round(8 * s)))
    head_gap = max(3, int(round(4 * s)))
    entries: list[tuple[str, tuple[int, int, int], str]] = []
    for name in config.classes:
        entries.append(("class", class_color(name), _ascii(name, "class")))
    for index, line in enumerate(config.counting.lines[:3]):
        entries.append(("line", _LINE_PALETTE[index % len(_LINE_PALETTE)], _ascii(line.name, "line")))
    if roi_shown:
        names = ", ".join(_ascii(p.name, "roi") for p in config.counting.polygons[:2])
        entries.append(("roi", _ROI_BORDER, f"ROI: {names}"))
    rows = entries + [("hint", (0, 0, 0), "FWD/BWD arrows = crossing direction")]
    # measure
    max_w = _measure("LEGEND", f_head, 1)[0]
    for kind, _color, label in rows:
        if kind == "hint":
            max_w = max(max_w, _measure(label, max(0.28, 0.34 * s), 1)[0])
        else:
            max_w = max(max_w, swatch + row_gap + _measure(label, f_row, 1)[0])
    leg_pad_x = max(7, int(round(10 * s)))
    leg_pad_y = max(5, int(round(7 * s)))
    leg_w = max_w + 2 * leg_pad_x
    head_h = _measure("LEGEND", f_head, 1)[1]
    body_h = sum((row_h if kind != "hint" else max(10, int(round(14 * s)))) for kind, _c, _l in rows)
    leg_h = leg_pad_y + head_h + head_gap + body_h + leg_pad_y
    lx0 = margin
    ly0 = y1 + max(4, int(round(6 * s)))
    lx1 = lx0 + leg_w
    ly1 = ly0 + leg_h
    _alpha_panel(img, lx0, ly0, lx1, ly1, _PANEL_BG, 0.84, radius)
    _rounded_rect(img, lx0, ly0, lx1 - 1, ly1 - 1, _PANEL_BORDER, 1, radius)
    cx = lx0 + leg_pad_x
    cy = ly0 + leg_pad_y
    _draw_text(img, "LEGEND", cx, cy, _TEXT_MUTED, f_head, 1)
    cy += head_h + head_gap
    for kind, color, label in rows:
        if kind == "hint":
            _draw_text(img, label, cx, cy, _TEXT_MUTED, max(0.28, 0.34 * s), 1)
            cy += max(10, int(round(14 * s)))
            continue
        mid_y = cy + row_h // 2
        if kind == "class":
            _rounded_rect(img, cx, mid_y - swatch // 2, cx + swatch - 1, mid_y + swatch // 2,
                          color, -1, max(2, swatch // 4), fill=True)
            _rounded_rect(img, cx - 1, mid_y - swatch // 2 - 1, cx + swatch, mid_y + swatch // 2 + 1,
                          _SWATCH_BORDER, 1, max(3, swatch // 4))
        elif kind == "line":
            cv2.line(img, (cx, mid_y), (cx + swatch * 2, mid_y), _DARK, max(4, int(round(5 * s))), cv2.LINE_AA)
            cv2.line(img, (cx, mid_y), (cx + swatch * 2, mid_y), color, max(2, int(round(3 * s))), cv2.LINE_AA)
        else:  # roi
            _rounded_rect(img, cx, mid_y - swatch // 2, cx + swatch - 1, mid_y + swatch // 2,
                          color, -1, max(2, swatch // 4), fill=True)
        _draw_text(img, label, cx + swatch + row_gap, cy + max(0, (row_h - _measure(label, f_row, 1)[1]) // 2),
                   _TEXT_LIGHT, f_row, 1)
        cy += row_h


def preview_frame(frame: np.ndarray, config: AnalysisConfig) -> np.ndarray:
    """Draw counting lines, ROI polygons, a title and a legend on a frame.

    The input array is never modified; a new BGR ``uint8`` frame is returned.
    """
    arr = _prepare_frame(frame)
    out = arr.copy()
    height, width = out.shape[:2]
    scale = _hud_scale(width)

    if config.counting.use_roi and config.counting.polygons:
        overlay = out.copy()
        for polygon in config.counting.polygons:
            pts = np.array([_px(p, width, height) for p in polygon.points], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(overlay, [pts], _ROI_FILL, cv2.LINE_AA)
        blended = cv2.addWeighted(overlay, _ROI_ALPHA, out, 1.0 - _ROI_ALPHA, 0.0)
        out[:] = blended

    if config.counting.use_roi and config.counting.polygons:
        _draw_roi_borders(out, config.counting.polygons, width, height, scale)
    _draw_counting_lines(out, config, width, height, scale)
    _preview_overlays(out, config, width, height)
    return out


# ---------------------------------------------------------------------------
# FrameAnnotator
# ---------------------------------------------------------------------------

@dataclass
class _RecentEvent:
    key: tuple[Any, ...]
    timestamp: float
    frame_index: int
    point: tuple[int, int] | None
    track_id: int | None
    class_name: str
    line_name: str
    direction_label: str
    direction: str
    color: tuple[int, int, int]


class FrameAnnotator:
    """Per-frame annotator used by the pipeline for the annotated video.

    Parameters
    ----------
    width, height:
        Frame size in pixels.  ``draw`` still works if a frame with a
        different size is passed (static layers are rebuilt lazily).
    config:
        The ``AnalysisConfig`` used for the run.  Only drawing-related fields
        are consulted (class list, lines, polygons, ROI/trail toggles,
        occupancy thresholds).
    event_overlay_sec:
        How long a crossing highlight (``COUNT #track``) remains on screen.
    """

    def __init__(
        self,
        width: int,
        height: int,
        config: AnalysisConfig,
        *,
        event_overlay_sec: float = _OVERLAY_DEFAULT_SEC,
    ) -> None:
        if int(width) <= 0 or int(height) <= 0:
            raise ValueError("width and height must be positive")
        if not isinstance(config, AnalysisConfig):
            raise TypeError("config must be an AnalysisConfig")
        self.width = int(width)
        self.height = int(height)
        self.config = config
        self.event_overlay_sec = max(0.1, float(event_overlay_sec))
        self._trail_maxlen = 28
        self._trail_keep_frames = 120
        self._recent: list[_RecentEvent] = []
        self._recent_keys: set[tuple[Any, ...]] = set()
        self._trails: dict[int, deque[tuple[int, int]]] = {}
        self._trail_last_seen: dict[int, int] = {}
        self._last_timestamp: float | None = None
        self._last_frame_index = 0
        self._frame_counter = 0
        self._class_palette: dict[str, tuple[int, int, int]] = {
            name: class_color(name) for name in config.classes
        }
        self._build_static_layers()

    # -- geometry / static layers ----------------------------------------
    def _build_static_layers(self) -> None:
        """Pre-render ROI fill, ROI border, counting lines and their labels."""
        width, height = self.width, self.height
        scale = _hud_scale(width)
        show_roi = bool(
            self.config.counting.use_roi
            and self.config.output.show_roi
            and self.config.counting.polygons
        )
        self._roi_bbox: tuple[int, int, int, int] | None = None
        self._roi_crop: np.ndarray | None = None
        self._roi_mask3: np.ndarray | None = None
        if show_roi:
            layer = np.zeros((height, width, 3), dtype=np.uint8)
            for polygon in self.config.counting.polygons:
                pts = np.array([_px(p, width, height) for p in polygon.points], dtype=np.int32)
                if len(pts) >= 3:
                    cv2.fillPoly(layer, [pts], _ROI_FILL, cv2.LINE_AA)
            mask = np.any(layer > 0, axis=2)
            if mask.any():
                ys, xs = np.where(mask)
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                self._roi_bbox = (x0, y0, x1, y1)
                self._roi_crop = layer[y0:y1, x0:x1].copy()
                self._roi_mask3 = _mask_to_bgr(mask[y0:y1, x0:x1])

        static = np.zeros((height, width, 3), dtype=np.uint8)
        if show_roi:
            _draw_roi_borders(static, self.config.counting.polygons, width, height, scale)
        _draw_counting_lines(static, self.config, width, height, scale)
        self._static_bbox: tuple[int, int, int, int] | None = None
        self._static_crop: np.ndarray | None = None
        self._static_mask3: np.ndarray | None = None
        static_mask = np.any(static > 0, axis=2)
        if static_mask.any():
            ys, xs = np.where(static_mask)
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            self._static_bbox = (x0, y0, x1, y1)
            self._static_crop = static[y0:y1, x0:x1].copy()
            self._static_mask3 = _mask_to_bgr(static_mask[y0:y1, x0:x1])

    def _ensure_geometry(self, width: int, height: int) -> None:
        if width == self.width and height == self.height:
            return
        self.width, self.height = width, height
        self._trails.clear()
        self._trail_last_seen.clear()
        self._build_static_layers()

    # -- helpers -----------------------------------------------------------
    def _color_for(self, class_name: str) -> tuple[int, int, int]:
        color = self._class_palette.get(class_name)
        if color is None:
            color = class_color(class_name)
            self._class_palette[class_name] = color
        return color

    def _occupancy_state(self, occupancy: float) -> tuple[str, str, tuple[int, int, int]]:
        low, high = self.config.analytics.occupancy_thresholds
        if occupancy < low:
            return "smooth", "SMOOTH", _STATE_COLORS["smooth"]
        if occupancy < high:
            return "slow", "SLOW", _STATE_COLORS["slow"]
        return "congested", "CONGESTED", _STATE_COLORS["congested"]

    # -- event bookkeeping -------------------------------------------------
    def _update_recent_events(
        self,
        events: Sequence[Any],
        *,
        frame_index: int,
        timestamp: float,
    ) -> None:
        for event in events or ():
            if event is None:
                continue
            track_id = _field(event, "track_id", "id")
            track_int = _safe_int(track_id, -1) if track_id is not None else None
            line_name = _ascii(_field(event, "line_name", default=""), "")
            if not line_name:
                line_name = "line"
            event_frame = _field(event, "frame_index", default=frame_index)
            event_frame = _safe_int(event_frame, frame_index)
            ts = _safe_float(_field(event, "timestamp", default=timestamp), timestamp)
            key = (track_int, line_name, event_frame)
            if key in self._recent_keys:
                continue
            direction = str(_field(event, "direction", default="") or "")
            raw_label = _field(event, "direction_label", default="")
            if direction == "backward":
                fallback = "BWD"
            else:
                fallback = "FWD"
            label = _ascii(raw_label, fallback) if raw_label else fallback
            point: tuple[int, int] | None = None
            point_px = _field(event, "point_px", default=None)
            if point_px is not None:
                try:
                    point = _locate(point_px, self.width, self.height)
                except (TypeError, ValueError, IndexError):
                    point = None
            if point is None:
                point_norm = _field(event, "point_norm", default=None)
                if point_norm is not None:
                    try:
                        point = _px(point_norm, self.width, self.height)
                    except (TypeError, ValueError, IndexError):
                        point = None
            class_name = _ascii(_field(event, "class_name", "class", "cls", default="vehicle"), "vehicle")
            self._recent.append(
                _RecentEvent(
                    key=key,
                    timestamp=ts,
                    frame_index=event_frame,
                    point=point,
                    track_id=track_int,
                    class_name=class_name,
                    line_name=line_name,
                    direction_label=label,
                    direction=direction,
                    color=self._color_for(class_name),
                )
            )
            self._recent_keys.add(key)
        # Drop expired events (and guard against clock resets).
        cutoff = timestamp - self.event_overlay_sec
        self._recent = [
            ev for ev in self._recent
            if ev.timestamp >= cutoff and ev.timestamp <= timestamp + 1e-6
        ]
        self._recent_keys = {ev.key for ev in self._recent}
        if len(self._recent) > 32:
            self._recent = self._recent[-32:]
            self._recent_keys = {ev.key for ev in self._recent}

    # -- trails ------------------------------------------------------------
    def _update_trails(self, detections: Sequence[Any], frame_index: int) -> None:
        for det in detections or ():
            track_id = _field(det, "track_id", "id")
            if track_id is None:
                continue
            coords = _field(det, "xyxy", "bbox", "box")
            if coords is None:
                continue
            try:
                x1, y1, x2, y2 = (float(coords[i]) for i in range(4))
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
                continue
            anchor = _locate(((x1 + x2) / 2.0, y2), self.width, self.height)
            tid = _safe_int(track_id, -1)
            trail = self._trails.get(tid)
            if trail is None:
                trail = deque(maxlen=self._trail_maxlen)
                self._trails[tid] = trail
            trail.append(anchor)
            self._trail_last_seen[tid] = frame_index
        # Occasionally forget tracks that have been gone for a while.
        if self._frame_counter % 60 == 0 or len(self._trails) > 300:
            edge = frame_index - self._trail_keep_frames
            stale = [tid for tid, seen in self._trail_last_seen.items() if seen < edge]
            for tid in stale:
                self._trails.pop(tid, None)
                self._trail_last_seen.pop(tid, None)

    # -- drawing: detections ------------------------------------------------
    def _draw_detections(
        self,
        out: np.ndarray,
        detections: Sequence[Any],
        *,
        highlight_ids: set[int],
        counted_ids: set[int],
    ) -> None:
        width, height = self.width, self.height
        scale = _hud_scale(width)
        show_trails = bool(self.config.output.show_trails)
        radius = max(4, int(round(7 * scale)))
        base_thick = max(2, int(round(2.0 * scale)))
        label_font = max(0.34, 0.45 * scale)
        pad_x = max(4, int(round(6 * scale)))
        pad_y = max(2, int(round(3 * scale)))

        if show_trails and self._trails:
            for det in detections or ():
                track_id = _field(det, "track_id", "id")
                if track_id is None:
                    continue
                tid = _safe_int(track_id, -1)
                trail = self._trails.get(tid)
                if not trail or len(trail) < 2:
                    continue
                class_name = _ascii(_field(det, "class_name", "class", "cls", default="vehicle"), "vehicle")
                color = self._color_for(class_name)
                points = list(trail)
                count = len(points)
                for i in range(1, count):
                    frac = i / float(count - 1)
                    f = 0.55 + 0.45 * frac
                    seg_color = (int(color[0] * f), int(color[1] * f), int(color[2] * f))
                    thick = max(2, int(round(2.0 * scale))) if frac < 0.6 else max(2, int(round(2.5 * scale)))
                    cv2.line(out, points[i - 1], points[i], (14, 18, 26), thick + 2, cv2.LINE_AA)
                    cv2.line(out, points[i - 1], points[i], seg_color, thick, cv2.LINE_AA)

        for det in detections or ():
            coords = _field(det, "xyxy", "bbox", "box")
            if coords is None:
                continue
            try:
                x1, y1, x2, y2 = (float(coords[i]) for i in range(4))
            except (TypeError, ValueError, IndexError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            # Clamp to the frame (allows boxes partially outside the image).
            bx1 = max(0, min(width - 1, int(round(x1))))
            by1 = max(0, min(height - 1, int(round(y1))))
            bx2 = max(0, min(width - 1, int(round(x2))))
            by2 = max(0, min(height - 1, int(round(y2))))
            if bx2 - bx1 < 2 or by2 - by1 < 2:
                continue

            track_id = _field(det, "track_id", "id")
            tid = _safe_int(track_id, -1) if track_id is not None else None
            class_name = _ascii(_field(det, "class_name", "class", "cls", default="vehicle"), "vehicle")
            color = self._color_for(class_name)
            highlighted = tid is not None and tid in highlight_ids

            if highlighted:
                _rounded_rect(out, bx1 - 4, by1 - 4, bx2 + 4, by2 + 4,
                              _EVENT_COLOR, max(2, int(round(2.0 * scale))),
                              radius + 3)
            _rounded_rect(out, bx1, by1, bx2, by2, _DARK, base_thick + 2, radius)
            _rounded_rect(out, bx1, by1, bx2, by2, color,
                          base_thick + 1 if highlighted else base_thick, radius)

            conf = _field(det, "confidence", "conf", default=None)
            parts = [class_name]
            if tid is not None:
                parts.append(f"#{tid}")
            if conf is not None:
                conf_val = _safe_float(conf, -1.0)
                if conf_val >= 0:
                    parts.append(f"{conf_val:.2f}")
            if tid is not None and tid in counted_ids:
                parts.append("[C]")
            label = " ".join(parts)
            tw, th, _ = _measure(label, label_font, 1)
            pw = tw + 2 * pad_x
            ph = th + 2 * pad_y
            lx = bx1
            ly = by1 - ph - max(2, int(round(3 * scale)))
            if ly < 0:
                ly = by1 + max(2, int(round(3 * scale)))
            if lx + pw > width:
                lx = max(0, width - pw)
            lx = max(0, lx)
            ly = max(0, min(height - ph, ly))
            pill_bg = tuple(int(c * 0.60) for c in color)
            border = _EVENT_COLOR if highlighted else color
            _rounded_rect(out, lx, ly, lx + pw - 1, ly + ph - 1, pill_bg, -1,
                          max(3, int(round(4 * scale))), fill=True)
            if highlighted or (tid is not None and tid in counted_ids):
                _rounded_rect(out, lx, ly, lx + pw - 1, ly + ph - 1, border,
                              max(1, int(round(1.5 * scale))), max(3, int(round(4 * scale))))
            _draw_text(out, label, lx + pad_x, ly + pad_y, (255, 255, 255), label_font, 1)

    # -- drawing: events ----------------------------------------------------
    def _draw_event_markers(self, out: np.ndarray, timestamp: float) -> None:
        scale = _hud_scale(self.width)
        width, height = self.width, self.height
        if not self._recent:
            return
        active = [ev for ev in self._recent if timestamp - ev.timestamp <= self.event_overlay_sec]
        if not active:
            return
        # Newest events first; limit label density in busy scenes.
        active_newest = sorted(active, key=lambda ev: (ev.timestamp, ev.frame_index), reverse=True)
        for ev in active:
            if ev.point is None:
                continue
            px, py = ev.point
            r_outer = max(7, int(round(11 * scale)))
            r_inner = max(3, int(round(4 * scale)))
            cv2.circle(out, (px, py), r_outer + 2, _DARK, -1, cv2.LINE_AA)
            cv2.circle(out, (px, py), r_outer, _EVENT_COLOR, 2, cv2.LINE_AA)
            cv2.circle(out, (px, py), r_inner, (255, 255, 255), -1, cv2.LINE_AA)
            # small cross-hair ticks for a "locked target" look
            tick = r_outer + max(3, int(round(5 * scale)))
            cv2.line(out, (px - tick, py), (px - r_outer - 2, py), _EVENT_COLOR, 2, cv2.LINE_AA)
            cv2.line(out, (px + r_outer + 2, py), (px + tick, py), _EVENT_COLOR, 2, cv2.LINE_AA)
            cv2.line(out, (px, py - tick), (px, py - r_outer - 2), _EVENT_COLOR, 2, cv2.LINE_AA)
            cv2.line(out, (px, py + r_outer + 2), (px, py + tick), _EVENT_COLOR, 2, cv2.LINE_AA)
        label_items = [ev for ev in active_newest if ev.point is not None][:6]
        fscale = max(0.34, 0.43 * scale)
        pad_x = max(4, int(round(6 * scale)))
        pad_y = max(2, int(round(3 * scale)))
        for index, ev in enumerate(label_items):
            px, py = ev.point  # type: ignore[misc]
            label = f"COUNT #{ev.track_id}" if ev.track_id is not None else "COUNT"
            if index % 2 == 0:
                lx = px + max(10, int(round(16 * scale)))
                ly = py - max(22, int(round(32 * scale))) - (index // 2) * max(12, int(round(18 * scale)))
                align, anchor = "left", "bottom"
            else:
                lx = px - max(10, int(round(16 * scale)))
                ly = py + max(22, int(round(32 * scale))) + (index // 2) * max(12, int(round(18 * scale)))
                align, anchor = "right", "top"
            _pill(out, label, lx, ly, bg=(30, 22, 26), fg=(255, 255, 255), scale=fscale,
                  border=_EVENT_COLOR, border_thickness=2, pad_x=pad_x, pad_y=pad_y,
                  radius=max(3, int(round(5 * scale))), align=align, anchor=anchor)
        _ = (width, height)  # geometry kept for readability

    # -- drawing: HUD -------------------------------------------------------
    def _draw_hud(
        self,
        out: np.ndarray,
        *,
        frame_index: int,
        timestamp: float,
        fps: float,
        total: int,
        counts_by_class: Mapping[str, Any],
        occupancy: float,
    ) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
        width, height = self.width, self.height
        s = _hud_scale(width)
        margin = max(6, int(round(12 * s)))
        pad = max(7, int(round(11 * s)))
        radius = max(7, int(round(12 * s)))
        gap_small = max(3, int(round(4 * s)))
        divider_color = (64, 80, 102)

        f_title = max(0.52, 0.74 * s)
        f_small = max(0.30, 0.40 * s)
        f_med = max(0.34, 0.47 * s)
        f_big = max(0.72, 0.98 * s)

        # ---- occupancy classification (shared by both panels) ------------
        occ = _safe_float(occupancy, 0.0)
        occ = max(0.0, min(1.0, occ))
        state_key, state_label, state_color = self._occupancy_state(occ)
        low, high = self.config.analytics.occupancy_thresholds
        occ_pct_text = f"{occ * 100.0:.1f}%"

        fps_val = _safe_float(fps, -1.0)
        fps_text = f"{fps_val:.1f}" if fps_val > 0 else "--"

        # ---- left panel: brand, time, total, per-class -------------------
        counts: dict[str, int] = {}
        if isinstance(counts_by_class, Mapping):
            for key, value in counts_by_class.items():
                counts[str(key)] = _safe_int(value, 0)
        class_order = list(self.config.classes)
        for key in counts:
            if key not in class_order:
                class_order.append(key)
        if not class_order:
            class_order = ["car"]
        class_rows = [(name, str(counts.get(name, 0))) for name in class_order[:10]]

        time_line = f"TIME {_fmt_time(timestamp)}  |  FRAME {int(frame_index)}"
        total_text = str(_safe_int(total, 0))
        title = "TrafficLens"
        total_label = "TOTAL COUNT"

        title_w, title_h, _ = _measure(title, f_title, 2)
        time_w, time_h, _ = _measure(time_line, f_small, 1)
        tl_w, tl_h, _ = _measure(total_label, f_small, 1)
        tv_w, tv_h, _ = _measure(total_text, f_big, 2)
        accent_w = max(3, int(round(5 * s)))
        accent_gap = max(5, int(round(8 * s)))
        swatch = max(8, int(round(11 * s)))
        count_gap = max(8, int(round(14 * s)))
        row_inner_max = 0
        row_metrics = []
        for name, value in class_rows:
            name_text = _ascii(name, "class")
            nw, nh, _ = _measure(name_text, f_med, 1)
            cw, ch, _ = _measure(value, f_med, 2)
            row_metrics.append((name_text, value, nw, nh, cw, ch))
            row_inner_max = max(row_inner_max, swatch + accent_gap + nw + count_gap + cw)
        inner_w = max(
            title_w + accent_w + accent_gap,
            time_w,
            tl_w + count_gap + tv_w,
            row_inner_max,
        )
        panel_w = inner_w + 2 * pad
        row_h = max(12, int(round(19 * s)))
        div_gap = max(4, int(round(6 * s)))
        left_h = (
            pad
            + title_h
            + gap_small
            + time_h
            + div_gap
            + 1
            + div_gap
            + max(tl_h, tv_h)
            + div_gap
            + 1
            + div_gap
            + row_h * len(row_metrics)
            + pad
        )
        lx0 = margin
        ly0 = margin
        lx1 = min(width - margin, lx0 + panel_w)
        ly1 = min(height - margin, ly0 + left_h)
        if lx1 - lx0 >= 40 and ly1 - ly0 >= 30:
            _alpha_panel(out, lx0, ly0, lx1, ly1, _PANEL_BG, 0.84, radius)
            _rounded_rect(out, lx0, ly0, lx1 - 1, ly1 - 1, _PANEL_BORDER, 1, radius)
            x = lx0 + pad
            y = ly0 + pad
            # brand accent + title
            _rounded_rect(out, x, y + max(1, int(round(2 * s))),
                          x + accent_w - 1, y + title_h - 2, _LINE_PALETTE[0], -1,
                          max(1, accent_w // 2), fill=True)
            _draw_text(out, title, x + accent_w + accent_gap, y, _TEXT_LIGHT, f_title, 2)
            y += title_h + gap_small
            _draw_text(out, time_line, x, y, _TEXT_MUTED, f_small, 1)
            y += time_h + div_gap
            cv2.line(out, (x, y), (lx1 - pad, y), divider_color, 1, cv2.LINE_AA)
            y += 1 + div_gap
            # total row: label left, big number right
            total_row_h = max(tl_h, tv_h)
            _draw_text(out, total_label, x, y + (total_row_h - tl_h) // 2, _TEXT_MUTED, f_small, 1)
            _draw_text(out, total_text, lx1 - pad - tv_w, y, _LINE_PALETTE[0], f_big, 2)
            y += total_row_h + div_gap
            cv2.line(out, (x, y), (lx1 - pad, y), divider_color, 1, cv2.LINE_AA)
            y += 1 + div_gap
            # class rows
            for name_text, value, nw, nh, cw, ch in row_metrics:
                mid = y + row_h // 2
                color = self._color_for(name_text)
                _rounded_rect(out, x, mid - swatch // 2, x + swatch - 1, mid + swatch // 2,
                              color, -1, max(2, swatch // 4), fill=True)
                _rounded_rect(out, x - 1, mid - swatch // 2 - 1, x + swatch, mid + swatch // 2 + 1,
                              _SWATCH_BORDER, 1, max(3, swatch // 4))
                text_y = y + (row_h - nh) // 2
                _draw_text(out, name_text, x + swatch + accent_gap, text_y, _TEXT_LIGHT, f_med, 1)
                _draw_text(out, value, lx1 - pad - cw, y + (row_h - ch) // 2, _TEXT_LIGHT, f_med, 2)
                y += row_h
        left_rect = (lx0, ly0, lx1, ly1)

        # ---- right panel: occupancy, processing fps ----------------------
        occ_label = "OCCUPANCY (2D BBOX AREA)"
        gauge_w = max(84, int(round(178 * s)))
        gauge_h = max(4, int(round(6 * s)))
        gauge_max = max(0.20, min(1.0, high * 1.6)) if high > 0 else 0.25
        frac = max(0.0, min(1.0, occ / gauge_max if gauge_max > 0 else 0.0))
        note_text = f"2D BBOX-AREA PROXY  |  THR {low * 100:.0f}% / {high * 100:.0f}%"
        state_text = state_label
        label_state = "FLOW STATE"
        label_proc = "PROCESS FPS"
        label_frame = "FRAME"
        frame_text = str(int(frame_index))
        occ_label_w, occ_label_h, _ = _measure(occ_label, max(0.28, 0.36 * s), 1)
        occ_big_w, occ_big_h, _ = _measure(occ_pct_text, f_big, 2)
        note_w, note_h, _ = _measure(note_text, max(0.26, 0.34 * s), 1)
        state_w, state_h, _ = _measure(state_text, f_med, 2)
        state_label_w, _, _ = _measure(label_state, f_med, 1)
        proc_w, proc_h, _ = _measure(label_proc, f_med, 1)
        frame_lw, _, _ = _measure(label_frame, f_med, 1)
        fps_w, _, _ = _measure(fps_text, f_med, 2)
        frame_tw, _, _ = _measure(frame_text, f_med, 2)
        row_w = max(
            state_label_w + count_gap + state_w,
            proc_w + count_gap + fps_w,
            frame_lw + count_gap + frame_tw,
        )
        r_inner_w = max(gauge_w, occ_label_w, occ_big_w, note_w, row_w)
        r_panel_w = r_inner_w + 2 * pad
        r_row_h = max(12, int(round(19 * s)))
        r_h = (
            pad
            + occ_label_h
            + gap_small
            + occ_big_h
            + gap_small
            + gauge_h
            + gap_small
            + note_h
            + div_gap
            + 1
            + div_gap
            + r_row_h * 3
            + pad
        )
        rx1 = width - margin
        rx0 = max(margin, rx1 - r_panel_w)
        ry0 = margin
        ry1 = min(height - margin, ry0 + r_h)
        if rx1 - rx0 >= 40 and ry1 - ry0 >= 30:
            _alpha_panel(out, rx0, ry0, rx1, ry1, _PANEL_BG, 0.84, radius)
            _rounded_rect(out, rx0, ry0, rx1 - 1, ry1 - 1, _PANEL_BORDER, 1, radius)
            x = rx0 + pad
            y = ry0 + pad
            _draw_text(out, occ_label, x, y, _TEXT_MUTED, max(0.28, 0.36 * s), 1)
            y += occ_label_h + gap_small
            _draw_text(out, occ_pct_text, x, y, _TEXT_LIGHT, f_big, 2)
            y += occ_big_h + gap_small
            # gauge track + fill + threshold ticks
            cv2.rectangle(out, (x, y), (x + gauge_w - 1, y + gauge_h - 1), (42, 54, 72), -1, cv2.LINE_AA)
            fill_w = int(round(gauge_w * frac))
            if fill_w > 0:
                cv2.rectangle(out, (x, y), (x + fill_w - 1, y + gauge_h - 1), state_color, -1, cv2.LINE_AA)
            for threshold in (low, high):
                if gauge_max > 0:
                    tx = x + int(round(gauge_w * max(0.0, min(1.0, threshold / gauge_max))))
                    tx = min(x + gauge_w - 1, tx)
                    cv2.line(out, (tx, y - 2), (tx, y + gauge_h + 1), (235, 240, 248), 1, cv2.LINE_AA)
            y += gauge_h + gap_small
            _draw_text(out, note_text, x, y, _TEXT_MUTED, max(0.26, 0.34 * s), 1)
            y += note_h + div_gap
            cv2.line(out, (x, y), (rx1 - pad, y), divider_color, 1, cv2.LINE_AA)
            y += 1 + div_gap

            def _value_row(label: str, value: str, fg: tuple[int, int, int], value_thickness: int = 2) -> None:
                nonlocal y
                lw, lh, _ = _measure(label, f_med, 1)
                vw, vh, _ = _measure(value, f_med, value_thickness)
                _draw_text(out, label, x, y + (r_row_h - lh) // 2, _TEXT_MUTED, f_med, 1)
                _draw_text(out, value, rx1 - pad - vw, y + (r_row_h - vh) // 2, fg, f_med, value_thickness)
                y += r_row_h

            _value_row(label_state, state_text, state_color, 2)
            _value_row(label_proc, fps_text, _TEXT_LIGHT, 2)
            _value_row(label_frame, frame_text, _TEXT_LIGHT, 1)
        right_rect = (rx0, ry0, rx1, ry1)
        return left_rect, right_rect

    # -- drawing: crossing toasts -------------------------------------------
    def _draw_event_toasts(
        self,
        out: np.ndarray,
        *,
        timestamp: float,
        left_rect: tuple[int, int, int, int],
        right_rect: tuple[int, int, int, int],
    ) -> None:
        if not self._recent:
            return
        active = [ev for ev in self._recent if timestamp - ev.timestamp <= self.event_overlay_sec]
        if not active:
            return
        newest = sorted(active, key=lambda ev: (ev.timestamp, ev.frame_index), reverse=True)[:2]
        width, _height = self.width, self.height
        s = _hud_scale(width)
        margin = max(6, int(round(12 * s)))
        fscale = max(0.34, 0.46 * s)
        pad_x = max(6, int(round(9 * s)))
        pad_y = max(3, int(round(5 * s)))
        gap = max(3, int(round(5 * s)))
        row_gap = max(3, int(round(5 * s)))
        gap_x0 = left_rect[2] + max(6, int(round(10 * s)))
        gap_x1 = right_rect[0] - max(6, int(round(10 * s)))
        available = gap_x1 - gap_x0
        y = margin
        if available < 140:
            gap_x0 = margin
            gap_x1 = width - margin
            available = gap_x1 - gap_x0
            y = max(left_rect[3], right_rect[3]) + max(4, int(round(6 * s)))
        for ev in newest:
            head = f"COUNT #{ev.track_id}" if ev.track_id is not None else "COUNT"
            tail = f"  {ev.class_name}  |  {ev.line_name} {ev.direction_label}"
            hw, hh, _ = _measure(head, fscale, 2)
            tw, th, _ = _measure(tail, fscale, 1)
            box_w = pad_x + hw + tw + pad_x
            box_h = max(hh, th) + 2 * pad_y
            if box_w > available:
                # Drop the line/direction suffix on narrow frames.
                tail = f" {ev.class_name}"
                tw, th, _ = _measure(tail, fscale, 1)
                box_w = pad_x + hw + tw + pad_x
                box_h = max(hh, th) + 2 * pad_y
            box_w = min(box_w, available)
            x0 = gap_x0 + max(0, (available - box_w) // 2)
            y0 = y
            _alpha_panel(out, x0, y0, x0 + box_w, y0 + box_h, (22, 24, 36), 0.88,
                         max(4, int(round(6 * s))))
            _rounded_rect(out, x0, y0, x0 + box_w - 1, y0 + box_h - 1, _EVENT_COLOR,
                          max(1, int(round(1.5 * s))), max(4, int(round(6 * s))))
            ty = y0 + pad_y
            _draw_text(out, head, x0 + pad_x, ty, _EVENT_COLOR, fscale, 2)
            _draw_text(out, tail, x0 + pad_x + hw, ty, _TEXT_LIGHT, fscale, 1)
            y += box_h + row_gap

    # -- public API ----------------------------------------------------------
    def draw(
        self,
        frame: np.ndarray,
        detections: Sequence[Any] = (),
        events: Sequence[Any] = (),
        *,
        frame_index: int = 0,
        timestamp: float = 0.0,
        fps: float = 0.0,
        total: int = 0,
        counts_by_class: Mapping[str, int] | None = None,
        occupancy: float = 0.0,
        crossed_track_ids: Iterable[int] | None = None,
    ) -> np.ndarray:
        """Render one annotated BGR frame without modifying ``frame``.

        ``fps`` is the measured processing FPS reported by the pipeline (0 or
        negative means "not available").  ``total`` and ``counts_by_class``
        are cumulative.  ``events`` may contain only the current frame's
        crossings; the annotator keeps them visible for
        ``event_overlay_sec`` seconds.  ``crossed_track_ids`` is the set of
        track IDs counted so far and is used for the ``[C]`` label badge.
        """
        arr = _prepare_frame(frame)
        out = arr.copy()
        height, width = out.shape[:2]
        self._ensure_geometry(width, height)
        self._frame_counter += 1
        timestamp = _safe_float(timestamp, 0.0)
        frame_index = _safe_int(frame_index, 0)

        # A timestamp going backwards means a new video started; drop the
        # transient overlay state but keep the annotator reusable.
        if self._last_timestamp is not None and timestamp < self._last_timestamp - 1e-6:
            self._recent.clear()
            self._recent_keys.clear()
            self._trails.clear()
            self._trail_last_seen.clear()
        self._last_timestamp = timestamp
        self._last_frame_index = frame_index

        detections = list(detections) if detections is not None else []
        events = list(events) if events is not None else []
        counts = dict(counts_by_class) if isinstance(counts_by_class, Mapping) else {}
        occupancy_val = max(0.0, min(1.0, _safe_float(occupancy, 0.0)))

        self._update_recent_events(events, frame_index=frame_index, timestamp=timestamp)
        if self.config.output.show_trails:
            self._update_trails(detections, frame_index)

        # ---- static scene geometry (pre-rendered) ------------------------
        # cv2.copyTo with a 3-channel mask writes only masked pixels and is an
        # order of magnitude faster than fancy boolean indexing on 720p frames.
        if self._roi_crop is not None and self._roi_bbox is not None and self._roi_mask3 is not None:
            x0, y0, x1, y1 = self._roi_bbox
            region = out[y0:y1, x0:x1]
            blended = cv2.addWeighted(region, 1.0 - _ROI_ALPHA, self._roi_crop, _ROI_ALPHA, 0.0)
            cv2.copyTo(blended, self._roi_mask3, region)
        if self._static_crop is not None and self._static_bbox is not None and self._static_mask3 is not None:
            x0, y0, x1, y1 = self._static_bbox
            region = out[y0:y1, x0:x1]
            cv2.copyTo(self._static_crop, self._static_mask3, region)

        # ---- highlight / counted sets ------------------------------------
        counted_ids: set[int] = set()
        if crossed_track_ids is not None:
            for value in crossed_track_ids:
                try:
                    counted_ids.add(int(value))
                except (TypeError, ValueError):
                    continue
        highlight_ids: set[int] = set()
        for ev in self._recent:
            if ev.track_id is None:
                continue
            if timestamp - ev.timestamp <= self.event_overlay_sec:
                highlight_ids.add(ev.track_id)
        if events:
            for ev in events:
                tid = _field(ev, "track_id", "id")
                if tid is not None:
                    try:
                        highlight_ids.add(int(tid))
                    except (TypeError, ValueError):
                        pass

        # ---- dynamic overlays --------------------------------------------
        self._draw_detections(out, detections, highlight_ids=highlight_ids, counted_ids=counted_ids)
        self._draw_event_markers(out, timestamp)
        left_rect, right_rect = self._draw_hud(
            out,
            frame_index=frame_index,
            timestamp=timestamp,
            fps=fps,
            total=_safe_int(total, 0),
            counts_by_class=counts,
            occupancy=occupancy_val,
        )
        self._draw_event_toasts(out, timestamp=timestamp, left_rect=left_rect, right_rect=right_rect)
        return out
