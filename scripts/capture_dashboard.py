#!/usr/bin/env python
"""Capture TrafficLens dashboard screenshots with Playwright + system Edge.

The Streamlit server is expected to be running already, e.g.::

    .venv\\Scripts\\streamlit.exe run app.py --server.headless true --server.port 8501

Then, from the project root::

    # landing + 30 s ?autorun=1 run (new browser session, so autorun fires once)
    .venv\\Scripts\\python.exe scripts\\capture_dashboard.py --mode all

    # only the pre-run landing page (no analysis is triggered)
    .venv\\Scripts\\python.exe scripts\\capture_dashboard.py --mode landing

    # run the uploaded-video path with a short clip and save to a scratch dir
    .venv\\Scripts\\python.exe scripts\\capture_dashboard.py --mode upload ^
        --upload-file assets\\preview\\e2e_3s.mp4 --out-dir outputs\\dashboard\\_scratch\\upload_shots --prefix upload

Outputs (default ``demo/screenshots/``):
``dashboard_landing.png`` (1600x1000), ``dashboard_overview.png`` (KPI + video),
``dashboard_charts.png`` (charts + per-window table), ``dashboard_events.png``
(events table + download area), ``dashboard_full.png`` (full page).

Windows note: the user profile path may contain non-ASCII characters, which
makes Playwright fail with ``EPERM: mkdtemp ...playwright-artifacts-XXXXXX``.
This helper sets ``TEMP``/``TMP``/``tempfile.tempdir`` to an ASCII directory
under ``assets/preview/pwtemp`` before launching the browser.  Use Edge's
installed channel (``--channel msedge``); if it is unavailable the helper
falls back to Chrome and then to Playwright's bundled Chromium.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _configure_ascii_temp(root: Path, subdir: str = "assets/preview/pwtemp") -> Path:
    """Point temp dirs at an ASCII path before Playwright launches a browser."""
    temp_dir = (root / subdir).resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(temp_dir)
    os.environ["TMP"] = str(temp_dir)
    os.environ["TMPDIR"] = str(temp_dir)
    tempfile.tempdir = str(temp_dir)
    return temp_dir


def _with_query(url: str, key: str, value: str | None) -> str:
    """Set (or remove, when value is None) one query parameter on *url*."""
    parts = urlsplit(url)
    pairs = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != key]
    if value is not None:
        pairs.append((key, value))
    return urlunsplit((parts.scheme, parts.netloc, parts.path or "/", urlencode(pairs), parts.fragment))


def _log(message: str) -> None:
    print(f"[capture {time.strftime('%H:%M:%S')}] {message}", flush=True)


def _launch_browser(playwright: Any, channel: str, headless: bool) -> tuple[Any, str]:
    """Launch Edge by default; fall back to Chrome / bundled Chromium."""
    if channel in {"", "auto", "chromium"}:
        attempts: list[str | None] = [None]
    elif channel == "msedge":
        attempts = ["msedge", "chrome", None]
    elif channel == "chrome":
        attempts = ["chrome", None]
    else:
        attempts = [channel, None]
    errors: list[str] = []
    for attempt in attempts:
        label = attempt or "bundled-chromium"
        kwargs: dict[str, Any] = {
            "headless": headless,
            "args": ["--hide-scrollbars", "--force-device-scale-factor=1"],
        }
        if attempt:
            kwargs["channel"] = attempt
        try:
            browser = playwright.chromium.launch(**kwargs)
            return browser, label
        except Exception as exc:  # try the next channel
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            _log(f"浏览器启动失败（{label}）：{type(exc).__name__}: {exc}")
    raise RuntimeError("无法启动浏览器: " + " | ".join(errors))


def _new_page(browser: Any, width: int, height: int) -> tuple[Any, Any]:
    context = browser.new_context(
        viewport={"width": width, "height": height},
        device_scale_factor=1,
        locale="zh-CN",
        accept_downloads=True,
    )
    page = context.new_page()
    page.set_default_timeout(30_000)
    return context, page


def _scroll_top(page: Any) -> None:
    try:
        page.evaluate(
            """() => {
                window.scrollTo(0, 0);
                for (const sel of ['[data-testid="stSidebar"]', '[data-testid="stSidebarContent"]',
                                   '[data-testid="stSidebarUserContent"]', '[data-testid="stMain"]',
                                   '[data-testid="stAppViewContainer"]']) {
                    const el = document.querySelector(sel);
                    if (el) el.scrollTop = 0;
                }
            }"""
        )
    except Exception:
        pass


def _alert_texts(page: Any) -> list[str]:
    try:
        return [text.replace("\n", " ").strip()[:300] for text in page.locator('[data-testid="stAlert"]').all_inner_texts()]
    except Exception:
        return []


def _exception_texts(page: Any) -> list[str]:
    try:
        return [text.replace("\n", " ").strip()[:400] for text in page.locator('[data-testid="stException"]').all_inner_texts()]
    except Exception:
        return []


def _goto_landing(page: Any, url: str, timeout_ms: int) -> None:
    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    page.wait_for_function(
        """() => !!document.querySelector('.st-key-tl_landing_preview img')
                 || !!document.querySelector('.tl-empty')
                 || !!document.querySelector('[data-testid="stAlert"]')
                 || !!document.querySelector('[data-testid="stException"]')""",
        timeout=timeout_ms,
    )
    try:
        page.wait_for_selector(".st-key-tl_landing_preview img", timeout=min(timeout_ms, 30_000))
        page.wait_for_function(
            """() => { const img = document.querySelector('.st-key-tl_landing_preview img');
                        return !img || (img.complete && img.naturalWidth > 0); }""",
            timeout=min(timeout_ms, 30_000),
        )
    except Exception:
        _log("首帧预览未在预期时间内出现（继续截图，页面会显示空状态提示）。")
    # Streamlit reruns replace the DOM; wait until no spinner and a short settle.
    try:
        page.wait_for_function(
            "() => !document.querySelector('[data-testid=\"stSpinner\"]')",
            timeout=15_000,
        )
    except Exception:
        pass
    page.wait_for_timeout(1_400)
    issues = _alert_texts(page) + _exception_texts(page)
    if issues:
        _log("着陆页提示: " + " | ".join(issues))


def _wait_for_results(page: Any, timeout_sec: float) -> None:
    """Wait until the dashboard shows KPI cards (run finished) or raises."""
    deadline = time.time() + timeout_sec
    last_alerts: list[str] = []
    while time.time() < deadline:
        if page.locator(".st-key-tl_kpis").count() > 0:
            break
        alerts = _alert_texts(page) + _exception_texts(page)
        if alerts:
            last_alerts = alerts
            joined = " ".join(alerts)
            if any(marker in joined for marker in ("分析失败", "未启动", "无法启动", "无法开始", "参数无效", "分析引擎不可用")):
                raise RuntimeError("分析未成功：" + " | ".join(alerts))
        page.wait_for_timeout(500)
    else:
        raise TimeoutError(
            f"等待分析结果超时（{timeout_sec:.0f} 秒）。"
            + (f" 页面提示: {' | '.join(last_alerts)}" if last_alerts else "")
        )

    # Results are rendered after a rerun; make sure no spinner/progress remains.
    try:
        page.wait_for_function(
            """() => !document.querySelector('[data-testid="stSpinner"]')
                     && !document.querySelector('[data-testid="stProgress"]')""",
            timeout=30_000,
        )
    except Exception:
        pass

    # Wait for video metadata, Altair charts and tables (ignore timeout: the
    # events table is legitimately absent when no vehicle crossed).
    try:
        page.wait_for_selector(".st-key-tl_video video", timeout=20_000)
        page.wait_for_function(
            """() => { const v = document.querySelector('.st-key-tl_video video');
                        return !v || v.readyState >= 2; }""",
            timeout=20_000,
        )
    except Exception:
        _log("标注视频元素未就绪（继续截图）。")
    try:
        page.wait_for_function(
            """() => document.querySelectorAll('.st-key-tl_charts .vega-embed').length >= 2
                     || !!document.querySelector('.st-key-tl_charts .tl-empty')""",
            timeout=30_000,
        )
    except Exception:
        _log("图表未在预期时间内渲染完成（继续截图）。")
    try:
        page.wait_for_selector(".st-key-tl_charts [data-testid=\"stDataFrame\"]", timeout=15_000)
    except Exception:
        pass
    # Seek the annotated video to a frame with content instead of its black poster.
    try:
        page.evaluate(
            """() => {
                const v = document.querySelector('.st-key-tl_video video');
                if (!v) return;
                try {
                    v.pause();
                    v.currentTime = Math.min(2.0, Math.max(0.1, (v.duration || 4) * 0.2));
                } catch (err) {}
            }"""
        )
    except Exception:
        pass
    page.wait_for_timeout(2_000)


def _capture_results(page: Any, out_dir: Path, prefix: str, width: int, height: int,
                     only: set[str] | None = None) -> list[Path]:
    """Save overview / charts / events / full-page screenshots for a results page."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    page.wait_for_timeout(600)
    _scroll_top(page)
    page.wait_for_timeout(700)

    def _wanted(name: str) -> bool:
        return only is None or name in only

    if _wanted("overview"):
        path = out_dir / f"{prefix}_overview.png"
        page.screenshot(path=str(path))
        saved.append(path)
        _log(f"已保存 {path} ({width}x{height})")

    if _wanted("charts"):
        locator = page.locator(".st-key-tl_charts")
        if locator.count():
            path = out_dir / f"{prefix}_charts.png"
            try:
                locator.first.scroll_into_view_if_needed()
                page.wait_for_timeout(500)
                locator.first.screenshot(path=str(path))
                saved.append(path)
                _log(f"已保存 {path}")
            except Exception as exc:
                _log(f"图表区域截图失败：{type(exc).__name__}: {exc}")
        else:
            _log("未找到图表区域 (.st-key-tl_charts)，跳过 charts 截图。")

    if _wanted("events"):
        locator = page.locator(".st-key-tl_events")
        if locator.count():
            path = out_dir / f"{prefix}_events.png"
            try:
                locator.first.scroll_into_view_if_needed()
                page.wait_for_timeout(500)
                locator.first.screenshot(path=str(path))
                saved.append(path)
                _log(f"已保存 {path}")
            except Exception as exc:
                _log(f"事件区域截图失败：{type(exc).__name__}: {exc}")
        else:
            _log("未找到事件区域 (.st-key-tl_events)，跳过 events 截图。")

    if _wanted("full"):
        path = out_dir / f"{prefix}_full.png"
        try:
            height = _capture_full_composite(page, path, width, height)
            saved.append(path)
            _log(f"已保存 {path} (full page composite, {width}x{height})")
        except Exception as exc:
            _log(f"整页拼合截图失败（回退 Playwright full_page）：{type(exc).__name__}: {exc}")
            _scroll_top(page)
            page.wait_for_timeout(400)
            page.screenshot(path=str(path), full_page=True)
            saved.append(path)
            _log(f"已保存 {path} (full_page fallback)")
    return saved


def _capture_full_composite(page: Any, path: Path, width: int, height: int) -> int:
    """Click-through full-page capture for Streamlit.

    Streamlit scrolls inside its own container, so Playwright's ``full_page``
    screenshot only sees the viewport.  Instead, grow the viewport to the full
    content height, take a regular screenshot, then restore the viewport.
    """
    metrics = page.evaluate(
        """() => {
            const containers = ['[data-testid="stMain"]', '[data-testid="stAppViewContainer"]',
                                '[data-testid="stMainBlockContainer"]', 'body'];
            let tallest = 0;
            for (const sel of containers) {
                const el = document.querySelector(sel);
                if (el) tallest = Math.max(tallest, el.scrollHeight || 0);
            }
            let bottom = 0;
            document.querySelectorAll('.st-key-tl_kpis, .st-key-tl_video, .st-key-tl_charts, .st-key-tl_events, .tl-footer')
                .forEach(el => {
                    const rect = el.getBoundingClientRect();
                    bottom = Math.max(bottom, rect.bottom + window.scrollY);
                });
            tallest = Math.max(tallest, bottom, document.documentElement.scrollHeight || 0);
            return {height: Math.ceil(tallest)};
        }"""
    )
    content_height = int(metrics.get("height") or 0)
    if content_height <= height + 40:
        # Nothing below the fold (or the layout is shorter than the viewport).
        _scroll_top(page)
        page.wait_for_timeout(600)
        page.screenshot(path=str(path))
        return height
    target_height = min(max(content_height + 48, height), 20000)
    _scroll_top(page)
    page.set_viewport_size({"width": width, "height": target_height})
    page.wait_for_timeout(1_200)
    _scroll_top(page)
    page.wait_for_timeout(400)
    try:
        page.screenshot(path=str(path))
    finally:
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(500)
        _scroll_top(page)
    return target_height


def _save_failure(page: Any, out_dir: Path, prefix: str) -> Path | None:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{prefix}_failure.png"
        page.screenshot(path=str(path))
        return path
    except Exception:
        return None


def _capture_landing(browser: Any, args: argparse.Namespace, base_url: str) -> list[Path]:
    context, page = _new_page(browser, args.width, args.height)
    try:
        _log(f"打开着陆页: {_with_query(base_url, 'autorun', None)}")
        _goto_landing(page, _with_query(base_url, "autorun", None), int(args.landing_timeout * 1000))
        _scroll_top(page)
        page.wait_for_timeout(400)
        out_dir = Path(args.out_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{args.prefix}_landing.png"
        page.screenshot(path=str(path))
        _log(f"已保存 {path} ({args.width}x{args.height})")
        return [path]
    except Exception:
        failure = _save_failure(page, Path(args.out_dir).resolve(), args.prefix)
        if failure:
            _log(f"失败现场截图: {failure}")
        raise
    finally:
        context.close()


def _capture_autorun(browser: Any, args: argparse.Namespace, base_url: str) -> list[Path]:
    context, page = _new_page(browser, args.width, args.height)
    try:
        url = _with_query(base_url, "autorun", "1")
        _log(f"打开自动演示: {url} （等待分析完成，最长 {args.timeout:.0f} 秒）")
        started = time.time()
        page.goto(url, wait_until="domcontentloaded", timeout=int(args.landing_timeout * 1000))
        _wait_for_results(page, args.timeout)
        _log(f"分析结果已展示，用时 {time.time() - started:.0f} 秒")
        only = set(args.only.split(",")) if args.only else None
        saved = _capture_results(page, Path(args.out_dir).resolve(), args.prefix, args.width, args.height, only)
        return saved
    except Exception:
        failure = _save_failure(page, Path(args.out_dir).resolve(), args.prefix)
        if failure:
            _log(f"失败现场截图: {failure}")
        issues = _alert_texts(page) + _exception_texts(page)
        if issues:
            _log("页面提示: " + " | ".join(issues))
        raise
    finally:
        context.close()


def _capture_upload(browser: Any, args: argparse.Namespace, base_url: str) -> list[Path]:
    upload_path = Path(args.upload_file).expanduser().resolve() if args.upload_file else None
    if upload_path is None or not upload_path.is_file():
        raise FileNotFoundError("--mode upload 需要 --upload-file 指向一个存在的视频文件")
    context, page = _new_page(browser, args.width, args.height)
    try:
        url = _with_query(base_url, "autorun", None)
        _log(f"打开展示页并切换到上传模式: {url}")
        page.goto(url, wait_until="domcontentloaded", timeout=int(args.landing_timeout * 1000))
        page.wait_for_function(
            """() => !!document.querySelector('.st-key-tl_landing_preview img')
                     || !!document.querySelector('.tl-empty')""",
            timeout=int(args.landing_timeout * 1000),
        )
        page.locator('[data-testid="stRadioOption"]').filter(has_text="上传视频").first.click()
        # Streamlit keeps the <input type=file> visually hidden inside the dropzone.
        page.wait_for_selector('input[type="file"]', state="attached", timeout=30_000)
        _log(f"上传文件: {upload_path}")
        page.locator('input[type="file"]').set_input_files(str(upload_path))
        page.wait_for_function(
            """() => {
                const side = document.querySelector('[data-testid="stSidebar"]');
                return !!side && side.innerText.includes('已上传');
            }""",
            timeout=60_000,
        )
        page.wait_for_timeout(1_500)
        start_button = page.get_by_role("button", name="开始分析")
        if start_button.count() == 0 or start_button.first.is_disabled():
            raise RuntimeError("「开始分析」按钮不可用（可能上传文件未被接受或模型/引擎前置条件不满足）。")
        start_button.first.click()
        _log("已点击「开始分析」，等待结果……")
        started = time.time()
        _wait_for_results(page, args.timeout)
        _log(f"上传视频分析完成，用时 {time.time() - started:.0f} 秒")
        only = set(args.only.split(",")) if args.only else None
        return _capture_results(page, Path(args.out_dir).resolve(), args.prefix, args.width, args.height, only)
    except Exception:
        failure = _save_failure(page, Path(args.out_dir).resolve(), args.prefix)
        if failure:
            _log(f"失败现场截图: {failure}")
        issues = _alert_texts(page) + _exception_texts(page)
        if issues:
            _log("页面提示: " + " | ".join(issues))
        raise
    finally:
        context.close()


def _health_check(base_url: str, timeout: float = 4.0) -> bool:
    """Best-effort check that the Streamlit server responds on /_stcore/health."""
    import urllib.request

    parts = urlsplit(base_url)
    health = urlunsplit((parts.scheme, parts.netloc, "/_stcore/health", "", ""))
    try:
        with urllib.request.urlopen(health, timeout=timeout) as response:
            return 200 <= int(getattr(response, "status", 200)) < 300
    except Exception:
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Capture TrafficLens Streamlit dashboard screenshots with Playwright/Edge.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--url", default="http://127.0.0.1:8501/", help="Streamlit dashboard base URL")
    parser.add_argument(
        "--mode", choices=["all", "landing", "autorun", "upload"], default="all",
        help="all = landing + 30s autorun; landing = pre-run only; autorun = results only; upload = upload a clip and run",
    )
    parser.add_argument("--upload-file", default="", help="video used by --mode upload")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "demo" / "screenshots"), help="screenshot output directory")
    parser.add_argument("--prefix", default="dashboard", help="filename prefix, e.g. dashboard -> dashboard_overview.png")
    parser.add_argument("--width", type=int, default=1600, help="viewport width")
    parser.add_argument("--height", type=int, default=1000, help="viewport height")
    parser.add_argument("--channel", default="msedge", help="browser channel: msedge, chrome, chromium, or auto")
    parser.add_argument("--headed", action="store_true", help="show the browser window (debugging)")
    parser.add_argument("--timeout", type=float, default=360.0, help="seconds to wait for one analysis run")
    parser.add_argument("--landing-timeout", type=float, default=90.0, help="seconds to wait for page load / preview")
    parser.add_argument("--only", default="", help="comma list of results shots to take: overview,charts,events,full")
    parser.add_argument("--temp-dir", default="assets/preview/pwtemp", help="ASCII temp directory for Playwright (Windows fix)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = parse_args(argv)
    temp_dir = _configure_ascii_temp(PROJECT_ROOT, args.temp_dir)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _log(f"项目目录: {PROJECT_ROOT}")
    _log(f"临时目录(TEMP/TMP): {temp_dir}")
    _log(f"输出目录: {out_dir}  模式: {args.mode}  viewport: {args.width}x{args.height}")
    if not _health_check(args.url):
        _log(f"无法访问 {args.url} 的 /_stcore/health；请先启动 Streamlit：")
        _log(".venv\\Scripts\\streamlit.exe run app.py --server.headless true --server.port 8501")
        return 2

    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:  # pragma: no cover
        _log(f"无法导入 Playwright: {type(exc).__name__}: {exc}")
        return 2

    saved: list[Path] = []
    started = time.time()
    with sync_playwright() as playwright:
        try:
            browser, label = _launch_browser(playwright, args.channel, not args.headed)
        except Exception as exc:
            _log(f"浏览器启动失败：{exc}")
            return 3
        _log(f"浏览器: {label} (headless={not args.headed})")
        try:
            if args.mode in {"all", "landing"}:
                saved += _capture_landing(browser, args, args.url)
            if args.mode in {"all", "autorun"}:
                saved += _capture_autorun(browser, args, args.url)
            if args.mode == "upload":
                saved += _capture_upload(browser, args, args.url)
        except Exception as exc:
            _log(f"截图失败: {type(exc).__name__}: {exc}")
            _log(traceback.format_exc())
            return 1
        finally:
            try:
                browser.close()
            except Exception:
                pass

    _log(f"完成，共 {len(saved)} 张截图，用时 {time.time() - started:.0f} 秒：")
    for path in saved:
        _log(f"  - {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
