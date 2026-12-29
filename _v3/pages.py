"""唯一生产界面入口：页面与静态资源只来自 static/v3/。不挂旧 static/，不设 redirect。

页面内资源用相对路径 js/…、css/…，因此资源目录挂在根下 /js、/css。
仅桌面本机页（/ 与 /setup）在服务端直出当前有效 `data-theme`、`data-theme-pref` 与匹配首屏背景色，消除启动闪白；
局域网手机页 `/voice` 不读取桌面私有主题配置，保持静态直出。
openapi 快照（static/v3/openapi.json）供局域网手机页读取，地址 /openapi.snapshot.json；
仅本机的 /openapi.json 仍由应用实时派生。
"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from _contracts import UiTheme
from _paths import RESOURCES_DIR
from _platform.theme import EffectiveTheme, theme_bg_hex

PAGES: dict[str, str] = {
    "/": "index.html",
    "/setup": "index.html",
    "/voice": "voice.html",
}
DESKTOP_THEMED_PAGES = frozenset({"/", "/setup"})
FAVICON_FILES: dict[str, tuple[str, str]] = {
    "/favicon.svg": ("ollama-voice-input.svg", "image/svg+xml"),
    "/favicon.ico": ("ollama-voice-input.ico", "image/x-icon"),
}
ASSET_DIRS = ("js", "css")
OPENAPI_SNAPSHOT_FILE = "openapi.json"
OPENAPI_SNAPSHOT_PATH = "/openapi.snapshot.json"
LAN_PUBLIC_PAGES = frozenset({"/voice", *FAVICON_FILES})
_PAGE_HEADERS = {"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"}
_ASSET_CACHE_CONTROL = "no-cache"
_HTML_TAG_RE = re.compile(r"<html\b[^>]*>", re.IGNORECASE)
_HEAD_CLOSE_RE = re.compile(r"</head>", re.IGNORECASE)

ThemeStateProvider = Callable[[], tuple[UiTheme, EffectiveTheme]]


class _RevalidatingStaticFiles(StaticFiles):
    """本地静态资源强制 ETag 复验，避免浏览器/WebKit2GTK 启发式缓存跨升级沿用旧 CSS/JS。"""

    async def get_response(self, path: str, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = _ASSET_CACHE_CONTROL
        return response


def render_themed_html(raw_html: str, *, pref: UiTheme, effective: EffectiveTheme) -> str:
    """将有效主题属性与匹配底色首帧内联样式注入桌面页 HTML（零白闪、零浅色翻黑）。"""
    bg_hex = theme_bg_hex(effective)
    html_tag = f'<html lang="zh-CN" data-theme="{effective}" data-theme-pref="{pref}">'
    rendered, replaced = _HTML_TAG_RE.subn(html_tag, raw_html, count=1)
    if replaced == 0:
        rendered = raw_html
    style_tag = (
        f'<style id="v3-initial-bg">'
        f"html,body{{background:{bg_hex};color-scheme:{effective};}}"
        f"</style>\n</head>"
    )
    rendered, head_replaced = _HEAD_CLOSE_RE.subn(style_tag, rendered, count=1)
    if head_replaced == 0:
        rendered = rendered + style_tag
    return rendered


def install_pages(
    app: FastAPI,
    static_v3: Path,
    *,
    resources_dir: Path = RESOURCES_DIR,
    get_theme_state: ThemeStateProvider | None = None,
) -> None:
    root = Path(static_v3).resolve()
    missing = [
        name
        for name in (*dict.fromkeys(PAGES.values()), *ASSET_DIRS, OPENAPI_SNAPSHOT_FILE)
        if not (root / name).exists()
    ]
    if missing:
        raise RuntimeError(f"static/v3 缺少生产界面文件: {missing}")

    res_root = Path(resources_dir).resolve()
    missing_icons = [filename for filename, _media in FAVICON_FILES.values() if not (res_root / filename).is_file()]
    if missing_icons:
        raise RuntimeError(f"resources 缺少图标文件: {missing_icons}（目录 {res_root}）")

    def static_page_route(file: Path):
        async def serve() -> FileResponse:
            return FileResponse(file, media_type="text/html; charset=utf-8", headers=_PAGE_HEADERS)

        return serve

    def themed_page_route(file: Path):
        async def serve() -> HTMLResponse:
            raw_html = file.read_text(encoding="utf-8")
            pref: UiTheme = "system"
            effective: EffectiveTheme = "light"
            if get_theme_state is not None:
                try:
                    pref, effective = get_theme_state()
                except Exception:
                    pref, effective = "system", "light"
            return HTMLResponse(
                render_themed_html(raw_html, pref=pref, effective=effective),
                headers=_PAGE_HEADERS,
            )

        return serve

    for url, name in PAGES.items():
        handler = themed_page_route(root / name) if url in DESKTOP_THEMED_PAGES else static_page_route(root / name)
        app.add_api_route(url, handler, methods=["GET"], include_in_schema=False)

    def icon_route(file: Path, media_type: str):
        async def serve() -> FileResponse:
            return FileResponse(file, media_type=media_type, headers={"Cache-Control": _ASSET_CACHE_CONTROL})

        return serve

    for url, (filename, media_type) in FAVICON_FILES.items():
        app.add_api_route(url, icon_route(res_root / filename, media_type), methods=["GET"], include_in_schema=False)

    snapshot = root / OPENAPI_SNAPSHOT_FILE

    async def openapi_snapshot() -> FileResponse:
        return FileResponse(snapshot, media_type="application/json", headers={"Cache-Control": "no-store"})

    app.add_api_route(OPENAPI_SNAPSHOT_PATH, openapi_snapshot, methods=["GET"], include_in_schema=False)
    for name in ASSET_DIRS:
        app.mount(f"/{name}", _RevalidatingStaticFiles(directory=str(root / name)), name=f"v3_{name}")


def is_lan_public_path(path: str) -> bool:
    """局域网对端无需令牌即可读取的只读界面资源（手机录音页及其脚本样式与契约快照）。"""
    if path in LAN_PUBLIC_PAGES or path == OPENAPI_SNAPSHOT_PATH:
        return True
    return any(path.startswith(f"/{name}/") for name in ASSET_DIRS)
