"""跨平台操作系统深浅色主题探测与有效主题解析（Logic 层单源）。

- Windows：读取 `HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize\\AppsUseLightTheme`（0=dark，非0=light）；
- macOS：读取 `defaults read -g AppleInterfaceStyle`（Dark=dark，否则 light）；
- Linux：优先 XDG Desktop Portal `org.freedesktop.portal.Settings`（`org.freedesktop.appearance` / `color-scheme`：1=dark、2=light），
  回退 GNOME `gsettings` `color-scheme` 与 `gtk-theme`；探测失败或无偏好回落 `"light"`。
背景色十六进制常量与 `static/v3/css/theme.css` 的 `--c-bg` 保持严格一致。
"""
from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import Literal

from _contracts import UiTheme
from _platform._win32_api import read_windows_apps_use_light_theme
from _platform.detect import detect_os
from _platform.protocol import OsName

EffectiveTheme = Literal["light", "dark"]
THEME_BG_LIGHT_HEX = "#ffffff"
THEME_BG_DARK_HEX = "#09090b"

Runner = Callable[..., subprocess.CompletedProcess]
PortalColorSchemeReader = Callable[[], int | None]


def theme_bg_hex(effective: EffectiveTheme) -> str:
    """返回与 `theme.css` `--c-bg` 严格一致的窗口底色十六进制值，非法取值抛 ValueError。"""
    if effective == "dark":
        return THEME_BG_DARK_HEX
    if effective == "light":
        return THEME_BG_LIGHT_HEX
    raise ValueError(f"无效的有效主题：{effective!r}（仅允许 'light' 或 'dark'）")


def _unwrap_variant(value: object) -> object:
    while hasattr(value, "unpack"):
        value = value.unpack()
    return value


def _read_xdg_portal_color_scheme() -> int | None:
    """尝试经 XDG Desktop Portal Settings 读取 color-scheme（1=prefer-dark, 2=prefer-light, 0=no-preference）。"""
    try:
        import dbus  # type: ignore[import-not-found]

        bus = dbus.SessionBus()
        obj = bus.get_object("org.freedesktop.portal.Desktop", "/org/freedesktop/portal/desktop")
        iface = dbus.Interface(obj, "org.freedesktop.portal.Settings")
        raw = iface.Read("org.freedesktop.appearance", "color-scheme")
        return int(_unwrap_variant(raw))
    except Exception:
        pass
    try:
        from gi.repository import Gio, GLib  # type: ignore[import-not-found]

        conn = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        reply = conn.call_sync(
            "org.freedesktop.portal.Desktop",
            "/org/freedesktop/portal/desktop",
            "org.freedesktop.portal.Settings",
            "Read",
            GLib.Variant("(ss)", ("org.freedesktop.appearance", "color-scheme")),
            GLib.VariantType.new("(v)"),
            Gio.DBusCallFlags.NONE,
            1500,
            None,
        )
        unpacked = _unwrap_variant(reply)
        if isinstance(unpacked, tuple) and unpacked:
            unpacked = _unwrap_variant(unpacked[0])
        return int(unpacked)
    except Exception:
        return None


def _run_stdout(cmd: list[str], *, run: Runner) -> str | None:
    try:
        proc = run(cmd, capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    raw = proc.stdout
    if isinstance(raw, (bytes, bytearray)):
        return raw.decode("utf-8", errors="replace").strip()
    return str(raw or "").strip()


def _detect_linux_theme(
    *,
    run: Runner = subprocess.run,
    portal_color_scheme: PortalColorSchemeReader | None = None,
) -> EffectiveTheme:
    reader = _read_xdg_portal_color_scheme if portal_color_scheme is None else portal_color_scheme
    try:
        scheme = reader()
    except Exception:
        scheme = None
    if scheme == 1:
        return "dark"
    if scheme == 2:
        return "light"

    gsettings_scheme = _run_stdout(
        ["gsettings", "get", "org.gnome.desktop.interface", "color-scheme"],
        run=run,
    )
    if gsettings_scheme:
        low = gsettings_scheme.strip("'\"").lower()
        if "prefer-dark" in low:
            return "dark"
        if "prefer-light" in low:
            return "light"

    gtk_theme = _run_stdout(
        ["gsettings", "get", "org.gnome.desktop.interface", "gtk-theme"],
        run=run,
    )
    if gtk_theme:
        low_gtk = gtk_theme.strip("'\"").lower()
        if low_gtk.endswith("-dark") or low_gtk.endswith(":dark"):
            return "dark"
    return "light"


def _detect_macos_theme(*, run: Runner = subprocess.run) -> EffectiveTheme:
    out = _run_stdout(["defaults", "read", "-g", "AppleInterfaceStyle"], run=run)
    if out and "dark" in out.lower():
        return "dark"
    return "light"


def detect_system_theme(
    *,
    os_name: OsName | None = None,
    reg_api=None,
    run: Runner = subprocess.run,
    portal_color_scheme: PortalColorSchemeReader | None = None,
) -> EffectiveTheme:
    """探测当前操作系统的应用级深浅色主题，无法判定时安全回落 'light'。"""
    target = os_name or detect_os()
    if target == "windows":
        apps_light = read_windows_apps_use_light_theme(reg_api=reg_api)
        return "dark" if apps_light is False else "light"
    if target == "macos":
        return _detect_macos_theme(run=run)
    return _detect_linux_theme(run=run, portal_color_scheme=portal_color_scheme)


def resolve_effective_theme(
    ui_theme: UiTheme,
    *,
    os_name: OsName | None = None,
    reg_api=None,
    run: Runner = subprocess.run,
    portal_color_scheme: PortalColorSchemeReader | None = None,
) -> EffectiveTheme:
    """将用户配置偏好（system/light/dark）解析为最终渲染主题（light/dark）。"""
    if ui_theme == "dark":
        return "dark"
    if ui_theme == "light":
        return "light"
    if ui_theme == "system":
        return detect_system_theme(
            os_name=os_name,
            reg_api=reg_api,
            run=run,
            portal_color_scheme=portal_color_scheme,
        )
    raise ValueError(f"不支持的 ui_theme: {ui_theme!r}（仅允许 'system' / 'light' / 'dark'）")


__all__ = [
    "EffectiveTheme",
    "THEME_BG_DARK_HEX",
    "THEME_BG_LIGHT_HEX",
    "detect_system_theme",
    "resolve_effective_theme",
    "theme_bg_hex",
]
