"""桌面集成（应用主进程，业务层）：开机自启、主窗主题同步与 Linux 门户 app id 条目落地。

- 配置同步（`sync_desktop_config`）：读取配置并彼此隔离地应用开机自启与主窗主题，自启 I/O 失败不阻塞主题同步。
- 自启：命令一律是 `_paths.app_command(paths, background=True)`（后台启动，不弹主窗口）；设置页开关经 config_changed 即时生效。
- 门户条目：GNOME 全局快捷键授权按 app id 记，xdg-desktop-portal 要能在 XDG 数据目录找到 `<app id>.desktop`；
  所有候选目录都没有时写到用户目录（已有的不覆盖：可能是安装包放的，或用户自己改过）。
"""
from __future__ import annotations

import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from _contracts import ErrorCode, LogicError
from _paths import APP_DISPLAY_NAME, AppPaths, app_command
from _platform.protocol import PlatformAdapter


def apply_autostart(adapter: PlatformAdapter, paths: AppPaths, enabled: bool) -> None:
    adapter.configure_autostart(enabled=enabled, command=app_command(paths, background=True))


def sync_desktop_config(
    load_config: Callable[[], Any],
    adapter: PlatformAdapter,
    paths: AppPaths,
    *,
    sync_theme: Callable[[Any], Any],
    on_error: Callable[[ErrorCode, str], None],
) -> None:
    """启动与 config_changed 共享的桌面配置落地：读取配置，隔离应用开机自启与主窗原生主题同步。"""
    try:
        cfg = load_config()
    except LogicError as exc:
        on_error(exc.code, exc.message)
        return
    except OSError as exc:
        on_error(ErrorCode.config_io, f"读取配置失败：{exc}")
        return
    try:
        apply_autostart(adapter, paths, cfg.autostart_enabled)
    except OSError as exc:
        on_error(ErrorCode.config_io, f"开机自启设置失败：{exc}")
    try:
        sync_theme(cfg.ui_theme)
    except Exception as exc:
        print(f"[daemon] 同步主窗口主题失败：{exc}", file=sys.stderr, flush=True)


def ensure_portal_app_entry(paths: AppPaths, environ: Mapping[str, str]) -> Path:
    """返回门户实际会用到的条目路径；缺失时写入 $XDG_DATA_HOME/applications（缺省 ~/.local/share）。"""
    from _linux.portal_dbus import find_portal_app_entry, portal_app_entry_candidates
    from _platform.linux import LinuxPlatformAdapter

    found = find_portal_app_entry(environ)
    if found is not None:
        return found
    target = portal_app_entry_candidates(environ)[0]
    entry = LinuxPlatformAdapter.render_autostart_desktop(app_command(paths, background=True), name=APP_DISPLAY_NAME)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(entry + "NoDisplay=true\n", encoding="utf-8")  # 只作门户身份，不出现在应用菜单
    return target


__all__ = ["apply_autostart", "ensure_portal_app_entry", "sync_desktop_config"]
