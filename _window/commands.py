"""窗口进程 stdin 协议：每行一个 JSON。

- `{"cmd": "show", "route": "/setup"}` → 恢复/前置并切换路由（免重载）；
- `{"cmd": "theme", "theme": "system", "effective": "dark"}` → 实时同步窗口标题栏与底色；
- `{"cmd": "quit"}` 或 EOF → 真正退出销毁窗口。

其它输入（空行、坏 JSON、未知命令、非法取值）一律忽略：stdin 只由应用主进程写。
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Literal

UiThemeValue = Literal["system", "light", "dark"]
EffectiveThemeValue = Literal["light", "dark"]
_VALID_THEMES = frozenset({"system", "light", "dark"})
_VALID_EFFECTIVE = frozenset({"light", "dark"})


@dataclass(frozen=True)
class Show:
    route: str


@dataclass(frozen=True)
class SetTheme:
    theme: UiThemeValue
    effective: EffectiveThemeValue


@dataclass(frozen=True)
class Quit:
    pass


Command = Show | SetTheme | Quit


def parse_command(line: str) -> Command | None:
    try:
        data = json.loads(line)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    cmd = data.get("cmd")
    if cmd == "quit":
        return Quit()
    if cmd == "show":
        route = data.get("route")
        if isinstance(route, str) and route.startswith("/") and not route.startswith("//"):
            return Show(route)
        return None
    if cmd == "theme":
        theme = data.get("theme")
        effective = data.get("effective")
        if (
            isinstance(theme, str)
            and isinstance(effective, str)
            and theme in _VALID_THEMES
            and effective in _VALID_EFFECTIVE
        ):
            return SetTheme(theme=theme, effective=effective)
        return None
    return None


def pump_commands(
    lines: Iterable[str],
    on_show: Callable[[str], None],
    on_quit: Callable[[], None],
    on_theme: Callable[[UiThemeValue, EffectiveThemeValue], None] | None = None,
) -> None:
    """逐行分派，quit 或输入结束（应用关掉管道/退出）都调用 on_quit 一次后返回。"""
    for line in lines:
        command = parse_command(line)
        if isinstance(command, Quit):
            break
        if isinstance(command, Show):
            on_show(command.route)
        elif isinstance(command, SetTheme) and on_theme is not None:
            on_theme(command.theme, command.effective)
    on_quit()


def encode(command: Command) -> bytes:
    if isinstance(command, Quit):
        payload: dict[str, object] = {"cmd": "quit"}
    elif isinstance(command, SetTheme):
        payload = {"cmd": "theme", "theme": command.theme, "effective": command.effective}
    else:
        payload = {"cmd": "show", "route": command.route}
    return (json.dumps(payload) + "\n").encode("utf-8")


__all__ = ["Command", "Quit", "SetTheme", "Show", "encode", "parse_command", "pump_commands"]
