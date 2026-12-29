"""跨平台系统主题探测（`_platform/theme.py`）与 Windows DWM 标题栏暗色 API（`_platform/_win32_api.py`）单测。"""
from __future__ import annotations

import ctypes
import subprocess

import pytest

from _platform._win32_api import (
    DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1,
    WINDOWS_APPS_USE_LIGHT_THEME_VALUE,
    WINDOWS_PERSONALIZE_REG_KEY,
    apply_windows_titlebar_theme,
    read_windows_apps_use_light_theme,
)
from _platform.theme import (
    THEME_BG_DARK_HEX,
    THEME_BG_LIGHT_HEX,
    detect_system_theme,
    resolve_effective_theme,
    theme_bg_hex,
)


def _fake_reg(value: object, *, missing: bool = False):
    class _Key:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class _FakeReg:
        HKEY_CURRENT_USER = 1

        @staticmethod
        def OpenKey(hive, subkey):
            assert hive == 1 and subkey == WINDOWS_PERSONALIZE_REG_KEY
            if missing:
                raise FileNotFoundError(subkey)
            return _Key()

        @staticmethod
        def QueryValueEx(_key, name):
            assert name == WINDOWS_APPS_USE_LIGHT_THEME_VALUE
            return value, 4

    return _FakeReg


def test_windows_apps_use_light_theme_and_dwm_titlebar_fallback():
    assert read_windows_apps_use_light_theme(reg_api=_fake_reg(0)) is False
    assert read_windows_apps_use_light_theme(reg_api=_fake_reg(1)) is True
    assert read_windows_apps_use_light_theme(reg_api=_fake_reg(None, missing=True)) is None

    assert detect_system_theme(os_name="windows", reg_api=_fake_reg(0)) == "dark"
    assert detect_system_theme(os_name="windows", reg_api=_fake_reg(1)) == "light"
    assert detect_system_theme(os_name="windows", reg_api=_fake_reg(0, missing=True)) == "light"

    # DwmSetWindowAttribute：先试 20，成功不调 19；20 返回非 0 时自动回退 19
    calls: list[tuple[int, int, int, int]] = []

    class _FakeDwmOk20:
        class _Fn:
            argtypes = None
            restype = None

            def __call__(self, hwnd, attr, pv, size):
                val = ctypes.cast(pv, ctypes.POINTER(ctypes.c_int)).contents.value
                calls.append((int(hwnd.value), int(attr.value), val, int(size.value)))
                return 0

        DwmSetWindowAttribute = _Fn()

    assert apply_windows_titlebar_theme(0x12345678, dark=True, dwmapi=_FakeDwmOk20()) is True
    assert calls == [(0x12345678, DWMWA_USE_IMMERSIVE_DARK_MODE, 1, 4)]

    calls.clear()

    class _FakeDwmFallback19:
        class _Fn:
            argtypes = None
            restype = None

            def __call__(self, hwnd, attr, pv, size):
                val = ctypes.cast(pv, ctypes.POINTER(ctypes.c_int)).contents.value
                a = int(attr.value)
                calls.append((int(hwnd.value), a, val, int(size.value)))
                return 0 if a == DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1 else -2147024809

        DwmSetWindowAttribute = _Fn()

    assert apply_windows_titlebar_theme(0x2000, dark=False, dwmapi=_FakeDwmFallback19()) is True
    assert [c[1] for c in calls] == [
        DWMWA_USE_IMMERSIVE_DARK_MODE,
        DWMWA_USE_IMMERSIVE_DARK_MODE_BEFORE_20H1,
    ]
    assert all(c[2] == 0 for c in calls)
    assert apply_windows_titlebar_theme(0, dark=True, dwmapi=_FakeDwmOk20()) is False


def test_linux_macos_system_theme_and_resolve_effective_theme():
    # macOS: AppleInterfaceStyle == Dark
    assert detect_system_theme(
        os_name="macos",
        run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "Dark\n", ""),
    ) == "dark"
    assert detect_system_theme(
        os_name="macos",
        run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "does not exist"),
    ) == "light"

    # Linux: Portal 优先（1=dark, 2=light）；无偏好或缺失回落 gsettings color-scheme → gtk-theme → light
    assert detect_system_theme(os_name="linux", portal_color_scheme=lambda: 1) == "dark"
    assert detect_system_theme(os_name="linux", portal_color_scheme=lambda: 2) == "light"
    assert detect_system_theme(
        os_name="linux",
        portal_color_scheme=lambda: 0,
        run=lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "'prefer-dark'\n", ""),
    ) == "dark"
    assert detect_system_theme(
        os_name="linux",
        portal_color_scheme=lambda: None,
        run=lambda cmd, **kw: (
            subprocess.CompletedProcess(cmd, 0, "'default'\n", "")
            if "color-scheme" in cmd
            else subprocess.CompletedProcess(cmd, 0, "'Adwaita-dark'\n", "")
        ),
    ) == "dark"
    assert detect_system_theme(
        os_name="linux",
        portal_color_scheme=lambda: None,
        run=lambda cmd, **kw: (_ for _ in ()).throw(FileNotFoundError("gsettings")),
    ) == "light"

    # resolve_effective_theme & theme_bg_hex
    assert resolve_effective_theme("dark") == "dark"
    assert resolve_effective_theme("light") == "light"
    assert resolve_effective_theme("system", os_name="windows", reg_api=_fake_reg(0)) == "dark"
    assert theme_bg_hex("dark") == THEME_BG_DARK_HEX == "#0d1117"
    assert theme_bg_hex("light") == THEME_BG_LIGHT_HEX == "#f4f6fa"
    with pytest.raises(ValueError):
        resolve_effective_theme("sepia")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        theme_bg_hex("system")  # type: ignore[arg-type]
