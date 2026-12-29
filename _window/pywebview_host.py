"""Windows / macOS 主窗口：pywebview（WebView2 / WKWebView）。

零白闪与完整生命周期（B3 / R1 / R2）：
- 创建窗口传 `hidden=True` 与与当前有效主题一致的 `background_color`；
- Windows UI 线程同步设置 WinForms `BackColor`、WebView2 `DefaultBackgroundColor`、
  `DwmSetWindowAttribute(20→19)` 原生暗色标题栏及 `CoreWebView2.Profile.PreferredColorScheme`；
- 严格区分四个独立状态：`core_ready`、`target_nav_completed`（仅匹配目标 `127.0.0.1` 的 `NavigationStarting`
  所记录的 `expected_nav_id`，绝不放行 `about:blank` 完成事件）、`frontend_ready`（前端 `__v3Navigate` 已挂载）、
  `initial_revealed`（首显幂等）与 `user_hidden`（用户主动关闭隐藏态）；
- 首帧超时兜底仅记诊断并在未隐藏/未退出的前提下按匹配底色显窗（`initial_revealed=True`），
  **绝不伪造 `target_nav_completed` / `frontend_ready`，绝不丢弃排队中的 `pending_route`**；
- 关闭即隐藏保活：拦截 `window.events.closing` 转为 `window.hide()`，仅 `Quit`/EOF/初始化失败时真正销毁；
- 托盘重开免重载：`handle_show(route)` 先恢复最小化态再前置激活，已就绪 SPA 路由通过 `evaluate_js` 调
  `window.__v3Navigate(route)` 切换面板，若前端尚未挂载则短暂轮询就绪而不无脑 `load_url` 整页重载；
- 主题实时跟随：`ui_theme=="system"` 时监听 Windows `SystemEvents.UserPreferenceChanged`（退场解绑防泄漏）
  复读 `AppsUseLightTheme` 刷新 DWM 标题栏与底色，并响应 stdin `SetTheme` 指令；macOS 同步最新 `NSWindow.appearance`。
"""
from __future__ import annotations

import argparse
import json
import ssl
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from _contracts import UiTheme
from _paths import APP_USER_MODEL_ID, RESOURCES_DIR
from _platform._win32_api import apply_windows_titlebar_theme, set_windows_app_user_model_id
from _platform.theme import EffectiveTheme, resolve_effective_theme, theme_bg_hex
from _window import BackendMissing
from _window.commands import pump_commands
from _window.geometry import WindowGeometry, clamp_to_screens, load_geometry, save_geometry
from _window.tls_policy import allow, load_cert_der

_WINDOWS_ICON_FILENAME = "ollama-voice-input.ico"
_SPA_ROUTES = frozenset({"/", "/setup", "/setup/"})
DEFAULT_REVEAL_TIMEOUT_S = 1.5
_DEFAULT_FRONTEND_RETRY_S = 0.05
_MAX_FRONTEND_RETRIES = 20


def _import_webview():
    try:
        import webview
    except ImportError as exc:
        raise BackendMissing(f"需要 pywebview：{exc}") from exc
    return webview


def _with_route(url: str, route: str) -> str:
    parts = urlsplit(url)
    path, _, query = route.partition("?")
    return urlunsplit((parts.scheme, parts.netloc, path, query, ""))


def _is_spa_route(route: str) -> bool:
    path = urlsplit(route).path or "/"
    return path in _SPA_ROUTES


def _spa_navigate_js(route: str) -> str:
    encoded = json.dumps(route)
    return (
        "(function(){"
        f"if(typeof window.__v3Navigate==='function'){{window.__v3Navigate({encoded});return true;}}"
        "return false;"
        "})()"
    )


def _apply_theme_js(pref: UiTheme, effective: EffectiveTheme) -> str:
    return (
        "(function(){"
        f"if(typeof window.__v3ApplyTheme==='function'){{window.__v3ApplyTheme({json.dumps(pref)},{json.dumps(effective)});}}"
        "})()"
    )


def _hex_to_rgb(bg_hex: str) -> tuple[int, int, int]:
    raw = bg_hex.lstrip("#")
    return int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)


def _is_disposed(obj) -> bool:
    return bool(getattr(obj, "IsDisposed", False) or getattr(obj, "Disposing", False))


def _resolve_cert_action(action_cls=None):
    if action_cls is not None:
        return action_cls
    from Microsoft.Web.WebView2.Core import CoreWebView2ServerCertificateErrorAction  # type: ignore[import-not-found]

    return CoreWebView2ServerCertificateErrorAction


def _resolve_preferred_color_scheme(scheme_cls=None):
    if scheme_cls is not None:
        return scheme_cls
    try:
        from Microsoft.Web.WebView2.Core import CoreWebView2PreferredColorScheme  # type: ignore[import-not-found]

        return CoreWebView2PreferredColorScheme
    except ImportError:
        return None


def _resolve_dotnet_action(action_cls=None):
    if action_cls is not None:
        return action_cls
    try:
        from System import Action  # type: ignore[import-not-found]

        return Action
    except ImportError:
        return None


def _resolve_drawing_icon(icon_cls=None):
    if icon_cls is not None:
        return icon_cls
    try:
        from System.Drawing import Icon  # type: ignore[import-not-found]

        return Icon
    except ImportError:
        return None


def _resolve_drawing_color(color_cls=None):
    if color_cls is not None:
        return color_cls
    try:
        from System.Drawing import Color  # type: ignore[import-not-found]

        return Color
    except ImportError:
        return None


def _resolve_system_events(events_cls=None):
    if events_cls is not None:
        return events_cls
    try:
        from Microsoft.Win32 import SystemEvents  # type: ignore[import-not-found]

        return SystemEvents
    except ImportError:
        return None


def _resolve_form_window_state(state_cls=None):
    if state_cls is not None:
        return state_cls
    try:
        from System.Windows.Forms import FormWindowState  # type: ignore[import-not-found]

        return FormWindowState
    except ImportError:
        return None


def _invoke_on_ui(control, fn: Callable[[], None], dotnet_action_cls=None) -> bool:
    if control is None or _is_disposed(control):
        return False

    def _safe_run() -> None:
        if _is_disposed(control):
            return
        fn()

    if getattr(control, "InvokeRequired", False):
        action_factory = _resolve_dotnet_action(dotnet_action_cls)
        delegate = action_factory(_safe_run) if action_factory is not None else _safe_run
        control.Invoke(delegate)
        return True
    _safe_run()
    return True


def _resolve_webview2_control(native_form):
    for candidate in (
        getattr(native_form, "webview", None),
        getattr(getattr(native_form, "browser", None), "webview", None),
    ):
        if candidate is None:
            continue
        if hasattr(candidate, "CoreWebView2") or hasattr(candidate, "CoreWebView2InitializationCompleted"):
            return candidate
        nested = getattr(candidate, "webview", None)
        if nested is not None and (
            hasattr(nested, "CoreWebView2") or hasattr(nested, "CoreWebView2InitializationCompleted")
        ):
            return nested
    return getattr(native_form, "webview", None)


def _extract_cert_der(server_cert) -> bytes:
    to_pem = getattr(server_cert, "ToPemEncoding", None)
    if callable(to_pem):
        return ssl.PEM_cert_to_DER_cert(str(to_pem()))
    to_x509 = getattr(server_cert, "ToX509Certificate2", None)
    if callable(to_x509):
        return bytes(to_x509().GetRawCertData())
    raise RuntimeError("CoreWebView2Certificate 缺少 ToPemEncoding / ToX509Certificate2 方法")


def _set_cert_action(event, action_value) -> None:
    setter = getattr(event, "set_Action", None)
    if callable(setter):
        setter(action_value)
        return
    event.Action = action_value


def _make_cert_error_handler(action_cls, app_cert_der: bytes):
    """WebView2：证书错误时比对出示证书（DER）与本应用证书，相同且主机为 127.0.0.1 才放行，否则取消。"""

    def on_error(_sender, event) -> None:
        try:
            uri = str(event.RequestUri)
            host = urlsplit(uri).hostname or ""
            presented = _extract_cert_der(event.ServerCertificate)
            if allow(host, presented, app_cert_der):
                _set_cert_action(event, action_cls.AlwaysAllow)
            else:
                print(f"主界面证书校验失败：{uri}（已拒绝）", file=sys.stderr, flush=True)
                _set_cert_action(event, action_cls.Cancel)
        except Exception as exc:
            print(f"[window] WebView2 证书校验异常，已拒绝连接：{exc}", file=sys.stderr, flush=True)
            try:
                _set_cert_action(event, action_cls.Cancel)
            except Exception as cancel_exc:
                print(f"[window] WebView2 设置拒绝动作失败：{cancel_exc}", file=sys.stderr, flush=True)

    return on_error


def _make_navigation_completed_handler(on_completed: Callable[[bool, object], None] | None = None):
    """WebView2：导航失败时记录状态到 stderr（window.log），成功静默并通知首帧状态机；内部异常隔离不崩 UI 线程。"""

    def on_nav_completed(_sender, event) -> None:
        try:
            is_success = bool(getattr(event, "IsSuccess", True))
            nav_id = getattr(event, "NavigationId", None)
            if not is_success:
                status = getattr(event, "WebErrorStatus", "unknown")
                print(
                    f"[window] WebView2 导航失败：status={status} nav_id={nav_id or ''}",
                    file=sys.stderr,
                    flush=True,
                )
            if on_completed is not None:
                on_completed(is_success, nav_id)
        except Exception as exc:
            print(f"[window] WebView2 导航诊断回调异常：{exc}", file=sys.stderr, flush=True)

    return on_nav_completed


def _make_resource_response_handler():
    """WebView2：仅对 127.0.0.1 本机子资源失败（无响应 / 0 / >=400）记录 stderr，剥离 #fragment。"""

    def on_resource_response(_sender, event) -> None:
        try:
            req = getattr(event, "Request", None)
            uri = str(getattr(req, "Uri", "") or "")
            parts = urlsplit(uri)
            if (parts.hostname or "").lower() != "127.0.0.1":
                return
            resp = getattr(event, "Response", None)
            status = None if resp is None else getattr(resp, "StatusCode", None)
            status_int = None if status is None else int(status)
            if resp is not None and status_int is not None and 0 < status_int < 400:
                return
            reason = "" if resp is None else str(getattr(resp, "ReasonPhrase", "") or "")
            clean_uri = urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))
            print(
                f"[window] WebView2 本地资源加载失败：status={status_int} reason={reason} uri={clean_uri}",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:
            print(f"[window] WebView2 资源诊断回调异常：{exc}", file=sys.stderr, flush=True)

    return on_resource_response


def _enable_default_context_menu(core) -> None:
    """启用 WebView2 默认右键菜单（支持选中复制），严禁开启 AreDevToolsEnabled；异常仅记 stderr。"""
    try:
        core_settings = getattr(core, "Settings", None)
        if core_settings is not None and hasattr(core_settings, "AreDefaultContextMenusEnabled"):
            core_settings.AreDefaultContextMenusEnabled = True
    except Exception as exc:
        print(f"[window] WebView2 启用默认右键菜单失败：{exc}", file=sys.stderr, flush=True)


def _bind_diagnostics(
    core,
    *,
    on_nav_starting: Callable[[object], None] | None = None,
    on_nav_completed: Callable[[bool, object], None] | None = None,
) -> None:
    """绑定导航与子资源响应失败日志到 stderr；与证书校验异常隔离，失败仅记日志不毁窗。"""
    if on_nav_starting is not None and getattr(core, "NavigationStarting", None) is not None:
        def _on_starting(_sender, event) -> None:
            try:
                on_nav_starting(event)
            except Exception as exc:
                print(f"[window] WebView2 NavigationStarting 回调异常：{exc}", file=sys.stderr, flush=True)

        try:
            core.NavigationStarting += _on_starting
        except Exception as exc:
            print(f"[window] WebView2 绑定 NavigationStarting 失败：{exc}", file=sys.stderr, flush=True)
    if getattr(core, "NavigationCompleted", None) is not None:
        try:
            core.NavigationCompleted += _make_navigation_completed_handler(on_nav_completed)
        except Exception as exc:
            print(f"[window] WebView2 绑定 NavigationCompleted 失败：{exc}", file=sys.stderr, flush=True)
    if getattr(core, "WebResourceResponseReceived", None) is not None:
        try:
            core.WebResourceResponseReceived += _make_resource_response_handler()
        except Exception as exc:
            print(f"[window] WebView2 绑定 WebResourceResponseReceived 失败：{exc}", file=sys.stderr, flush=True)


def _apply_form_icon(native_form, ico_str: str | None, drawing_icon_cls=None) -> None:
    if not ico_str or native_form is None or _is_disposed(native_form):
        return
    icon_cls = _resolve_drawing_icon(drawing_icon_cls)
    if icon_cls is None:
        return
    try:
        native_form.Icon = icon_cls(ico_str)
    except Exception as exc:
        print(f"[window] 设置 WinForms 窗口图标失败：{exc}", file=sys.stderr, flush=True)


def _extract_win32_hwnd(native_form) -> int:
    handle = getattr(native_form, "Handle", None)
    if handle is None:
        return 0
    to_int64 = getattr(handle, "ToInt64", None)
    if callable(to_int64):
        try:
            return int(to_int64())
        except Exception:
            return 0
    try:
        return int(handle)
    except (TypeError, ValueError):
        return 0


def _apply_windows_chrome_theme(
    native_form,
    wv,
    core,
    *,
    pref: UiTheme,
    effective: EffectiveTheme,
    apply_titlebar: Callable[..., bool] = apply_windows_titlebar_theme,
    drawing_color_cls=None,
    preferred_color_scheme_cls=None,
) -> None:
    """在 WinForms UI 线程同步应用窗口底色、WebView2 底色、DWM 暗色标题栏与 PreferredColorScheme。"""
    if native_form is None or _is_disposed(native_form):
        return
    bg_hex = theme_bg_hex(effective)
    r, g, b = _hex_to_rgb(bg_hex)
    color_cls = _resolve_drawing_color(drawing_color_cls)
    if color_cls is not None:
        try:
            color = color_cls.FromArgb(255, r, g, b)
            native_form.BackColor = color
            if wv is not None:
                wv.DefaultBackgroundColor = color
        except Exception as exc:
            print(f"[window] 设置 WinForms/WebView2 底色失败：{exc}", file=sys.stderr, flush=True)

    hwnd = _extract_win32_hwnd(native_form)
    if hwnd > 0:
        try:
            apply_titlebar(hwnd, dark=(effective == "dark"))
        except Exception as exc:
            print(f"[window] 设置 Windows 标题栏深浅色失败：{exc}", file=sys.stderr, flush=True)

    if core is not None:
        profile = getattr(core, "Profile", None)
        if profile is not None and hasattr(profile, "PreferredColorScheme"):
            scheme_cls = _resolve_preferred_color_scheme(preferred_color_scheme_cls)
            try:
                if scheme_cls is not None:
                    scheme_map = {
                        "system": getattr(scheme_cls, "Auto", 0),
                        "light": getattr(scheme_cls, "Light", 1),
                        "dark": getattr(scheme_cls, "Dark", 2),
                    }
                    profile.PreferredColorScheme = scheme_map[pref]
                else:
                    profile.PreferredColorScheme = {"system": 0, "light": 1, "dark": 2}[pref]
            except Exception as exc:
                print(f"[window] 设置 WebView2 PreferredColorScheme 失败：{exc}", file=sys.stderr, flush=True)


def _restore_and_activate_win_form(native_form, window, *, window_state_cls=None) -> None:
    """Windows 托盘唤醒：最小化先恢复 Normal 再显示并前置激活。"""
    if native_form is not None and not _is_disposed(native_form):
        state_cls = _resolve_form_window_state(window_state_cls)
        minimized = getattr(state_cls, "Minimized", 1) if state_cls is not None else 1
        normal = getattr(state_cls, "Normal", 0) if state_cls is not None else 0
        try:
            if getattr(native_form, "WindowState", None) == minimized:
                native_form.WindowState = normal
        except Exception:
            pass
    restore_fn = getattr(window, "restore", None)
    if callable(restore_fn):
        try:
            restore_fn()
        except Exception:
            pass
    window.show()
    if native_form is not None and not _is_disposed(native_form):
        activate_fn = getattr(native_form, "Activate", None)
        if callable(activate_fn):
            try:
                activate_fn()
            except Exception:
                pass


def _apply_macos_appearance(native_window, *, pref: UiTheme, effective: EffectiveTheme, appkit_mod=None) -> None:
    """macOS NSWindow 原生外观跟随系统/亮色/暗色。"""
    if native_window is None:
        return
    setter = getattr(native_window, "setAppearance_", None)
    if not callable(setter):
        return
    if pref == "system":
        try:
            setter(None)
        except Exception:
            pass
        return
    appkit = appkit_mod
    if appkit is None:
        try:
            import AppKit as appkit  # type: ignore[import-not-found]
        except ImportError:
            return
    ns_appearance = getattr(appkit, "NSAppearance", None)
    if ns_appearance is None:
        return
    name = "NSAppearanceNameDarkAqua" if effective == "dark" else "NSAppearanceNameAqua"
    try:
        setter(ns_appearance.appearanceNamed_(name))
    except Exception as exc:
        print(f"[window] 设置 macOS NSWindow 外观失败：{exc}", file=sys.stderr, flush=True)


def _try_spa_navigate_js(window, route: str) -> bool:
    """尝试经 `window.__v3Navigate` 无刷新切 SPA 路由；返回 True 表示前端已就绪并消费，False 表示尚未挂载。"""
    eval_js = getattr(window, "evaluate_js", None)
    if not callable(eval_js):
        return False
    try:
        res = eval_js(_spa_navigate_js(route))
        return res is not False
    except Exception:
        return False


def run(
    args: argparse.Namespace,
    *,
    webview_mod=None,
    platform: str | None = None,
    resources_dir: Path = RESOURCES_DIR,
    stdin=None,
    set_aumid: Callable[[str], bool] = set_windows_app_user_model_id,
    apply_titlebar: Callable[..., bool] = apply_windows_titlebar_theme,
    theme_resolver: Callable[[UiTheme], EffectiveTheme] = resolve_effective_theme,
    cert_action_cls=None,
    dotnet_action_cls=None,
    drawing_icon_cls=None,
    drawing_color_cls=None,
    preferred_color_scheme_cls=None,
    system_events_cls=None,
    window_state_cls=None,
    appkit_mod=None,
    reveal_timeout_s: float = DEFAULT_REVEAL_TIMEOUT_S,
    frontend_retry_s: float = _DEFAULT_FRONTEND_RETRY_S,
) -> int:
    webview = _import_webview() if webview_mod is None else webview_mod
    settings = getattr(webview, "settings", None)
    if isinstance(settings, dict):
        settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True
    app_cert_der = load_cert_der(args.cert)
    in_stream = sys.stdin if stdin is None else stdin
    resolved_platform = sys.platform if platform is None else platform
    geometry_file = getattr(args, "geometry_file", None)
    initial_geom = _resolve_initial_geometry(webview, geometry_file)
    win_kwargs: dict[str, object] = {
        "width": initial_geom.width,
        "height": initial_geom.height,
        "text_select": True,
        "hidden": True,
    }
    if initial_geom.x is not None and initial_geom.y is not None:
        win_kwargs["x"] = initial_geom.x
        win_kwargs["y"] = initial_geom.y

    initial_pref: UiTheme = getattr(args, "theme", "system") or "system"
    initial_effective: EffectiveTheme = theme_resolver(initial_pref)
    initial_bg = theme_bg_hex(initial_effective)
    win_kwargs["background_color"] = initial_bg

    if resolved_platform != "win32":
        return _run_macos(
            args,
            webview=webview,
            in_stream=in_stream,
            win_kwargs=win_kwargs,
            geometry_file=geometry_file,
            initial_geom=initial_geom,
            initial_pref=initial_pref,
            initial_effective=initial_effective,
            appkit_mod=appkit_mod,
            reveal_timeout_s=reveal_timeout_s,
            frontend_retry_s=frontend_retry_s,
        )

    return _run_windows(
        args,
        webview=webview,
        app_cert_der=app_cert_der,
        resources_dir=resources_dir,
        in_stream=in_stream,
        win_kwargs=win_kwargs,
        geometry_file=geometry_file,
        initial_geom=initial_geom,
        initial_pref=initial_pref,
        initial_effective=initial_effective,
        set_aumid=set_aumid,
        apply_titlebar=apply_titlebar,
        theme_resolver=theme_resolver,
        cert_action_cls=cert_action_cls,
        dotnet_action_cls=dotnet_action_cls,
        drawing_icon_cls=drawing_icon_cls,
        drawing_color_cls=drawing_color_cls,
        preferred_color_scheme_cls=preferred_color_scheme_cls,
        system_events_cls=system_events_cls,
        window_state_cls=window_state_cls,
        reveal_timeout_s=reveal_timeout_s,
        frontend_retry_s=frontend_retry_s,
    )


def _run_macos(
    args: argparse.Namespace,
    *,
    webview,
    in_stream,
    win_kwargs: dict[str, object],
    geometry_file: str | Path | None,
    initial_geom: WindowGeometry,
    initial_pref: UiTheme,
    initial_effective: EffectiveTheme,
    appkit_mod,
    reveal_timeout_s: float,
    frontend_retry_s: float,
) -> int:
    window = webview.create_window(args.title, args.url, **win_kwargs)
    flush_geometry = _bind_geometry_persistence(window, geometry_file, initial_geom)
    state_lock = threading.Lock()
    target_nav_completed = False
    frontend_ready = False
    initial_revealed = False
    user_hidden = False
    allow_close = False
    current_pref: UiTheme = initial_pref
    current_effective: EffectiveTheme = initial_effective
    pending_route: str | None = None
    reveal_timer: threading.Timer | None = None
    frontend_timer: threading.Timer | None = None
    frontend_retries = 0

    def _cancel_timers_locked() -> None:
        nonlocal reveal_timer, frontend_timer
        if reveal_timer is not None:
            reveal_timer.cancel()
            reveal_timer = None
        if frontend_timer is not None:
            frontend_timer.cancel()
            frontend_timer = None

    def _apply_current_theme() -> None:
        with state_lock:
            pref = current_pref
            eff = current_effective
        _apply_macos_appearance(getattr(window, "native", None), pref=pref, effective=eff, appkit_mod=appkit_mod)

    def _reveal_initial() -> None:
        nonlocal initial_revealed, reveal_timer
        with state_lock:
            if allow_close or initial_revealed or user_hidden:
                return
            initial_revealed = True
            if reveal_timer is not None:
                reveal_timer.cancel()
                reveal_timer = None
        _apply_current_theme()
        window.show()
        if initial_geom.maximized and callable(getattr(window, "maximize", None)):
            try:
                window.maximize()
            except Exception:
                pass

    def _schedule_frontend_retry_locked() -> None:
        nonlocal frontend_timer, frontend_retries
        if allow_close or frontend_timer is not None or frontend_retries >= _MAX_FRONTEND_RETRIES:
            return
        if frontend_retry_s <= 0:
            return
        frontend_retries += 1
        frontend_timer = threading.Timer(frontend_retry_s, _retry_pending_route)
        frontend_timer.daemon = True
        frontend_timer.start()

    def _consume_pending_route() -> None:
        nonlocal frontend_ready, pending_route, frontend_retries
        with state_lock:
            if allow_close or not target_nav_completed or pending_route is None:
                return
            route = pending_route
        if _is_spa_route(route):
            if _try_spa_navigate_js(window, route):
                with state_lock:
                    frontend_ready = True
                    frontend_retries = 0
                    if pending_route == route:
                        pending_route = None
                return
            # 前端尚未挂载 __v3Navigate：保留 pending_route 定时重试，绝不无脑 load_url 整页重载
            with state_lock:
                _schedule_frontend_retry_locked()
            return
        with state_lock:
            if pending_route == route:
                pending_route = None
        window.load_url(_with_route(args.url, route))

    def _retry_pending_route() -> None:
        nonlocal frontend_timer
        with state_lock:
            frontend_timer = None
        _consume_pending_route()

    def _on_loaded(*_ev) -> None:
        nonlocal target_nav_completed, reveal_timer
        with state_lock:
            if allow_close:
                return
            target_nav_completed = True
            if reveal_timer is not None:
                reveal_timer.cancel()
                reveal_timer = None
            should_reveal = not initial_revealed and not user_hidden
        _apply_current_theme()
        _consume_pending_route()
        if should_reveal:
            _reveal_initial()

    def _on_closing(*_ev) -> bool:
        nonlocal user_hidden, initial_revealed
        flush_geometry()
        with state_lock:
            if allow_close:
                return True
            user_hidden = True
            initial_revealed = True
        hide_fn = getattr(window, "hide", None)
        if callable(hide_fn):
            hide_fn()
        return False

    events = getattr(window, "events", None)
    if events is not None:
        if getattr(events, "loaded", None) is not None:
            events.loaded += _on_loaded
        if getattr(events, "closing", None) is not None:
            events.closing += _on_closing

    def handle_show(route: str) -> None:
        nonlocal pending_route, user_hidden, initial_revealed, frontend_retries
        with state_lock:
            if allow_close:
                return
            user_hidden = False
            pending_route = route
            frontend_retries = 0
            nav_done = target_nav_completed
            already_shown = initial_revealed
            if nav_done:
                initial_revealed = True
        if not nav_done:
            if already_shown:
                restore_fn = getattr(window, "restore", None)
                if callable(restore_fn):
                    try:
                        restore_fn()
                    except Exception:
                        pass
                window.show()
            return
        restore_fn = getattr(window, "restore", None)
        if callable(restore_fn):
            try:
                restore_fn()
            except Exception:
                pass
        _apply_current_theme()
        _consume_pending_route()
        window.show()

    def handle_theme(pref: UiTheme, effective: EffectiveTheme) -> None:
        nonlocal current_pref, current_effective
        with state_lock:
            if allow_close:
                return
            current_pref = pref
            current_effective = effective
        _apply_current_theme()
        eval_js = getattr(window, "evaluate_js", None)
        if callable(eval_js):
            try:
                eval_js(_apply_theme_js(pref, effective))
            except Exception:
                pass

    def handle_quit() -> None:
        nonlocal allow_close
        flush_geometry()
        with state_lock:
            allow_close = True
            _cancel_timers_locked()
        window.destroy()

    def _on_reveal_timeout() -> None:
        with state_lock:
            if initial_revealed or user_hidden or allow_close:
                return
        print("[window] macOS 首帧加载超时，已按匹配主题底色呈现窗口", file=sys.stderr, flush=True)
        _reveal_initial()

    def started_non_win() -> None:
        nonlocal reveal_timer
        _apply_current_theme()
        if reveal_timeout_s > 0:
            with state_lock:
                if not target_nav_completed and not initial_revealed and not user_hidden and not allow_close:
                    reveal_timer = threading.Timer(reveal_timeout_s, _on_reveal_timeout)
                    reveal_timer.daemon = True
                    reveal_timer.start()
        threading.Thread(
            target=lambda: pump_commands(in_stream, handle_show, handle_quit, handle_theme),
            name="window-stdin",
            daemon=True,
        ).start()

    try:
        webview.start(started_non_win)
    finally:
        flush_geometry()
        with state_lock:
            _cancel_timers_locked()
    return 0


def _run_windows(
    args: argparse.Namespace,
    *,
    webview,
    app_cert_der: bytes,
    resources_dir: Path,
    in_stream,
    win_kwargs: dict[str, object],
    geometry_file: str | Path | None,
    initial_geom: WindowGeometry,
    initial_pref: UiTheme,
    initial_effective: EffectiveTheme,
    set_aumid: Callable[[str], bool],
    apply_titlebar: Callable[..., bool],
    theme_resolver: Callable[[UiTheme], EffectiveTheme],
    cert_action_cls,
    dotnet_action_cls,
    drawing_icon_cls,
    drawing_color_cls,
    preferred_color_scheme_cls,
    system_events_cls,
    window_state_cls,
    reveal_timeout_s: float,
    frontend_retry_s: float,
) -> int:
    set_aumid(APP_USER_MODEL_ID)
    ico_path = Path(resources_dir) / _WINDOWS_ICON_FILENAME
    icon_arg = str(ico_path) if ico_path.is_file() else None
    window = webview.create_window(args.title, html="", **win_kwargs)
    flush_geometry = _bind_geometry_persistence(window, geometry_file, initial_geom)

    state_lock = threading.Lock()
    pending_url = args.url
    pending_route: str | None = None
    core_ready = False
    target_nav_completed = False
    frontend_ready = False
    initial_revealed = False
    user_hidden = False
    allow_close = False
    attached = False
    cert_bound = False
    init_failed = False
    exit_code = 0
    current_pref: UiTheme = initial_pref
    current_effective: EffectiveTheme = initial_effective
    expected_nav_id: object | None = None
    reveal_timer: threading.Timer | None = None
    frontend_timer: threading.Timer | None = None
    frontend_retries = 0
    wv_ref: list[object] = [None]
    core_ref: list[object] = [None]
    sys_events_binding: list[tuple[object, object] | None] = [None]

    def _cancel_timers_locked() -> None:
        nonlocal reveal_timer, frontend_timer
        if reveal_timer is not None:
            reveal_timer.cancel()
            reveal_timer = None
        if frontend_timer is not None:
            frontend_timer.cancel()
            frontend_timer = None

    def _unbind_system_events() -> None:
        binding = sys_events_binding[0]
        if binding is None:
            return
        sys_events_binding[0] = None
        events_obj, handler = binding
        try:
            events_obj.UserPreferenceChanged -= handler
        except Exception:
            pass

    def _fail_init(message: str) -> None:
        nonlocal init_failed, exit_code, allow_close
        with state_lock:
            if init_failed:
                return
            init_failed = True
            allow_close = True
            exit_code = 1
            _cancel_timers_locked()
        _unbind_system_events()
        print(f"[window] {message}", file=sys.stderr, flush=True)
        try:
            window.destroy()
        except Exception:
            pass

    def _apply_current_theme_on_ui() -> None:
        with state_lock:
            pref = current_pref
            eff = current_effective
        native_form = getattr(window, "native", None)
        _apply_windows_chrome_theme(
            native_form,
            wv_ref[0],
            core_ref[0],
            pref=pref,
            effective=eff,
            apply_titlebar=apply_titlebar,
            drawing_color_cls=drawing_color_cls,
            preferred_color_scheme_cls=preferred_color_scheme_cls,
        )

    def _reveal_initial_on_ui() -> None:
        nonlocal initial_revealed, reveal_timer
        with state_lock:
            if init_failed or allow_close or initial_revealed or user_hidden:
                return
            initial_revealed = True
            if reveal_timer is not None:
                reveal_timer.cancel()
                reveal_timer = None
        _apply_current_theme_on_ui()
        native_form = getattr(window, "native", None)
        _restore_and_activate_win_form(native_form, window, window_state_cls=window_state_cls)
        if initial_geom.maximized:
            max_fn = getattr(window, "maximize", None)
            if callable(max_fn):
                try:
                    max_fn()
                except Exception:
                    pass
            elif native_form is not None and not _is_disposed(native_form):
                state_cls = _resolve_form_window_state(window_state_cls)
                maximized = getattr(state_cls, "Maximized", 2) if state_cls is not None else 2
                try:
                    native_form.WindowState = maximized
                except Exception:
                    pass

    def _schedule_frontend_retry_locked() -> None:
        nonlocal frontend_timer, frontend_retries
        if init_failed or allow_close or frontend_timer is not None or frontend_retries >= _MAX_FRONTEND_RETRIES:
            return
        if frontend_retry_s <= 0:
            return
        frontend_retries += 1
        frontend_timer = threading.Timer(frontend_retry_s, _retry_pending_route)
        frontend_timer.daemon = True
        frontend_timer.start()

    def _consume_pending_route() -> None:
        nonlocal frontend_ready, pending_route, frontend_retries
        with state_lock:
            if init_failed or allow_close or not target_nav_completed or pending_route is None:
                return
            route = pending_route
        if _is_spa_route(route):
            if _try_spa_navigate_js(window, route):
                with state_lock:
                    frontend_ready = True
                    frontend_retries = 0
                    if pending_route == route:
                        pending_route = None
                return
            # 前端暂未挂 __v3Navigate：保留 pending_route 定时重试，绝不无脑 load_url 整页重载
            with state_lock:
                _schedule_frontend_retry_locked()
            return
        with state_lock:
            if pending_route == route:
                pending_route = None
        window.load_url(_with_route(args.url, route))

    def _retry_pending_route() -> None:
        nonlocal frontend_timer
        with state_lock:
            frontend_timer = None
        _consume_pending_route()

    def _on_nav_starting(event) -> None:
        nonlocal expected_nav_id
        uri = str(getattr(event, "Uri", "") or "")
        parts = urlsplit(uri)
        # 仅锁定本机目标导航（排除 about:blank 等空白页导航）
        if parts.scheme == "https" and (parts.hostname or "").lower() == "127.0.0.1":
            nav_id = getattr(event, "NavigationId", None)
            if nav_id is not None:
                with state_lock:
                    if not target_nav_completed:
                        expected_nav_id = nav_id

    def _on_nav_completed(is_success: bool, nav_id: object) -> None:
        nonlocal target_nav_completed, reveal_timer
        with state_lock:
            if init_failed or allow_close or target_nav_completed:
                return
            if not is_success:
                return
            # 严格校验 expected_nav_id 非空且相等，绝不放行 about:blank 完成事件
            if expected_nav_id is None or nav_id is None or nav_id != expected_nav_id:
                return
            target_nav_completed = True
            if reveal_timer is not None:
                reveal_timer.cancel()
                reveal_timer = None
            should_reveal = not initial_revealed and not user_hidden
        _consume_pending_route()
        if should_reveal:
            _reveal_initial_on_ui()

    def _on_reveal_timeout() -> None:
        # 超时只做两件事：记诊断 + 在未隐藏/未退出时按匹配底色显窗；绝不伪造 target_nav_completed/frontend_ready，绝不丢 pending_route
        with state_lock:
            if initial_revealed or user_hidden or init_failed or allow_close:
                return
        print("[window] WebView2 首帧等待超时，已按匹配主题底色呈现窗口", file=sys.stderr, flush=True)
        native_form = getattr(window, "native", None)
        if native_form is not None and not _is_disposed(native_form):
            _invoke_on_ui(native_form, _reveal_initial_on_ui, dotnet_action_cls)
        else:
            _reveal_initial_on_ui()

    def _on_user_pref_changed(_sender, _event) -> None:
        nonlocal current_effective
        with state_lock:
            if init_failed or allow_close or current_pref != "system":
                return
        try:
            new_eff = theme_resolver("system")
        except Exception:
            return
        with state_lock:
            if current_pref != "system" or new_eff == current_effective:
                return
            current_effective = new_eff
        native_form = getattr(window, "native", None)
        if native_form is not None and not _is_disposed(native_form):
            _invoke_on_ui(native_form, _apply_current_theme_on_ui, dotnet_action_cls)

    def _bind_system_events_once() -> None:
        if sys_events_binding[0] is not None:
            return
        events_obj = _resolve_system_events(system_events_cls)
        if events_obj is None or getattr(events_obj, "UserPreferenceChanged", None) is None:
            return
        try:
            events_obj.UserPreferenceChanged += _on_user_pref_changed
            sys_events_binding[0] = (events_obj, _on_user_pref_changed)
        except Exception as exc:
            print(f"[window] 绑定 Windows SystemEvents.UserPreferenceChanged 失败：{exc}", file=sys.stderr, flush=True)

    def _bind_core_and_navigate(core, native_form) -> None:
        nonlocal cert_bound, core_ready, reveal_timer
        if _is_disposed(native_form):
            return
        try:
            action_cls = _resolve_cert_action(cert_action_cls)
            on_error = _make_cert_error_handler(action_cls, app_cert_der)
            with state_lock:
                if cert_bound or init_failed:
                    return
                core.ServerCertificateErrorDetected += on_error
                cert_bound = True
        except Exception as exc:
            _fail_init(f"WebView2 证书校验初始化失败：{exc}")
            return
        core_ref[0] = core
        _enable_default_context_menu(core)
        _apply_current_theme_on_ui()
        _bind_diagnostics(core, on_nav_starting=_on_nav_starting, on_nav_completed=_on_nav_completed)
        with state_lock:
            if init_failed:
                return
            core_ready = True
            target_url = pending_url
            if reveal_timeout_s > 0 and not target_nav_completed and not initial_revealed and reveal_timer is None:
                reveal_timer = threading.Timer(reveal_timeout_s, _on_reveal_timeout)
                reveal_timer.daemon = True
                reveal_timer.start()
        try:
            core.Navigate(target_url)
        except Exception as exc:
            _fail_init(f"WebView2 首次导航失败：{exc}")

    def _attach_on_ui() -> None:
        nonlocal attached
        native_form = getattr(window, "native", None)
        if native_form is None or _is_disposed(native_form):
            return
        _apply_form_icon(native_form, icon_arg, drawing_icon_cls)
        wv = _resolve_webview2_control(native_form)
        wv_ref[0] = wv
        _apply_current_theme_on_ui()
        _bind_system_events_once()
        with state_lock:
            if attached or init_failed:
                return
            attached = True
        if wv is None:
            _fail_init("无法获取 WebView2 控件（window.native.webview 为空）")
            return
        core = getattr(wv, "CoreWebView2", None)
        if core is not None:
            _bind_core_and_navigate(core, native_form)
            return

        def on_init_completed(_sender, event) -> None:
            if _is_disposed(native_form):
                return
            is_success = bool(getattr(event, "IsSuccess", False))
            init_core = getattr(wv, "CoreWebView2", None)
            if not is_success or init_core is None:
                detail = getattr(event, "InitializationException", None)
                _fail_init(
                    f"WebView2 初始化失败（IsSuccess={is_success}, CoreWebView2={init_core is not None}, error={detail}）"
                )
                return
            _bind_core_and_navigate(init_core, native_form)

        wv.CoreWebView2InitializationCompleted += on_init_completed
        late_core = getattr(wv, "CoreWebView2", None)
        if late_core is not None:
            _bind_core_and_navigate(late_core, native_form)

    def _attach_windows_webview(*_event_args) -> None:
        with state_lock:
            if attached or init_failed:
                return
        native_form = getattr(window, "native", None)
        if native_form is None or _is_disposed(native_form):
            return
        _invoke_on_ui(native_form, _attach_on_ui, dotnet_action_cls)

    def _on_closing(*_event_args) -> bool:
        nonlocal user_hidden, initial_revealed
        flush_geometry()
        with state_lock:
            if allow_close or init_failed:
                return True
            user_hidden = True
            initial_revealed = True
        hide_fn = getattr(window, "hide", None)
        if callable(hide_fn):
            hide_fn()
        return False

    def _restore_window_on_ui() -> None:
        native_form = getattr(window, "native", None)
        if native_form is not None and not _is_disposed(native_form):
            _invoke_on_ui(
                native_form,
                lambda: _restore_and_activate_win_form(native_form, window, window_state_cls=window_state_cls),
                dotnet_action_cls,
            )
        else:
            window.show()

    events = getattr(window, "events", None)
    if events is not None:
        before_show = getattr(events, "before_show", None)
        if before_show is not None:
            before_show += _attach_windows_webview
        closing = getattr(events, "closing", None)
        if closing is not None:
            closing += _on_closing

    def handle_show(route: str) -> None:
        nonlocal pending_url, pending_route, user_hidden, initial_revealed, frontend_retries
        next_url = _with_route(args.url, route)
        with state_lock:
            if init_failed or allow_close:
                return
            user_hidden = False
            pending_url = next_url
            if not core_ready:
                return
            pending_route = route
            frontend_retries = 0
            nav_done = target_nav_completed
            already_shown = initial_revealed
            if nav_done:
                initial_revealed = True
        if not nav_done:
            if already_shown:
                _restore_window_on_ui()
            return
        _restore_window_on_ui()
        _consume_pending_route()

    def handle_theme(pref: UiTheme, effective: EffectiveTheme) -> None:
        nonlocal current_pref, current_effective
        with state_lock:
            if init_failed or allow_close:
                return
            current_pref = pref
            current_effective = effective
        native_form = getattr(window, "native", None)
        if native_form is not None and not _is_disposed(native_form):
            _invoke_on_ui(native_form, _apply_current_theme_on_ui, dotnet_action_cls)
        eval_js = getattr(window, "evaluate_js", None)
        if callable(eval_js):
            try:
                eval_js(_apply_theme_js(pref, effective))
            except Exception:
                pass

    def handle_quit() -> None:
        nonlocal allow_close
        flush_geometry()
        with state_lock:
            allow_close = True
            _cancel_timers_locked()
        _unbind_system_events()
        window.destroy()

    def started_win() -> None:
        _attach_windows_webview()
        threading.Thread(
            target=lambda: pump_commands(in_stream, handle_show, handle_quit, handle_theme),
            name="window-stdin",
            daemon=True,
        ).start()

    start_kwargs = {"icon": icon_arg} if icon_arg is not None else {}
    try:
        webview.start(started_win, **start_kwargs)
    finally:
        flush_geometry()
        with state_lock:
            _cancel_timers_locked()
        _unbind_system_events()
    return exit_code


def _resolve_initial_geometry(webview_mod, geometry_file: str | Path | None) -> WindowGeometry:
    geom = load_geometry(geometry_file)
    raw_screens = getattr(webview_mod, "screens", None) or ()
    screen_rects: list[tuple[int, int, int, int]] = []
    for scr in raw_screens:
        try:
            sx = int(getattr(scr, "x", 0))
            sy = int(getattr(scr, "y", 0))
            sw = int(getattr(scr, "width", 0))
            sh = int(getattr(scr, "height", 0))
            if sw > 0 and sh > 0:
                screen_rects.append((sx, sy, sw, sh))
        except (TypeError, ValueError):
            continue
    return clamp_to_screens(geom, screen_rects) if screen_rects else geom


def _snapshot_native_geometry(window, fallback: WindowGeometry) -> WindowGeometry | None:
    """优先从 WinForms 原生窗体读取精确几何（最小化时返回 None 跳过；最大化时保留 RestoreBounds）。"""
    native = getattr(window, "native", None)
    if native is not None and not _is_disposed(native):
        ws = getattr(native, "WindowState", None)
        ws_name = str(ws).split(".")[-1].lower() if ws is not None else ""
        if ws_name == "minimized":
            return None
        if ws_name == "maximized":
            rb = getattr(native, "RestoreBounds", None)
            if rb is not None:
                try:
                    rw, rh = int(rb.Width), int(rb.Height)
                    if rw > 0 and rh > 0:
                        return WindowGeometry(width=rw, height=rh, x=int(rb.X), y=int(rb.Y), maximized=True)
                except Exception:
                    pass
            return WindowGeometry(
                width=fallback.width, height=fallback.height, x=fallback.x, y=fallback.y, maximized=True
            )
        try:
            nw, nh = int(native.Width), int(native.Height)
            nx, ny = int(native.Left), int(native.Top)
            if nw > 0 and nh > 0:
                return WindowGeometry(width=nw, height=nh, x=nx, y=ny, maximized=False)
        except Exception:
            pass
    try:
        ww = int(getattr(window, "width", 0) or 0)
        wh = int(getattr(window, "height", 0) or 0)
        wx = getattr(window, "x", None)
        wy = getattr(window, "y", None)
        if ww > 0 and wh > 0:
            return WindowGeometry(
                width=ww,
                height=wh,
                x=int(wx) if isinstance(wx, (int, float)) else fallback.x,
                y=int(wy) if isinstance(wy, (int, float)) else fallback.y,
                maximized=False,
            )
    except Exception:
        pass
    return fallback


def _bind_geometry_persistence(
    window,
    geometry_file: str | Path | None,
    initial: WindowGeometry,
) -> Callable[[], None]:
    """监听窗口缩放与移动防抖保存几何状态，并返回供隐藏/关闭/退场调用的立即落盘函数（不额外叠加 closing 回调）。"""
    if not geometry_file:
        return lambda: None
    events = getattr(window, "events", None)
    lock = threading.Lock()
    current: list[WindowGeometry] = [initial]
    timer_box: list[threading.Timer | None] = [None]

    def _flush() -> None:
        snap = _snapshot_native_geometry(window, current[0])
        with lock:
            if snap is not None:
                current[0] = snap
            timer = timer_box[0]
            timer_box[0] = None
            geom = current[0]
        if timer is not None:
            timer.cancel()
        save_geometry(geometry_file, geom)

    def _schedule() -> None:
        snap = _snapshot_native_geometry(window, current[0])
        if snap is None:
            return
        with lock:
            current[0] = snap
            old = timer_box[0]
            if old is not None:
                old.cancel()
            t = threading.Timer(0.3, _flush)
            t.daemon = True
            timer_box[0] = t
            t.start()

    def _on_resized(width: int, height: int) -> None:
        snap = _snapshot_native_geometry(window, current[0])
        if snap is None:
            return
        if not snap.maximized and int(width) > 0 and int(height) > 0:
            snap = WindowGeometry(width=int(width), height=int(height), x=snap.x, y=snap.y, maximized=False)
        with lock:
            current[0] = snap
        _schedule()

    def _on_moved(x: int, y: int) -> None:
        snap = _snapshot_native_geometry(window, current[0])
        if snap is None or snap.maximized:
            return
        with lock:
            current[0] = WindowGeometry(
                width=snap.width, height=snap.height, x=int(x), y=int(y), maximized=False
            )
        _schedule()

    if events is not None:
        for name, handler in (("resized", _on_resized), ("moved", _on_moved)):
            hook = getattr(events, name, None)
            if hook is not None:
                try:
                    hook += handler
                except Exception:
                    pass

    return _flush


__all__ = ["DEFAULT_REVEAL_TIMEOUT_S", "run"]
