"""Linux 主窗口：gi 的 GTK 3 + WebKit2GTK 4.1。

- 信任：只把本应用服务端证书登记为 127.0.0.1 的例外（WebContext.allow_tls_certificate_for_host，逐证书比对），
  不设任何全局忽略；其它主机或其它证书仍按系统规则拒绝。
- 主题与保活（B3）：启动按 `--theme` 同步 GTK 暗色标题栏属性与 WebView 底色；拦截 `delete-event` 隐藏保活
  （仅收到 `Quit`/EOF 时真正销毁）；托盘重开通过 `evaluate_javascript` 调 `window.__v3Navigate(route)` 免重载；
  实时响应 `SetTheme` 命令。stdin 命令在读线程里解析，经 GLib.idle_add 回 GTK 主线程。
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from urllib.parse import urlsplit, urlunsplit

from _contracts import UiTheme
from _platform.theme import EffectiveTheme, resolve_effective_theme, theme_bg_hex
from _window import BackendMissing
from _window.commands import pump_commands
from _window.external_links import open_external_url, should_open_externally
from _window.tls_policy import TRUSTED_HOST

try:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("WebKit2", "4.1")
    from gi.repository import Gio, GLib, Gtk, WebKit2
    try:
        from gi.repository import Gdk
    except ImportError:
        Gdk = None
except (ImportError, ValueError) as exc:  # 没装 gi 或没有 WebKit2GTK 4.1
    raise BackendMissing(f"需要 gi 的 WebKit2GTK 4.1（gir1.2-webkit2-4.1）：{type(exc).__name__}: {exc}") from exc

_SPA_ROUTES = frozenset({"/", "/setup", "/setup/"})


def _with_route(url: str, route: str) -> str:
    parts = urlsplit(url)
    path, _, query = route.partition("?")
    return urlunsplit((parts.scheme, parts.netloc, path, query, ""))


def _is_spa_route(route: str) -> bool:
    return (urlsplit(route).path or "/") in _SPA_ROUTES


def _apply_gtk_theme(view, effective: EffectiveTheme, *, gtk_mod=None, gdk_mod=None) -> None:
    gtk = Gtk if gtk_mod is None else gtk_mod
    gdk = Gdk if gdk_mod is None else gdk_mod
    settings_cls = getattr(gtk, "Settings", None)
    get_default = getattr(settings_cls, "get_default", None) if settings_cls is not None else None
    if callable(get_default):
        try:
            settings = get_default()
            if settings is not None:
                settings.set_property("gtk-application-prefer-dark-theme", effective == "dark")
        except Exception:
            pass
    set_bg = getattr(view, "set_background_color", None)
    rgba_cls = getattr(gdk, "RGBA", None) if gdk is not None else None
    if callable(set_bg) and rgba_cls is not None:
        try:
            rgba = rgba_cls()
            rgba.parse(theme_bg_hex(effective))
            set_bg(rgba)
        except Exception:
            pass


def _eval_webkit_js(view, script: str) -> bool:
    eval_js = getattr(view, "evaluate_javascript", None)
    if callable(eval_js):
        try:
            eval_js(script, -1, None, None, None, None, None)
            return True
        except TypeError:
            eval_js(script)
            return True
        except Exception:
            return False
    run_js = getattr(view, "run_javascript", None)
    if callable(run_js):
        try:
            run_js(script, None, None, None)
            return True
        except TypeError:
            run_js(script)
            return True
        except Exception:
            return False
    return False


def wire_external_link_handlers(view, app_origin: str, webkit_mod=None, *, opener=None) -> None:
    """拦截外链导航与新窗请求并交系统浏览器打开（使用 WebKit2GTK 4.1 规范 `decision.get_navigation_action().get_request().get_uri()`）。"""
    webkit = WebKit2 if webkit_mod is None else webkit_mod
    nav_type = webkit.PolicyDecisionType.NAVIGATION_ACTION
    new_win_type = webkit.PolicyDecisionType.NEW_WINDOW_ACTION

    def _open(uri: str) -> bool:
        if opener is None:
            return open_external_url(uri)
        return open_external_url(uri, opener=opener)

    def _uri_from_nav_action(nav_action) -> str:
        request = nav_action.get_request() if nav_action is not None else None
        uri = request.get_uri() if request is not None else ""
        return uri if isinstance(uri, str) else ""

    def on_decide_policy(_view, decision, decision_type) -> bool:
        if decision_type not in (nav_type, new_win_type):
            return False
        uri = _uri_from_nav_action(decision.get_navigation_action())
        if decision_type == new_win_type:
            if should_open_externally(uri, app_origin):
                _open(uri)
            decision.ignore()
            return True
        if should_open_externally(uri, app_origin):
            _open(uri)
            decision.ignore()
            return True
        return False

    def on_create(_view, navigation_action):
        uri = _uri_from_nav_action(navigation_action)
        if should_open_externally(uri, app_origin):
            _open(uri)
        return None

    view.connect("decide-policy", on_decide_policy)
    view.connect("create", on_create)


def run(args: argparse.Namespace, *, stdin=None, theme_resolver=resolve_effective_theme) -> int:
    in_stream = sys.stdin if stdin is None else stdin
    initial_pref: UiTheme = getattr(args, "theme", "system") or "system"
    initial_effective: EffectiveTheme = theme_resolver(initial_pref)

    context = WebKit2.WebContext.get_default()
    context.set_cache_model(WebKit2.CacheModel.DOCUMENT_VIEWER)  # 本地 127.0.0.1 主窗口禁磁盘启发式缓存，避免升级后读旧 CSS/JS
    context.clear_cache()
    context.allow_tls_certificate_for_host(Gio.TlsCertificate.new_from_file(args.cert), TRUSTED_HOST)
    view = WebKit2.WebView.new_with_context(context)
    _apply_gtk_theme(view, initial_effective)
    wire_external_link_handlers(view, args.url, WebKit2)
    window = Gtk.Window(title=args.title)
    window.set_default_size(1180, 820)
    window.add(view)

    state = {"allow_close": False, "loaded": False}

    def on_delete_event(*_ev) -> bool:
        if state["allow_close"]:
            return False
        hide_fn = getattr(window, "hide", None)
        if callable(hide_fn):
            hide_fn()
        return True  # 拦截关闭转为隐藏保活

    window.connect("delete-event", on_delete_event)
    window.connect("destroy", lambda *_: Gtk.main_quit())

    def tls_failed(_view, failing_uri, _certificate, errors):
        print(f"主界面证书校验失败：{failing_uri}（{errors}）", file=sys.stderr, flush=True)
        return False  # 不放行：交给 WebKit 显示错误页

    def on_load_changed(_view, load_event) -> None:
        finished = getattr(getattr(WebKit2, "LoadEvent", None), "FINISHED", 3)
        if load_event == finished:
            state["loaded"] = True

    view.connect("load-failed-with-tls-errors", tls_failed)
    view.connect("load-changed", on_load_changed)

    def show(route: str) -> bool:
        show_all = getattr(window, "show_all", None)
        if callable(show_all):
            show_all()
        if state["loaded"] and _is_spa_route(route):
            script = (
                "(function(){"
                f"if(typeof window.__v3Navigate==='function'){{window.__v3Navigate({json.dumps(route)});}}"
                f"else{{window.location.assign({json.dumps(_with_route(args.url, route))});}}"
                "})()"
            )
            if not _eval_webkit_js(view, script):
                view.load_uri(_with_route(args.url, route))
        else:
            view.load_uri(_with_route(args.url, route))
        window.present()
        return False

    def set_theme(pref: UiTheme, effective: EffectiveTheme) -> bool:
        _apply_gtk_theme(view, effective)
        if state["loaded"]:
            _eval_webkit_js(
                view,
                f"window.__v3ApplyTheme && window.__v3ApplyTheme({json.dumps(pref)}, {json.dumps(effective)})",
            )
        return False

    def quit_() -> bool:
        state["allow_close"] = True
        window.destroy()
        return False

    reader = threading.Thread(
        target=lambda: pump_commands(
            in_stream,
            lambda r: GLib.idle_add(show, r),
            lambda: GLib.idle_add(quit_),
            lambda pref, eff: GLib.idle_add(set_theme, pref, eff),
        ),
        name="window-stdin",
        daemon=True,
    )
    view.load_uri(args.url)
    window.show_all()
    reader.start()
    Gtk.main()
    return 0


__all__ = ["run", "wire_external_link_handlers"]
