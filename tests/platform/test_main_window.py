"""U8 主窗口：证书信任规则（只限 127.0.0.1 且证书逐字节相同）、stdin 命令、窗口进程入口（真实运行：缺 WebKit 退出码 3，
替身后端读到 EOF 退出 0）、应用侧启动器（在则写 show、不在则拉起、非 0 退出报底栏、关闭先 quit 后结束会话）。"""
from __future__ import annotations

import importlib.util
import io
import os
import ssl
import subprocess
import sys
import time
from pathlib import Path

import pytest

from _desktop.main_window import MainWindow, window_command
from _paths import APP_DISPLAY_NAME, APP_USER_MODEL_ID, INTERNAL_WINDOW_FLAG, AppPaths
from _platform.theme import THEME_BG_DARK_HEX, THEME_BG_LIGHT_HEX
from _window import BackendMissing, pywebview_host, tls_policy
from _window.__main__ import EXIT_BACKEND_MISSING, choose_backend, main
from _window.commands import Quit, SetTheme, Show, encode, parse_command, pump_commands

ROOT = Path(__file__).resolve().parents[2]


def test_tls_trusts_only_the_app_certificate_on_loopback(tmp_path):
    original = b"\x30\x82\x01\x2c" + bytes(range(256)) + b"cert-body"  # 只验证 PEM→DER 往返与逐字节比对，不需要真证书
    cert = tmp_path / "cert.pem"
    cert.write_text(ssl.DER_cert_to_PEM_cert(original), encoding="ascii")
    der = tls_policy.load_cert_der(cert)
    assert der == original
    assert tls_policy.allow("127.0.0.1", der, der)
    assert not tls_policy.allow("localhost", der, der) and not tls_policy.allow("192.168.1.2", der, der)
    assert not tls_policy.allow("127.0.0.1", der[:-1] + b"\x00", der) and not tls_policy.allow("127.0.0.1", b"", b"")
    with pytest.raises(OSError):
        tls_policy.load_cert_der(tmp_path / "missing.pem")


def test_stdin_commands_show_theme_quit_and_eof():
    assert parse_command('{"cmd": "show", "route": "/setup"}') == Show("/setup")
    assert parse_command('{"cmd": "theme", "theme": "system", "effective": "dark"}') == SetTheme("system", "dark")
    assert parse_command('{"cmd": "quit"}') == Quit()
    for junk in (
        "",
        "not json",
        '{"cmd": "show", "route": "https://evil"}',
        '{"cmd": "show", "route": "//evil"}',
        '{"cmd": "theme", "theme": "sepia", "effective": "dark"}',
        '{"cmd": "theme", "theme": "dark", "effective": "system"}',
        '{"cmd": "theme", "theme": ["dark"], "effective": "dark"}',
        '{"cmd": "theme", "theme": "dark", "effective": {"v": "dark"}}',
        "[1]",
        '{"cmd": "reboot"}',
    ):
        assert parse_command(junk) is None
    assert parse_command(encode(Show("/history?x=1")).decode()) == Show("/history?x=1")
    assert parse_command(encode(SetTheme("dark", "dark")).decode()) == SetTheme("dark", "dark")
    seen: list = []
    pump_commands(
        io.StringIO('{"cmd": "show", "route": "/a"}\njunk\n{"cmd": "theme", "theme": "dark", "effective": "dark"}\n{"cmd": "show", "route": "/b"}\n'),
        seen.append,
        lambda: seen.append("quit"),
        lambda t, e: seen.append(("theme", t, e)),
    )
    assert seen == ["/a", ("theme", "dark", "dark"), "/b", "quit"]  # 读到 EOF 也退出
    seen.clear()
    pump_commands(io.StringIO('{"cmd": "quit"}\n{"cmd": "show", "route": "/late"}\n'), seen.append, lambda: seen.append("quit"))
    assert seen == ["quit"]


def test_window_entry_runs_for_real_and_rejects_non_loopback(tmp_path):
    assert choose_backend("auto", "linux") == "webkit_gtk" and choose_backend("auto", "win32") == "pywebview"
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}
    argv = [sys.executable, "-m", "_window", "--url", "https://127.0.0.1:17945/", "--cert", str(tmp_path / "c.pem")]
    bad = subprocess.run([*argv[:4], "https://example.com/", *argv[5:]], env=env, capture_output=True, text=True, timeout=30)
    assert bad.returncode == 2 and "只允许 https://127.0.0.1" in bad.stderr
    if importlib.util.find_spec("gi") is not None:
        pytest.skip("本解释器装有 gi：缺 WebKit 的退出码路径无法在此真实触发")
    missing = subprocess.run([*argv, "--backend", "webkit_gtk"], env=env, capture_output=True, text=True, timeout=30)
    assert missing.returncode == EXIT_BACKEND_MISSING and "WebKit2GTK 4.1" in missing.stderr

    seen: list = []

    def fake_backend(args) -> int:
        pump_commands(io.StringIO('{"cmd": "show", "route": "/setup"}\n'), lambda r: seen.append((args.url, r)),
                      lambda: seen.append("quit"))
        return 0

    assert main(argv[3:], backends={"webkit_gtk": fake_backend, "pywebview": fake_backend}) == 0
    assert seen == [("https://127.0.0.1:17945/", "/setup"), "quit"]


class FakeHandle:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.code: int | None = None
        self.stdin = io.BytesIO()
        self.terminated = False

    def poll(self):
        return self.code

    def terminate_session(self, timeout_s):
        self.terminated = True
        self.code = -15
        return [self.pid]


def _wait_until(predicate, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "等待条件超时"
        time.sleep(0.02)


def test_launcher_reuses_running_window_respawns_dead_one_and_reports_failure(tmp_path):
    paths = AppPaths.for_roots(config_root=tmp_path / "c", data_root=tmp_path / "d", runtime_dir=tmp_path / "r")
    spawned: list = []
    failures: list[str] = []

    def spawn(argv, *, cwd, env, log_path, stdin_pipe):
        assert stdin_pipe and cwd == paths.program_root and log_path == paths.logs / "window.log"
        spawned.append((argv, FakeHandle(100 + len(spawned))))
        return spawned[-1][1]

    window = MainWindow(paths=paths, origin="https://127.0.0.1:18945", environ={}, on_failed=failures.append, spawn=spawn,
                        close_wait_s=0.2)
    window.show("/setup")
    assert spawned[0][0] == window_command(paths, "https://127.0.0.1:18945", "/setup")
    assert "https://127.0.0.1:18945/setup" in spawned[0][0]
    window.show("/history")
    assert len(spawned) == 1 and spawned[0][1].stdin.getvalue() == encode(Show("/history"))

    paths.logs.mkdir(parents=True)
    (paths.logs / "window.log").write_text("主界面无法打开：需要 gi 的 WebKit2GTK 4.1\n", encoding="utf-8")
    spawned[0][1].code = 3
    _wait_until(lambda: failures)
    assert failures == ["主界面无法打开：主界面无法打开：需要 gi 的 WebKit2GTK 4.1"]
    window.show("/")
    assert len(spawned) == 2

    window.close()  # 不肯退出的窗口：先写 quit，等待后结束会话
    second = spawned[1][1]
    assert second.stdin.getvalue() == encode(Quit()) and second.terminated
    assert len(failures) == 1  # 关闭引起的退出不报失败


def test_window_command_uses_internal_window_flag_when_frozen(tmp_path):
    paths = AppPaths.for_roots(config_root=tmp_path / "c", data_root=tmp_path / "d", runtime_dir=tmp_path / "r")
    assert window_command(paths, "https://127.0.0.1:17945", "/setup", theme="dark", frozen=False, executable="/py") == [
        "/py", "-m", "_window", "--url", "https://127.0.0.1:17945/setup", "--cert", str(paths.cert),
        "--title", APP_DISPLAY_NAME, "--theme", "dark", "--geometry-file", str(paths.window_geometry),
    ]
    assert window_command(paths, "https://127.0.0.1:17945", "/setup", frozen=True,
                          executable="/app/ollama-voice-input") == [
        "/app/ollama-voice-input", INTERNAL_WINDOW_FLAG, "--url", "https://127.0.0.1:17945/setup",
        "--cert", str(paths.cert), "--title", APP_DISPLAY_NAME, "--theme", "system",
        "--geometry-file", str(paths.window_geometry),
    ]


def test_launcher_passes_theme_and_sync_theme_writes_stdin(tmp_path):
    paths = AppPaths.for_roots(config_root=tmp_path / "c", data_root=tmp_path / "d", runtime_dir=tmp_path / "r")
    spawned: list = []

    def spawn(argv, *, cwd, env, log_path, stdin_pipe):
        del cwd, env, log_path, stdin_pipe
        spawned.append((argv, FakeHandle(200 + len(spawned))))
        return spawned[-1][1]

    window = MainWindow(
        paths=paths,
        origin="https://127.0.0.1:18945",
        environ={},
        on_failed=lambda _m: None,
        spawn=spawn,
        get_theme=lambda: "dark",
        theme_resolver=lambda pref: "dark" if pref in ("dark", "system") else "light",
    )
    assert window.sync_theme("dark") is False  # 未开窗时静默无操作
    window.show("/")
    assert "--theme" in spawned[0][0] and spawned[0][0][spawned[0][0].index("--theme") + 1] == "dark"
    assert window.sync_theme("light") is True
    assert window.sync_theme("system") is True
    assert spawned[0][1].stdin.getvalue() == encode(SetTheme("light", "light")) + encode(SetTheme("system", "dark"))
    spawned[0][1].code = 0
    window.close()


# ---------------------------------------------------------------- pywebview_host (Windows WebView2 & macOS)
class _FakeEventSlot:
    def __init__(self, on_add=None, on_sub=None) -> None:
        self.handlers: list = []
        self._on_add = on_add
        self._on_sub = on_sub

    def __iadd__(self, handler):
        self.handlers.append(handler)
        if self._on_add is not None:
            self._on_add(handler)
        return self

    def __isub__(self, handler):
        if handler in self.handlers:
            self.handlers.remove(handler)
        if self._on_sub is not None:
            self._on_sub(handler)
        return self

    def fire(self, *args):
        results = []
        for handler in list(self.handlers):
            results.append(handler(*args))
        return results


class _FakeCertAction:
    AlwaysAllow = "ALWAYS_ALLOW"
    Cancel = "CANCEL"


class _FakePreferredColorScheme:
    Auto = "AUTO"
    Light = "LIGHT"
    Dark = "DARK"


class _FakeDrawingColor:
    @staticmethod
    def FromArgb(a: int, r: int, g: int, b: int):
        return (a, r, g, b)


class _FakeFormWindowState:
    Normal = 0
    Minimized = 1
    Maximized = 2


class _FakeCoreProfile:
    def __init__(self, timeline: list[tuple]) -> None:
        self._timeline = timeline
        self._scheme = None

    @property
    def PreferredColorScheme(self):
        return self._scheme

    @PreferredColorScheme.setter
    def PreferredColorScheme(self, value) -> None:
        self._scheme = value
        self._timeline.append(("set_preferred_color_scheme", value))


class _FakeCoreSettings:
    def __init__(self, timeline: list[tuple]) -> None:
        self._timeline = timeline
        self._ctx_menu = False
        self.AreDevToolsEnabled = False

    @property
    def AreDefaultContextMenusEnabled(self) -> bool:
        return self._ctx_menu

    @AreDefaultContextMenusEnabled.setter
    def AreDefaultContextMenusEnabled(self, value: bool) -> None:
        self._ctx_menu = bool(value)
        self._timeline.append(("set_context_menu", self._ctx_menu))


class _FakeCoreWebView2:
    def __init__(self, timeline: list[tuple]) -> None:
        self.timeline = timeline
        self.Settings = _FakeCoreSettings(timeline)
        self.Profile = _FakeCoreProfile(timeline)
        self.ServerCertificateErrorDetected = _FakeEventSlot(
            on_add=lambda _h: timeline.append(("bind_cert_handler",))
        )
        self.NavigationStarting = _FakeEventSlot(
            on_add=lambda _h: timeline.append(("bind_nav_starting",))
        )
        self.NavigationCompleted = _FakeEventSlot(
            on_add=lambda _h: timeline.append(("bind_nav_completed",))
        )
        self.WebResourceResponseReceived = _FakeEventSlot(
            on_add=lambda _h: timeline.append(("bind_resource_response",))
        )

    def Navigate(self, url: str) -> None:
        self.timeline.append(("navigate", url))


class _FakeWebView2Control:
    def __init__(self, timeline: list[tuple], *, initial_core=None) -> None:
        self.CoreWebView2 = initial_core
        self.DefaultBackgroundColor = None
        self.CoreWebView2InitializationCompleted = _FakeEventSlot(
            on_add=lambda _h: timeline.append(("bind_init_completed",))
        )


class _FakeWinForm:
    def __init__(self, wv: _FakeWebView2Control, timeline: list[tuple], *, invoke_required: bool = False, handle: int = 4242) -> None:
        self.webview = wv
        self.timeline = timeline
        self.InvokeRequired = invoke_required
        self.IsDisposed = False
        self.Disposing = False
        self.Icon = None
        self.BackColor = None
        self.Handle = handle
        self.WindowState = _FakeFormWindowState.Normal
        self.invoked_delegates: list = []

    def Invoke(self, delegate) -> None:
        self.timeline.append(("invoke", type(delegate).__name__))
        self.invoked_delegates.append(delegate)
        delegate()

    def Activate(self) -> None:
        self.timeline.append(("activate",))


class _FakeWindowEvents:
    def __init__(self) -> None:
        self.before_show = _FakeEventSlot()
        self.closing = _FakeEventSlot()
        self.loaded = _FakeEventSlot()
        self.resized = _FakeEventSlot()
        self.moved = _FakeEventSlot()


class _FakePyWebViewWindow:
    def __init__(
        self,
        title: str,
        url: str | None,
        html: str | None,
        native,
        timeline: list[tuple],
        *,
        eval_result=True,
    ) -> None:
        self.title = title
        self.url = url
        self.html = html
        self.native = native
        self.timeline = timeline
        self.events = _FakeWindowEvents()
        self.destroyed = False
        self.hidden = True
        self._eval_result = eval_result
        self.eval_scripts: list[str] = []

    def load_url(self, url: str) -> None:
        self.timeline.append(("load_url", url))

    def evaluate_js(self, script: str):
        self.eval_scripts.append(script)
        self.timeline.append(("evaluate_js", script))
        return self._eval_result

    def show(self) -> None:
        self.hidden = False
        self.timeline.append(("show",))

    def hide(self) -> None:
        self.hidden = True
        self.timeline.append(("hide",))

    def restore(self) -> None:
        self.timeline.append(("restore",))

    def destroy(self) -> None:
        self.destroyed = True
        self.timeline.append(("destroy",))


class _FakePyWebViewModule:
    def __init__(self, native_factory, timeline: list[tuple], on_start, *, eval_result=True) -> None:
        self._native_factory = native_factory
        self.timeline = timeline
        self._on_start = on_start
        self._eval_result = eval_result
        self.settings: dict[str, object] = {}
        self.created: list[dict] = []
        self.start_calls: list[dict] = []
        self.window: _FakePyWebViewWindow | None = None

    def create_window(
        self,
        title: str,
        url: str | None = None,
        *,
        html: str | None = None,
        width: int = 0,
        height: int = 0,
        x: int | None = None,
        y: int | None = None,
        text_select: bool = False,
        hidden: bool = False,
        background_color: str | None = None,
    ):
        record = {
            "title": title,
            "url": url,
            "html": html,
            "width": width,
            "height": height,
            "text_select": text_select,
            "hidden": hidden,
            "background_color": background_color,
        }
        if x is not None:
            record["x"] = x
        if y is not None:
            record["y"] = y
        self.created.append(record)
        self.window = _FakePyWebViewWindow(
            title,
            url,
            html,
            self._native_factory(),
            self.timeline,
            eval_result=self._eval_result,
        )
        return self.window

    def start(self, func, **kwargs) -> None:
        self.start_calls.append(dict(kwargs))
        self._on_start(self.window, func)


def _write_fake_cert(tmp_path: Path, body: bytes = b"\x30\x82\x01\x2c" + b"A" * 64) -> tuple[Path, bytes, str]:
    pem = ssl.DER_cert_to_PEM_cert(body)
    cert_path = tmp_path / "cert.pem"
    cert_path.write_text(pem, encoding="ascii")
    return cert_path, body, pem


def test_pywebview_windows_defers_navigation_binds_cert_first_and_sets_icon_and_aumid(tmp_path, capsys):
    import argparse
    import queue
    import threading

    cert_path, der, pem = _write_fake_cert(tmp_path)
    other_der = der[:-1] + b"\xff"
    other_pem = ssl.DER_cert_to_PEM_cert(other_der)
    res_dir = tmp_path / "resources"
    res_dir.mkdir()
    ico_path = res_dir / "ollama-voice-input.ico"
    ico_path.write_bytes(b"\x00\x00\x01\x00fake-ico")

    timeline: list[tuple] = []
    aumids: list[str] = []
    icon_instances: list[str] = []
    stdin_q: queue.Queue[str] = queue.Queue()
    first_handled = threading.Event()

    class _QueueStream:
        def __init__(self) -> None:
            self._delivered = 0

        def __iter__(self):
            return self

        def __next__(self) -> str:
            if self._delivered >= 1:
                first_handled.set()
            item = stdin_q.get()
            if item == "":
                raise StopIteration
            self._delivered += 1
            return item

    class _FakeDrawingIcon:
        def __init__(self, path: str) -> None:
            self.path = path
            icon_instances.append(path)

    wv = _FakeWebView2Control(timeline, initial_core=None)
    form = _FakeWinForm(wv, timeline, invoke_required=False)
    core = _FakeCoreWebView2(timeline)

    def on_start(win: _FakePyWebViewWindow, started_cb) -> None:
        win.events.before_show.fire(win)
        win.events.before_show.fire(win)  # 幂等：重复触发不得重复绑定
        started_cb()
        # 初始化完成前收到 show("/setup")：只更新 pending_url，不得提前 load_url
        stdin_q.put('{"cmd": "show", "route": "/setup"}\n')
        assert first_handled.wait(timeout=5.0)
        assert not any(ev[0] == "load_url" for ev in timeline)
        # WebView2 完成初始化：必须先绑证错、启用右键菜单、绑导航/资源诊断，再 Navigate("/setup")
        wv.CoreWebView2 = core
        wv.CoreWebView2InitializationCompleted.fire(wv, type("E", (), {"IsSuccess": True})())
        nav_idx = timeline.index(("navigate", "https://127.0.0.1:17945/setup"))
        assert timeline.index(("bind_cert_handler",)) < nav_idx
        assert timeline.index(("set_context_menu", True)) < nav_idx
        assert timeline.index(("bind_nav_completed",)) < nav_idx
        assert timeline.index(("bind_resource_response",)) < nav_idx
        assert core.Settings.AreDefaultContextMenusEnabled is True
        assert core.Settings.AreDevToolsEnabled is False
        assert len(core.ServerCertificateErrorDetected.handlers) == 1
        assert len(core.NavigationCompleted.handlers) == 1
        assert len(core.WebResourceResponseReceived.handlers) == 1

        # 导航与子资源响应诊断：成功与非本机静默；失败写 stderr 且剥离 #fragment
        core.NavigationStarting.handlers[0](
            core, type("NavStart", (), {"Uri": "https://127.0.0.1:17945/setup", "NavigationId": 1})()
        )
        nav_h = core.NavigationCompleted.handlers[0]
        nav_h(core, type("NavOk", (), {"IsSuccess": True, "WebErrorStatus": "Unknown", "NavigationId": 1})())
        nav_h(core, type("NavFail", (), {"IsSuccess": False, "WebErrorStatus": "ConnectionAborted", "NavigationId": 2})())

        res_h = core.WebResourceResponseReceived.handlers[0]

        def _res_ev(uri: str, status: int | None, reason: str = "", *, missing_resp: bool = False):
            req = type("Req", (), {"Uri": uri})()
            resp = None if missing_resp else type("Resp", (), {"StatusCode": status, "ReasonPhrase": reason})()
            return type("ResEv", (), {"Request": req, "Response": resp})()

        res_h(core, _res_ev("https://127.0.0.1:17945/css/theme.css", 200, "OK"))
        res_h(core, _res_ev("https://127.0.0.1:17945/css/theme.css", 304, "Not Modified"))
        res_h(core, _res_ev("https://example.com/external.css", 500, "Server Error"))
        res_h(core, _res_ev("https://127.0.0.1:17945/css/theme.css#token=secret_frag", 0, ""))
        res_h(core, _res_ev("https://127.0.0.1:17945/css/studio.css?_css_retry=1", 404, "Not Found"))
        res_h(core, _res_ev("https://127.0.0.1:17945/js/home.js#frag2", None, missing_resp=True))

        # 校证：1) ToPemEncoding + set_Action 放行本应用证书 + 127.0.0.1
        actions: list[str] = []

        class _PemCert:
            def ToPemEncoding(self):
                return pem

        class _SetterEvent:
            def __init__(self, uri: str, cert) -> None:
                self.RequestUri = uri
                self.ServerCertificate = cert

            def set_Action(self, value) -> None:
                actions.append(value)

        handler = core.ServerCertificateErrorDetected.handlers[0]
        handler(core, _SetterEvent("https://127.0.0.1:17945/setup", _PemCert()))
        # 2) ToX509Certificate2 + 属性 Action 回退路径
        class _X509Cert:
            def ToX509Certificate2(self):
                return type("X", (), {"GetRawCertData": lambda self: bytearray(der)})()

        class _PropEvent:
            def __init__(self, uri: str, cert) -> None:
                self.RequestUri = uri
                self.ServerCertificate = cert
                self.Action = None

        prop_ev = _PropEvent("https://127.0.0.1:17945/", _X509Cert())
        handler(core, prop_ev)
        # 3) 错误主机 / 错误证书 / 损坏 PEM 均严格 Cancel（损坏 PEM 写 stderr）
        handler(core, _SetterEvent("https://localhost:17945/", _PemCert()))
        handler(core, _SetterEvent("https://192.168.1.9:17945/", _PemCert()))
        handler(core, _SetterEvent("https://127.0.0.1:17945/", type("Bad", (), {"ToPemEncoding": lambda self: other_pem})()))
        handler(core, _SetterEvent("https://127.0.0.1:17945/", type("Broken", (), {"ToPemEncoding": lambda self: "not-pem"})()))

        assert actions == [
            _FakeCertAction.AlwaysAllow,
            _FakeCertAction.Cancel,
            _FakeCertAction.Cancel,
            _FakeCertAction.Cancel,
            _FakeCertAction.Cancel,
        ]
        assert prop_ev.Action == _FakeCertAction.AlwaysAllow

        # 初始化完成后收到 show("/history") → load_url + show，随后 quit 结束
        stdin_q.put('{"cmd": "show", "route": "/history"}\n')
        stdin_q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed)

    mod = _FakePyWebViewModule(lambda: form, timeline, on_start)
    args = argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path), theme="light")
    rc = pywebview_host.run(
        args,
        webview_mod=mod,
        platform="win32",
        resources_dir=res_dir,
        stdin=_QueueStream(),
        set_aumid=lambda aid: (aumids.append(aid) or True),
        apply_titlebar=lambda _hwnd, **_kw: True,
        theme_resolver=lambda pref: "dark" if pref == "dark" else "light",
        cert_action_cls=_FakeCertAction,
        drawing_icon_cls=_FakeDrawingIcon,
        drawing_color_cls=_FakeDrawingColor,
        preferred_color_scheme_cls=_FakePreferredColorScheme,
        reveal_timeout_s=0,
    )
    assert rc == 0
    assert aumids == [APP_USER_MODEL_ID]
    assert mod.settings.get("OPEN_EXTERNAL_LINKS_IN_BROWSER") is True
    assert mod.created == [
        {
            "title": APP_DISPLAY_NAME,
            "url": None,
            "html": "",
            "width": 1180,
            "height": 820,
            "text_select": True,
            "hidden": True,
            "background_color": THEME_BG_LIGHT_HEX,
        }
    ]
    assert mod.start_calls == [{"icon": str(ico_path)}]
    assert icon_instances == [str(ico_path)] and isinstance(form.Icon, _FakeDrawingIcon)
    assert ("load_url", "https://127.0.0.1:17945/history") in timeline
    err_text = capsys.readouterr().err
    assert "主界面证书校验失败" in err_text
    assert "证书校验异常" in err_text
    assert "WebView2 导航失败：status=ConnectionAborted nav_id=2" in err_text
    assert "WebView2 本地资源加载失败：status=0 reason= uri=https://127.0.0.1:17945/css/theme.css" in err_text
    assert "WebView2 本地资源加载失败：status=404 reason=Not Found uri=https://127.0.0.1:17945/css/studio.css?_css_retry=1" in err_text
    assert "WebView2 本地资源加载失败：status=None reason= uri=https://127.0.0.1:17945/js/home.js" in err_text
    assert "secret_frag" not in err_text and "frag2" not in err_text
    assert "example.com" not in err_text and "Not Modified" not in err_text and "status=200" not in err_text


def test_pywebview_windows_invoke_marshalling_disposed_guard_and_init_failure(tmp_path, capsys):
    import argparse

    cert_path, _der, _pem = _write_fake_cert(tmp_path)
    args = argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path))

    # 1. InvokeRequired=True 时必须用 System.Action 委托切回 UI 线程并直接绑定就绪 CoreWebView2
    timeline: list[tuple] = []
    core = _FakeCoreWebView2(timeline)
    wv = _FakeWebView2Control(timeline, initial_core=core)
    form = _FakeWinForm(wv, timeline, invoke_required=True)

    class _FakeDotNetAction:
        def __init__(self, fn) -> None:
            self._fn = fn

        def __call__(self) -> None:
            self._fn()

    mod1 = _FakePyWebViewModule(lambda: form, timeline, lambda _win, started: started())
    rc1 = pywebview_host.run(
        args,
        webview_mod=mod1,
        platform="win32",
        resources_dir=tmp_path,
        stdin=io.StringIO('{"cmd": "quit"}\n'),
        set_aumid=lambda _a: True,
        cert_action_cls=_FakeCertAction,
        dotnet_action_cls=_FakeDotNetAction,
    )
    assert rc1 == 0
    assert ("invoke", "_FakeDotNetAction") in timeline
    assert timeline.index(("bind_cert_handler",)) < timeline.index(("navigate", "https://127.0.0.1:17945/"))

    # 2. IsDisposed=True 时不得操作已销毁窗体或触发 Invoke
    timeline2: list[tuple] = []
    wv2 = _FakeWebView2Control(timeline2, initial_core=_FakeCoreWebView2(timeline2))
    form2 = _FakeWinForm(wv2, timeline2, invoke_required=True)
    form2.IsDisposed = True
    mod2 = _FakePyWebViewModule(lambda: form2, timeline2, lambda win, started: (win.events.before_show.fire(win), started()))
    rc2 = pywebview_host.run(
        args,
        webview_mod=mod2,
        platform="win32",
        resources_dir=tmp_path,
        stdin=io.StringIO('{"cmd": "quit"}\n'),
        set_aumid=lambda _a: True,
        cert_action_cls=_FakeCertAction,
        dotnet_action_cls=_FakeDotNetAction,
    )
    assert rc2 == 0 and form2.invoked_delegates == [] and not any(ev[0] == "navigate" for ev in timeline2)

    # 3. CoreWebView2InitializationCompleted IsSuccess=False → 写 stderr、销毁窗口并返回非零退出码
    timeline3: list[tuple] = []
    wv3 = _FakeWebView2Control(timeline3, initial_core=None)
    form3 = _FakeWinForm(wv3, timeline3, invoke_required=False)

    def fail_init(win, started):
        win.events.before_show.fire(win)
        wv3.CoreWebView2InitializationCompleted.fire(
            wv3, type("E", (), {"IsSuccess": False, "InitializationException": "HRESULT 0x80070002"})()
        )
        started()

    mod3 = _FakePyWebViewModule(lambda: form3, timeline3, fail_init)
    rc3 = pywebview_host.run(
        args,
        webview_mod=mod3,
        platform="win32",
        resources_dir=tmp_path,
        stdin=io.StringIO(""),
        set_aumid=lambda _a: True,
        cert_action_cls=_FakeCertAction,
    )
    assert rc3 != 0 and mod3.window.destroyed is True
    assert "WebView2 初始化失败" in capsys.readouterr().err


def test_pywebview_macos_untouched_and_missing_backend_and_no_ignore_ssl(tmp_path, monkeypatch):
    import argparse

    cert_path, _der, _pem = _write_fake_cert(tmp_path)
    args = argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path))
    aumids: list[str] = []
    timeline: list[tuple] = []
    mod = _FakePyWebViewModule(lambda: None, timeline, lambda _win, started: (started(), _wait_until(lambda: _win.destroyed)))
    rc = pywebview_host.run(
        args,
        webview_mod=mod,
        platform="darwin",
        resources_dir=tmp_path,
        stdin=io.StringIO('{"cmd": "quit"}\n'),
        set_aumid=lambda aid: (aumids.append(aid) or True),
        theme_resolver=lambda _pref: "light",
        reveal_timeout_s=0,
    )
    assert rc == 0 and aumids == []
    assert mod.settings.get("OPEN_EXTERNAL_LINKS_IN_BROWSER") is True
    assert mod.created == [
        {
            "title": APP_DISPLAY_NAME,
            "url": "https://127.0.0.1:17945/",
            "html": None,
            "width": 1180,
            "height": 820,
            "text_select": True,
            "hidden": True,
            "background_color": THEME_BG_LIGHT_HEX,
        }
    ]
    assert mod.start_calls == [{}]  # macOS 不传 icon

    # 缺少 pywebview 抛 BackendMissing
    monkeypatch.setitem(sys.modules, "webview", None)
    with pytest.raises(BackendMissing):
        pywebview_host.run(args, platform="darwin")

    # 严禁代码使用全局 SSL 忽略或无 await 盲清证书白名单
    src = (ROOT / "_window" / "pywebview_host.py").read_text(encoding="utf-8")
    assert "IGNORE_SSL_ERRORS" not in src
    assert "ignore-certificate-errors" not in src
    assert "ClearServerCertificateErrorActionsAsync" not in src


def test_pywebview_windows_diagnostics_and_settings_errors_are_isolated_from_cert_init(tmp_path, capsys):
    """B2 异常隔离：Settings 与诊断事件绑定/回调异常仅写 stderr 不毁窗；证书绑定异常仍致命毁窗。"""
    import argparse

    cert_path, _der, _pem = _write_fake_cert(tmp_path)
    args = argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path))

    class _BrokenSettings:
        @property
        def AreDefaultContextMenusEnabled(self) -> bool:
            return False

        @AreDefaultContextMenusEnabled.setter
        def AreDefaultContextMenusEnabled(self, _value: bool) -> None:
            raise RuntimeError("settings com error")

    class _BrokenSlot:
        def __iadd__(self, _handler):
            raise RuntimeError("slot subscribe error")

    # 1. Settings 写失败 + 诊断事件绑定失败 → 仅记 stderr，仍完成 Navigate 且不毁窗
    timeline1: list[tuple] = []
    core1 = _FakeCoreWebView2(timeline1)
    core1.Settings = _BrokenSettings()  # type: ignore[assignment]
    core1.NavigationCompleted = _BrokenSlot()  # type: ignore[assignment]
    core1.WebResourceResponseReceived = _BrokenSlot()  # type: ignore[assignment]
    wv1 = _FakeWebView2Control(timeline1, initial_core=core1)
    form1 = _FakeWinForm(wv1, timeline1, invoke_required=False)
    mod1 = _FakePyWebViewModule(
        lambda: form1,
        timeline1,
        lambda win, started: (win.events.before_show.fire(win), started(), _wait_until(lambda: win.destroyed)),
    )
    rc1 = pywebview_host.run(
        args,
        webview_mod=mod1,
        platform="win32",
        resources_dir=tmp_path,
        stdin=io.StringIO('{"cmd": "quit"}\n'),
        set_aumid=lambda _a: True,
        cert_action_cls=_FakeCertAction,
    )
    err1 = capsys.readouterr().err
    assert rc1 == 0
    assert ("navigate", "https://127.0.0.1:17945/") in timeline1
    assert "启用默认右键菜单失败" in err1
    assert "绑定 NavigationCompleted 失败" in err1
    assert "绑定 WebResourceResponseReceived 失败" in err1

    # 2. 诊断回调内部遇到损坏 event 属性 → 仅写 stderr，不抛出崩溃 UI 线程
    class _ExplodingEvent:
        @property
        def IsSuccess(self):
            raise RuntimeError("nav arg broken")

        @property
        def Request(self):
            raise RuntimeError("req arg broken")

    pywebview_host._make_navigation_completed_handler()(None, _ExplodingEvent())
    pywebview_host._make_resource_response_handler()(None, _ExplodingEvent())
    err2 = capsys.readouterr().err
    assert "导航诊断回调异常" in err2 and "资源诊断回调异常" in err2

    # 3. 证书校验事件绑定失败 → 依然走致命 _fail_init 毁窗并返回非 0
    timeline3: list[tuple] = []
    core3 = _FakeCoreWebView2(timeline3)
    core3.ServerCertificateErrorDetected = _BrokenSlot()  # type: ignore[assignment]
    wv3 = _FakeWebView2Control(timeline3, initial_core=core3)
    form3 = _FakeWinForm(wv3, timeline3, invoke_required=False)
    mod3 = _FakePyWebViewModule(
        lambda: form3,
        timeline3,
        lambda win, started: (win.events.before_show.fire(win), started()),
    )
    rc3 = pywebview_host.run(
        args,
        webview_mod=mod3,
        platform="win32",
        resources_dir=tmp_path,
        stdin=io.StringIO(""),
        set_aumid=lambda _a: True,
        cert_action_cls=_FakeCertAction,
    )
    assert rc3 != 0 and mod3.window.destroyed is True
    assert not any(ev[0] == "navigate" for ev in timeline3)
    assert "证书校验初始化失败" in capsys.readouterr().err


def test_external_links_policy_and_webkit_gtk_signal_wiring(monkeypatch):
    import types

    from _window.external_links import open_external_url, should_open_externally

    origin = "https://127.0.0.1:17945/"
    assert should_open_externally("https://github.com/jackche8/voice-input", origin) is True
    assert should_open_externally("http://example.com/doc", origin) is True
    assert should_open_externally("https://127.0.0.1:18000/", origin) is True
    assert should_open_externally("https://127.0.0.1:17945/about", origin) is False
    for blocked in ("", "about:blank", "javascript:alert(1)", "file:///etc/passwd", "data:text/html,x", "http://bad:port"):
        assert should_open_externally(blocked, origin) is False, blocked

    opened: list[str] = []
    assert open_external_url("https://github.com/jackche8/voice-input", opener=lambda u: (opened.append(u) or True)) is True
    assert open_external_url("file:///etc/passwd", opener=lambda u: (opened.append(u) or True)) is False
    assert open_external_url("https://example.com", opener=lambda _u: (_ for _ in ()).throw(RuntimeError("no browser"))) is False
    assert opened == ["https://github.com/jackche8/voice-input"]

    # 注入假 gi / WebKit2 模块（即使在无 GTK 的隔离环境也能实测 webkit_gtk.wire_external_link_handlers）
    class _PolicyDecisionType:
        NAVIGATION_ACTION = 0
        NEW_WINDOW_ACTION = 1
        RESPONSE = 2

    fake_webkit = types.SimpleNamespace(PolicyDecisionType=_PolicyDecisionType)
    fake_repo = types.SimpleNamespace(
        Gdk=types.SimpleNamespace(WindowState=types.SimpleNamespace(MAXIMIZED=4)),
        Gio=object(),
        GLib=object(),
        Gtk=object(),
        WebKit2=fake_webkit,
    )
    fake_gi = types.ModuleType("gi")
    fake_gi.require_version = lambda *_a: None  # type: ignore[attr-defined]
    fake_gi.repository = fake_repo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gi", fake_gi)
    monkeypatch.setitem(sys.modules, "gi.repository", fake_repo)
    monkeypatch.delitem(sys.modules, "_window.webkit_gtk", raising=False)

    import importlib

    webkit_gtk = importlib.import_module("_window.webkit_gtk")

    signals: dict[str, object] = {}

    class _FakeWebView:
        def connect(self, name: str, handler) -> None:
            signals[name] = handler

    class _FakeRequest:
        def __init__(self, uri: str) -> None:
            self._uri = uri

        def get_uri(self) -> str:
            return self._uri

    class _FakeNavAction:
        def __init__(self, uri: str) -> None:
            self._req = _FakeRequest(uri)

        def get_request(self):
            return self._req

    class _FakeDecision:
        """故意不提供已废弃的 get_request()，强制验证走 get_navigation_action().get_request().get_uri()。"""

        def __init__(self, uri: str) -> None:
            self._nav = _FakeNavAction(uri)
            self.ignored = False

        def get_navigation_action(self):
            return self._nav

        def ignore(self) -> None:
            self.ignored = True

    browser_opened: list[str] = []
    view = _FakeWebView()
    webkit_gtk.wire_external_link_handlers(
        view,
        origin,
        fake_webkit,
        opener=lambda u: (browser_opened.append(u) or True),
    )
    assert set(signals) == {"decide-policy", "create"}

    decide = signals["decide-policy"]
    create = signals["create"]

    # 1) 外部导航 → 打开系统浏览器 + ignore + 返回 True
    ext_nav = _FakeDecision("https://github.com/jackche8/voice-input/releases")
    assert decide(view, ext_nav, _PolicyDecisionType.NAVIGATION_ACTION) is True
    assert ext_nav.ignored is True

    # 2) 同源导航 → 放行（不 ignore、不开浏览器、返回 False）
    same_nav = _FakeDecision("https://127.0.0.1:17945/logs")
    assert decide(view, same_nav, _PolicyDecisionType.NAVIGATION_ACTION) is False
    assert same_nav.ignored is False

    # 3) NEW_WINDOW_ACTION：外链开浏览器并 ignore；同源也 ignore 禁弹窗
    ext_new = _FakeDecision("https://jackche8.github.io/voice-input/")
    assert decide(view, ext_new, _PolicyDecisionType.NEW_WINDOW_ACTION) is True
    assert ext_new.ignored is True

    same_new = _FakeDecision("https://127.0.0.1:17945/about")
    assert decide(view, same_new, _PolicyDecisionType.NEW_WINDOW_ACTION) is True
    assert same_new.ignored is True

    # 4) RESPONSE 策略不拦截
    resp_dec = _FakeDecision("https://github.com/x")
    assert decide(view, resp_dec, _PolicyDecisionType.RESPONSE) is False
    assert resp_dec.ignored is False

    # 5) create 信号：外链开浏览器并返回 None；同源返回 None 且不开浏览器
    assert create(view, _FakeNavAction("https://github.com/jackche8/voice-input/issues")) is None
    assert create(view, _FakeNavAction("https://127.0.0.1:17945/")) is None
    assert browser_opened == [
        "https://github.com/jackche8/voice-input/releases",
        "https://jackche8.github.io/voice-input/",
        "https://github.com/jackche8/voice-input/issues",
    ]

    # 6) webkit_gtk.run() 必须接入外链拦截信号（防止仅测辅助函数漏测入口接线）
    import argparse

    run_signals: list[str] = []

    class _RunView:
        def connect(self, name: str, _handler) -> None:
            run_signals.append(name)

        def load_uri(self, _uri: str) -> None:
            run_signals.append("load_uri")

    class _RunContext:
        def set_cache_model(self, _m) -> None: ...
        def clear_cache(self) -> None: ...
        def allow_tls_certificate_for_host(self, _c, _h) -> None: ...

    class _RunWindow:
        def __init__(self, **_kw) -> None: ...
        def set_default_size(self, _w, _h) -> None: ...
        def add(self, _v) -> None: ...
        def connect(self, _sig, _cb) -> None: ...
        def show_all(self) -> None: ...
        def destroy(self) -> None: ...

    fake_webkit.CacheModel = types.SimpleNamespace(DOCUMENT_VIEWER=0)
    fake_webkit.WebContext = types.SimpleNamespace(get_default=lambda: _RunContext())
    fake_webkit.WebView = types.SimpleNamespace(new_with_context=lambda _c: _RunView())
    fake_repo.Gio = types.SimpleNamespace(TlsCertificate=types.SimpleNamespace(new_from_file=lambda _p: object()))
    fake_repo.GLib = types.SimpleNamespace(idle_add=lambda fn, *a: fn(*a))
    fake_repo.Gtk = types.SimpleNamespace(Window=_RunWindow, main=lambda: None, main_quit=lambda: None)
    monkeypatch.setattr(webkit_gtk, "Gio", fake_repo.Gio)
    monkeypatch.setattr(webkit_gtk, "GLib", fake_repo.GLib)
    monkeypatch.setattr(webkit_gtk, "Gtk", fake_repo.Gtk)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))

    assert webkit_gtk.run(argparse.Namespace(url=origin, cert="c.pem", title="t")) == 0
    assert "decide-policy" in run_signals and "create" in run_signals
    assert run_signals.index("decide-policy") < run_signals.index("load_uri")


def test_pywebview_windows_b3_zero_flash_hide_keepalive_spa_nav_and_live_theme(tmp_path, capsys):
    """闭合 B3（Windows）：hidden=True+底色+DWM 标题栏、NavigationId 首帧就绪显窗、超时兜底、关闭隐藏保活、最小化恢复、免重载 SPA 导航、SetTheme 与 SystemEvents 实时跟随与退场解绑。"""
    import argparse
    import queue

    cert_path, _der, _pem = _write_fake_cert(tmp_path)
    timeline: list[tuple] = []
    titlebar_calls: list[tuple[int, bool]] = []
    sys_theme = {"value": "dark"}

    class _FakeSystemEvents:
        UserPreferenceChanged = _FakeEventSlot(
            on_add=lambda _h: timeline.append(("bind_sys_events",)),
            on_sub=lambda _h: timeline.append(("unbind_sys_events",)),
        )

    wv = _FakeWebView2Control(timeline, initial_core=None)
    form = _FakeWinForm(wv, timeline, invoke_required=False, handle=9001)
    core = _FakeCoreWebView2(timeline)
    stdin_q: queue.Queue[str] = queue.Queue()

    class _QStream:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = stdin_q.get()
            if item == "":
                raise StopIteration
            return item

    def on_start(win: _FakePyWebViewWindow, started_cb) -> None:
        win.events.before_show.fire(win)
        started_cb()
        # 1) Core 初始化完成但尚未 NavigationCompleted → 保持隐藏，已应用暗色底色与 DWM 暗色标题栏
        wv.CoreWebView2 = core
        wv.CoreWebView2InitializationCompleted.fire(wv, type("E", (), {"IsSuccess": True})())
        assert win.hidden is True
        assert form.BackColor == (255, 0x09, 0x09, 0x0B)
        assert wv.DefaultBackgroundColor == (255, 0x09, 0x09, 0x0B)
        assert (9001, True) in titlebar_calls
        assert core.Profile.PreferredColorScheme == _FakePreferredColorScheme.Auto

        # 2) 首帧完成前收到 Show("/setup") 排队，不提前显窗，不调用 load_url
        stdin_q.put('{"cmd": "show", "route": "/setup"}\n')
        time.sleep(0.05)
        assert win.hidden is True and not any(ev[0] == "load_url" for ev in timeline)

        # 3) NavigationStarting 绑定 nav_id=7；忽略无关 nav_id=99 与失败 IsSuccess=False，仅 nav_id=7 成功才显窗并消费排队路由
        core.NavigationStarting.handlers[0](core, type("S", (), {"Uri": "https://127.0.0.1:17945/", "NavigationId": 7})())
        nav_done = core.NavigationCompleted.handlers[0]
        nav_done(core, type("N", (), {"IsSuccess": False, "WebErrorStatus": "Timeout", "NavigationId": 7})())
        assert win.hidden is True
        nav_done(core, type("N", (), {"IsSuccess": True, "WebErrorStatus": "Unknown", "NavigationId": 99})())
        assert win.hidden is True
        nav_done(core, type("N", (), {"IsSuccess": True, "WebErrorStatus": "Unknown", "NavigationId": 7})())
        assert win.hidden is False
        assert any("__v3Navigate(\"/setup\")" in s for s in win.eval_scripts)
        assert not any(ev[0] == "load_url" for ev in timeline)

        # 4) 用户点关闭按钮（closing 事件）→ 拦截转为 hide() 保活，绝不 destroy
        results = win.events.closing.fire(win)
        assert results == [False] and win.hidden is True and win.destroyed is False

        # 5) 窗口被最小化后从托盘重开 "/" → 先恢复 Normal + show + Activate + SPA evaluate_js（零 load_url 重载！）
        form.WindowState = _FakeFormWindowState.Minimized
        stdin_q.put('{"cmd": "show", "route": "/"}\n')
        _wait_until(lambda: not win.hidden and form.WindowState == _FakeFormWindowState.Normal)
        assert ("activate",) in timeline
        assert any('__v3Navigate("/")' in s for s in win.eval_scripts)
        assert not any(ev[0] == "load_url" for ev in timeline)

        # 6) 系统主题切换（system 模式下收到 SystemEvents.UserPreferenceChanged）→ 实时刷新标题栏与底色
        sys_theme["value"] = "light"
        _FakeSystemEvents.UserPreferenceChanged.fire(None, None)
        assert form.BackColor == (255, 0xFF, 0xFF, 0xFF)
        assert wv.DefaultBackgroundColor == (255, 0xFF, 0xFF, 0xFF)
        assert titlebar_calls[-1] == (9001, False)

        # 7) 收到 SetTheme("dark", "dark") → 实时切暗色并锁定，后续系统主题事件不再覆盖
        stdin_q.put('{"cmd": "theme", "theme": "dark", "effective": "dark"}\n')
        _wait_until(lambda: titlebar_calls[-1] == (9001, True))
        assert core.Profile.PreferredColorScheme == _FakePreferredColorScheme.Dark
        assert any('__v3ApplyTheme("dark","dark")' in s for s in win.eval_scripts)
        _FakeSystemEvents.UserPreferenceChanged.fire(None, None)
        assert titlebar_calls[-1] == (9001, True)  # 手动 dark 不被系统事件覆盖

        # 8) 收到 Quit → 真正销毁并解绑 SystemEvents 防内存泄漏
        stdin_q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed)

    mod = _FakePyWebViewModule(lambda: form, timeline, on_start)
    args = argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path), theme="system")
    rc = pywebview_host.run(
        args,
        webview_mod=mod,
        platform="win32",
        resources_dir=tmp_path,
        stdin=_QStream(),
        set_aumid=lambda _a: True,
        apply_titlebar=lambda hwnd, *, dark: (titlebar_calls.append((hwnd, dark)) or True),
        theme_resolver=lambda pref: sys_theme["value"] if pref == "system" else pref,
        cert_action_cls=_FakeCertAction,
        drawing_color_cls=_FakeDrawingColor,
        preferred_color_scheme_cls=_FakePreferredColorScheme,
        system_events_cls=_FakeSystemEvents,
        window_state_cls=_FakeFormWindowState,
        reveal_timeout_s=0,
    )
    assert rc == 0
    assert mod.created[0]["hidden"] is True and mod.created[0]["background_color"] == THEME_BG_DARK_HEX
    assert _FakeSystemEvents.UserPreferenceChanged.handlers == []  # 退场已解绑防泄漏
    assert ("unbind_sys_events",) in timeline

    # 9) 首帧超时兜底：不触发 NavigationCompleted 时超时记录 stderr 并以匹配主题底色显窗
    t_to: list[tuple] = []
    core_to = _FakeCoreWebView2(t_to)
    wv_to = _FakeWebView2Control(t_to, initial_core=core_to)
    form_to = _FakeWinForm(wv_to, t_to, invoke_required=False, handle=9002)
    q_to: queue.Queue[str] = queue.Queue()

    class _ToStream:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = q_to.get()
            if item == "":
                raise StopIteration
            return item

    def on_start_timeout(win: _FakePyWebViewWindow, started_cb) -> None:
        win.events.before_show.fire(win)
        started_cb()
        _wait_until(lambda: not win.hidden, timeout_s=2.0)
        q_to.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed, timeout_s=2.0)

    mod_to = _FakePyWebViewModule(lambda: form_to, t_to, on_start_timeout)
    rc_to = pywebview_host.run(
        args,
        webview_mod=mod_to,
        platform="win32",
        resources_dir=tmp_path,
        stdin=_ToStream(),
        set_aumid=lambda _a: True,
        apply_titlebar=lambda _h, **_kw: True,
        theme_resolver=lambda _p: "dark",
        cert_action_cls=_FakeCertAction,
        drawing_color_cls=_FakeDrawingColor,
        preferred_color_scheme_cls=_FakePreferredColorScheme,
        reveal_timeout_s=0.05,
    )
    assert rc_to == 0 and ("show",) in t_to
    assert "首帧等待超时" in capsys.readouterr().err


def test_pywebview_macos_and_webkit_gtk_b3_theme_hide_keepalive_and_spa_nav(tmp_path, monkeypatch):
    """闭合 B3（macOS + Linux GTK）：主题同步、关闭隐藏保活、免重载 SPA 导航、SetTheme 实时生效。"""
    import argparse
    import importlib
    import queue
    import types

    cert_path, _der, _pem = _write_fake_cert(tmp_path)

    # 1) macOS：NSWindow.setAppearance_ + closing 隐藏保活 + loaded 显窗 + SPA evaluate_js 免重载
    appearances: list[object] = []

    class _FakeNSWindow:
        def setAppearance_(self, val) -> None:
            appearances.append(val)

    fake_appkit = types.SimpleNamespace(
        NSAppearance=types.SimpleNamespace(appearanceNamed_=lambda name: f"APPEARANCE:{name}")
    )
    mac_timeline: list[tuple] = []
    mac_q: queue.Queue[str] = queue.Queue()

    class _MacStream:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = mac_q.get()
            if item == "":
                raise StopIteration
            return item

    def on_mac_start(win: _FakePyWebViewWindow, started_cb) -> None:
        started_cb()
        assert win.hidden is True
        win.events.loaded.fire(win)
        assert win.hidden is False
        assert win.events.closing.fire(win) == [False] and win.hidden is True and not win.destroyed
        mac_q.put('{"cmd": "show", "route": "/setup"}\n')
        _wait_until(lambda: not win.hidden)
        assert any('__v3Navigate("/setup")' in s for s in win.eval_scripts)
        assert not any(ev[0] == "load_url" for ev in mac_timeline)
        mac_q.put('{"cmd": "theme", "theme": "light", "effective": "light"}\n')
        _wait_until(lambda: "APPEARANCE:NSAppearanceNameAqua" in appearances)
        mac_q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed)

    mod_mac = _FakePyWebViewModule(lambda: _FakeNSWindow(), mac_timeline, on_mac_start)
    rc_mac = pywebview_host.run(
        argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path), theme="dark"),
        webview_mod=mod_mac,
        platform="darwin",
        resources_dir=tmp_path,
        stdin=_MacStream(),
        theme_resolver=lambda pref: "dark" if pref == "dark" else "light",
        appkit_mod=fake_appkit,
        reveal_timeout_s=0,
    )
    assert rc_mac == 0
    assert "APPEARANCE:NSAppearanceNameDarkAqua" in appearances
    assert "APPEARANCE:NSAppearanceNameAqua" in appearances

    # 2) Linux WebKit2GTK：GTK 暗色属性 + Gdk.RGBA 底色 + delete-event 隐藏保活 + evaluate_javascript 免重载 + SetTheme
    gtk_props: list[tuple[str, object]] = []
    bg_colors: list[str] = []
    js_calls: list[str] = []
    uri_loads: list[str] = []
    win_ops: list[str] = []
    win_signals: dict[str, object] = {}
    view_signals: dict[str, object] = {}

    class _FakeRGBA:
        def __init__(self) -> None:
            self.spec = ""

        def parse(self, spec: str) -> None:
            self.spec = spec

    class _FakeGtkSettings:
        def set_property(self, key: str, val: object) -> None:
            gtk_props.append((key, val))

    class _FakeWebView:
        def connect(self, sig: str, cb) -> None:
            view_signals[sig] = cb

        def set_background_color(self, rgba) -> None:
            bg_colors.append(rgba.spec)

        def load_uri(self, uri: str) -> None:
            uri_loads.append(uri)

        def evaluate_javascript(self, script: str, *_args) -> None:
            js_calls.append(script)

    class _FakeGtkWindow:
        def __init__(self, **_kw) -> None:
            pass

        def set_default_size(self, _w, _h) -> None:
            pass

        def add(self, _v) -> None:
            pass

        def connect(self, sig: str, cb) -> None:
            win_signals[sig] = cb

        def show_all(self) -> None:
            win_ops.append("show_all")

        def hide(self) -> None:
            win_ops.append("hide")

        def present(self) -> None:
            win_ops.append("present")

        def destroy(self) -> None:
            win_ops.append("destroy")

    class _PolicyType:
        NAVIGATION_ACTION = 0
        NEW_WINDOW_ACTION = 1

    fake_webkit = types.SimpleNamespace(
        PolicyDecisionType=_PolicyType,
        CacheModel=types.SimpleNamespace(DOCUMENT_VIEWER=0),
        LoadEvent=types.SimpleNamespace(FINISHED=3),
        WebContext=types.SimpleNamespace(
            get_default=lambda: types.SimpleNamespace(
                set_cache_model=lambda _m: None,
                clear_cache=lambda: None,
                allow_tls_certificate_for_host=lambda _c, _h: None,
            )
        ),
        WebView=types.SimpleNamespace(new_with_context=lambda _c: _FakeWebView()),
    )
    gtk_q: queue.Queue[str] = queue.Queue()

    class _GtkStream:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = gtk_q.get()
            if item == "":
                raise StopIteration
            return item

    def fake_gtk_main() -> None:
        # 首次加载完成 → 触发 delete-event 转为 hide 保活 → 再收 show("/setup") 走 JS 免重载 → SetTheme 切亮色 → Quit 真销毁
        view_signals["load-changed"](None, 3)
        assert win_signals["delete-event"](None, None) is True  # 拦截关闭
        assert "hide" in win_ops and "destroy" not in win_ops
        gtk_q.put('{"cmd": "show", "route": "/setup"}\n')
        gtk_q.put('{"cmd": "theme", "theme": "light", "effective": "light"}\n')
        gtk_q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: "destroy" in win_ops)

    fake_gtk = types.SimpleNamespace(
        Settings=types.SimpleNamespace(get_default=lambda: _FakeGtkSettings()),
        Window=_FakeGtkWindow,
        main=fake_gtk_main,
        main_quit=lambda: None,
    )
    fake_gdk = types.SimpleNamespace(RGBA=_FakeRGBA)
    fake_repo = types.SimpleNamespace(
        Gdk=fake_gdk,
        Gio=types.SimpleNamespace(TlsCertificate=types.SimpleNamespace(new_from_file=lambda _p: object())),
        GLib=types.SimpleNamespace(idle_add=lambda fn, *a: fn(*a)),
        Gtk=fake_gtk,
        WebKit2=fake_webkit,
    )
    fake_gi = types.ModuleType("gi")
    fake_gi.require_version = lambda *_a: None  # type: ignore[attr-defined]
    fake_gi.repository = fake_repo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gi", fake_gi)
    monkeypatch.setitem(sys.modules, "gi.repository", fake_repo)
    monkeypatch.delitem(sys.modules, "_window.webkit_gtk", raising=False)
    webkit_gtk = importlib.import_module("_window.webkit_gtk")

    rc_gtk = webkit_gtk.run(
        argparse.Namespace(url="https://127.0.0.1:17945/", cert=str(cert_path), title="t", theme="dark"),
        stdin=_GtkStream(),
        theme_resolver=lambda pref: "dark" if pref == "dark" else "light",
    )
    assert rc_gtk == 0
    assert gtk_props == [
        ("gtk-application-prefer-dark-theme", True),
        ("gtk-application-prefer-dark-theme", False),
    ]
    assert bg_colors == [THEME_BG_DARK_HEX, THEME_BG_LIGHT_HEX]
    assert uri_loads == ["https://127.0.0.1:17945/"]  # 仅首次加载，托盘重开零重载
    assert any('__v3Navigate("/setup")' in s for s in js_calls)
    assert any('__v3ApplyTheme("light", "light")' in s for s in js_calls)
    assert "present" in win_ops and "destroy" in win_ops


def test_pywebview_r1_r2_races_blank_nav_timeout_pending_route_frontend_not_ready_and_macos_theme(tmp_path, capsys):
    """R1 + R2 竞态回归：
    - R1①：Windows about:blank 先触发 NavigationCompleted（expected_nav_id=None）绝不提前显窗；
    - R1②：初始化期收到 /setup + 超时显窗 + 后续目标导航完成仍消费 /setup 且不伪造就绪、不整页重载；
    - R1③：目标导航完成但前端暂未挂 __v3Navigate（evaluate_js 返回 False）绝不无脑 load_url，挂载后重试生效；
    - R2：① macOS 超时首显后用户关闭隐藏，延迟 loaded 绝不再弹出；② loaded 始终应用最新 SetTheme，不回退 initial_pref。
    """
    import argparse
    import queue
    import types

    cert_path, _der, _pem = _write_fake_cert(tmp_path)

    # ---------------- R1① + R1② + R1③ (Windows) ----------------
    timeline: list[tuple] = []
    wv = _FakeWebView2Control(timeline, initial_core=None)
    form = _FakeWinForm(wv, timeline, invoke_required=False, handle=9911)
    core = _FakeCoreWebView2(timeline)
    q: queue.Queue[str] = queue.Queue()

    class _Stream:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = q.get()
            if item == "":
                raise StopIteration
            return item

    def on_start_win(win: _FakePyWebViewWindow, started_cb) -> None:
        win.events.before_show.fire(win)
        started_cb()
        wv.CoreWebView2 = core
        wv.CoreWebView2InitializationCompleted.fire(wv, type("E", (), {"IsSuccess": True})())

        # R1①：about:blank 触发 NavigationStarting + NavigationCompleted → expected_nav_id 仍为 None，绝不提前显窗
        core.NavigationStarting.handlers[0](core, type("S", (), {"Uri": "about:blank", "NavigationId": 1})())
        core.NavigationCompleted.handlers[0](core, type("N", (), {"IsSuccess": True, "NavigationId": 1})())
        assert win.hidden is True

        # R1②：初始化期收到 Show("/setup")，然后等待超时兜底显窗
        q.put('{"cmd": "show", "route": "/setup"}\n')
        _wait_until(lambda: not win.hidden, timeout_s=2.0)
        assert not any(ev[0] == "load_url" for ev in timeline)
        assert win.eval_scripts == []  # 超时未伪造 target_nav_completed，未提前调 evaluate_js

        # R1③：目标导航完成时前端暂未挂载 __v3Navigate（evaluate_js 返回 False）→ 绝不无脑 load_url 整页重载
        win._eval_result = False
        core.NavigationStarting.handlers[0](core, type("S", (), {"Uri": "https://127.0.0.1:17945/", "NavigationId": 11})())
        core.NavigationCompleted.handlers[0](core, type("N", (), {"IsSuccess": True, "NavigationId": 11})())
        assert any('__v3Navigate("/setup")' in s for s in win.eval_scripts)
        assert not any(ev[0] == "load_url" for ev in timeline)
        # 随后前端挂载 __v3Navigate（evaluate_js 改为返回 True）→ 定时重试消费 pending_route="/setup"，全程零 load_url
        before_count = len(win.eval_scripts)
        win._eval_result = True
        _wait_until(lambda: len(win.eval_scripts) > before_count, timeout_s=2.0)
        assert '__v3Navigate("/setup")' in win.eval_scripts[-1]
        assert not any(ev[0] == "load_url" for ev in timeline)

        q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed, timeout_s=2.0)

    mod_win = _FakePyWebViewModule(lambda: form, timeline, on_start_win)
    rc_win = pywebview_host.run(
        argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path), theme="dark"),
        webview_mod=mod_win,
        platform="win32",
        resources_dir=tmp_path,
        stdin=_Stream(),
        set_aumid=lambda _a: True,
        apply_titlebar=lambda _h, **_kw: True,
        theme_resolver=lambda pref: "dark" if pref == "dark" else "light",
        cert_action_cls=_FakeCertAction,
        drawing_color_cls=_FakeDrawingColor,
        preferred_color_scheme_cls=_FakePreferredColorScheme,
        window_state_cls=_FakeFormWindowState,
        reveal_timeout_s=0.05,
        frontend_retry_s=0.02,
    )
    assert rc_win == 0
    assert "首帧等待超时" in capsys.readouterr().err

    # ---------------- R2① + R2② (macOS) ----------------
    appearances: list[object] = []

    class _NSWin:
        def setAppearance_(self, val) -> None:
            appearances.append(val)

    fake_appkit = types.SimpleNamespace(
        NSAppearance=types.SimpleNamespace(appearanceNamed_=lambda name: f"APP:{name}")
    )
    mac_tl: list[tuple] = []
    mac_q: queue.Queue[str] = queue.Queue()

    class _MacQ:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = mac_q.get()
            if item == "":
                raise StopIteration
            return item

    def on_start_mac(win: _FakePyWebViewWindow, started_cb) -> None:
        started_cb()
        # 等待超时首显
        _wait_until(lambda: not win.hidden, timeout_s=2.0)
        # 用户在 loaded 到达前切亮色主题，并点击关闭隐藏窗口
        mac_q.put('{"cmd": "theme", "theme": "light", "effective": "light"}\n')
        _wait_until(lambda: appearances and appearances[-1] == "APP:NSAppearanceNameAqua", timeout_s=2.0)
        assert win.events.closing.fire(win) == [False] and win.hidden is True
        shows_before_loaded = sum(1 for ev in mac_tl if ev == ("show",))
        # 延迟 loaded 到达：1) 绝不再次弹出已关闭隐藏的窗口；2) 必须保持最新 Aqua 主题，绝不回退 DarkAqua！
        win.events.loaded.fire(win)
        assert win.hidden is True
        assert sum(1 for ev in mac_tl if ev == ("show",)) == shows_before_loaded
        assert appearances[-1] == "APP:NSAppearanceNameAqua"
        mac_q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed, timeout_s=2.0)

    mod_mac = _FakePyWebViewModule(lambda: _NSWin(), mac_tl, on_start_mac)
    rc_mac = pywebview_host.run(
        argparse.Namespace(title=APP_DISPLAY_NAME, url="https://127.0.0.1:17945/", cert=str(cert_path), theme="dark"),
        webview_mod=mod_mac,
        platform="darwin",
        resources_dir=tmp_path,
        stdin=_MacQ(),
        theme_resolver=lambda pref: "dark" if pref == "dark" else "light",
        appkit_mod=fake_appkit,
        reveal_timeout_s=0.05,
        frontend_retry_s=0.02,
    )
    assert rc_mac == 0


def test_pywebview_and_webkit_gtk_geometry_persistence_with_hide_keepalive(tmp_path, monkeypatch):
    """融合回归（v3.4.12 几何持久化 + B3 隐藏保活与零白闪）：启动恢复宽高/坐标/最大化，关闭隐藏与退出均原子落盘。"""
    import argparse
    import importlib
    import queue
    import types

    from _window.geometry import WindowGeometry, load_geometry, save_geometry

    cert_path, _der, _pem = _write_fake_cert(tmp_path)
    geom_file = tmp_path / "window_geometry.json"
    save_geometry(geom_file, WindowGeometry(width=1400, height=900, x=120, y=60, maximized=True))

    # 1) Windows pywebview：启动按 geometry_file 创建（仍 hidden=True），首帧就绪后恢复最大化，点关闭隐藏即落盘新尺寸
    tl: list[tuple] = []
    core = _FakeCoreWebView2(tl)
    wv = _FakeWebView2Control(tl, initial_core=core)
    form = _FakeWinForm(wv, tl, invoke_required=False, handle=7777)
    form.Width, form.Height, form.Left, form.Top = 1400, 900, 120, 60
    q: queue.Queue[str] = queue.Queue()

    class _Q:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = q.get()
            if item == "":
                raise StopIteration
            return item

    def on_win(win: _FakePyWebViewWindow, started_cb) -> None:
        win.events.before_show.fire(win)
        started_cb()
        assert win.hidden is True and form.WindowState == _FakeFormWindowState.Normal
        core.NavigationStarting.handlers[0](core, type("S", (), {"Uri": "https://127.0.0.1:17945/", "NavigationId": 5})())
        core.NavigationCompleted.handlers[0](core, type("N", (), {"IsSuccess": True, "NavigationId": 5})())
        assert win.hidden is False and form.WindowState == _FakeFormWindowState.Maximized
        form.WindowState = _FakeFormWindowState.Normal
        form.Width, form.Height, form.Left, form.Top = 1280, 760, 200, 140
        assert win.events.closing.fire(win) == [False] and win.hidden is True and not win.destroyed
        saved = load_geometry(geom_file)
        assert saved == WindowGeometry(width=1280, height=760, x=200, y=140, maximized=False)
        q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: win.destroyed, timeout_s=2.0)

    mod = _FakePyWebViewModule(lambda: form, tl, on_win)
    rc = pywebview_host.run(
        argparse.Namespace(
            title=APP_DISPLAY_NAME,
            url="https://127.0.0.1:17945/",
            cert=str(cert_path),
            theme="dark",
            geometry_file=str(geom_file),
        ),
        webview_mod=mod,
        platform="win32",
        resources_dir=tmp_path,
        stdin=_Q(),
        set_aumid=lambda _a: True,
        apply_titlebar=lambda _h, **_kw: True,
        theme_resolver=lambda _p: "dark",
        cert_action_cls=_FakeCertAction,
        drawing_color_cls=_FakeDrawingColor,
        preferred_color_scheme_cls=_FakePreferredColorScheme,
        window_state_cls=_FakeFormWindowState,
        reveal_timeout_s=0,
    )
    assert rc == 0
    assert mod.created[0]["width"] == 1400 and mod.created[0]["height"] == 900
    assert mod.created[0]["x"] == 120 and mod.created[0]["y"] == 60
    assert mod.created[0]["hidden"] is True and mod.created[0]["background_color"] == THEME_BG_DARK_HEX

    # 2) Linux WebKit2GTK：恢复尺寸/位置/最大化，delete-event 隐藏保活时立刻落盘
    gtk_geom = tmp_path / "gtk_geometry.json"
    save_geometry(gtk_geom, WindowGeometry(width=1320, height=840, x=80, y=50, maximized=True))
    win_signals: dict[str, object] = {}
    ops: list[tuple] = []

    class _W:
        def __init__(self, **_kw) -> None:
            self._size = (1320, 840)
            self._pos = (80, 50)

        def set_default_size(self, w: int, h: int) -> None:
            ops.append(("size", w, h))

        def move(self, x: int, y: int) -> None:
            ops.append(("move", x, y))

        def maximize(self) -> None:
            ops.append(("maximize",))

        def get_size(self):
            return self._size

        def get_position(self):
            return self._pos

        def add(self, _v) -> None:
            pass

        def connect(self, sig: str, cb) -> None:
            win_signals[sig] = cb

        def show_all(self) -> None:
            ops.append(("show_all",))

        def hide(self) -> None:
            ops.append(("hide",))

        def present(self) -> None:
            pass

        def destroy(self) -> None:
            ops.append(("destroy",))
            win_signals["destroy"]()

    win_box: list[_W] = []

    def _make_win(**kw):
        w = _W(**kw)
        win_box.append(w)
        return w

    gtk_q: queue.Queue[str] = queue.Queue()

    class _GQ:
        def __iter__(self):
            return self

        def __next__(self) -> str:
            item = gtk_q.get()
            if item == "":
                raise StopIteration
            return item

    def fake_main() -> None:
        win_signals["window-state-event"](None, types.SimpleNamespace(new_window_state=0))
        win_box[0]._size = (1111, 777)
        win_box[0]._pos = (33, 44)
        win_signals["configure-event"](None, None)
        assert win_signals["delete-event"](None, None) is True
        assert load_geometry(gtk_geom) == WindowGeometry(width=1111, height=777, x=33, y=44, maximized=False)
        gtk_q.put('{"cmd": "quit"}\n')
        _wait_until(lambda: ("destroy",) in ops, timeout_s=2.0)

    class _PT:
        NAVIGATION_ACTION = 0
        NEW_WINDOW_ACTION = 1

    fake_wk = types.SimpleNamespace(
        PolicyDecisionType=_PT,
        CacheModel=types.SimpleNamespace(DOCUMENT_VIEWER=0),
        LoadEvent=types.SimpleNamespace(FINISHED=3),
        WebContext=types.SimpleNamespace(
            get_default=lambda: types.SimpleNamespace(
                set_cache_model=lambda _m: None,
                clear_cache=lambda: None,
                allow_tls_certificate_for_host=lambda _c, _h: None,
            )
        ),
        WebView=types.SimpleNamespace(
            new_with_context=lambda _c: types.SimpleNamespace(
                connect=lambda _s, _cb: None,
                set_background_color=lambda _r: None,
                load_uri=lambda _u: None,
            )
        ),
    )
    fake_gdk = types.SimpleNamespace(
        RGBA=lambda: types.SimpleNamespace(parse=lambda _s: None),
        WindowState=types.SimpleNamespace(MAXIMIZED=4),
    )
    fake_repo = types.SimpleNamespace(
        Gdk=fake_gdk,
        Gio=types.SimpleNamespace(TlsCertificate=types.SimpleNamespace(new_from_file=lambda _p: object())),
        GLib=types.SimpleNamespace(idle_add=lambda fn, *a: fn(*a), timeout_add=lambda _ms, fn: 1, source_remove=lambda _id: None),
        Gtk=types.SimpleNamespace(Window=_make_win, main=fake_main, main_quit=lambda: None),
        WebKit2=fake_wk,
    )
    fake_gi = types.ModuleType("gi")
    fake_gi.require_version = lambda *_a: None  # type: ignore[attr-defined]
    fake_gi.repository = fake_repo  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "gi", fake_gi)
    monkeypatch.setitem(sys.modules, "gi.repository", fake_repo)
    monkeypatch.delitem(sys.modules, "_window.webkit_gtk", raising=False)
    wk_mod = importlib.import_module("_window.webkit_gtk")

    assert (
        wk_mod.run(
            argparse.Namespace(
                url="https://127.0.0.1:17945/",
                cert=str(cert_path),
                title="t",
                theme="dark",
                geometry_file=str(gtk_geom),
            ),
            stdin=_GQ(),
            theme_resolver=lambda _p: "dark",
        )
        == 0
    )
    assert ("size", 1320, 840) in ops and ("move", 80, 50) in ops and ("maximize",) in ops
