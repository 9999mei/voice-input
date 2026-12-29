"""PyInstaller 单可执行冻结入口：在导入任何 Qt / PySide6 模块前先按 argv[1] 派发内部子进程。

支持 6 路派发：
- `--internal-child-guard`  → `_platform.child_guard.main(rest)`
- `--internal-server`       → `uvicorn.main.main(args=rest, prog_name="uvicorn")`（显式导入 `app`）
- `--internal-setup-worker` → `_v3.setup_worker.main(rest)`（`__main__` 退出走 `os._exit(code)`）
- `--internal-window`       → `_window.__main__.main(rest)`
- `--internal-smoke-ocr`    → 离线冻结产物冒烟（校验随包 RapidOCR + ONNX Runtime + CTranslate2 + SentencePiece，不导入 Qt）
- 其它（无参 / `--background` / macOS `-psn_*` 等）→ `daemon.main()`
"""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from _paths import (
    INTERNAL_CHILD_GUARD_FLAG,
    INTERNAL_SERVER_FLAG,
    INTERNAL_SETUP_WORKER_FLAG,
    INTERNAL_SMOKE_OCR_FLAG,
    INTERNAL_WINDOW_FLAG,
    resolve_program_root,
)


def _run_child_guard(rest: list[str]) -> int:
    from _platform import child_guard

    return int(child_guard.main(rest))


def _configure_windows_server_event_loop(*, platform: str | None = None) -> bool:
    """Windows 服务端改用 SelectorEventLoop，避免 ProactorEventLoop 在 TLS 断开时抛 WinError 10054 刷屏。"""
    resolved = sys.platform if platform is None else platform
    if resolved != "win32":
        return False
    import asyncio

    policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
    if policy_cls is None:
        return False
    asyncio.set_event_loop_policy(policy_cls())
    return True


def _run_server(rest: list[str]) -> int:
    _configure_windows_server_event_loop()
    import app as _app  # noqa: F401  # 确保 PyInstaller 静态分析追踪整个服务端依赖树
    import uvicorn

    try:
        uvicorn.main.main(args=rest, prog_name="uvicorn")
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return code if isinstance(code, int) else 1
    return 0


def _run_setup_worker(rest: list[str]) -> int:
    from _v3 import setup_worker

    return int(setup_worker.main(rest))


def _run_window(rest: list[str]) -> int:
    from _window.__main__ import main as window_main

    return int(window_main(rest))


def _run_smoke_ocr(rest: list[str]) -> int:
    """打包期离线冒烟：在零 Qt 预导入下核验随包 RapidOCR + ONNX Runtime + CTranslate2 + SentencePiece。"""
    if len(rest) != 1 or not rest[0].strip():
        if sys.stderr is not None:
            print("[smoke-ocr] 用法：--internal-smoke-ocr <image_path>", file=sys.stderr, flush=True)
        return 2
    image_path = Path(rest[0]).resolve()
    if not image_path.is_file():
        if sys.stderr is not None:
            print(f"[smoke-ocr] 冒烟样本图片不存在：{image_path}", file=sys.stderr, flush=True)
        return 2
    try:
        import ctranslate2
        import onnxruntime
        import sentencepiece

        import _ocr
        import _ocr_layout

        root = resolve_program_root()
        allowed_roots = [root]
        if root.name == "Frameworks" and (root.parent / "Resources").is_dir():
            allowed_roots.append((root.parent / "Resources").resolve())
        bundled_models = root / "rapidocr" / "models"
        is_frozen = bool(getattr(sys, "frozen", False))
        if is_frozen or bundled_models.is_dir():
            det_path = (bundled_models / _ocr.DET_MODEL_FILENAME).resolve()
            rec_path = (bundled_models / _ocr.REC_MODEL_FILENAME).resolve()
            if not det_path.is_file() or not rec_path.is_file():
                raise FileNotFoundError(f"缺少随包 RapidOCR 模型：{det_path} / {rec_path}")
            if not any(det_path.is_relative_to(base) for base in allowed_roots) or not any(
                rec_path.is_relative_to(base) for base in allowed_roots
            ):
                raise RuntimeError(f"随包 RapidOCR 模型路径越出当前程序包边界 {allowed_roots}：{det_path}")
            model_dir: Path | None = bundled_models
        else:
            det_path, rec_path = _ocr.resolve_model_paths()
            model_dir = det_path.parent

        providers = list(onnxruntime.get_available_providers())
        if not providers:
            raise RuntimeError("onnxruntime 未报告任何可用 ExecutionProvider")
        compute_types = sorted(ctranslate2.get_supported_compute_types("cpu"))
        if not compute_types:
            raise RuntimeError("ctranslate2 CPU compute types 为空")
        _sp_proc = sentencepiece.SentencePieceProcessor()
        assert _sp_proc is not None

        engine = _ocr.RapidOcrEngine(model_dir=model_dir)
        result = _ocr_layout.extract_ocr_layout_result(image_path.read_bytes(), recognize_fn=engine.recognize_rgb)
        if not result.blocks or not result.ocr_text.strip():
            raise RuntimeError("extract_ocr_layout_result 未识别到任何文本块")

        summary = {
            "ok": True,
            "blocks": len(result.blocks),
            "chars": len(result.ocr_text.strip()),
            "det_model": str(det_path),
            "rec_model": str(rec_path),
            "onnx_providers": providers,
            "ctranslate2_cpu_compute_types": compute_types,
            "sentencepiece_ready": True,
        }
        if sys.stdout is not None:
            print(json.dumps(summary, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        if sys.stderr is not None:
            print(f"[smoke-ocr] 失败：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


def _run_daemon() -> int:
    import daemon

    daemon.main()
    return 0


def configure_utf8_stdio() -> None:
    """冻结入口统一将非空 stdout/stderr 重配为 UTF-8（errors='replace'），消除 Windows GBK 日志乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def flush_stdio() -> None:
    """Windows `console=False` 冻结态下 stdout/stderr 可能为 None，刷新前显式判空。"""
    if sys.stdout is not None:
        sys.stdout.flush()
    if sys.stderr is not None:
        sys.stderr.flush()


def dispatch(
    argv: Sequence[str],
    *,
    run_child_guard: Callable[[list[str]], int] = _run_child_guard,
    run_server: Callable[[list[str]], int] = _run_server,
    run_setup_worker: Callable[[list[str]], int] = _run_setup_worker,
    run_window: Callable[[list[str]], int] = _run_window,
    run_smoke_ocr: Callable[[list[str]], int] = _run_smoke_ocr,
    run_daemon: Callable[[], int] = _run_daemon,
) -> int:
    """按 argv[1] 派发内部子进程或应用主进程，返回整型退出码（不直接调 os._exit）。"""
    flag = argv[1] if len(argv) > 1 else ""
    rest = list(argv[2:])
    if flag == INTERNAL_CHILD_GUARD_FLAG:
        return int(run_child_guard(rest))
    if flag == INTERNAL_SERVER_FLAG:
        return int(run_server(rest))
    if flag == INTERNAL_SETUP_WORKER_FLAG:
        return int(run_setup_worker(rest))
    if flag == INTERNAL_WINDOW_FLAG:
        return int(run_window(rest))
    if flag == INTERNAL_SMOKE_OCR_FLAG:
        return int(run_smoke_ocr(rest))
    return int(run_daemon())


if __name__ == "__main__":
    configure_utf8_stdio()
    exit_code = dispatch(sys.argv)
    flush_stdio()
    if len(sys.argv) > 1 and sys.argv[1] == INTERNAL_SETUP_WORKER_FLAG:
        os._exit(exit_code)  # 与 _v3/setup_worker.py 一致：中止时下载线程可能卡在网络读，直接退出
    raise SystemExit(exit_code)
