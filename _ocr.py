"""常驻内存 RapidOCR（ONNX Runtime）逻辑层封装：零子进程冷启、零联网依赖内置 PP-OCRv6 模型。

- 默认显式绑定 `rapidocr` wheel 内置的 `PP-OCRv6_det_small.onnx` 与 `PP-OCRv6_rec_small.onnx`，完全绕过运行时联网下载；
- `RapidOCR.__call__` 内部会更新实例参数，所有懒加载与推理调用均受 `threading.Lock` 保护；
- 采用 `Det.limit_type="max", Det.limit_side_len=1920, Global.use_cls=False, Det.unclip_ratio=1.3, Rec.rec_batch_num=4`，
  避免窄条选区被按短边放大导致耗时飙升，同时保留词级框供 `_ocr_segment` 做精确分块与软/硬换行判定。
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from _contracts import ErrorCode, LogicError, SetupCapability

DET_MODEL_FILENAME = "PP-OCRv6_det_small.onnx"
REC_MODEL_FILENAME = "PP-OCRv6_rec_small.onnx"
DEFAULT_DET_LIMIT_SIDE_LEN = 1920
DEFAULT_MAX_SIDE_LEN = 4096
DEFAULT_UNCLIP_RATIO = 1.3
DEFAULT_REC_BATCH_NUM = 4
DEFAULT_MAX_INTRA_THREADS = 4


@dataclass(frozen=True)
class RapidOcrWord:
    """单个词级框（原图像素坐标）。"""

    x0: int
    y0: int
    x1: int
    y1: int
    text: str
    score: float


@dataclass(frozen=True)
class RapidOcrLine:
    """RapidOCR 检出的单条文本行（原图像素坐标 + 可选词级框列表）。"""

    x0: int
    y0: int
    x1: int
    y1: int
    text: str
    score: float
    words: tuple[RapidOcrWord, ...] = ()


def resolve_bundled_model_dir(*, model_dir: Path | None = None) -> Path:
    """解析 RapidOCR 内置模型目录；显式入参优先，否则取已安装 `rapidocr` 包内的 `models/` 目录。"""
    if model_dir is not None:
        return Path(model_dir).resolve()
    try:
        import rapidocr
    except ImportError as exc:
        raise LogicError(ErrorCode.ocr_failed, f"缺少 RapidOCR 依赖: {exc}") from exc
    return (Path(rapidocr.__file__).resolve().parent / "models").resolve()


def resolve_model_paths(*, model_dir: Path | None = None) -> tuple[Path, Path]:
    """校验并返回 `(det_model_path, rec_model_path)`；任一缺失即显式抛 `LogicError(ocr_failed)`，绝不联网下载。"""
    base = resolve_bundled_model_dir(model_dir=model_dir)
    det_path = base / DET_MODEL_FILENAME
    rec_path = base / REC_MODEL_FILENAME
    missing = [name for name, path in ((DET_MODEL_FILENAME, det_path), (REC_MODEL_FILENAME, rec_path)) if not path.is_file()]
    if missing:
        raise LogicError(
            ErrorCode.ocr_failed,
            f"RapidOCR 内置模型文件缺失（目录 {base}）：{', '.join(missing)}",
            details={"model_dir": str(base), "missing": missing},
        )
    return det_path, rec_path


def _poly_to_xyxy(box: Any, *, max_w: int, max_h: int) -> tuple[int, int, int, int] | None:
    try:
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
    except (TypeError, ValueError, IndexError):
        return None
    if not xs or not ys:
        return None
    x0 = max(0, min(max_w, round(min(xs))))
    y0 = max(0, min(max_h, round(min(ys))))
    x1 = max(0, min(max_w, round(max(xs))))
    y1 = max(0, min(max_h, round(max(ys))))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _default_intra_threads() -> int:
    cpus = os.cpu_count() or DEFAULT_MAX_INTRA_THREADS
    return max(1, min(DEFAULT_MAX_INTRA_THREADS, cpus))


def build_rapidocr_params(
    det_path: Path,
    rec_path: Path,
    *,
    intra_threads: int | None = None,
) -> dict[str, Any]:
    """构造离线常驻 RapidOCR 唯一参数表（显式路径绕过联网下载）。"""
    threads = _default_intra_threads() if intra_threads is None else max(1, int(intra_threads))
    return {
        "Global.use_cls": False,
        "Global.max_side_len": DEFAULT_MAX_SIDE_LEN,
        "Global.log_level": "warning",
        "Det.model_path": str(det_path),
        "Rec.model_path": str(rec_path),
        "Det.limit_type": "max",
        "Det.limit_side_len": DEFAULT_DET_LIMIT_SIDE_LEN,
        "Det.unclip_ratio": DEFAULT_UNCLIP_RATIO,
        "Rec.rec_batch_num": DEFAULT_REC_BATCH_NUM,
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
    }


def _parse_rapidocr_output(res: Any, *, width: int, height: int) -> list[RapidOcrLine]:
    boxes = getattr(res, "boxes", None)
    txts = getattr(res, "txts", None)
    scores = getattr(res, "scores", None)
    if boxes is None or txts is None:
        return []
    box_list = list(boxes)
    txt_list = list(txts)
    score_list = list(scores) if scores is not None else [1.0] * len(txt_list)
    word_results = getattr(res, "word_results", None)
    word_lines = list(word_results) if word_results is not None else [() for _ in txt_list]

    parsed: list[RapidOcrLine] = []
    for idx, (box, raw_txt, raw_score) in enumerate(zip(box_list, txt_list, score_list)):
        text = str(raw_txt or "").strip()
        if not text:
            continue
        rect = _poly_to_xyxy(box, max_w=width, max_h=height)
        if rect is None:
            continue
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = 0.0
        words: list[RapidOcrWord] = []
        raw_words = word_lines[idx] if idx < len(word_lines) else ()
        for item in raw_words or ():
            try:
                w_txt, w_score, w_box = item
            except (TypeError, ValueError):
                continue
            word_str = str(w_txt or "").strip()
            if not word_str:
                continue
            w_rect = _poly_to_xyxy(w_box, max_w=width, max_h=height)
            if w_rect is None:
                continue
            try:
                wf_score = float(w_score)
            except (TypeError, ValueError):
                wf_score = score
            words.append(RapidOcrWord(*w_rect, text=word_str, score=wf_score))
        parsed.append(RapidOcrLine(*rect, text=text, score=score, words=tuple(words)))
    return parsed


class RapidOcrEngine:
    """进程内常驻、线程安全的 RapidOCR ONNX 引擎包装器（懒加载）。"""

    def __init__(
        self,
        *,
        model_dir: Path | None = None,
        intra_threads: int | None = None,
        engine_factory: Any = None,
    ) -> None:
        self._model_dir = model_dir
        self._intra_threads = intra_threads
        self._engine_factory = engine_factory
        self._lock = threading.Lock()
        self._engine: Any = None

    def _ensure_loaded_locked(self) -> Any:
        if self._engine is not None:
            return self._engine
        det_path, rec_path = resolve_model_paths(model_dir=self._model_dir)
        params = build_rapidocr_params(det_path, rec_path, intra_threads=self._intra_threads)
        factory = self._engine_factory
        if factory is None:
            try:
                from rapidocr import RapidOCR
            except ImportError as exc:
                raise LogicError(ErrorCode.ocr_failed, f"缺少 RapidOCR 依赖: {exc}") from exc
            factory = RapidOCR
        try:
            self._engine = factory(params=params)
        except LogicError:
            raise
        except Exception as exc:
            raise LogicError(ErrorCode.ocr_failed, f"RapidOCR 初始化失败: {exc}") from exc
        return self._engine

    def recognize_rgb(self, rgb_arr: np.ndarray) -> list[RapidOcrLine]:
        """对 H×W×3 uint8 RGB 数组执行线程安全 OCR 推理并返回原图坐标文本行。"""
        if not isinstance(rgb_arr, np.ndarray) or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
            raise LogicError(ErrorCode.invalid_request, "OCR 输入必须是 H×W×3 RGB 图像数组")
        height, width = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
        if width <= 0 or height <= 0:
            raise LogicError(ErrorCode.invalid_request, f"OCR 图像尺寸非法: {width}x{height}")
        bgr = np.ascontiguousarray(rgb_arr[:, :, ::-1], dtype=np.uint8)
        with self._lock:
            engine = self._ensure_loaded_locked()
            try:
                res = engine(bgr, return_word_box=True)
            except LogicError:
                raise
            except Exception as exc:
                raise LogicError(ErrorCode.ocr_failed, f"RapidOCR 推理失败: {exc}") from exc
        return _parse_rapidocr_output(res, width=width, height=height)


_singleton_lock = threading.Lock()
_singleton_engine: RapidOcrEngine | None = None


def get_ocr_engine() -> RapidOcrEngine:
    """返回进程内唯一常驻 `RapidOcrEngine` 单例。"""
    global _singleton_engine
    with _singleton_lock:
        if _singleton_engine is None:
            _singleton_engine = RapidOcrEngine()
        return _singleton_engine


def reset_ocr_engine() -> None:
    """清空常驻单例（供测试隔离重置）。"""
    global _singleton_engine
    with _singleton_lock:
        _singleton_engine = None


def recognize_image(
    rgb_arr: np.ndarray,
    *,
    engine: RapidOcrEngine | None = None,
) -> list[RapidOcrLine]:
    """使用指定或默认常驻 RapidOCR 引擎识别 RGB 图像数组。"""
    target = get_ocr_engine() if engine is None else engine
    return target.recognize_rgb(rgb_arr)


def probe_ocr_engine(*, model_dir: Path | None = None) -> SetupCapability:
    """只读检查 RapidOCR + ONNX Runtime 与内置 PP-OCRv6 模型文件就绪态（不加载会话、不联网）。"""
    label = "本地 OCR 引擎 (RapidOCR)"
    try:
        import onnxruntime  # noqa: F401
        det_path, rec_path = resolve_model_paths(model_dir=model_dir)
    except LogicError as exc:
        return SetupCapability(id="ocr_engine", label=label, available=False, required=True, detail=exc.message)
    except ImportError as exc:
        return SetupCapability(
            id="ocr_engine",
            label=label,
            available=False,
            required=True,
            detail=f"缺少 ONNX Runtime 依赖: {exc}",
        )
    return SetupCapability(
        id="ocr_engine",
        label=label,
        available=True,
        required=True,
        detail=f"内置模型就绪（{det_path.name} / {rec_path.name}）",
    )


__all__ = [
    "DEFAULT_DET_LIMIT_SIDE_LEN",
    "DEFAULT_MAX_INTRA_THREADS",
    "DEFAULT_MAX_SIDE_LEN",
    "DEFAULT_REC_BATCH_NUM",
    "DEFAULT_UNCLIP_RATIO",
    "DET_MODEL_FILENAME",
    "REC_MODEL_FILENAME",
    "RapidOcrEngine",
    "RapidOcrLine",
    "RapidOcrWord",
    "build_rapidocr_params",
    "get_ocr_engine",
    "probe_ocr_engine",
    "recognize_image",
    "reset_ocr_engine",
    "resolve_bundled_model_dir",
    "resolve_model_paths",
]
