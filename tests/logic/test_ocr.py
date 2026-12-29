"""常驻 RapidOCR（ONNX Runtime）逻辑层单测：离线模型路径绑定、线程安全单例、参数口径、错误映射与能力探测。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import _ocr
from _contracts import ErrorCode, LogicError
from _ocr import (
    DEFAULT_DET_LIMIT_SIDE_LEN,
    DEFAULT_MAX_SIDE_LEN,
    DEFAULT_REC_BATCH_NUM,
    DEFAULT_UNCLIP_RATIO,
    DET_MODEL_FILENAME,
    REC_MODEL_FILENAME,
    RapidOcrEngine,
    build_rapidocr_params,
    probe_ocr_engine,
    reset_ocr_engine,
    resolve_model_paths,
)
from _ocr_text import clean_cjk_spaces


def test_cjk_adjacent_spaces_removed_preserving_english_and_newlines():
    raw = "你 好  世\t界\n使 用 Python 3 编 程\n第 二 段 文 字\n权 重 ， 并 核 对 。\n權重 , 並 核 對 .\nHello , world ."
    cleaned = clean_cjk_spaces(raw)
    assert cleaned == "你好世界\n使用 Python 3 编程\n第二段文字\n权重，并核对。\n權重,並核對.\nHello , world ."


def test_resolve_model_paths_and_offline_params(tmp_path: Path):
    # 默认内置模型目录必须存在且包含 det/rec 两个 ONNX 文件
    det_path, rec_path = resolve_model_paths()
    assert det_path.name == DET_MODEL_FILENAME and det_path.is_file()
    assert rec_path.name == REC_MODEL_FILENAME and rec_path.is_file()

    params = build_rapidocr_params(det_path, rec_path, intra_threads=4)
    assert params["Global.use_cls"] is False
    assert params["Global.max_side_len"] == DEFAULT_MAX_SIDE_LEN
    assert params["Det.model_path"] == str(det_path)
    assert params["Rec.model_path"] == str(rec_path)
    assert params["Det.limit_type"] == "max"
    assert params["Det.limit_side_len"] == DEFAULT_DET_LIMIT_SIDE_LEN == 1920
    assert params["Det.unclip_ratio"] == DEFAULT_UNCLIP_RATIO == 1.3
    assert params["Rec.rec_batch_num"] == DEFAULT_REC_BATCH_NUM == 4
    assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == 4

    # 缺模型时显式失败，绝不尝试联网下载
    empty_dir = tmp_path / "empty-models"
    empty_dir.mkdir()
    with pytest.raises(LogicError) as missing_err:
        resolve_model_paths(model_dir=empty_dir)
    assert missing_err.value.code == ErrorCode.ocr_failed
    assert DET_MODEL_FILENAME in missing_err.value.message
    assert REC_MODEL_FILENAME in missing_err.value.message


def test_rapidocr_engine_lazy_thread_safe_singleton_and_bgr_conversion(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / DET_MODEL_FILENAME).write_bytes(b"det")
    (models_dir / REC_MODEL_FILENAME).write_bytes(b"rec")

    init_calls: list[dict] = []
    seen_bgr: list[tuple[int, int, int]] = []

    class _FakeEngine:
        def __init__(self, *, params: dict) -> None:
            init_calls.append(dict(params))

        def __call__(self, bgr: np.ndarray, *, return_word_box: bool = False):
            assert return_word_box is True
            # 验证传入已从 RGB(10, 20, 30) 转为 BGR(30, 20, 10)
            seen_bgr.append(tuple(int(v) for v in bgr[0, 0]))
            return SimpleNamespace(
                boxes=[[[4, 6], [64, 6], [64, 22], [4, 22]]],
                txts=["Hello world"],
                scores=[0.98],
                word_results=[[
                    ("Hello", 0.99, [[4, 6], [30, 6], [30, 22], [4, 22]]),
                    ("world", 0.97, [[34, 6], [64, 6], [64, 22], [34, 22]]),
                ]],
            )

    engine = RapidOcrEngine(model_dir=models_dir, intra_threads=2, engine_factory=_FakeEngine)
    rgb = np.full((40, 80, 3), (10, 20, 30), dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: engine.recognize_rgb(rgb), range(12)))

    assert len(init_calls) == 1
    assert init_calls[0]["Det.model_path"] == str(models_dir / DET_MODEL_FILENAME)
    assert init_calls[0]["Rec.model_path"] == str(models_dir / REC_MODEL_FILENAME)
    assert all(px == (30, 20, 10) for px in seen_bgr)
    for lines in results:
        assert len(lines) == 1
        assert (lines[0].x0, lines[0].y0, lines[0].x1, lines[0].y1) == (4, 6, 64, 22)
        assert lines[0].text == "Hello world"
        assert [(w.text, w.x0, w.x1) for w in lines[0].words] == [("Hello", 4, 30), ("world", 34, 64)]


def test_rapidocr_engine_error_paths_and_probe(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    (models_dir / DET_MODEL_FILENAME).write_bytes(b"det")
    (models_dir / REC_MODEL_FILENAME).write_bytes(b"rec")

    # 非法数组形状显式抛 invalid_request
    engine_ok = RapidOcrEngine(model_dir=models_dir, engine_factory=lambda **_: (lambda *a, **kw: SimpleNamespace(boxes=None, txts=None, scores=None)))
    with pytest.raises(LogicError) as bad_shape:
        engine_ok.recognize_rgb(np.zeros((10, 10), dtype=np.uint8))
    assert bad_shape.value.code == ErrorCode.invalid_request

    # 底层推理异常统一映射为 ocr_failed
    def _boom_factory(**_kw):
        def _call(*_a, **_k):
            raise RuntimeError("ort crash")
        return _call

    engine_boom = RapidOcrEngine(model_dir=models_dir, engine_factory=_boom_factory)
    with pytest.raises(LogicError) as infer_err:
        engine_boom.recognize_rgb(np.zeros((16, 16, 3), dtype=np.uint8))
    assert infer_err.value.code == ErrorCode.ocr_failed and "ort crash" in infer_err.value.message

    # 只读探针：完整目录就绪，缺目录失败
    ready = probe_ocr_engine(model_dir=models_dir)
    assert ready.id == "ocr_engine" and ready.available is True and ready.required is True
    missing = probe_ocr_engine(model_dir=tmp_path / "missing")
    assert missing.id == "ocr_engine" and missing.available is False and missing.required is True

    # 模块级单例重置不残留状态
    reset_ocr_engine()
    e1 = _ocr.get_ocr_engine()
    assert _ocr.get_ocr_engine() is e1
    reset_ocr_engine()
    assert _ocr.get_ocr_engine() is not e1
    reset_ocr_engine()
