"""_ocr_layout 排版提取：RGB 解码、墨迹紧框收敛、0 命中自动对比度兜底、分块成行与环形背景采色单测。"""
from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from _contracts import ErrorCode, LogicError
from _ocr import RapidOcrLine, RapidOcrWord
from _ocr_layout import (
    extract_ocr_layout,
    extract_ocr_layout_result,
    extract_ocr_text,
    sample_ring_colors,
    tighten_ink_box,
)
from tests.logic.ocr_samples import dark_low_contrast_sample, fonts_missing, text_similar


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_layout_blocks_lines_word_filtering_and_ring_color_sampling():
    # 原图 320x200：上半区深底 #1e293b，下半区浅底 #f1f5f9
    img = Image.new("RGB", (320, 200), (241, 245, 249))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 320, 100], fill=(30, 41, 59))
    # 文字区域内画对比墨迹（验证 tighten_ink_box 收敛到真实墨迹，且 2~5px 环形采色不受字形污染）
    draw.rectangle([20, 20, 59, 37], fill=(240, 240, 240))
    draw.rectangle([20, 44, 99, 63], fill=(240, 240, 240))
    draw.rectangle([220, 20, 289, 37], fill=(240, 240, 240))
    draw.rectangle([24, 120, 73, 137], fill=(20, 20, 20))
    draw.rectangle([24, 142, 75, 159], fill=(20, 20, 20))

    def fake_recognize(_rgb: np.ndarray) -> list[RapidOcrLine]:
        return [
            # DBNet 行高框比实际墨迹略宽略高，经 tighten_ink_box 后应精确收敛回 (20,20)-(60,38)
            RapidOcrLine(18, 17, 62, 41, "你 好", 0.96, words=(RapidOcrWord(19, 18, 61, 40, "你好", 0.96),)),
            RapidOcrLine(18, 42, 102, 66, "世 界", 0.95),
            RapidOcrLine(218, 18, 292, 40, "Settings", 0.94),
            # 低置信度噪点与低置信单符号噪点均应被过滤
            RapidOcrLine(150, 44, 170, 62, "noise", 0.12),
            RapidOcrLine(5, 70, 9, 88, "|", 0.30),
            RapidOcrLine(22, 118, 76, 140, "Hello", 0.97),
            RapidOcrLine(22, 140, 78, 162, "world", 0.96),
        ]

    w, h, full_text, blocks = extract_ocr_layout(_png_bytes(img), recognize_fn=fake_recognize)
    assert (w, h) == (320, 200)
    assert [[(line.bbox, line.text, line.soft_wrap) for line in b.lines] for b in blocks] == [
        [((20, 20, 40, 18), "你好", False), ((20, 44, 80, 20), "世界", False)],
        [((220, 20, 70, 18), "Settings", False)],
        [((24, 120, 50, 18), "Hello", False), ((24, 142, 52, 18), "world", False)],
    ]
    assert [(b.bbox, b.ocr_text, b.bg_color, b.fg_color) for b in blocks] == [
        ((20, 20, 80, 44), "你好\n世界", "#1e293b", "#f8fafc"),
        ((220, 20, 70, 18), "Settings", "#1e293b", "#f8fafc"),
        ((24, 120, 52, 40), "Hello\nworld", "#f1f5f9", "#0f172a"),
    ]
    assert full_text == "你好\n世界\n\nSettings\n\nHello\nworld"
    assert extract_ocr_text(_png_bytes(img), recognize_fn=fake_recognize) == full_text


def test_tighten_ink_box_tightens_flat_bg_and_preserves_box_on_textured_bg():
    # 平坦白底黑块：宽松 DBNet 框 (16, 14, 74, 46) 收敛到精确墨迹 (20, 20, 70, 36)
    flat = np.full((60, 100, 3), 255, dtype=np.uint8)
    flat[20:36, 20:70] = (25, 30, 35)
    assert tighten_ink_box(flat, 16, 14, 74, 46) == (20, 20, 70, 36)

    # 复杂高方差噪点/照片背景：保持原 DBNet 框不误裁
    rng = np.random.default_rng(42)
    noisy = rng.integers(0, 255, size=(60, 100, 3), dtype=np.uint8)
    assert tighten_ink_box(noisy, 16, 14, 74, 46) == (16, 14, 74, 46)


def test_ring_color_sampling_luma_boundary_and_tight_crop_fallback():
    dark_arr = np.full((40, 40, 3), 139, dtype=np.uint8)
    bg1, fg1 = sample_ring_colors(dark_arr, (10, 10, 15, 15))
    assert bg1 == "#8b8b8b" and fg1 == "#f8fafc"

    light_arr = np.full((40, 40, 3), 140, dtype=np.uint8)
    bg2, fg2 = sample_ring_colors(light_arr, (10, 10, 15, 15))
    assert bg2 == "#8c8c8c" and fg2 == "#0f172a"

    tight_arr = np.full((12, 12, 3), (20, 30, 40), dtype=np.uint8)
    bg3, fg3 = sample_ring_colors(tight_arr, (0, 0, 12, 12))
    assert bg3 == "#141e28" and fg3 == "#f8fafc"


def test_zero_hit_triggers_single_autocontrast_fallback_preserving_original_colors():
    # 深底极低对比图 #181e2c + 浅灰字 #2a303e：首轮返回空，自动对副本 autocontrast 重试后命中，且贴片仍采原图深底色
    img = Image.new("RGB", (200, 60), (24, 30, 44))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 18, 160, 36], fill=(42, 48, 62))

    seen_peaks: list[int] = []

    def fake_recognize(rgb: np.ndarray) -> list[RapidOcrLine]:
        peak = int(rgb.max()) - int(rgb.min())
        seen_peaks.append(peak)
        if len(seen_peaks) == 1:
            return []
        return [RapidOcrLine(20, 18, 160, 36, "Dark Status", 0.99)]

    res = extract_ocr_layout_result(_png_bytes(img), recognize_fn=fake_recognize)
    assert len(seen_peaks) == 2
    assert seen_peaks[0] < 50 and seen_peaks[1] > 200  # 第二轮已自动拉伸对比度
    assert res.ocr_text == "Dark Status"
    assert res.blocks[0].bg_color == "#181e2c"  # 贴片仍采原图深底色，而非增强后底色
    assert res.blocks[0].fg_color == "#f8fafc"


def test_extract_ocr_layout_error_paths_and_alpha_compositing():
    with pytest.raises(LogicError) as empty_err:
        extract_ocr_layout(b"")
    assert empty_err.value.code == ErrorCode.invalid_request

    with pytest.raises(LogicError) as bad_err:
        extract_ocr_layout(b"not-an-image")
    assert bad_err.value.code == ErrorCode.invalid_request

    # 透明底白字 RGBA 自动垫深底 #111827
    rgba = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).rectangle([20, 10, 100, 28], fill=(245, 245, 245, 255))
    res = extract_ocr_layout_result(
        _png_bytes(rgba),
        recognize_fn=lambda _rgb: [RapidOcrLine(20, 10, 100, 28, "WhiteOnAlpha", 0.95)],
    )
    assert res.blocks[0].bg_color == "#111827" and res.blocks[0].fg_color == "#f8fafc"

    # 两轮均空 → 显式 ocr_failed
    white_png = _png_bytes(Image.new("RGB", (40, 20), "white"))
    calls: list[int] = []
    with pytest.raises(LogicError) as blank_err:
        extract_ocr_layout(white_png, recognize_fn=lambda _rgb: (calls.append(1) or []))
    assert blank_err.value.code == ErrorCode.ocr_failed
    assert blank_err.value.message == "没有识别到文字"
    assert len(calls) == 2


def test_real_rapidocr_dark_low_contrast_sample_hits_without_presets():
    reason = fonts_missing()
    if reason:
        pytest.skip(reason)
    sample = dark_low_contrast_sample()
    w, h, text, blocks = extract_ocr_layout(sample.png)
    assert (w, h) == sample.size
    assert len(blocks) == 1
    assert text_similar(text, sample.lines[0].text)
    assert blocks[0].bg_color == "#181e2c"
    assert blocks[0].fg_color == "#f8fafc"
