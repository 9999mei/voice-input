"""真实 RapidOCR（PP-OCRv6 ONNX）识别精度：全部 11 项生成器样本逐行严格对照真值（含繁体无放宽），整屏不超时。

缺样本字体时按惯例 skip；RapidOCR 模型内置于 wheel 中，本机必实跑。
"""
from __future__ import annotations

import time

import pytest

from _ocr import probe_ocr_engine
from _ocr_layout import extract_ocr_layout
from tests.logic.ocr_samples import (
    ACCURACY_SAMPLES,
    BBOX_TOLERANCE_PX,
    FULLSCREEN_SAMPLES,
    all_samples,
    bbox_close,
    fonts_missing,
    text_similar,
)


@pytest.fixture(scope="module", autouse=True)
def _real_rapidocr():
    cap = probe_ocr_engine()
    if not cap.available:
        pytest.skip(f"RapidOCR 不可用: {cap.detail}")
    reason = fonts_missing()
    if reason:
        pytest.skip(reason)


# 简/繁中文段落启用去空白后逐字严格相等校验，杜绝个别繁体字混简滑过 0.9 相似度阈值（R5）
STRICT_EXACT_SAMPLES = frozenset({"traditional_paragraph", "chinese_paragraph"})


@pytest.mark.parametrize("name", ACCURACY_SAMPLES)
def test_every_truth_line_is_recognized_in_place_with_blocks_and_wraps(name: str) -> None:
    sample = all_samples()[name]
    _w, _h, _text, blocks = extract_ocr_layout(sample.png)
    found = [(index, line) for index, block in enumerate(blocks) for line in block.lines]
    assert len(found) == len(sample.lines), f"识别出 {len(found)} 行，真值 {len(sample.lines)} 行"
    block_of: dict[int, int] = {}
    for truth in sample.lines:
        hits = [(index, line) for index, line in found if bbox_close(line.bbox, truth.bbox)]
        assert hits, f"{truth.text!r} 没有行框偏差 ≤{BBOX_TOLERANCE_PX}px 的识别行（真值 {truth.bbox}）"
        index, line = hits[0]
        if name in STRICT_EXACT_SAMPLES:
            assert "".join(line.text.split()) == "".join(truth.text.split()), (truth.text, line.text)
        else:
            assert text_similar(line.text, truth.text), (truth.text, line.text)
        assert line.soft_wrap == truth.soft_wrap, (truth.text, truth.soft_wrap)
        assert block_of.setdefault(truth.block, index) == index, f"{truth.text!r} 被分到了别的块"
    assert len(set(block_of.values())) == len(block_of), "不同真值块被合成了一块"
    if name in ("code", "terminal"):  # 复制代码：逐行、无多余空行、缩进保留
        copied = blocks[0].ocr_text.split("\n")
        assert [len(row) - len(row.lstrip(" ")) for row in copied] == [t.indent for t in sample.lines]


@pytest.mark.parametrize("name", FULLSCREEN_SAMPLES)
def test_fullscreen_selection_finishes_within_budget(name: str) -> None:
    sample = all_samples()[name]
    started = time.monotonic()
    _w, _h, text, blocks = extract_ocr_layout(sample.png)
    elapsed = time.monotonic() - started
    assert blocks and text
    if name in ("fullscreen_article", "fullscreen_traditional"):
        assert elapsed <= 5.0, f"{name} 耗时 {elapsed:.2f}s 超过 5.0s 上限"
    else:
        assert elapsed <= 25.0, f"{name} 耗时 {elapsed:.2f}s 超过 25.0s 上限"
