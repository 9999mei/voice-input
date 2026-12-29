"""OCR 原位排版提取、墨迹紧框收敛、0 命中自动对比度兜底与局部环形背景色采样（逻辑层）。

基于常驻 RapidOCR（`_ocr.recognize_image`）提取文本行与词级框，经 `tighten_ink_box` 在平坦背景上
将 DBNet 行高框收敛至精确像素墨迹框（匹配 `_ui_desktop/inplace_layout.py` 原字号换算口径）；
首轮 0 命中时自动对副本做一次零配置 `ImageOps.autocontrast` 兜底（原图 `orig_rgb` 不变用于采色与紧框）；
行分块与软/硬换行交给 `_ocr_segment`，块文本与全文由 `_ocr_text` 派生。
"""
from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from _contracts import ErrorCode, LogicError, OcrTextBlock, OcrTextLine
from _ocr import RapidOcrLine, recognize_image
from _ocr_segment import LineSpan, segment_lines
from _ocr_text import block_display_text, clean_cjk_spaces, is_cjk_or_fullwidth, join_block_texts

OCR_MAX_IMAGE_PIXELS = 40_000_000
MIN_LINE_SCORE = 0.20
MIN_NOISE_SYMBOL_SCORE = 0.45

RING_INNER_PX = 2
RING_OUTER_PX = 5
DARK_FG_COLOR = "#0f172a"
LIGHT_FG_COLOR = "#f8fafc"
LUMA_THRESHOLD = 140.0

_LIGHT_CANVAS_RGB = (255, 255, 255)
_DARK_CANVAS_RGB = (17, 24, 39)
_INK_RING_PAD_PX = 4
_INK_RING_MAX_MAD = 18.0
_INK_MIN_PEAK_DIFF = 8
_INK_MIN_KEEP_RATIO = 0.25

OcrRecognizeFn = Callable[[np.ndarray], Sequence[RapidOcrLine]]


@dataclass(frozen=True)
class OcrLayoutResult:
    """原位排版 OCR 完整结果（含原图尺寸、全文与分块）。"""

    image_width: int
    image_height: int
    ocr_text: str
    blocks: list[OcrTextBlock]


def _perceptual_luma_rgb(rgb: np.ndarray) -> float:
    return float(
        0.299 * float(np.mean(rgb[:, 0]))
        + 0.587 * float(np.mean(rgb[:, 1]))
        + 0.114 * float(np.mean(rgb[:, 2]))
    )


def decode_ocr_rgb(image_bytes: bytes) -> Image.Image:
    """解码图像字节为不透明 RGB 图像（透明图按前景色亮度自动垫浅/深底）；非法或超限抛 invalid_request。"""
    if not image_bytes:
        raise LogicError(ErrorCode.invalid_request, "OCR 图像不能为空")
    try:
        raw_img = Image.open(io.BytesIO(image_bytes))
    except (Image.DecompressionBombError, Image.UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise LogicError(ErrorCode.invalid_request, f"无效的图像数据: {exc}") from exc

    width, height = raw_img.size
    if width <= 0 or height <= 0:
        raise LogicError(ErrorCode.invalid_request, f"图像尺寸非法: {width}x{height}")
    if width * height > OCR_MAX_IMAGE_PIXELS:
        raise LogicError(
            ErrorCode.invalid_request,
            f"图像像素尺寸超过上限（{width}x{height} > {OCR_MAX_IMAGE_PIXELS}）",
        )
    try:
        raw_img.load()
    except (Image.DecompressionBombError, Image.UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise LogicError(ErrorCode.invalid_request, f"图像解码失败: {exc}") from exc

    has_alpha = raw_img.mode in ("RGBA", "LA") or (
        raw_img.mode == "P" and "transparency" in raw_img.info
    )
    if has_alpha or raw_img.mode == "P":
        rgba = raw_img.convert("RGBA")
        arr = np.asarray(rgba, dtype=np.uint8)
        alpha = arr[:, :, 3]
        if np.any(alpha < 255):
            fg_mask = alpha > 24
            if np.any(fg_mask):
                fg_luma = _perceptual_luma_rgb(arr[:, :, :3][fg_mask])
                bg_fill = _DARK_CANVAS_RGB if fg_luma >= LUMA_THRESHOLD else _LIGHT_CANVAS_RGB
            else:
                bg_fill = _LIGHT_CANVAS_RGB
            canvas = Image.new("RGBA", rgba.size, (*bg_fill, 255))
            return Image.alpha_composite(canvas, rgba).convert("RGB")
        return rgba.convert("RGB")
    return raw_img.convert("RGB")


def _is_single_symbol_noise(text: str) -> bool:
    if len(text) != 1:
        return False
    ch = text[0]
    return not (ch.isalnum() or is_cjk_or_fullwidth(ch))


def _compute_line_ink_mask(
    rgb_arr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    expand_x: int = 2,
    expand_y: int = 1,
) -> tuple[int, int, np.ndarray] | None:
    """计算平坦背景文字行局部区域 `(sx0, sy0, ink_bool_mask)`；复杂纹理或低对比返回 None。"""
    img_h, img_w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    x0 = max(0, min(img_w, int(x0)))
    y0 = max(0, min(img_h, int(y0)))
    x1 = max(0, min(img_w, int(x1)))
    y1 = max(0, min(img_h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return None

    ox0 = max(0, x0 - _INK_RING_PAD_PX)
    oy0 = max(0, y0 - _INK_RING_PAD_PX)
    ox1 = min(img_w, x1 + _INK_RING_PAD_PX)
    oy1 = min(img_h, y1 + _INK_RING_PAD_PX)
    outer = rgb_arr[oy0:oy1, ox0:ox1]
    mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
    ix0 = max(0, x0 - 1) - ox0
    iy0 = max(0, y0 - 1) - oy0
    ix1 = min(img_w, x1 + 1) - ox0
    iy1 = min(img_h, y1 + 1) - oy0
    mask[iy0:iy1, ix0:ix1] = False
    ring = outer[mask]
    if ring.shape[0] == 0:
        return None

    bg = np.median(ring, axis=0).astype(np.int16)
    mad = float(np.median(np.abs(ring.astype(np.int16) - bg), axis=0).max())
    if mad > _INK_RING_MAX_MAD:
        return None

    sx0 = max(0, x0 - expand_x)
    sy0 = max(0, y0 - expand_y)
    sx1 = min(img_w, x1 + expand_x)
    sy1 = min(img_h, y1 + expand_y)
    patch = rgb_arr[sy0:sy1, sx0:sx1].astype(np.int16)
    diff = np.max(np.abs(patch - bg), axis=2)
    peak = int(diff.max())
    if peak < _INK_MIN_PEAK_DIFF:
        return None
    thr = max(6, int(round(peak * 0.12)))
    return sx0, sy0, diff >= thr


def tighten_ink_box(
    rgb_arr: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    expand_x: int = 2,
    expand_y: int = 1,
) -> tuple[int, int, int, int]:
    """在平坦背景上将检测框收敛到像素墨迹紧框；复杂纹理或低对比图自动回退原框。"""
    img_h, img_w = int(rgb_arr.shape[0]), int(rgb_arr.shape[1])
    x0 = max(0, min(img_w, int(x0)))
    y0 = max(0, min(img_h, int(y0)))
    x1 = max(0, min(img_w, int(x1)))
    y1 = max(0, min(img_h, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return x0, y0, x1, y1

    computed = _compute_line_ink_mask(rgb_arr, x0, y0, x1, y1, expand_x=expand_x, expand_y=expand_y)
    if computed is None:
        return x0, y0, x1, y1
    sx0, sy0, ink_mask = computed
    ys, xs = np.nonzero(ink_mask)
    if xs.size == 0:
        return x0, y0, x1, y1
    nx0 = sx0 + int(xs.min())
    ny0 = sy0 + int(ys.min())
    nx1 = sx0 + int(xs.max()) + 1
    ny1 = sy0 + int(ys.max()) + 1
    orig_w, orig_h = x1 - x0, y1 - y0
    if (nx1 - nx0) < orig_w * _INK_MIN_KEEP_RATIO or (ny1 - ny0) < orig_h * _INK_MIN_KEEP_RATIO:
        return x0, y0, x1, y1
    return nx0, ny0, nx1, ny1


def _lines_to_spans(lines: Sequence[RapidOcrLine], rgb_arr: np.ndarray) -> list[LineSpan]:
    spans: list[LineSpan] = []
    for line in lines:
        cleaned = clean_cjk_spaces(line.text)
        if not cleaned:
            continue
        if line.score < MIN_LINE_SCORE:
            continue
        if _is_single_symbol_noise(cleaned) and line.score < MIN_NOISE_SYMBOL_SCORE:
            continue

        # 单次计算行墨迹掩码，复用给整行框与行内词水平紧框（避免全屏繁/中文数千字重复算外环中位数）
        computed = _compute_line_ink_mask(rgb_arr, line.x0, line.y0, line.x1, line.y1)
        x0, y0, x1, y1 = line.x0, line.y0, line.x1, line.y1
        ink_mask: np.ndarray | None = None
        sx0 = sy0 = 0
        if computed is not None:
            sx0, sy0, ink_mask = computed
            ys, xs = np.nonzero(ink_mask)
            if xs.size > 0:
                nx0, ny0 = sx0 + int(xs.min()), sy0 + int(ys.min())
                nx1, ny1 = sx0 + int(xs.max()) + 1, sy0 + int(ys.max()) + 1
                if (nx1 - nx0) >= (x1 - x0) * _INK_MIN_KEEP_RATIO and (ny1 - ny0) >= (y1 - y0) * _INK_MIN_KEEP_RATIO:
                    x0, y0, x1, y1 = nx0, ny0, nx1, ny1
        if x1 <= x0 or y1 <= y0:
            continue

        words_list: list[tuple[int, int, str]] = []
        mask_w = int(ink_mask.shape[1]) if ink_mask is not None else 0
        for word in line.words:
            w_text = clean_cjk_spaces(word.text)
            if not w_text:
                continue
            wx0, wx1 = max(x0, min(x1, word.x0)), max(x0, min(x1, word.x1))
            if ink_mask is not None and wx1 > wx0:
                c0 = max(0, wx0 - 1 - sx0)
                c1 = min(mask_w, wx1 + 1 - sx0)
                if c1 > c0:
                    col_any = np.flatnonzero(ink_mask[:, c0:c1].any(axis=0))
                    if col_any.size > 0:
                        tx0 = sx0 + c0 + int(col_any[0])
                        tx1 = sx0 + c0 + int(col_any[-1]) + 1
                        if (tx1 - tx0) >= (wx1 - wx0) * _INK_MIN_KEEP_RATIO:
                            wx0, wx1 = max(x0, tx0), min(x1, tx1)
            if wx1 > wx0:
                words_list.append((wx0, wx1, w_text))
        if not words_list:
            words_list = [(x0, x1, cleaned)]
        spans.append(LineSpan(x0=x0, y0=y0, x1=x1, y1=y1, text=cleaned, words=tuple(words_list)))
    return spans


def sample_ring_colors(
    rgb_arr: np.ndarray,
    bbox: tuple[int, int, int, int],
) -> tuple[str, str]:
    """采样 bbox 外围 2~5px 环形像素各通道中位数得 bg_color，按感知亮度 L<140 选 fg_color。"""
    img_h, img_w = rgb_arr.shape[:2]
    x, y, w, h = bbox
    x1 = x + w
    y1 = y + h

    ox0 = max(0, x - RING_OUTER_PX)
    oy0 = max(0, y - RING_OUTER_PX)
    ox1 = min(img_w, x1 + RING_OUTER_PX)
    oy1 = min(img_h, y1 + RING_OUTER_PX)

    ix0 = max(0, x - RING_INNER_PX)
    iy0 = max(0, y - RING_INNER_PX)
    ix1 = min(img_w, x1 + RING_INNER_PX)
    iy1 = min(img_h, y1 + RING_INNER_PX)

    patch = rgb_arr[oy0:oy1, ox0:ox1]
    mask = np.ones((oy1 - oy0, ox1 - ox0), dtype=bool)
    mask[iy0 - oy0 : iy1 - oy0, ix0 - ox0 : ix1 - ox0] = False
    ring = patch[mask]

    if ring.shape[0] == 0:
        top = patch[0:1, :, :].reshape(-1, 3)
        bottom = patch[-1:, :, :].reshape(-1, 3)
        left = patch[:, 0:1, :].reshape(-1, 3)
        right = patch[:, -1:, :].reshape(-1, 3)
        ring = np.concatenate([top, bottom, left, right], axis=0)

    med = np.median(ring, axis=0)
    r, g, b = int(round(float(med[0]))), int(round(float(med[1]))), int(round(float(med[2])))
    r, g, b = max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    bg_hex = f"#{r:02x}{g:02x}{b:02x}"
    fg_hex = LIGHT_FG_COLOR if luma < LUMA_THRESHOLD else DARK_FG_COLOR
    return bg_hex, fg_hex


def _block(lines: list[OcrTextLine], rgb_arr: np.ndarray) -> OcrTextBlock:
    x0 = min(line.bbox[0] for line in lines)
    y0 = min(line.bbox[1] for line in lines)
    x1 = max(line.bbox[0] + line.bbox[2] for line in lines)
    y1 = max(line.bbox[1] + line.bbox[3] for line in lines)
    bbox = (x0, y0, x1 - x0, y1 - y0)
    bg_color, fg_color = sample_ring_colors(rgb_arr, bbox)
    return OcrTextBlock(
        bbox=bbox,
        lines=lines,
        ocr_text=block_display_text(lines),
        bg_color=bg_color,
        fg_color=fg_color,
    )


def extract_ocr_layout_result(
    image_bytes: bytes,
    *,
    recognize_fn: OcrRecognizeFn | None = None,
    _sample_colors: bool = True,
) -> OcrLayoutResult:
    """提取原图宽高、全文 OCR 文本（块间空一行）与带局部背景/前景色的分块列表。

    首轮 0 命中时自动对副本做一次 `ImageOps.autocontrast` 兜底重试；采色与墨迹收敛始终基于原图 `orig_rgb`。
    """
    orig_rgb = decode_ocr_rgb(image_bytes)
    orig_w, orig_h = orig_rgb.size
    rgb_arr = np.asarray(orig_rgb, dtype=np.uint8)
    runner = recognize_image if recognize_fn is None else recognize_fn

    raw_lines = runner(rgb_arr)
    spans = _lines_to_spans(raw_lines, rgb_arr)
    if not spans:
        enhanced = ImageOps.autocontrast(orig_rgb)
        enhanced_arr = np.asarray(enhanced, dtype=np.uint8)
        raw_lines = runner(enhanced_arr)
        spans = _lines_to_spans(raw_lines, enhanced_arr)
    if not spans:
        raise LogicError(ErrorCode.ocr_failed, "没有识别到文字")

    block_lines = segment_lines(spans)
    ocr_text = join_block_texts([block_display_text(lines) for lines in block_lines])
    if not ocr_text:
        raise LogicError(ErrorCode.ocr_failed, "没有识别到文字")

    blocks = [_block(lines, rgb_arr) for lines in block_lines] if _sample_colors else []
    return OcrLayoutResult(
        image_width=orig_w,
        image_height=orig_h,
        ocr_text=ocr_text,
        blocks=blocks,
    )


def extract_ocr_layout(
    image_bytes: bytes,
    *,
    recognize_fn: OcrRecognizeFn | None = None,
) -> tuple[int, int, str, list[OcrTextBlock]]:
    """兼容便捷解包入口：返回 `(image_width, image_height, ocr_text, blocks)`。"""
    result = extract_ocr_layout_result(image_bytes, recognize_fn=recognize_fn)
    return result.image_width, result.image_height, result.ocr_text, result.blocks


def extract_ocr_text(
    image_bytes: bytes,
    *,
    recognize_fn: OcrRecognizeFn | None = None,
) -> str:
    """纯文本 OCR 提取（复用同一 RapidOCR + 0 命中 autocontrast 兜底链路，跳过贴片采色）。"""
    return extract_ocr_layout_result(image_bytes, recognize_fn=recognize_fn, _sample_colors=False).ocr_text


__all__ = [
    "DARK_FG_COLOR",
    "LIGHT_FG_COLOR",
    "LUMA_THRESHOLD",
    "MIN_LINE_SCORE",
    "MIN_NOISE_SYMBOL_SCORE",
    "OCR_MAX_IMAGE_PIXELS",
    "RING_INNER_PX",
    "RING_OUTER_PX",
    "OcrLayoutResult",
    "OcrRecognizeFn",
    "decode_ocr_rgb",
    "extract_ocr_layout",
    "extract_ocr_layout_result",
    "extract_ocr_text",
    "sample_ring_colors",
    "tighten_ink_box",
]
