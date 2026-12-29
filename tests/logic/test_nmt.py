"""本地轻量 NMT（`_nmt.py`）逻辑层全分支单测（零外网依赖）：

覆盖 B4 全部强约束：
- SentencePiece 实际 token 预算切分长段、显式传 `max_decoding_length`、截断与空译显式失败；
- 词法级代码/注释分流（引号内 `#`/`//`、URL `http(s)://`、Python `a // b` 整除、`//=`、CSS `#0f172a`、英文撇号、行尾注释、纯代码行）；
- `▁`（U+2581）解码残留清理与中文标点去空格；
- `translate_blocks_nmt` 与 `translate_text_nmt` 共用核心、缺包显式抛 `translate_failed`（不下载不回退）；
- `install_nmt_package` SHA256 校验、跳过 `stanza/` 白名单原子解压、zip-slip 防护与多目录优先级探测。
"""
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pytest

from _contracts import ErrorCode, LogicError, OcrTextBlock, OcrTextLine, TranslateDirectionMode, TranslateRequest
from _nmt import (
    NMT_EXTRACT_WHITELIST,
    NMT_MAX_DECODING_LENGTH,
    NMT_MODEL_MANIFEST,
    NMT_REQUIRED_FILES,
    LocalNmtEngine,
    classify_code_or_prose,
    decode_nmt_tokens,
    find_comment_start,
    install_nmt_package,
    is_pure_code_line,
    probe_nmt_capability,
    probe_nmt_models,
    split_text_by_token_budget,
    translate_blocks_nmt,
    translate_text_nmt,
)


def _create_fake_pair_dir(base: Path, pair: str) -> Path:
    pair_dir = base / pair
    (pair_dir / "model").mkdir(parents=True, exist_ok=True)
    for rel in NMT_REQUIRED_FILES:
        target = pair_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"fake-weight-bytes")
    return pair_dir


def _build_fake_argos_zip(
    zip_path: Path,
    *,
    prefix: str = "translate-en_zh-1_9",
    include_stanza: bool = True,
    omit: set[str] | None = None,
    extra_entries: dict[str, bytes] | None = None,
) -> str:
    omit = omit or set()
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel in (*NMT_REQUIRED_FILES, "metadata.json", "README.md"):
            if rel in omit:
                continue
            zf.writestr(f"{prefix}/{rel}", f"content:{rel}".encode("utf-8"))
        if include_stanza:
            zf.writestr(f"{prefix}/stanza/resources.json", b"{}")
            zf.writestr(f"{prefix}/stanza/en/tokenize/ewt.pt", b"heavy-stanza-weights")
        for raw_name, data in (extra_entries or {}).items():
            zf.writestr(raw_name, data)
    return hashlib.sha256(zip_path.read_bytes()).hexdigest()


class _StubBackend:
    """可控单向 NMT 桩：按空白拆分模拟 SentencePiece tokens，记录入参便于断言预算与解码上限。"""

    def __init__(self, handler=None) -> None:
        self.calls: list[dict] = []
        self._handler = handler

    def encode_pieces(self, text: str) -> list[str]:
        return [f"\u2581{tok}" for tok in text.split()] if text.strip() else []

    def translate_tokens(
        self,
        source_batch: list[list[str]],
        *,
        beam_size: int,
        max_batch_size: int,
        max_decoding_length: int,
    ) -> list[list[str]]:
        self.calls.append(
            {
                "batch": [list(row) for row in source_batch],
                "beam_size": beam_size,
                "max_batch_size": max_batch_size,
                "max_decoding_length": max_decoding_length,
            }
        )
        if self._handler is not None:
            return self._handler(source_batch, max_decoding_length)
        return [[f"\u2581译:{''.join(row).replace(chr(0x2581), ' ').strip()}"] for row in source_batch]


def test_decode_nmt_tokens_strips_sentencepiece_u2581_and_cjk_punctuation_spaces():
    zh_tokens = ["\u2581按", "\u2581E", "sc", "\u2581", "关闭", "窗口", "\u2581", "。"]
    assert decode_nmt_tokens(zh_tokens, target_lang="zh") == "按 Esc 关闭窗口。"

    en_tokens = ["\u2581The", "\u2581installation", "\u2581will", "\u2581download", "."]
    assert decode_nmt_tokens(en_tokens, target_lang="en") == "The installation will download."


def test_lexical_code_comment_splitter_handles_quotes_urls_floor_div_and_css_hex():
    # 1. 引号内的 # 与 // 不是注释
    assert find_comment_start("msg = '# not a comment'") is None
    assert find_comment_start('url = "https://example.com/a//b#frag"') is None
    assert find_comment_start("tpl = `foo // bar # baz`") is None
    # 引号外紧跟的真实注释仍能准确识别
    assert find_comment_start("msg = '# fake'  # real comment") == (16, "#")
    assert find_comment_start('const u = "https://a.test"; // real js comment') == (28, "//")

    # 2. URL 裸出现（非引号内）不被误切为 // 注释
    assert find_comment_start("Visit https://example.com/docs for help") is None
    assert classify_code_or_prose("Visit https://example.com/docs for help").kind == "prose"

    # 3. Python 整除运算符 // 与 //= 绝不误切为注释；行尾真实 # 注释仍被提取
    for expr in (
        "mid = (lo + hi) // 2",
        "pages = (total + size - 1) // size",
        "q = a // b + 1",
        "n //= 2",
        "ratio = count // len(items)",
    ):
        assert find_comment_start(expr) is None, expr
        assert classify_code_or_prose(expr).kind == "keep", expr

    floor_with_comment = classify_code_or_prose("q = total // page_size  # compute page count")
    assert floor_with_comment.kind == "comment"
    assert floor_with_comment.prefix == "q = total // page_size  # "
    assert floor_with_comment.translatable == "compute page count"

    # 4. CSS 十六进制色值、C# / PR#42、英文撇号 don't 均不误判
    assert find_comment_start("color: #0f172a;") is None
    assert find_comment_start("Use C# and PR#42 to fix it.") is None
    assert find_comment_start("Don't forget user's settings // check") == (29, "//")

    # 5. 纯代码行原样保留；自然语言句子绝不误判为代码
    for code_line in (
        "def load_settings(path):",
        "    with open(path, encoding='utf-8') as fh:",
        "        data = json.load(fh)",
        "    if timeout <= 0:",
        "        raise ValueError('timeout must be positive')",
        "    return Settings(timeout=timeout)",
        "$ sudo apt install python3-venv",
        "const count = items.length;",
    ):
        assert is_pure_code_line(code_line), code_line
        assert classify_code_or_prose(code_line).kind == "keep", code_line

    for prose_line in (
        "New Window",
        "Open File...",
        "Press Esc to close the window.",
        "The installer downloads the speech model weights, verifies every checksum and starts the service.",
        "Selections larger than the screen are clipped (see docs).",
        "安裝程式會先下載語音模型權重，並逐一核對校驗值。",
    ):
        assert not is_pure_code_line(prose_line), prose_line
        assert classify_code_or_prose(prose_line).kind == "prose", prose_line


def test_split_text_by_token_budget_preserves_separators_and_bounds_tokens():
    # 每词 1 token，预算 8 tokens：按句/词切分并精确还原
    text = "One two three four. Five six seven eight nine. Ten eleven twelve."
    chunks = split_text_by_token_budget(text, lambda s: len(s.split()), max_tokens=6)
    assert len(chunks) >= 3
    for chunk_text, _sep in chunks:
        assert len(chunk_text.split()) <= 6
    assert "".join(c + s for c, s in chunks) == text

    # 单超长无空格串走二分硬切
    long_word = "a" * 50
    hard = split_text_by_token_budget(long_word, lambda s: len(s), max_tokens=12)
    assert all(len(c) <= 12 for c, _s in hard)
    assert "".join(c + s for c, s in hard) == long_word


def test_translate_blocks_and_text_share_nmt_core_with_code_and_long_chunking(tmp_path: Path):
    _create_fake_pair_dir(tmp_path, "en_zh")
    _create_fake_pair_dir(tmp_path, "zh_en")
    stubs: dict[str, _StubBackend] = {}

    def make_backend(pair: str, _pair_dir: Path) -> _StubBackend:
        stub = _StubBackend()
        stubs[pair] = stub
        return stub

    engine = LocalNmtEngine(
        [tmp_path],
        max_source_tokens=10,
        max_decoding_length=256,
        backend_factory=make_backend,
    )

    # 1. 代码块（纯代码行 + 整除行 + 纯注释 + 行尾注释）+ 段落块（含长段自动按 token 预算切块）
    code_lines = [
        OcrTextLine(bbox=(10, 10, 180, 14), text="def load_settings(path):"),
        OcrTextLine(bbox=(38, 30, 160, 14), text="mid = (lo + hi) // 2"),
        OcrTextLine(bbox=(38, 50, 220, 14), text="# read timeout from settings"),
        OcrTextLine(bbox=(38, 70, 320, 14), text="timeout = data.get('timeout', 15)  # seconds before giving up"),
    ]
    long_sentence = (
        "One two three four five six seven eight. "
        "Nine ten eleven twelve thirteen fourteen fifteen sixteen."
    )
    para_lines = [
        OcrTextLine(bbox=(10, 110, 400, 14), text=long_sentence),
        OcrTextLine(bbox=(10, 130, 80, 14), text="---"),
    ]
    blocks = [
        OcrTextBlock(bbox=(10, 10, 350, 74), lines=code_lines, ocr_text="..."),
        OcrTextBlock(bbox=(10, 110, 400, 34), lines=para_lines, ocr_text="..."),
    ]
    done = translate_blocks_nmt(blocks, source_lang="en", target_lang="zh", engine=engine)
    assert "en_zh" in stubs
    assert len(stubs["en_zh"].calls) == 1
    call = stubs["en_zh"].calls[0]
    assert call["max_decoding_length"] == 256
    # 每个发给 NMT 的 chunk 均 <= 10 tokens，且纯代码/纯符号/整除行未送进 NMT
    assert all(len(row) <= 10 for row in call["batch"])
    assert len(call["batch"]) == 4  # 2 条注释 + 长段被切为 2 块

    code_out = done[0].translated_text.split("\n")
    assert code_out[0] == "def load_settings(path):"
    assert code_out[1].strip() == "mid = (lo + hi) // 2"
    assert code_out[2].endswith("# 译:read timeout from settings")
    assert "timeout = data.get('timeout', 15)  # 译:seconds before giving up" in code_out[3]
    assert done[1].translated_text.endswith("\n---")

    # 2. 纯代码 + 纯符号块：0 次 NMT 调用
    pure_blocks = [
        OcrTextBlock(
            bbox=(10, 10, 180, 14),
            lines=[OcrTextLine(bbox=(10, 10, 180, 14), text="if timeout <= 0:")],
            ocr_text="if timeout <= 0:",
        ),
        OcrTextBlock(
            bbox=(10, 30, 60, 14),
            lines=[OcrTextLine(bbox=(10, 30, 60, 14), text="2026-12-28")],
            ocr_text="2026-12-28",
        ),
    ]
    before_calls = len(stubs["en_zh"].calls)
    same = translate_blocks_nmt(pure_blocks, source_lang="en", target_lang="zh", engine=engine)
    assert len(stubs["en_zh"].calls) == before_calls
    assert [b.translated_text for b in same] == ["if timeout <= 0:", "2026-12-28"]

    # 3. translate_text_nmt 共用核心：保留多行、代码行与自动方向判定
    resp = translate_text_nmt(
        TranslateRequest(text="def f():\n    # hello world\n\nOpen settings."),
        engine=engine,
    )
    assert resp.source_lang == "en" and resp.target_lang == "zh" and resp.direction_mode == TranslateDirectionMode.auto
    assert resp.text.splitlines() == [
        "def f():",
        "    # 译:hello world",
        "",
        "译:Open settings.",
    ]


def test_nmt_missing_models_truncation_and_empty_output_fail_loud(tmp_path: Path):
    # 1. 空目录缺模型：显式抛 translate_failed，不下载不回退
    empty_engine = LocalNmtEngine([tmp_path / "no-models"])
    block = OcrTextBlock(
        bbox=(0, 0, 80, 14),
        lines=[OcrTextLine(bbox=(0, 0, 80, 14), text="Open Settings")],
        ocr_text="Open Settings",
    )
    with pytest.raises(LogicError) as missing_err:
        translate_blocks_nmt([block], source_lang="en", target_lang="zh", engine=empty_engine)
    assert missing_err.value.code == ErrorCode.translate_failed
    assert "en_zh" in missing_err.value.message

    # 仅装了 en_zh 时，zh->en 仍显式失败
    _create_fake_pair_dir(tmp_path, "en_zh")
    partial_engine = LocalNmtEngine([tmp_path])
    zh_block = OcrTextBlock(
        bbox=(0, 0, 80, 14),
        lines=[OcrTextLine(bbox=(0, 0, 80, 14), text="打开设置")],
        ocr_text="打开设置",
    )
    with pytest.raises(LogicError) as missing_zh_en:
        translate_blocks_nmt([zh_block], source_lang="zh", target_lang="en", engine=partial_engine)
    assert missing_zh_en.value.code == ErrorCode.translate_failed
    assert "zh_en" in missing_zh_en.value.message

    # 2. 达到 max_decoding_length 截断 → 显式 translate_failed
    trunc_engine = LocalNmtEngine(
        [tmp_path],
        max_decoding_length=32,
        backend_factory=lambda _p, _d: _StubBackend(handler=lambda batch, limit: [["x"] * limit for _ in batch]),
    )
    with pytest.raises(LogicError) as trunc_err:
        translate_blocks_nmt([block], source_lang="en", target_lang="zh", engine=trunc_engine)
    assert trunc_err.value.code == ErrorCode.translate_failed and "截断" in trunc_err.value.message

    # 3. 空译文 → 显式 translate_failed，绝不把原文冒充译文
    empty_out_engine = LocalNmtEngine(
        [tmp_path],
        backend_factory=lambda _p, _d: _StubBackend(handler=lambda batch, _l: [["\u2581"] for _ in batch]),
    )
    with pytest.raises(LogicError) as empty_out:
        translate_blocks_nmt([block], source_lang="en", target_lang="zh", engine=empty_out_engine)
    assert empty_out.value.code == ErrorCode.translate_failed and "空译文" in empty_out.value.message

    # 4. 非法方向 → invalid_request
    with pytest.raises(LogicError) as bad_dir:
        translate_blocks_nmt([block], source_lang="en", target_lang="en", engine=empty_engine)
    assert bad_dir.value.code == ErrorCode.invalid_request


def test_install_nmt_package_sha256_whitelist_no_stanza_and_probe_priority(tmp_path: Path):
    assert [spec.pair for spec in NMT_MODEL_MANIFEST] == ["en_zh", "zh_en"]
    assert NMT_MAX_DECODING_LENGTH == 512
    assert "stanza/resources.json" not in NMT_EXTRACT_WHITELIST

    archive = tmp_path / "translate-en_zh-1_9.argosmodel"
    good_sha = _build_fake_argos_zip(
        archive,
        include_stanza=True,
        extra_entries={"../evil.txt": b"escape", "translate-en_zh-1_9/../../escape2.txt": b"escape2"},
    )

    # 1. SHA256 不匹配拒绝安装
    dest_dir = tmp_path / "data_nmt" / "en_zh"
    with pytest.raises(LogicError) as bad_hash:
        install_nmt_package(archive, dest_dir, expected_sha256="0" * 64)
    assert bad_hash.value.code == ErrorCode.dependency_failed and "SHA256" in bad_hash.value.message
    assert not dest_dir.exists()

    # 2. 合法安装：白名单文件齐全，stanza 与穿越路径彻底跳过
    installed = install_nmt_package(archive, dest_dir, expected_sha256=good_sha)
    assert installed == dest_dir
    for rel in NMT_REQUIRED_FILES:
        assert (dest_dir / rel).is_file()
    assert not (dest_dir / "stanza").exists()
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "escape2.txt").exists()

    # 3. 缺必需文件拒绝安装
    incomplete_zip = tmp_path / "incomplete.argosmodel"
    incomplete_sha = _build_fake_argos_zip(incomplete_zip, omit={"model/model.bin"})
    with pytest.raises(LogicError) as missing_file:
        install_nmt_package(incomplete_zip, tmp_path / "data_nmt" / "broken", expected_sha256=incomplete_sha)
    assert missing_file.value.code == ErrorCode.dependency_failed and "model/model.bin" in missing_file.value.message

    # 4. 多目录优先级探测（用户数据根优先，其次程序根预置目录）
    bundled_root = tmp_path / "bundled_nmt"
    _create_fake_pair_dir(bundled_root, "en_zh")
    _create_fake_pair_dir(bundled_root, "zh_en")

    probe_partial = probe_nmt_models([tmp_path / "data_nmt"])
    assert probe_partial.complete is False and probe_partial.missing_pairs == ("zh_en",)
    cap_missing = probe_nmt_capability([tmp_path / "data_nmt"])
    assert cap_missing.id == "nmt_models" and cap_missing.available is False

    probe_both = probe_nmt_models([tmp_path / "data_nmt", bundled_root])
    assert probe_both.complete is True
    assert probe_both.pair_dirs["en_zh"] == dest_dir  # 用户目录优先
    assert probe_both.pair_dirs["zh_en"] == bundled_root / "zh_en"  # 程序根兜底
    cap_ok = probe_nmt_capability([tmp_path / "data_nmt", bundled_root])
    assert cap_ok.available is True
