"""本地轻量 NMT（`_nmt.py`）逻辑层全分支单测（零外网依赖）：

覆盖 B4 与审查项 R1–R4 全部强约束：
- R1：整除 `//`（`return a // b`、`return a // b  # round down`、`a // b`、`mid = (lo + hi) // 2`、`n //= 2`）绝不误判为行注释；
- R2：含 `->` / `>=` / `<=` 的自然语言（`Use Settings -> Advanced to continue.`、`Find files >= 10 MB`）绝不误判为纯代码，缺模型时必报 `translate_failed`；
- R3：自动方向判定基于真实待翻译文本（`timeout = settings.get('timeout', 15)  # 从设置读取超时` 判为 `zh -> en`），保留首行与各行前导缩进；
- R4：损坏的非空 `sentencepiece.model` / `model/config.json` / `model/shared_vocabulary.json` / `model/model.bin` 在探测期报 `available=False` 且加载/推理统一转为 `LogicError(ErrorCode.translate_failed)`；
- B4：SentencePiece 实际 token 预算切分长段、显式 `max_decoding_length`、截断与空译显式失败、`▁` 清理、SHA256 校验与跳过 `stanza/` 白名单原子解压。
"""
from __future__ import annotations

import hashlib
import io
import json
import struct
import zipfile
from functools import cache
from pathlib import Path

import pytest
import sentencepiece as spm

from _contracts import ErrorCode, LogicError, OcrTextBlock, OcrTextLine, TranslateDirectionMode, TranslateRequest
from _nmt import (
    NMT_EXTRACT_WHITELIST,
    NMT_MAX_DECODING_LENGTH,
    NMT_MODEL_MANIFEST,
    NMT_REQUIRED_FILES,
    LocalNmtEngine,
    _CTranslate2DirectionBackend,
    classify_code_or_prose,
    decode_nmt_tokens,
    extract_translatable_segments_text,
    find_comment_start,
    install_nmt_package,
    is_pure_code_line,
    normalize_identifier_for_nmt,
    probe_nmt_capability,
    probe_nmt_models,
    split_text_by_token_budget,
    translate_blocks_nmt,
    translate_text_nmt,
    validate_nmt_pair_dir,
)


@cache
def _valid_sp_model_bytes() -> bytes:
    """进程内纯内存一次性训练极小真实 SentencePiece ModelProto（~2 KB），零临时文件、零外网、真解析。"""
    buf = io.BytesIO()
    spm.SentencePieceTrainer.Train(
        sentence_iterator=iter(["hello world", "open settings", "read timeout"]),
        model_writer=buf,
        vocab_size=21,
        model_type="unigram",
        character_coverage=1.0,
        minloglevel=2,
    )
    return buf.getvalue()


def _valid_ct2_header_bytes() -> bytes:
    """构造满足 CTranslate2 v6 规范头部的轻量二进制样本（binary_version=6, spec='TransformerSpec', rev=7, vars=0）。"""
    spec = b"TransformerSpec\x00"
    return (
        struct.pack("<I", 6)
        + struct.pack("<H", len(spec))
        + spec
        + struct.pack("<II", 7, 0)
    )


def _valid_pair_file_contents() -> dict[str, bytes]:
    return {
        "sentencepiece.model": _valid_sp_model_bytes(),
        "model/model.bin": _valid_ct2_header_bytes(),
        "model/config.json": json.dumps({"add_source_eos": True, "eos_token": "</s>"}).encode("utf-8"),
        "model/shared_vocabulary.json": json.dumps(["<unk>", "<s>", "</s>", "\u2581hello"]).encode("utf-8"),
        "metadata.json": json.dumps({"from_code": "en", "to_code": "zh"}).encode("utf-8"),
        "README.md": b"# OPUS-MT CC-BY 4.0\n",
    }


def _create_fake_pair_dir(base: Path, pair: str) -> Path:
    pair_dir = base / pair
    (pair_dir / "model").mkdir(parents=True, exist_ok=True)
    contents = _valid_pair_file_contents()
    for rel in NMT_REQUIRED_FILES:
        target = pair_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(contents[rel])
    return pair_dir


def _build_fake_argos_zip(
    zip_path: Path,
    *,
    prefix: str = "translate-en_zh-1_9",
    include_stanza: bool = True,
    omit: set[str] | None = None,
    overrides: dict[str, bytes] | None = None,
    extra_entries: dict[str, bytes] | None = None,
) -> str:
    omit = omit or set()
    contents = {**_valid_pair_file_contents(), **(overrides or {})}
    with zipfile.ZipFile(zip_path, "w") as zf:
        for rel in (*NMT_REQUIRED_FILES, "metadata.json", "README.md"):
            if rel in omit:
                continue
            zf.writestr(f"{prefix}/{rel}", contents[rel])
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


def test_lexical_code_comment_splitter_handles_r1_floor_div_r2_prose_symbols_quotes_and_urls():
    # 1. 引号内的 # 与 // 不是注释
    assert find_comment_start("msg = '# not a comment'") is None
    assert find_comment_start('url = "https://example.com/a//b#frag"') is None
    assert find_comment_start("tpl = `foo // bar # baz`") is None
    assert find_comment_start("msg = '# fake'  # real comment") == (16, "#")
    assert find_comment_start('const u = "https://a.test"; // real js comment') == (28, "//")

    # 2. URL 裸出现不被误切为 // 注释
    assert find_comment_start("Visit https://example.com/docs for help") is None
    assert classify_code_or_prose("Visit https://example.com/docs for help").kind == "prose"

    # 3. R1：全部整除形式（含 return a // b、独立 a // b、带 # 行尾注释、if n // 2 > 0:）绝不误切为 // 注释
    for expr in (
        "a // b",
        "return a // b",
        "yield total // count",
        "assert n // 2 == 3",
        "if n // 2 > 0:",
        "mid = (lo + hi) // 2",
        "pages = (total + size - 1) // size",
        "q = a // b + 1",
        "n //= 2",
        "ratio = count // len(items)",
    ):
        assert find_comment_start(expr) is None, expr
        assert is_pure_code_line(expr), expr
        assert classify_code_or_prose(expr).kind == "keep", expr

    ret_comment = classify_code_or_prose("return a // b  # round down")
    assert ret_comment.kind == "comment"
    assert ret_comment.prefix == "return a // b  # "
    assert ret_comment.translatable == "round down"

    expr_comment = classify_code_or_prose("a // b  # integer quotient")
    assert expr_comment.kind == "comment"
    assert expr_comment.prefix == "a // b  # "
    assert expr_comment.translatable == "integer quotient"

    floor_with_comment = classify_code_or_prose("q = total // page_size  # compute page count")
    assert floor_with_comment.kind == "comment"
    assert floor_with_comment.prefix == "q = total // page_size  # "
    assert floor_with_comment.translatable == "compute page count"

    # 真正的 C/JS // 注释仍准确识别
    assert find_comment_start("// pure js comment") == (0, "//")
    assert find_comment_start("const x = 1; // init") == (13, "//")
    assert find_comment_start("timeout = data.get('timeout', 15) // seconds before giving up") == (34, "//")
    assert find_comment_start("Don't forget user's settings // check") == (29, "//")

    # 4. CSS 色值、C# / PR#42
    assert find_comment_start("color: #0f172a;") is None
    assert find_comment_start("Use C# and PR#42 to fix it.") is None

    # 5. 纯代码行原样保留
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

    # 6. R2：含 -> / >= / <= 等符号的自然语言句子绝不误判为纯代码
    for prose_line in (
        "Use Settings -> Advanced to continue.",
        "Find files >= 10 MB",
        "Click File -> Open -> Recent",
        "Requires Python >= 3.12 and RAM <= 64 GB.",
        "New Window",
        "Open File...",
        "Press Esc to close the window.",
        "The installer downloads the speech model weights, verifies every checksum and starts the service.",
        "Selections larger than the screen are clipped (see docs).",
        "安裝程式會先下載語音模型權重，並逐一核對校驗值。",
    ):
        assert not is_pure_code_line(prose_line), prose_line
        assert classify_code_or_prose(prose_line).kind == "prose", prose_line


def test_r2_prose_with_arrows_or_comparisons_requires_nmt_model_and_never_returns_source_ok(tmp_path: Path):
    """R2 回归：缺模型时对含 `->` / `>=` 的自然语言必须显式报 translate_failed，严禁误判纯代码返回原文成功。"""
    empty_engine = LocalNmtEngine([tmp_path / "missing"])
    for text in ("Use Settings -> Advanced to continue.", "Find files >= 10 MB"):
        with pytest.raises(LogicError) as err:
            translate_text_nmt(TranslateRequest(text=text), engine=empty_engine)
        assert err.value.code == ErrorCode.translate_failed, text


def test_r3_auto_direction_uses_translatable_comment_and_preserves_first_line_indent(tmp_path: Path):
    """R3 回归：代码带中文注释自动判向为 zh -> en（不受英文代码干扰），且严格保留首行及各行前导缩进。"""
    _create_fake_pair_dir(tmp_path, "en_zh")
    _create_fake_pair_dir(tmp_path, "zh_en")
    used_pairs: list[str] = []

    def make_backend(pair: str, _pair_dir: Path) -> _StubBackend:
        used_pairs.append(pair)
        return _StubBackend(
            handler=lambda batch, _l: [["\u2581Read", "\u2581timeout", "\u2581from", "\u2581settings"] for _ in batch]
        )

    engine = LocalNmtEngine([tmp_path], backend_factory=make_backend)
    src = "    timeout = settings.get('timeout', 15)  # 从设置读取超时"
    assert extract_translatable_segments_text([src]) == "从设置读取超时"

    resp = translate_text_nmt(TranslateRequest(text=src), engine=engine)
    assert used_pairs == ["zh_en"]
    assert resp.source_lang == "zh" and resp.target_lang == "en" and resp.direction_mode == TranslateDirectionMode.auto
    assert resp.text == "    timeout = settings.get('timeout', 15)  # Read timeout from settings"

    # 首行带缩进的自然语言行同样保留前导缩进
    en_engine = LocalNmtEngine(
        [tmp_path],
        backend_factory=lambda _p, _d: _StubBackend(handler=lambda batch, _l: [["\u2581打开设置"] for _ in batch]),
    )
    indented_prose = "    Open settings\n        Save changes"
    prose_resp = translate_text_nmt(TranslateRequest(text=indented_prose), engine=en_engine)
    assert prose_resp.text == "    打开设置\n        打开设置"


def test_split_text_by_token_budget_preserves_separators_and_bounds_tokens():
    text = "One two three four. Five six seven eight nine. Ten eleven twelve."
    chunks = split_text_by_token_budget(text, lambda s: len(s.split()), max_tokens=6)
    assert len(chunks) >= 3
    for chunk_text, _sep in chunks:
        assert len(chunk_text.split()) <= 6
    assert "".join(c + s for c, s in chunks) == text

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

    code_lines = [
        OcrTextLine(bbox=(10, 10, 180, 14), text="def load_settings(path):"),
        OcrTextLine(bbox=(38, 30, 160, 14), text="return a // b  # round down"),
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
    assert all(len(row) <= 10 for row in call["batch"])
    assert len(call["batch"]) == 5  # 3 条注释 + 长段被切为 2 块

    code_out = done[0].translated_text.split("\n")
    assert code_out[0] == "def load_settings(path):"
    assert code_out[1].strip() == "return a // b  # 译:round down"
    assert code_out[2].endswith("# 译:read timeout from settings")
    assert "timeout = data.get('timeout', 15)  # 译:seconds before giving up" in code_out[3]
    assert done[1].translated_text.endswith("\n---")

    # 纯代码 + 纯符号块：0 次 NMT 调用
    pure_blocks = [
        OcrTextBlock(
            bbox=(10, 10, 180, 14),
            lines=[OcrTextLine(bbox=(10, 10, 180, 14), text="return a // b")],
            ocr_text="return a // b",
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
    assert [b.translated_text for b in same] == ["return a // b", "2026-12-28"]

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


def test_r4_corrupt_models_detected_in_probe_and_converted_to_logic_error(tmp_path: Path):
    """R4 回归：损坏的非空 sentencepiece.model / config.json / shared_vocabulary.json / model.bin 均必须判为不可用且转 LogicError。"""
    # 1. 构造完整合法双包确认基线为 available=True
    base = tmp_path / "models"
    en_zh_dir = _create_fake_pair_dir(base, "en_zh")
    _create_fake_pair_dir(base, "zh_en")
    assert validate_nmt_pair_dir(en_zh_dir) is None
    assert probe_nmt_models([base]).complete is True
    assert probe_nmt_capability([base]).available is True

    # 2. 破坏 sentencepiece.model（非空垃圾字节）→ 探针 available=False，且真 _CTranslate2DirectionBackend 抛 LogicError(translate_failed) 而非 RuntimeError
    orig_sp = (en_zh_dir / "sentencepiece.model").read_bytes()
    (en_zh_dir / "sentencepiece.model").write_bytes(b"corrupt-non-empty-proto")
    probe_bad_sp = probe_nmt_models([base])
    assert probe_bad_sp.complete is False and "en_zh" in probe_bad_sp.corrupt_pairs
    assert "sentencepiece.model" in probe_bad_sp.corrupt_pairs["en_zh"]
    cap_bad_sp = probe_nmt_capability([base])
    assert cap_bad_sp.available is False and "sentencepiece.model" in (cap_bad_sp.detail or "")

    with pytest.raises(LogicError) as sp_err:
        _CTranslate2DirectionBackend(en_zh_dir, intra_threads=1)
    assert sp_err.value.code == ErrorCode.translate_failed and "SentencePiece" in sp_err.value.message

    # 通过 LocalNmtEngine 调用同样报 LogicError(translate_failed) 并指出损坏原因
    block = OcrTextBlock(
        bbox=(0, 0, 80, 14),
        lines=[OcrTextLine(bbox=(0, 0, 80, 14), text="Open Settings")],
        ocr_text="Open Settings",
    )
    with pytest.raises(LogicError) as eng_sp_err:
        translate_blocks_nmt([block], source_lang="en", target_lang="zh", engine=LocalNmtEngine([base]))
    assert eng_sp_err.value.code == ErrorCode.translate_failed and "损坏" in eng_sp_err.value.message
    (en_zh_dir / "sentencepiece.model").write_bytes(orig_sp)

    # 3. 破坏 model/config.json（非法 JSON 与非对象根节点）
    orig_cfg = (en_zh_dir / "model" / "config.json").read_bytes()
    (en_zh_dir / "model" / "config.json").write_text("{broken json", encoding="utf-8")
    assert probe_nmt_capability([base]).available is False
    assert "config.json" in (validate_nmt_pair_dir(en_zh_dir) or "")
    (en_zh_dir / "model" / "config.json").write_text("[]", encoding="utf-8")
    assert probe_nmt_capability([base]).available is False
    (en_zh_dir / "model" / "config.json").write_bytes(orig_cfg)

    # 4. 破坏 model/shared_vocabulary.json
    orig_vocab = (en_zh_dir / "model" / "shared_vocabulary.json").read_bytes()
    (en_zh_dir / "model" / "shared_vocabulary.json").write_text("{}", encoding="utf-8")
    assert probe_nmt_capability([base]).available is False
    assert "shared_vocabulary.json" in (validate_nmt_pair_dir(en_zh_dir) or "")
    (en_zh_dir / "model" / "shared_vocabulary.json").write_bytes(orig_vocab)

    # 5. 破坏 model/model.bin（非法二进制头）→ 探针 available=False 且真 _CTranslate2DirectionBackend 抛 LogicError(translate_failed)
    (en_zh_dir / "model" / "model.bin").write_bytes(b"not-a-ctranslate2-model-binary")
    assert probe_nmt_capability([base]).available is False
    assert "model.bin" in (validate_nmt_pair_dir(en_zh_dir) or "")
    with pytest.raises(LogicError) as bin_err:
        _CTranslate2DirectionBackend(en_zh_dir, intra_threads=1)
    assert bin_err.value.code == ErrorCode.translate_failed and "CTranslate2" in bin_err.value.message


def test_nmt_missing_models_truncation_and_empty_output_fail_loud(tmp_path: Path):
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

    trunc_engine = LocalNmtEngine(
        [tmp_path],
        max_decoding_length=32,
        backend_factory=lambda _p, _d: _StubBackend(handler=lambda batch, limit: [["x"] * limit for _ in batch]),
    )
    with pytest.raises(LogicError) as trunc_err:
        translate_blocks_nmt([block], source_lang="en", target_lang="zh", engine=trunc_engine)
    assert trunc_err.value.code == ErrorCode.translate_failed and "截断" in trunc_err.value.message

    empty_out_engine = LocalNmtEngine(
        [tmp_path],
        backend_factory=lambda _p, _d: _StubBackend(handler=lambda batch, _l: [["\u2581"] for _ in batch]),
    )
    with pytest.raises(LogicError) as empty_out:
        translate_blocks_nmt([block], source_lang="en", target_lang="zh", engine=empty_out_engine)
    assert empty_out.value.code == ErrorCode.translate_failed and "空译文" in empty_out.value.message

    with pytest.raises(LogicError) as bad_dir:
        translate_blocks_nmt([block], source_lang="en", target_lang="en", engine=empty_engine)
    assert bad_dir.value.code == ErrorCode.invalid_request


def test_install_nmt_package_sha256_whitelist_no_stanza_corrupt_reject_and_probe_priority(tmp_path: Path):
    assert [spec.pair for spec in NMT_MODEL_MANIFEST] == ["en_zh", "zh_en"]
    assert NMT_MAX_DECODING_LENGTH == 512
    assert "stanza/resources.json" not in NMT_EXTRACT_WHITELIST

    archive = tmp_path / "translate-en_zh-1_9.argosmodel"
    good_sha = _build_fake_argos_zip(
        archive,
        include_stanza=True,
        extra_entries={"../evil.txt": b"escape", "translate-en_zh-1_9/../../escape2.txt": b"escape2"},
    )

    dest_dir = tmp_path / "data_nmt" / "en_zh"
    with pytest.raises(LogicError) as bad_hash:
        install_nmt_package(archive, dest_dir, expected_sha256="0" * 64)
    assert bad_hash.value.code == ErrorCode.dependency_failed and "SHA256" in bad_hash.value.message
    assert not dest_dir.exists()

    installed = install_nmt_package(archive, dest_dir, expected_sha256=good_sha)
    assert installed == dest_dir
    for rel in NMT_REQUIRED_FILES:
        assert (dest_dir / rel).is_file()
    assert not (dest_dir / "stanza").exists()
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "escape2.txt").exists()

    # 缺必需文件拒绝安装
    incomplete_zip = tmp_path / "incomplete.argosmodel"
    incomplete_sha = _build_fake_argos_zip(incomplete_zip, omit={"model/model.bin"})
    with pytest.raises(LogicError) as missing_file:
        install_nmt_package(incomplete_zip, tmp_path / "data_nmt" / "broken", expected_sha256=incomplete_sha)
    assert missing_file.value.code == ErrorCode.dependency_failed and "model/model.bin" in missing_file.value.message

    # 包内 sentencepiece.model 损坏同样在安装阶段拦截，绝不落盘到目标目录
    corrupt_zip = tmp_path / "corrupt-sp.argosmodel"
    corrupt_sha = _build_fake_argos_zip(corrupt_zip, overrides={"sentencepiece.model": b"garbage-proto"})
    corrupt_dest = tmp_path / "data_nmt" / "corrupt_target"
    with pytest.raises(LogicError) as corrupt_install:
        install_nmt_package(corrupt_zip, corrupt_dest, expected_sha256=corrupt_sha)
    assert corrupt_install.value.code == ErrorCode.dependency_failed
    assert "sentencepiece.model" in corrupt_install.value.message
    assert not corrupt_dest.exists()

    # 多目录优先级探测（用户数据根优先，其次程序根预置目录）
    bundled_root = tmp_path / "bundled_nmt"
    _create_fake_pair_dir(bundled_root, "en_zh")
    _create_fake_pair_dir(bundled_root, "zh_en")

    probe_partial = probe_nmt_models([tmp_path / "data_nmt"])
    assert probe_partial.complete is False and probe_partial.missing_pairs == ("zh_en",)
    cap_missing = probe_nmt_capability([tmp_path / "data_nmt"])
    assert cap_missing.id == "nmt_models" and cap_missing.available is False

    probe_both = probe_nmt_models([tmp_path / "data_nmt", bundled_root])
    assert probe_both.complete is True
    assert probe_both.pair_dirs["en_zh"] == dest_dir
    assert probe_both.pair_dirs["zh_en"] == bundled_root / "zh_en"
    cap_ok = probe_nmt_capability([tmp_path / "data_nmt", bundled_root])
    assert cap_ok.available is True


def test_hyphenated_slash_ui_terms_acronyms_identifier_normalization_and_sentence_split(tmp_path: Path):
    """回归：连字符/斜杠/破折号界面项与小写自然语言不被误杀为代码；版本号与技术短缩写原样保留；按句拆翻。"""
    # 1. 连字符、斜杠、破折号及小写自然语言全部进入 prose 翻译（不再被当成减法/除法/代码关键字跳过）
    for ui_item in (
        "iphone-control",
        "lithium-trace",
        "supervisor-agents",
        "ppBrowser",
        "auto-save",
        "read-only",
        "Settings - General",
        "Home / Settings",
        "Yes/No",
        "On/Off",
        "return home",
        "class schedule",
        "import settings from disk",
        "YES",
        "SAVE",
    ):
        assert not is_pure_code_line(ui_item), ui_item
        assert classify_code_or_prose(ui_item).kind == "prose", ui_item

    # 2. 版本号与常见技术短缩写原样保留防 NMT 幻觉
    for keep_token in ("v3.5.1", "V2.0.0-rc1", "OK", "AI", "PDF", "CPU", "GPU", "USB-C", "HTTPS", "+"):
        assert classify_code_or_prose(keep_token).kind == "keep", keep_token

    # 3. 单条英文粘连标识符插空格拆词；普通多词句子与中文保持原样
    assert normalize_identifier_for_nmt("supervisor-agents", source_lang="en") == "supervisor agents"
    assert normalize_identifier_for_nmt("ppBrowser", source_lang="en") == "pp Browser"
    assert normalize_identifier_for_nmt("open_file_dialog", source_lang="en") == "open file dialog"
    assert normalize_identifier_for_nmt("Settings - General", source_lang="en") == "Settings - General"
    assert normalize_identifier_for_nmt("supervisor-agents", source_lang="zh") == "supervisor-agents"

    # 4. 长短多句按句号/问号/感叹号拆句同批并行翻译，并在中文相邻句末标点间不留多余空格
    _create_fake_pair_dir(tmp_path, "en_zh")
    seen_batches: list[list[str]] = []

    def handler(batch: list[list[str]], _max_len: int) -> list[list[str]]:
        texts = ["".join(row).replace("\u2581", " ").strip() for row in batch]
        seen_batches.append(texts)
        mapping = {
            "iphone control": ["\u2581iphone", "\u2581控制器"],
            "pp Browser": ["\u2581pp", "\u2581浏览器"],
            "First sentence.": ["\u2581第一句", "。"],
            "Second sentence!": ["\u2581第二句", "！"],
        }
        return [mapping.get(t, [f"\u2581译:{t}"]) for t in texts]

    engine = LocalNmtEngine([tmp_path], backend_factory=lambda _p, _d: _StubBackend(handler=handler))
    out, chunks = engine.translate_items(
        ["iphone-control", "ppBrowser", "v3.5.1", "OK", "First sentence. Second sentence!"],
        source_lang="en",
        target_lang="zh",
        single_line=True,
    )
    assert seen_batches == [["iphone control", "pp Browser", "First sentence.", "Second sentence!"]]
    assert chunks == 4
    assert out == ["iphone 控制器", "pp 浏览器", "v3.5.1", "OK", "第一句。第二句！"]

