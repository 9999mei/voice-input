"""本地轻量离线 NMT（CTranslate2 INT8 + SentencePiece，直读官方 Argos en_zh / zh_en 模型包）。

- 与 Ollama `qwen3.5:4b` 完全解耦，专供截屏原位翻译（`/api/v1/ocr-inplace`）与图片翻译（`/api/v1/ocr-translate`）；
- 已实证 `translate-zt_en-1_9.argosmodel` 与 `translate-zh_en-1_9.argosmodel` 推理权重逐字节相同，仅需 `en_zh` + `zh_en` 两包；
- 推理期严禁隐式下载、严禁回退 Ollama、严禁把原文冒充译文；缺模型显式抛 `LogicError(ErrorCode.translate_failed, ...)`；
- 按 SentencePiece 实际 token 预算（默认 ≤180 tokens）切分长段并显式设 `max_decoding_length=512`，校验截断与空译；
- 解码固定使用 `"".join(hyp).replace("\u2581", " ").strip()`（规避源语言 `sentencepiece.model` 解码目标子词残留 `▁`），中文经 `clean_cjk_spaces`；
- 词法级代码/注释分流器：跳过引号内 `#`/`//`、跳过 URL `scheme://`、区分 Python `a // b` 整除运算与注释，纯代码原样、注释仅译注释。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import threading
import uuid
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from _contracts import (
    DEFAULT_TRANSLATE_LANG_PAIR,
    ErrorCode,
    LogicError,
    OcrTextBlock,
    SetupCapability,
    TranslateRequest,
    TranslateResponse,
    validate_direction_override,
)
from _ocr_text import block_segments, block_translated_text, clean_cjk_spaces
from _translate import has_translatable_language, resolve_translation_direction

NMT_MAX_SOURCE_TOKENS = 180
NMT_MAX_DECODING_LENGTH = 512
NMT_DEFAULT_BEAM_SIZE = 2
NMT_DEFAULT_MAX_BATCH_SIZE = 32
NMT_DEFAULT_MAX_INTRA_THREADS = 4

NMT_REQUIRED_FILES: tuple[str, ...] = (
    "sentencepiece.model",
    "model/model.bin",
    "model/config.json",
    "model/shared_vocabulary.json",
)
NMT_OPTIONAL_META_FILES: tuple[str, ...] = (
    "metadata.json",
    "README.md",
)
NMT_EXTRACT_WHITELIST: frozenset[str] = frozenset((*NMT_REQUIRED_FILES, *NMT_OPTIONAL_META_FILES))


@dataclass(frozen=True)
class NmtModelSpec:
    """官方 Argos 单向翻译模型包规格（固定 SHA256，剔除未使用的 `stanza/` 目录）。"""

    pair: str
    from_code: str
    to_code: str
    filename: str
    url: str
    sha256: str
    approx_bytes: int


NMT_MODEL_MANIFEST: tuple[NmtModelSpec, ...] = (
    NmtModelSpec(
        pair="en_zh",
        from_code="en",
        to_code="zh",
        filename="translate-en_zh-1_9.argosmodel",
        url="https://argos-net.com/v1/translate-en_zh-1_9.argosmodel",
        sha256="433e7c4f034d87fbe2353161e05f18646d7999452f801a4e1f0378522b9850ab",
        approx_bytes=70_743_021,
    ),
    NmtModelSpec(
        pair="zh_en",
        from_code="zh",
        to_code="en",
        filename="translate-zh_en-1_9.argosmodel",
        url="https://argos-net.com/v1/translate-zh_en-1_9.argosmodel",
        sha256="62e7af5a3a48b530e47b7b3e5c78c2de79073ecd815750d2bf3ab35b4a67da2d",
        approx_bytes=74_481_402,
    ),
)
NMT_SPECS_BY_PAIR: dict[str, NmtModelSpec] = {spec.pair: spec for spec in NMT_MODEL_MANIFEST}


@dataclass(frozen=True)
class NmtModelsProbe:
    """本地 NMT 模型目录只读探测事实。"""

    complete: bool
    pair_dirs: dict[str, Path]
    missing_pairs: tuple[str, ...]
    bytes_on_disk: int
    corrupt_pairs: dict[str, str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.corrupt_pairs is None:
            object.__setattr__(self, "corrupt_pairs", {})


_SP_VALIDATE_LOCK = threading.Lock()
_SP_VALIDATE_CACHE: dict[tuple[str, int, int], str | None] = {}
_CT2_MAX_BINARY_VERSION = 6
_CT2_MAX_SPEC_NAME_LEN = 128


def _dir_bytes(root: Path) -> int:
    total = 0
    for item in root.rglob("*"):
        if item.is_file() and not item.is_symlink():
            total += item.stat().st_size
    return total


def _validate_ct2_model_bin_header(path: Path) -> str | None:
    """轻量校验 CTranslate2 `model.bin` 二进制文件头（version ∈ [1..6] + 合法 spec 名 + revision/vars 槽位）。"""
    try:
        with path.open("rb") as fh:
            head = fh.read(256)
    except OSError as exc:
        return f"model/model.bin 无法读取：{exc}"
    if len(head) < 16:
        return "model/model.bin 文件过短（已截断或损坏）"
    binary_version = struct.unpack_from("<I", head, 0)[0]
    if not (1 <= binary_version <= _CT2_MAX_BINARY_VERSION):
        return f"model/model.bin 文件头非法（binary_version={binary_version}）"
    spec_len = struct.unpack_from("<H", head, 4)[0]
    if spec_len < 2 or spec_len > _CT2_MAX_SPEC_NAME_LEN or 6 + spec_len + 8 > len(head):
        return f"model/model.bin 模型规格头损坏（spec_len={spec_len}）"
    spec_raw = head[6 : 6 + spec_len]
    if spec_raw[-1] != 0:
        return "model/model.bin 模型规格名缺少结束符"
    try:
        spec_name = spec_raw[:-1].decode("ascii")
    except UnicodeDecodeError:
        return "model/model.bin 模型规格名非合法 ASCII"
    if not spec_name or not all(32 <= ord(ch) <= 126 for ch in spec_name):
        return "model/model.bin 模型规格名非法"
    return None


def _validate_sentencepiece_model(path: Path) -> str | None:
    """校验 `sentencepiece.model` 可被 SentencePieceProcessor 解析，按 `(path, mtime_ns, size)` 轻量缓存。"""
    try:
        st = path.stat()
    except OSError as exc:
        return f"sentencepiece.model 无法读取：{exc}"
    if st.st_size <= 0:
        return "sentencepiece.model 为空文件"
    cache_key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _SP_VALIDATE_LOCK:
        if cache_key in _SP_VALIDATE_CACHE:
            return _SP_VALIDATE_CACHE[cache_key]
    try:
        import sentencepiece as spm
    except ImportError as exc:
        return f"缺少 sentencepiece 依赖：{exc}"
    err: str | None = None
    try:
        proc = spm.SentencePieceProcessor()
        loaded = proc.Load(str(path))
        if not loaded:
            err = "sentencepiece.model 加载返回失败"
    except Exception as exc:
        err = f"sentencepiece.model 损坏或无法解析：{exc}"
    with _SP_VALIDATE_LOCK:
        if len(_SP_VALIDATE_CACHE) > 64:
            _SP_VALIDATE_CACHE.clear()
        _SP_VALIDATE_CACHE[cache_key] = err
    return err


def validate_nmt_pair_dir(pair_dir: Path) -> str | None:
    """校验单个方向模型目录完整性与结构可读性；合法返回 None，缺失或损坏返回中文原因。"""
    if not pair_dir.is_dir():
        return "模型目录不存在"
    missing = [
        rel
        for rel in NMT_REQUIRED_FILES
        if not (pair_dir / rel).is_file() or (pair_dir / rel).stat().st_size <= 0
    ]
    if missing:
        return f"缺少或为空：{', '.join(missing)}"

    # 1. model/config.json 必须是合法 JSON 对象
    try:
        cfg_raw = json.loads((pair_dir / "model" / "config.json").read_text(encoding="utf-8"))
        if not isinstance(cfg_raw, dict):
            return "model/config.json 损坏（根节点不是 JSON 对象）"
    except (OSError, ValueError) as exc:
        return f"model/config.json 损坏（非合法 JSON）：{exc}"

    # 2. model/shared_vocabulary.json 必须是非空 JSON 列表
    try:
        vocab_raw = json.loads((pair_dir / "model" / "shared_vocabulary.json").read_text(encoding="utf-8"))
        if not isinstance(vocab_raw, list) or not vocab_raw:
            return "model/shared_vocabulary.json 损坏（词表为空或格式错误）"
    except (OSError, ValueError) as exc:
        return f"model/shared_vocabulary.json 损坏（非合法 JSON）：{exc}"

    # 3. model/model.bin 二进制头校验
    bin_err = _validate_ct2_model_bin_header(pair_dir / "model" / "model.bin")
    if bin_err is not None:
        return bin_err

    # 4. sentencepiece.model 原生 ModelProto 解析校验
    sp_err = _validate_sentencepiece_model(pair_dir / "sentencepiece.model")
    if sp_err is not None:
        return sp_err
    return None


def is_nmt_pair_complete(pair_dir: Path) -> bool:
    """单个方向模型目录是否完整且结构可读（JSON/二进制头/SentencePiece 均校验通过）。"""
    return validate_nmt_pair_dir(pair_dir) is None


def probe_nmt_models(search_dirs: Sequence[Path]) -> NmtModelsProbe:
    """按优先顺序扫描候选目录（如 `[paths.nmt_models_dir, paths.bundled_nmt_models_dir]`），返回就绪与损坏事实。"""
    pair_dirs: dict[str, Path] = {}
    missing: list[str] = []
    corrupt: dict[str, str] = {}
    total_bytes = 0
    for spec in NMT_MODEL_MANIFEST:
        found: Path | None = None
        first_corrupt: str | None = None
        for base in search_dirs:
            candidate = Path(base) / spec.pair
            if not candidate.exists():
                continue
            err = validate_nmt_pair_dir(candidate)
            if err is None:
                found = candidate
                break
            if first_corrupt is None:
                first_corrupt = err
        if found is not None:
            pair_dirs[spec.pair] = found
            total_bytes += _dir_bytes(found)
        else:
            missing.append(spec.pair)
            if first_corrupt is not None:
                corrupt[spec.pair] = first_corrupt
    return NmtModelsProbe(
        complete=not missing,
        pair_dirs=pair_dirs,
        missing_pairs=tuple(missing),
        bytes_on_disk=total_bytes,
        corrupt_pairs=corrupt,
    )


def probe_nmt_capability(search_dirs: Sequence[Path]) -> SetupCapability:
    """返回设置页只读能力项：本地截屏翻译模型（Argos NMT），缺失或损坏均明确报 available=False。"""
    label = "本地截屏翻译模型 (NMT)"
    probe = probe_nmt_models(search_dirs)
    if probe.complete:
        return SetupCapability(
            id="nmt_models",
            label=label,
            available=True,
            required=False,
            detail="en_zh / zh_en 模型就绪",
        )
    parts: list[str] = []
    for pair in probe.missing_pairs:
        reason = probe.corrupt_pairs.get(pair)
        parts.append(f"{pair}（{reason}）" if reason else f"{pair}（未安装）")
    return SetupCapability(
        id="nmt_models",
        label=label,
        available=False,
        required=False,
        detail="本地截屏翻译模型不可用：" + "；".join(parts) + "（可在设置页重新下载）",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_relpath(raw_name: str) -> str | None:
    """从 zip 成员路径剥离顶层单目录前缀，拒绝绝对路径与 `..` 穿越，仅放行白名单文件。"""
    normalized = raw_name.replace("\\", "/").lstrip("/")
    if not normalized or normalized.endswith("/"):
        return None
    parts = [part for part in normalized.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts):
        return None
    # Argos 官方包顶层为 translate-en_zh-1_9/，剥离单层前缀后核对白名单；也兼容无顶层目录打包
    rel = "/".join(parts[1:]) if len(parts) >= 2 and "/".join(parts[1:]) in NMT_EXTRACT_WHITELIST else "/".join(parts)
    if rel not in NMT_EXTRACT_WHITELIST:
        return None
    return rel


def install_nmt_package(
    zip_path: Path,
    dest_pair_dir: Path,
    *,
    expected_sha256: str,
) -> Path:
    """校验 `.argosmodel` SHA256 并按白名单（跳过 `stanza/`）原子解压安装到 `dest_pair_dir`。"""
    archive = Path(zip_path)
    if not archive.is_file():
        raise LogicError(ErrorCode.dependency_failed, f"NMT 模型包不存在: {archive}")
    expected = expected_sha256.strip().lower()
    actual = _sha256_file(archive)
    if actual != expected:
        raise LogicError(
            ErrorCode.dependency_failed,
            f"NMT 模型包 {archive.name} SHA256 校验失败（期望 {expected[:12]}…，实际 {actual[:12]}…）",
            details={"expected": expected, "actual": actual},
        )

    dest = Path(dest_pair_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = dest.parent / f".ovi-nmt-{dest.name}.staging-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    backup = dest.parent / f".ovi-nmt-{dest.name}.old-{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        staging.mkdir(parents=True, exist_ok=True)
        try:
            with zipfile.ZipFile(archive) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = _safe_member_relpath(info.filename)
                    if rel is None:
                        continue
                    target = (staging / rel).resolve()
                    if not target.is_relative_to(staging.resolve()):
                        raise LogicError(ErrorCode.dependency_failed, f"NMT 模型包存在非法路径: {info.filename!r}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info, "r") as src_fh, target.open("wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh)
        except zipfile.BadZipFile as exc:
            raise LogicError(ErrorCode.dependency_failed, f"NMT 模型包损坏（不是合法 ZIP）: {exc}") from exc

        validation_err = validate_nmt_pair_dir(staging)
        if validation_err is not None:
            raise LogicError(
                ErrorCode.dependency_failed,
                f"NMT 模型包校验不通过：{validation_err}",
                details={"reason": validation_err},
            )

        if dest.exists():
            os.replace(dest, backup)
        try:
            os.replace(staging, dest)
        except OSError:
            if backup.exists() and not dest.exists():
                os.replace(backup, dest)
            raise
        if backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
        return dest
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# 词法级代码 / 注释分流器（B4）
# ---------------------------------------------------------------------------

_CSS_HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{3,8}(?:$|[\s,;)\]}'\"])")
_FLOOR_DIV_LHS_RE = re.compile(r"(?:[A-Za-z_]\w*|\d+(?:\.\d+)?|[)\]])$")
_FLOOR_DIV_LHS_KEYWORD_RE = re.compile(
    r"^\s*(?:return|yield|assert|if|elif|while|for|in|and|or|not|raise|lambda|print)\b"
)
_FLOOR_DIV_RHS_RE = re.compile(
    r"^[+-]?\s*(?:"
    r"\d+(?:\.\d+)?"
    r"|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\([^()]*\)|\[[^\[\]]*\])?"
    r"|\([^()]+\)"
    r")(?:\s*(?:[-+*/%&|^<>]=?|==|!=|//)\s*(?:\d+(?:\.\d+)?|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*(?:\([^()]*\)|\[[^\[\]]*\])?|\([^()]+\)))*"
    r"\s*(?:[:;,)\]}]\s*)?(?:#.*)?$"
)

# 纯代码行语法特征：只拦确定性代码语法，绝不把 `-` / `/` / `->` / `>=` / `<=` 界面词与自然语言误判为代码
_CODE_KEYWORD_START_RE = re.compile(
    r"^\s*(?:"
    r"(?:async\s+)?def\s+[A-Za-z_]\w*\s*\("
    r"|class\s+[A-Za-z_]\w*\s*(?:\(|:|extends\b|implements\b|\{|<)"
    r"|from\s+[A-Za-z_][\w.]*\s+import\s+"
    r"|import\s+[A-Za-z_][\w.]*(?:\s*,\s*[A-Za-z_][\w.]*|\s+as\s+[A-Za-z_]\w*)*\s*;?\s*$"
    r"|return(?:\s*$|\s*;|\s+(?:None|True|False|null|undefined|this|self|[+-]?\d|['\"`(\[{]|.*[()\[\]{}=.;]|.*(?:===|!==|==|!=|<=|>=|&&|\|\||//|<<|>>)))"
    r"|yield(?:\s*$|\s*;|\s+(?:from\s+\S+|None|True|False|[+-]?\d|['\"`(\[{]|.*[()\[\]{}=.;]|.*(?:===|!==|==|!=|<=|>=|&&|\|\||//|<<|>>)))"
    r"|assert\s+(?:.*[()\[\]{}=.;]|.*(?:===|!==|==|!=|<=|>=|&&|\|\||//|<<|>>))"
    r"|raise\s+[A-Za-z_]\w*(?:\s*\(|\s*$|;)"
    r"|(?:if|elif|while)\s+.+:\s*$"
    r"|else\s*:\s*$|try\s*:\s*$|finally\s*:\s*$|except(?:\s+.+)?:\s*$"
    r"|for\s+.+\s+in\s+.+:\s*$"
    r"|with\s+.+:\s*$"
    r"|(?:export\s+)?(?:const|let|var)\s+[A-Za-z_$][\w$]*\s*="
    r"|(?:export\s+)?(?:async\s+)?function\s+[A-Za-z_$][\w$]*\s*\("
    r"|(?:pub\s+)?(?:fn|struct|enum|impl|trait)\s+[A-Za-z_]\w*"
    r"|(?:public|private|protected|static)\s+(?:static\s+)?[A-Za-z_<>\[\]]+\s+[A-Za-z_]\w*"
    r"|(?:\$|>>>|\.\.\.)\s+\S+"
    r"|@[A-Za-z_][\w.]*(?:\(.*\))?\s*$"
    r")"
)
_CODE_ASSIGN_RE = re.compile(r"^\s*[A-Za-z_$][\w$.\[\]]*\s*(?:[:+\-*/%&|^]?=|//\s*=)\s*\S+")
_CODE_CALL_OR_STMT_RE = re.compile(
    r"^\s*(?:await\s+)?[A-Za-z_$][\w$.]*\([^)]*\)\s*[;:]?\s*$"
)
_EXPR_ATOM = r"(?:[+-]?\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*(?:\([^()]*\)|\[[^\[\]]*\])*|\([^()]+\))"
# 仅匹配明确编程比较/逻辑/位运算/整除符，严禁将连字符（iphone-control / auto-save）与斜杠（Yes/No）误判为减法/除法
_CODE_PURE_EXPR_RE = re.compile(
    rf"^\s*{_EXPR_ATOM}(?:\s*(?:===|!==|==|!=|<=|>=|&&|\|\||//|<<|>>)\s*{_EXPR_ATOM})+\s*[;:]?\s*$"
)
_CODE_TRAILING_SYNTAX_RE = re.compile(r"[;{}]\s*$")
_CODE_CLI_CMD_RE = re.compile(
    r"^\s*(?:sudo|apt|apt-get|pip|pip3|uv|python|python3|npm|pnpm|yarn|node|git|docker|systemctl|journalctl|curl|wget|chmod|chown|mkdir|rm|cp|mv|ls|cd|cat|grep|sed|awk|pytest)\s+(?:-[A-Za-z0-9-]+|\S+/\S+|\S+\.\S+)"
)
_VERSION_TOKEN_RE = re.compile(r"^[vV]\d+(?:\.\d+)+(?:[-+._][0-9A-Za-z]+)*$")
_NO_VOWEL_ACRONYM_RE = re.compile(r"^[BCDFGHJKLMNPQRSTVWXZ]{2,4}$")
_TECH_ACRONYMS = frozenset(
    {
        "OK", "AI", "ID", "UI", "UX", "IP", "IO", "OS", "API", "URL", "URI",
        "OCR", "ASR", "CPU", "GPU", "NPU", "TPU", "RAM", "ROM", "USB", "USB-C",
        "GUI", "LAN", "WAN", "APP", "EXE", "DMG", "DEB", "ISO", "ZIP", "TAR", "LOG",
        "UTF-8", "JSON", "YAML", "HTTP", "HTTPS", "HTML", "CUDA",
    }
)
_STANDALONE_IDENT_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*$")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def _is_untranslatable_token(text: str) -> bool:
    """版本号（v3.5.0）与常见全大写技术短缩写（OK/AI/PDF/CPU/USB-C 等）原样保留，避免轻量 NMT 幻觉。"""
    stripped = text.strip()
    if not stripped:
        return True
    if _VERSION_TOKEN_RE.match(stripped):
        return True
    if stripped in _TECH_ACRONYMS:
        return True
    if _NO_VOWEL_ACRONYM_RE.match(stripped):
        return True
    return False


def normalize_identifier_for_nmt(text: str, *, source_lang: str) -> str:
    """仅对英文单条粘连标识符（kebab-case / snake_case / camelCase）插空格拆词，提升轻量 NMT 命中率。"""
    if source_lang != "en":
        return text
    stripped = text.strip()
    if not stripped or not _STANDALONE_IDENT_RE.match(stripped):
        return text
    if "-" not in stripped and "_" not in stripped and not _CAMEL_SPLIT_RE.search(stripped):
        return text
    spaced = stripped.replace("-", " ").replace("_", " ")
    spaced = _CAMEL_SPLIT_RE.sub(" ", spaced)
    return " ".join(spaced.split())


def _is_floor_division(line: str, slash_idx: int) -> bool:
    """判定 `line[slash_idx:slash_idx+2] == "//"` 是否为 Python/数学整除运算而非行尾注释（R1）。"""
    before = line[:slash_idx].rstrip()
    after = line[slash_idx + 2 :]
    if not before:
        return False
    if after.startswith("="):  # `//=` 整除赋值
        return True
    if before[-1] in ";{}":
        return False
    after_stripped = after.lstrip()
    if not after_stripped:
        return False
    if not (_FLOOR_DIV_LHS_RE.search(before) and _FLOOR_DIV_RHS_RE.match(after_stripped)):
        return False
    # 左侧须是单表达式、含运算/定界符的表达式、或 Python 语句关键字开头的表达式（防止多词自然语言误判为整除）
    return (
        len(before.split()) == 1
        or any(ch in before for ch in ("=", "(", "[", "+", "-", "*", "%", ",", ":", "<", ">"))
        or bool(_FLOOR_DIV_LHS_KEYWORD_RE.match(before))
    )


def find_comment_start(line: str) -> tuple[int, str] | None:
    """词法扫描返回首个真实注释起止 `(index, marker)`（`"#"` 或 `"//"`），无注释返回 `None`。

    严格跳过单/双/反引号字符串内部、URL `scheme://`、CSS `#RRGGBB` 色值与 Python `//` 整除运算。
    """
    n = len(line)
    i = 0
    quote: str | None = None
    while i < n:
        ch = line[i]
        if quote is not None:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == quote:
                quote = None
            i += 1
            continue

        if ch in ("'", '"', "`"):
            # 忽略英文缩写撇号（如 don't / user's）：前后均为字母时单引号不开启字符串
            if ch == "'" and i > 0 and i + 1 < n and line[i - 1].isalpha() and line[i + 1].isalpha():
                i += 1
                continue
            quote = ch
            i += 1
            continue

        if ch == "#":
            if _CSS_HEX_COLOR_RE.match(line[i:]):
                i += 1
                continue
            # 行首或前有空白/分隔符才视为注释，避免误切 `C#`、`PR#42`、`foo#bar`
            if i == 0 or line[i - 1].isspace() or line[i - 1] in ";{}":
                return i, "#"
            i += 1
            continue

        if ch == "/" and i + 1 < n and line[i + 1] == "/":
            # 跳过 URL `http://` / `https://` / `file://` 等 `scheme://`
            if i > 0 and line[i - 1] == ":":
                i += 2
                continue
            if _is_floor_division(line, i):
                i += 2
                continue
            if i == 0 or line[i - 1].isspace() or line[i - 1] in ";{}":
                return i, "//"
            i += 2
            continue

        i += 1
    return None


def is_pure_code_line(text: str) -> bool:
    """判断无注释片段是否属于纯代码/命令行语句（应原样保留，不送 NMT 破坏标识符与运算符）。

    绝不因单处 `->` / `>=` / `<=` 符号把自然语言句子误判为代码（R2）。
    """
    stripped = text.strip()
    if not stripped:
        return True
    if _CODE_KEYWORD_START_RE.match(stripped):
        return True
    if _CODE_CLI_CMD_RE.match(stripped):
        return True
    if _CODE_ASSIGN_RE.match(stripped):
        return True
    if _CODE_CALL_OR_STMT_RE.match(stripped):
        return True
    if _CODE_PURE_EXPR_RE.match(stripped):
        return True
    if _CODE_TRAILING_SYNTAX_RE.search(stripped) and not stripped.endswith("。"):
        if stripped.endswith(("{", "}")) or any(tok in stripped for tok in ("(", ")", "=", "::", "->")):
            return True
    return False


@dataclass(frozen=True)
class _SplitLinePlan:
    kind: str  # "keep" | "prose" | "comment"
    prefix: str
    translatable: str


def classify_code_or_prose(line: str) -> _SplitLinePlan:
    """将单行/硬行段分流为：原样保留 / 整段自然语言翻译 / 保留代码前缀与注释符仅译注释正文。"""
    if not has_translatable_language(line) or _is_untranslatable_token(line):
        return _SplitLinePlan("keep", line, "")

    hit = find_comment_start(line)
    if hit is not None:
        idx, marker = hit
        before = line[:idx]
        after = line[idx + len(marker) :]
        body = after.lstrip(" \t")
        ws_after_marker = after[: len(after) - len(body)]
        if not body or not has_translatable_language(body):
            return _SplitLinePlan("keep", line, "")
        if not before.strip() or is_pure_code_line(before):
            return _SplitLinePlan("comment", f"{before}{marker}{ws_after_marker}", body)

    if is_pure_code_line(line):
        return _SplitLinePlan("keep", line, "")
    # 保留普通自然语言行的原始前导缩进，避免翻译后缩进丢失（R3）
    lead_len = len(line) - len(line.lstrip(" \t"))
    return _SplitLinePlan("prose", line[:lead_len], line[lead_len:])


def extract_translatable_segments_text(items: Sequence[str]) -> str:
    """提取所有条目中真正需要翻译的自然语言与注释正文，供自动方向判定避开纯代码干扰（R3）。"""
    parts = [
        plan.translatable
        for item in items
        for plan in (classify_code_or_prose(item),)
        if plan.kind != "keep" and plan.translatable
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 按 SentencePiece 实际 token 预算切分长段（B4）
# ---------------------------------------------------------------------------

_NMT_SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\r?\n[ \t]*\r?\n+"),
    re.compile(r"\r?\n"),
    re.compile(r"(?<=[。！？；])[ \t]*|(?<=[.!?;])[ \t]+"),
    re.compile(r"(?<=[，、：])[ \t]*|(?<=[,:])[ \t]+"),
    re.compile(r"[ \t]+"),
)


def _split_keep_sep(text: str, pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    raw_parts: list[tuple[str, str]] = []
    pos = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start == pos and end == pos:
            continue
        raw_parts.append((text[pos:start], text[start:end]))
        pos = end
    tail = text[pos:]
    if tail or not raw_parts:
        raw_parts.append((tail, ""))

    merged: list[tuple[str, str]] = []
    leading_ws = ""
    for piece, sep in raw_parts:
        if not piece.strip():
            if merged:
                prev_piece, prev_sep = merged[-1]
                merged[-1] = (prev_piece, prev_sep + piece + sep)
            else:
                leading_ws += piece + sep
            continue
        if leading_ws:
            piece = leading_ws + piece
            leading_ws = ""
        merged.append((piece, sep))
    if leading_ws and merged:
        prev_piece, prev_sep = merged[-1]
        merged[-1] = (prev_piece, prev_sep + leading_ws)
    return merged


def _hard_split_by_tokens(
    text: str,
    trailing_sep: str,
    token_len: Callable[[str], int],
    max_tokens: int,
) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    pos = 0
    total = len(text)
    while pos < total:
        lo = pos + 1
        hi = total
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if token_len(text[pos:mid]) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        parts.append((text[pos:best], trailing_sep if best >= total else ""))
        pos = best
    return parts


def split_text_by_token_budget(
    text: str,
    token_len: Callable[[str], int],
    *,
    max_tokens: int = NMT_MAX_SOURCE_TOKENS,
) -> list[tuple[str, str]]:
    """按 SentencePiece 实际 token 长度递归切分并保留原分隔符，每块均满足 `<= max_tokens`。"""
    if not text or token_len(text) <= max_tokens:
        return [(text, "")]

    def _recurse(segment: str, trailing_sep: str, depth: int) -> list[tuple[str, str]]:
        if token_len(segment) <= max_tokens:
            return [(segment, trailing_sep)]
        if depth >= len(_NMT_SEPARATORS):
            return _hard_split_by_tokens(segment, trailing_sep, token_len, max_tokens)
        units = _split_keep_sep(segment, _NMT_SEPARATORS[depth])
        if len(units) <= 1:
            return _recurse(segment, trailing_sep, depth + 1)
        last_piece, last_sep = units[-1]
        units[-1] = (last_piece, last_sep + trailing_sep)
        flattened: list[tuple[str, str]] = []
        for piece, sep in units:
            if token_len(piece) <= max_tokens:
                flattened.append((piece, sep))
            else:
                flattened.extend(_recurse(piece, sep, depth + 1))
        packed: list[tuple[str, str]] = []
        cur_text, cur_sep = flattened[0]
        for next_text, next_sep in flattened[1:]:
            candidate = cur_text + cur_sep + next_text
            if token_len(candidate) <= max_tokens:
                cur_text = candidate
                cur_sep = next_sep
            else:
                packed.append((cur_text, cur_sep))
                cur_text, cur_sep = next_text, next_sep
        packed.append((cur_text, cur_sep))
        return packed

    return _recurse(text, "", 0)


# ---------------------------------------------------------------------------
# 引擎实现与公开翻译接口
# ---------------------------------------------------------------------------


class NmtDirectionBackend(Protocol):
    """单向 NMT 推理抽象（真实 CTranslate2+SentencePiece 与测试替身共用）。"""

    def encode_pieces(self, text: str) -> list[str]: ...

    def translate_tokens(
        self,
        source_batch: list[list[str]],
        *,
        beam_size: int,
        max_batch_size: int,
        max_decoding_length: int,
    ) -> list[list[str]]: ...


def decode_nmt_tokens(tokens: Sequence[str], *, target_lang: str) -> str:
    """规范解码 Argos SentencePiece 目标子词：消除源词表 OOV 残留的 `▁`（U+2581），中文去除标点空格。"""
    text = "".join(tokens).replace("\u2581", " ").strip()
    if target_lang == "zh":
        text = clean_cjk_spaces(text)
    return text


def _default_nmt_intra_threads() -> int:
    cpus = os.cpu_count() or NMT_DEFAULT_MAX_INTRA_THREADS
    return max(1, min(NMT_DEFAULT_MAX_INTRA_THREADS, cpus))


class _CTranslate2DirectionBackend:
    """真实 CTranslate2 INT8 + SentencePiece 单向推理后端。"""

    def __init__(self, pair_dir: Path, *, intra_threads: int, inter_threads: int = 1) -> None:
        try:
            import ctranslate2
            import sentencepiece as spm
        except ImportError as exc:
            raise LogicError(ErrorCode.translate_failed, f"缺少本地 NMT 依赖（ctranslate2 / sentencepiece）: {exc}") from exc

        self._lock = threading.Lock()
        sp_path = pair_dir / "sentencepiece.model"
        try:
            self._sp = spm.SentencePieceProcessor()
            if not self._sp.Load(str(sp_path)):
                raise LogicError(ErrorCode.translate_failed, f"无法加载 SentencePiece 模型: {sp_path}")
        except LogicError:
            raise
        except Exception as exc:
            raise LogicError(
                ErrorCode.translate_failed,
                f"无法加载 SentencePiece 模型（{sp_path}）: {exc}",
            ) from exc
        try:
            self._translator = ctranslate2.Translator(
                str(pair_dir / "model"),
                device="cpu",
                compute_type="int8",
                intra_threads=intra_threads,
                inter_threads=inter_threads,
            )
        except LogicError:
            raise
        except Exception as exc:
            raise LogicError(ErrorCode.translate_failed, f"无法加载 CTranslate2 模型 ({pair_dir}): {exc}") from exc

    def encode_pieces(self, text: str) -> list[str]:
        try:
            return list(self._sp.EncodeAsPieces(text))
        except Exception as exc:
            raise LogicError(ErrorCode.translate_failed, f"本地 NMT 分词失败: {exc}") from exc

    def translate_tokens(
        self,
        source_batch: list[list[str]],
        *,
        beam_size: int,
        max_batch_size: int,
        max_decoding_length: int,
    ) -> list[list[str]]:
        with self._lock:
            try:
                results = self._translator.translate_batch(
                    source_batch,
                    beam_size=beam_size,
                    max_batch_size=max_batch_size,
                    batch_type="examples",
                    max_decoding_length=max_decoding_length,
                    replace_unknowns=True,
                )
            except Exception as exc:
                raise LogicError(ErrorCode.translate_failed, f"本地 NMT 推理失败: {exc}") from exc
        out: list[list[str]] = []
        for res in results:
            hyps = getattr(res, "hypotheses", None) or []
            out.append(list(hyps[0]) if hyps else [])
        return out


class LocalNmtEngine:
    """本地轻量 NMT 引擎：按方向懒加载常驻 CTranslate2 INT8，严禁隐式下载或回退 Ollama。"""

    def __init__(
        self,
        search_dirs: Sequence[Path],
        *,
        intra_threads: int | None = None,
        beam_size: int = NMT_DEFAULT_BEAM_SIZE,
        max_source_tokens: int = NMT_MAX_SOURCE_TOKENS,
        max_decoding_length: int = NMT_MAX_DECODING_LENGTH,
        max_batch_size: int = NMT_DEFAULT_MAX_BATCH_SIZE,
        backend_factory: Callable[[str, Path], NmtDirectionBackend] | None = None,
    ) -> None:
        self._search_dirs = tuple(Path(p) for p in search_dirs)
        self._intra_threads = _default_nmt_intra_threads() if intra_threads is None else max(1, int(intra_threads))
        self._beam_size = max(1, int(beam_size))
        self._max_source_tokens = max(1, int(max_source_tokens))
        self._max_decoding_length = max(1, int(max_decoding_length))
        self._max_batch_size = max(1, int(max_batch_size))
        self._backend_factory = backend_factory
        self._lock = threading.Lock()
        self._backends: dict[str, NmtDirectionBackend] = {}

    def _resolve_pair_dir(self, pair: str) -> Path:
        if pair not in NMT_SPECS_BY_PAIR:
            raise LogicError(ErrorCode.invalid_request, f"不支持的本地 NMT 方向: {pair!r}")
        first_corrupt: str | None = None
        for base in self._search_dirs:
            candidate = base / pair
            if not candidate.exists():
                continue
            err = validate_nmt_pair_dir(candidate)
            if err is None:
                return candidate
            if first_corrupt is None:
                first_corrupt = err
        if first_corrupt is not None:
            raise LogicError(
                ErrorCode.translate_failed,
                f"本地截屏翻译模型损坏（{pair}：{first_corrupt}），请前往设置页重新下载",
                details={"corrupt_pair": pair, "reason": first_corrupt},
            )
        raise LogicError(
            ErrorCode.translate_failed,
            f"本地截屏翻译模型未安装或文件不完整（缺少 {pair}），请前往设置页下载",
            details={"missing_pair": pair},
        )

    def _get_backend(self, pair: str) -> NmtDirectionBackend:
        with self._lock:
            backend = self._backends.get(pair)
            if backend is not None:
                return backend
            pair_dir = self._resolve_pair_dir(pair)
            if self._backend_factory is not None:
                backend = self._backend_factory(pair, pair_dir)
            else:
                backend = _CTranslate2DirectionBackend(pair_dir, intra_threads=self._intra_threads)
            self._backends[pair] = backend
            return backend

    def translate_items(
        self,
        items: Sequence[str],
        *,
        source_lang: str,
        target_lang: str,
        single_line: bool = False,
    ) -> tuple[list[str], int]:
        """批量翻译条目（含词法代码/注释分流与按 token 预算切块），返回 `(译文列表, 实际 NMT 推理块数)`。"""
        if not items:
            return [], 0
        pair = f"{source_lang}_{target_lang}"
        if pair not in NMT_SPECS_BY_PAIR:
            raise LogicError(ErrorCode.invalid_request, f"不支持的本地 NMT 方向: {source_lang!r} -> {target_lang!r}")

        plans = [classify_code_or_prose(item) for item in items]
        if all(plan.kind == "keep" for plan in plans):
            return [plan.prefix for plan in plans], 0

        backend = self._get_backend(pair)
        piece_cache: dict[str, list[str]] = {}

        def _encode(seg: str) -> list[str]:
            cached = piece_cache.get(seg)
            if cached is None:
                cached = backend.encode_pieces(seg)
                piece_cache[seg] = cached
            return cached

        def _token_len(seg: str) -> int:
            return len(_encode(seg))

        # 收集所有待推理的切分块，保留归属关系与精确分隔符
        flat_sources: list[str] = []
        flat_encoded: list[list[str]] = []
        item_chunk_ranges: list[tuple[int, int, list[str]]] = []

        for plan in plans:
            if plan.kind == "keep":
                item_chunk_ranges.append((0, 0, []))
                continue
            prepared = normalize_identifier_for_nmt(plan.translatable, source_lang=source_lang)
            sentence_pairs = _split_keep_sep(prepared, _NMT_SEPARATORS[2])
            chunk_pairs: list[tuple[str, str]] = []
            for sent_text, sent_sep in sentence_pairs:
                sub_pairs = split_text_by_token_budget(
                    sent_text,
                    _token_len,
                    max_tokens=self._max_source_tokens,
                )
                for sub_idx, (sub_text, sub_sep) in enumerate(sub_pairs):
                    tail_sep = sub_sep + sent_sep if sub_idx == len(sub_pairs) - 1 else sub_sep
                    chunk_pairs.append((sub_text, tail_sep))
            start_idx = len(flat_sources)
            seps: list[str] = []
            for chunk_text, sep in chunk_pairs:
                flat_sources.append(chunk_text)
                flat_encoded.append(_encode(chunk_text))
                seps.append(sep)
            item_chunk_ranges.append((start_idx, len(flat_sources), seps))

        if not flat_encoded:
            return [plan.prefix for plan in plans], 0

        hypotheses = backend.translate_tokens(
            flat_encoded,
            beam_size=self._beam_size,
            max_batch_size=self._max_batch_size,
            max_decoding_length=self._max_decoding_length,
        )
        if len(hypotheses) != len(flat_sources):
            raise LogicError(
                ErrorCode.translate_failed,
                f"本地 NMT 返回条数不匹配：期望 {len(flat_sources)}，实际 {len(hypotheses)}",
            )

        decoded_chunks: list[str] = []
        for idx, (src_chunk, hyp) in enumerate(zip(flat_sources, hypotheses)):
            if len(hyp) >= self._max_decoding_length:
                raise LogicError(
                    ErrorCode.translate_failed,
                    f"第 {idx + 1}/{len(flat_sources)} 段本地 NMT 译文达到长度上限（{self._max_decoding_length}）被截断，拒绝返回不完整译文",
                    details={"chunk": idx + 1, "max_decoding_length": self._max_decoding_length},
                )
            decoded = decode_nmt_tokens(hyp, target_lang=target_lang)
            if has_translatable_language(src_chunk) and not decoded:
                raise LogicError(
                    ErrorCode.translate_failed,
                    f"第 {idx + 1}/{len(flat_sources)} 段本地 NMT 返回空译文，拒绝回退原文",
                    details={"chunk": idx + 1},
                )
            if single_line:
                decoded = " ".join(decoded.splitlines()).strip()
            decoded_chunks.append(decoded)

        outputs: list[str] = []
        for plan, (start_idx, end_idx, seps) in zip(plans, item_chunk_ranges):
            if plan.kind == "keep":
                outputs.append(plan.prefix)
                continue
            pieces = decoded_chunks[start_idx:end_idx]
            rebuilt_parts: list[str] = []
            for piece_idx, (text, sep) in enumerate(zip(pieces, seps)):
                out_sep = sep
                # 中文相邻译句之间去掉原英文句末空格，避免出现「第一句。 第二句。」多余空格
                if (
                    target_lang == "zh"
                    and piece_idx < len(pieces) - 1
                    and sep
                    and sep.strip() == ""
                    and "\n" not in sep
                    and text
                    and text[-1] in "。！？；"
                ):
                    out_sep = ""
                rebuilt_parts.append(text + out_sep)
            rebuilt = "".join(rebuilt_parts)
            outputs.append(f"{plan.prefix}{rebuilt}")
        return outputs, len(flat_sources)


def translate_blocks_nmt(
    blocks: list[OcrTextBlock],
    *,
    source_lang: str,
    target_lang: str,
    lang_pair: str = DEFAULT_TRANSLATE_LANG_PAIR,
    engine: LocalNmtEngine | None = None,
    search_dirs: Sequence[Path] = (),
) -> list[OcrTextBlock]:
    """批量翻译 OCR 文本块（与旧 `translate_blocks` 契约一致）：逐硬行段代码分流 + NMT 推理并按原缩进拼回。"""
    try:
        _norm_pair, override = validate_direction_override(lang_pair, source_lang, target_lang)
    except ValueError as exc:
        raise LogicError(ErrorCode.invalid_request, str(exc)) from exc
    if override is None:
        raise LogicError(ErrorCode.invalid_request, "translate_blocks_nmt 必须显式指定 source_lang 与 target_lang")
    if not blocks:
        return []

    norm_source, norm_target = override
    segment_counts = [len(block_segments(block.lines)) for block in blocks]
    items = [segment.text for block in blocks for segment in block_segments(block.lines)]

    nmt = engine if engine is not None else LocalNmtEngine(search_dirs)
    translated, _chunks = nmt.translate_items(
        items,
        source_lang=norm_source,
        target_lang=norm_target,
        single_line=True,
    )

    out_blocks: list[OcrTextBlock] = []
    start = 0
    for block, count in zip(blocks, segment_counts):
        texts = translated[start : start + count]
        start += count
        out_blocks.append(block.model_copy(update={"translated_text": block_translated_text(block.lines, texts)}))
    return out_blocks


def translate_text_nmt(
    request: TranslateRequest,
    *,
    engine: LocalNmtEngine | None = None,
    search_dirs: Sequence[Path] = (),
) -> TranslateResponse:
    """使用本地 NMT 翻译整段 OCR/图片文本（保留每行缩进与换行结构；自动判向基于真实待翻译文本，避免代码干扰）。"""
    if not request.text.strip():
        raise LogicError(ErrorCode.invalid_request, "翻译文本不能为空")

    lines = request.text.split("\n")
    translatable_sample = extract_translatable_segments_text(lines)
    direction = resolve_translation_direction(
        translatable_sample or request.text,
        lang_pair=request.lang_pair,
        source_lang=request.source_lang,
        target_lang=request.target_lang,
    )
    nmt = engine if engine is not None else LocalNmtEngine(search_dirs)
    translated_lines, chunk_count = nmt.translate_items(
        lines,
        source_lang=direction.source_lang,
        target_lang=direction.target_lang,
        single_line=False,
    )
    return TranslateResponse(
        text="\n".join(translated_lines),
        lang_pair=direction.lang_pair,
        source_lang=direction.source_lang,
        target_lang=direction.target_lang,
        direction_mode=direction.mode,
        chunks=max(1, chunk_count),
    )


__all__ = [
    "NMT_DEFAULT_BEAM_SIZE",
    "NMT_DEFAULT_MAX_BATCH_SIZE",
    "NMT_DEFAULT_MAX_INTRA_THREADS",
    "NMT_EXTRACT_WHITELIST",
    "NMT_MAX_DECODING_LENGTH",
    "NMT_MAX_SOURCE_TOKENS",
    "NMT_MODEL_MANIFEST",
    "NMT_OPTIONAL_META_FILES",
    "NMT_REQUIRED_FILES",
    "NMT_SPECS_BY_PAIR",
    "LocalNmtEngine",
    "NmtDirectionBackend",
    "NmtModelSpec",
    "NmtModelsProbe",
    "classify_code_or_prose",
    "decode_nmt_tokens",
    "extract_translatable_segments_text",
    "find_comment_start",
    "install_nmt_package",
    "is_nmt_pair_complete",
    "is_pure_code_line",
    "normalize_identifier_for_nmt",
    "probe_nmt_capability",
    "probe_nmt_models",
    "split_text_by_token_budget",
    "translate_blocks_nmt",
    "translate_text_nmt",
    "validate_nmt_pair_dir",
]
