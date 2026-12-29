"""真实模型链路：4b 未下载时必须显式 skip，不得报绿。测试不得在 live 识别服务上建会话（单会话独占，会挡住用户语音）。"""
from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from _ollama import DEFAULT_OLLAMA_BASE_URL, OllamaClient

ROOT = Path(__file__).resolve().parents[2]


def _4b_present() -> tuple[bool, str]:
    url = os.environ.get("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")
    try:
        with httpx.Client(timeout=2.0, trust_env=False) as http_client:
            resp = http_client.get(f"{url}/api/tags")
    except httpx.HTTPError as exc:
        return False, f"无法连接 Ollama ({url}): {exc}"
    if resp.status_code != 200:
        return False, f"Ollama /api/tags HTTP {resp.status_code}"
    try:
        data = resp.json()
    except ValueError:
        return False, "Ollama /api/tags 不是合法 JSON"
    names = [m.get("name", "") for m in data.get("models") or []]
    if any(name == "qwen3.5:4b" or name.startswith("qwen3.5:4b") for name in names):
        return True, "present"
    return False, "qwen3.5:4b 未落盘（fake-ip 阻塞官方 pull，本层不改系统代理/DNS/Ollama）"


def test_real_qwen35_4b_skipped_until_downloaded():
    present, reason = _4b_present()
    if not present:
        pytest.skip(reason)
    # 即使将来已下载，本测试也不在 L1 宣称产品验收通过；仅做一次最小 think:false 探活。
    with OllamaClient(timeout_s=30) as client:
        text = client.chat(
            model="qwen3.5:4b",
            messages=[{"role": "user", "content": "只回复：ok"}],
            think=False,
        )
    assert text
