"""The README's first command runs end to end, with no key and no network.

demo.py calls a live model, so nothing ran it in CI and it stayed broken: it crashed at
its cache step on every provider. This runs the whole script against a fake transport.

Run: pytest tests/test_demo.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import demo  # noqa: E402

VARIABLES = (
    "LLM_PROVIDER", "LLM_MODEL", "OPENAI_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "XAI_API_KEY", "GROK_API_KEY",
    "QWEN_API_KEY",
)


@pytest.fixture
def no_keys(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


class AnthropicReply:
    """A transport that answers every request with the same Messages API body."""

    def send(self, request):
        return {
            "content": [{"type": "text", "text": "It searches a vector DB [rag]."}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 120, "output_tokens": 12},
        }


def test_the_demo_runs_to_the_end(no_keys, capsys):
    no_keys.setenv("ANTHROPIC_API_KEY", "test-key")

    assert demo.main(transport=AnthropicReply()) == 0

    out = capsys.readouterr().out
    assert "It searches a vector DB [rag]." in out
    assert "120 in + 12 out" in out
    assert "Step 7" in out


def test_without_a_key_it_says_what_to_set(no_keys, capsys):
    assert demo.main() == 1
    assert ".env" in capsys.readouterr().out


def test_retrieval_and_cache_do_what_the_demo_claims():
    assert demo.retrieve("How does RAG retrieve external knowledge?")[0][1] == "rag"
    first = "How does RAG retrieve external knowledge?"
    assert demo.similarity("How does RAG retrieve knowledge?", first) >= demo.CACHE_THRESHOLD
    assert demo.similarity("When should I use LoRA?", first) < demo.CACHE_THRESHOLD
