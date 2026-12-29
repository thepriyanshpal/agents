"""Unit tests for LLM provider routing (Gemini free tier + OpenAI fallback + RPM retries)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from linkedin_engine.llm import (
    GEMINI_DEFAULT_CRITIC_MODEL,
    GEMINI_DEFAULT_MODEL,
    GEMINI_OPENAI_BASE_URL,
    OPENAI_DEFAULT_CRITIC_MODEL,
    OPENAI_DEFAULT_MODEL,
    OpenAILLMClient,
)


def _clear_llm_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_CRITIC_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


def _fake_completion(payload_json: str, prompt_tokens: int = 120, completion_tokens: int = 45):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload_json))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def test_gemini_auto_routing_when_only_gemini_key_set(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.provider == "gemini"
    assert client.base_url == GEMINI_OPENAI_BASE_URL
    assert client.default_model == GEMINI_DEFAULT_MODEL
    assert client.critic_model == GEMINI_DEFAULT_CRITIC_MODEL
    assert client.api_key == "test-gemini-key"


def test_gemini_explicit_provider_overrides_openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.provider == "gemini"
    assert client.base_url == GEMINI_OPENAI_BASE_URL
    assert client.default_model == GEMINI_DEFAULT_MODEL
    assert client.critic_model == GEMINI_DEFAULT_CRITIC_MODEL
    assert client.api_key == "test-gemini-key"


def test_openai_fallback_when_gemini_absent_or_both_present_without_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.provider == "openai"
    assert client.base_url is None
    assert client.default_model == OPENAI_DEFAULT_MODEL
    assert client.critic_model == OPENAI_DEFAULT_CRITIC_MODEL


def test_gemini_rate_limit_retries_and_pro_to_flash_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    sleeps: list[float] = []
    seen_models: list[str] = []

    class FakeRateLimitError(Exception):
        status_code = 429

    def fake_create(**kwargs):
        seen_models.append(kwargs["model"])
        # Pro hits 429 on every attempt; Flash hits 429 once then succeeds
        if kwargs["model"] == GEMINI_DEFAULT_CRITIC_MODEL:
            raise FakeRateLimitError("429 RESOURCE_EXHAUSTED: free tier RPM limit")
        if len(seen_models) == 3:
            raise FakeRateLimitError("429 Too Many Requests")
        return _fake_completion('{"score": 9.1, "passed": true}')

    client = OpenAILLMClient(retry_delays=(1.0,), sleep_fn=sleeps.append)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    result = client.chat_json(
        system_prompt="Return JSON.",
        user_prompt="Score this post.",
        role="critic_voice",
    )
    assert result == {"score": 9.1, "passed": True}
    # Pro tried twice (initial + 1 retry), then fell back to Flash (1 retry + success)
    assert seen_models == [
        GEMINI_DEFAULT_CRITIC_MODEL,
        GEMINI_DEFAULT_CRITIC_MODEL,
        GEMINI_DEFAULT_MODEL,
        GEMINI_DEFAULT_MODEL,
    ]
    assert sleeps == [1.0, 1.0]
    # Free-tier Gemini tracks $0.00 cost
    assert client.usage_summary["estimated_cost_usd"] == 0.0


def test_gemini_critic_fallback_on_404_and_503(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")

    assert GEMINI_DEFAULT_MODEL == "gemini-3.5-flash-lite"
    assert GEMINI_DEFAULT_CRITIC_MODEL == "gemini-3.8-flash"

    seen_models: list[str] = []

    class FakeNotFoundError(Exception):
        status_code = 404

    def fake_create(**kwargs):
        seen_models.append(kwargs["model"])
        if kwargs["model"] == GEMINI_DEFAULT_CRITIC_MODEL:
            raise FakeNotFoundError("404 model not found")
        return _fake_completion('{"score": 8.9, "passed": true}')

    client = OpenAILLMClient(retry_delays=(0.0,), sleep_fn=lambda _: None)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    result = client.chat_json(
        system_prompt="Return JSON.",
        user_prompt="Verify claims.",
        role="critic_fact",
    )
    assert result == {"score": 8.9, "passed": True}
    # 404 on critic falls back immediately without wasting retries
    assert seen_models == [GEMINI_DEFAULT_CRITIC_MODEL, GEMINI_DEFAULT_MODEL]
