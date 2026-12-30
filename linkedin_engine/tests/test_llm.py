"""Unit tests for LLM provider routing (strong OpenAI GPT-5/GPT-4 defaults, GPT-5.5 temperature handling, Gemini fallback)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from linkedin_engine.llm import (
    GEMINI_DEFAULT_CRITIC_MODEL,
    GEMINI_DEFAULT_MODEL,
    GEMINI_OPENAI_BASE_URL,
    OPENAI_DEFAULT_CRITIC_MODEL,
    OPENAI_DEFAULT_MODEL,
    OPENAI_DEFAULT_RESEARCH_MODEL,
    OPENAI_DEFAULT_WRITER_MODEL,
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
        "OPENAI_WRITER_MODEL",
        "OPENAI_CRITIC_MODEL",
        "OPENAI_RESEARCH_MODEL",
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


def test_openai_strong_defaults_and_role_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    seen: list[tuple[str, str, bool]] = []

    def fake_create(**kwargs):
        seen.append((kwargs["model"], kwargs["messages"][1]["content"], "temperature" in kwargs))
        return _fake_completion('{"ok": true}')

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.provider == "openai"
    assert client.base_url is None
    assert client.writer_model == OPENAI_DEFAULT_WRITER_MODEL == "gpt-5.4"
    assert client.default_model == OPENAI_DEFAULT_MODEL == "gpt-5.4"
    assert client.critic_model == OPENAI_DEFAULT_CRITIC_MODEL == "gpt-4.1-mini"
    assert client.research_model == OPENAI_DEFAULT_RESEARCH_MODEL == "gpt-5.4-mini"

    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    client.chat_json(system_prompt="s", user_prompt="draft", role="writer_draft")
    client.chat_json(system_prompt="s", user_prompt="revise", role="writer_revise")
    client.chat_json(system_prompt="s", user_prompt="fact", role="critic_fact")
    client.chat_json(system_prompt="s", user_prompt="ed", role="critic_editorial")
    client.chat_json(system_prompt="s", user_prompt="res", role="research_score")

    assert [m for m, _, _ in seen] == [
        "gpt-5.4",
        "gpt-5.4",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "gpt-5.4-mini",
    ]


def test_openai_env_overrides_and_gpt55_omits_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_WRITER_MODEL", "gpt-5.5")
    monkeypatch.setenv("OPENAI_CRITIC_MODEL", "gpt-5.5")
    monkeypatch.setenv("OPENAI_RESEARCH_MODEL", "gpt-4.1-mini")

    seen_kwargs: list[dict] = []

    def fake_create(**kwargs):
        seen_kwargs.append(kwargs)
        return _fake_completion('{"score_100": 90}')

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.writer_model == "gpt-5.5"
    assert client.critic_model == "gpt-5.5"
    assert client.research_model == "gpt-4.1-mini"
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    res = client.chat_json(system_prompt="s", user_prompt="u", temperature=0.45, role="writer_draft")
    assert res == {"score_100": 90}
    assert seen_kwargs[0]["model"] == "gpt-5.5"
    assert "temperature" not in seen_kwargs[0]

    critic_res = client.chat_json(system_prompt="s", user_prompt="u2", temperature=0.0, role="critic_fact")
    assert critic_res == {"score_100": 90}
    assert seen_kwargs[1]["model"] == "gpt-5.5"
    assert "temperature" not in seen_kwargs[1]


def test_openai_reactive_temperature_retry_and_404_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("OPENAI_WRITER_MODEL", "gpt-future-reasoning")

    calls: list[tuple[str, bool]] = []

    class FakeTempError(Exception):
        status_code = 400

    class FakeNotFound(Exception):
        status_code = 404

    def fake_create(**kwargs):
        calls.append((kwargs["model"], "temperature" in kwargs))
        if kwargs["model"] == "gpt-future-reasoning" and "temperature" in kwargs:
            raise FakeTempError("Unsupported value: 'temperature' does not support 0.2 with this model.")
        if kwargs["model"] == "gpt-future-reasoning":
            raise FakeNotFound("404 model not found")
        return _fake_completion('{"ok": true}')

    client = OpenAILLMClient(retry_delays=(0.0,), sleep_fn=lambda _: None)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    res = client.chat_json(system_prompt="s", user_prompt="u", temperature=0.2, role="writer_draft")
    assert res == {"ok": True}
    # First tried with temperature, retried without temperature, then fell back to gpt-4.1
    assert calls == [
        ("gpt-future-reasoning", True),
        ("gpt-future-reasoning", False),
        ("gpt-4.1", True),
    ]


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
        role="critic_editorial",
    )
    assert result == {"score": 9.1, "passed": True}
    assert seen_models == [
        GEMINI_DEFAULT_CRITIC_MODEL,
        GEMINI_DEFAULT_CRITIC_MODEL,
        GEMINI_DEFAULT_MODEL,
        GEMINI_DEFAULT_MODEL,
    ]
    assert sleeps == [1.0, 1.0]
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
    assert seen_models == [GEMINI_DEFAULT_CRITIC_MODEL, GEMINI_DEFAULT_MODEL]


def test_gpt54_cost_tracking_uses_actual_rates_cached_tokens_and_image_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from linkedin_engine.llm import (
        OPENAI_GPT54_CACHED_INPUT_RATE_PER_1M,
        OPENAI_GPT54_INPUT_RATE_PER_1M,
        OPENAI_GPT54_OUTPUT_RATE_PER_1M,
    )

    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    assert OPENAI_GPT54_INPUT_RATE_PER_1M == 2.50
    assert OPENAI_GPT54_CACHED_INPUT_RATE_PER_1M == 0.25
    assert OPENAI_GPT54_OUTPUT_RATE_PER_1M == 15.00

    responses = [
        # Call 1: 100k prompt (40k cached + 60k uncached), 20k completion
        # Cost = 0.06*2.50 + 0.04*0.25 + 0.02*15.00 = 0.15 + 0.01 + 0.30 = $0.4600
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
            usage=SimpleNamespace(
                prompt_tokens=100_000,
                completion_tokens=20_000,
                prompt_tokens_details=SimpleNamespace(cached_tokens=40_000),
            ),
        ),
        # Call 2: 10k uncached prompt, 2k completion (no prompt_tokens_details)
        # Cost = 0.01*2.50 + 0.002*15.00 = 0.025 + 0.030 = $0.0550
        _fake_completion('{"ok": true}', prompt_tokens=10_000, completion_tokens=2_000),
    ]
    idx = {"n": 0}

    def fake_create(**kwargs):
        resp = responses[idx["n"]]
        idx["n"] += 1
        return resp

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.writer_model == "gpt-5.4"
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    client.chat_json(system_prompt="s", user_prompt="u1", role="writer_draft")
    assert client.usage_summary["estimated_cost_usd"] == 0.46
    assert client.usage_summary["cached_prompt_tokens"] == 40_000

    client.chat_json(system_prompt="s", user_prompt="u2", role="writer_revise")
    assert client.usage_summary["estimated_cost_usd"] == 0.515

    client.record_image_usage("gpt-image-2", 0.032)
    summary = client.usage_summary
    assert summary["image_calls"] == 1
    assert summary["image_cost_usd"] == 0.032
    assert summary["estimated_cost_usd"] == 0.547


def test_gpt41_mini_cost_tracking_uses_exact_rates(monkeypatch: pytest.MonkeyPatch) -> None:
    from linkedin_engine.llm import (
        OPENAI_GPT41_MINI_CACHED_INPUT_RATE_PER_1M,
        OPENAI_GPT41_MINI_INPUT_RATE_PER_1M,
        OPENAI_GPT41_MINI_OUTPUT_RATE_PER_1M,
        UsageTracker,
    )

    assert OPENAI_GPT41_MINI_INPUT_RATE_PER_1M == 0.40
    assert OPENAI_GPT41_MINI_CACHED_INPUT_RATE_PER_1M == 0.10
    assert OPENAI_GPT41_MINI_OUTPUT_RATE_PER_1M == 1.60

    # Direct UsageTracker check: 1M uncached input ($0.40) + 1M cached input ($0.10) + 1M output ($1.60) = $2.10
    tracker = UsageTracker()
    tracker.record(
        role="critic_fact",
        prompt_tokens=2_000_000,
        completion_tokens=1_000_000,
        model="gpt-4.1-mini",
        cached_tokens=1_000_000,
    )
    assert tracker.as_dict()["estimated_cost_usd"] == 2.1

    # End-to-end OpenAILLMClient critic calls route to gpt-4.1-mini and bill at $0.40 / $0.10 / $1.60 per 1M
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    responses = [
        # critic_fact: 100k prompt (40k cached + 60k uncached), 20k completion
        # Cost = 0.06*0.40 + 0.04*0.10 + 0.02*1.60 = 0.024 + 0.004 + 0.032 = $0.0600
        SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"score": 9.2}'))],
            usage=SimpleNamespace(
                prompt_tokens=100_000,
                completion_tokens=20_000,
                prompt_tokens_details=SimpleNamespace(cached_tokens=40_000),
            ),
        ),
        # critic_editorial: 10k uncached prompt, 5k completion
        # Cost = 0.01*0.40 + 0.005*1.60 = 0.004 + 0.008 = $0.0120
        _fake_completion('{"score_100": 88}', prompt_tokens=10_000, completion_tokens=5_000),
    ]
    seen_models: list[str] = []

    def fake_create(**kwargs):
        seen_models.append(kwargs["model"])
        return responses[len(seen_models) - 1]

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert client.critic_model == "gpt-4.1-mini"
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    client.chat_json(system_prompt="s", user_prompt="fact", role="critic_fact")
    assert client.usage_summary["estimated_cost_usd"] == 0.06
    assert client.usage_summary["cached_prompt_tokens"] == 40_000

    client.chat_json(system_prompt="s", user_prompt="editorial", role="critic_editorial")
    assert seen_models == ["gpt-4.1-mini", "gpt-4.1-mini"]
    assert client.usage_summary["estimated_cost_usd"] == 0.072
