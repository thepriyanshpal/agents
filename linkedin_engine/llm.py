"""Unified OpenAI-compatible LLM client with strict JSON extraction, GPT-5 support, and usage tracking."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from openai import OpenAI

from linkedin_engine.ssl_init import init_ssl

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
GEMINI_DEFAULT_CRITIC_MODEL = "gemini-3.8-flash"

OPENAI_DEFAULT_WRITER_MODEL = "gpt-5.4"
OPENAI_DEFAULT_CRITIC_MODEL = "gpt-4.1-mini"
OPENAI_DEFAULT_RESEARCH_MODEL = "gpt-5.4-mini"
OPENAI_DEFAULT_MODEL = OPENAI_DEFAULT_WRITER_MODEL
OPENAI_FALLBACK_MODELS: tuple[str, ...] = ("gpt-4.1", "gpt-4o")

OPENAI_GPT54_INPUT_RATE_PER_1M = 2.50
OPENAI_GPT54_CACHED_INPUT_RATE_PER_1M = 0.25
OPENAI_GPT54_OUTPUT_RATE_PER_1M = 15.00

OPENAI_GPT41_MINI_INPUT_RATE_PER_1M = 0.40
OPENAI_GPT41_MINI_CACHED_INPUT_RATE_PER_1M = 0.10
OPENAI_GPT41_MINI_OUTPUT_RATE_PER_1M = 1.60

_NO_TEMPERATURE_MODEL_PREFIXES: tuple[str, ...] = (
    "gpt-5.5",
    "o1",
    "o3",
    "o4",
)


class LLMClientProtocol(Protocol):
    """Minimal protocol so tests can inject deterministic mock LLMs cleanly."""

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.2,
        role: str = "general",
    ) -> dict[str, Any]: ...

    @property
    def usage_summary(self) -> dict[str, Any]: ...


@dataclass
class UsageTracker:
    calls: int = 0
    prompt_tokens: int = 0
    cached_prompt_tokens: int = 0
    completion_tokens: int = 0
    image_calls: int = 0
    image_cost_usd: float = 0.0
    estimated_cost_usd: float = 0.0
    by_role: dict[str, int] = field(default_factory=dict)

    def record(
        self,
        role: str,
        prompt_tokens: int,
        completion_tokens: int,
        model: str,
        *,
        cached_tokens: int = 0,
    ) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        clamped_cached = max(0, min(int(cached_tokens or 0), prompt_tokens))
        uncached_prompt = max(0, prompt_tokens - clamped_cached)
        self.cached_prompt_tokens += clamped_cached
        self.completion_tokens += completion_tokens
        self.by_role[role] = self.by_role.get(role, 0) + 1
        lowered = model.lower()
        if "gemini" in lowered:
            # Gemini AI Studio free tier ($0/mo within free RPM/RPD quotas)
            in_rate, cached_in_rate, out_rate = (0.0, 0.0, 0.0)
        elif "gpt-4.1-mini" in lowered or "mini" in lowered or "nano" in lowered:
            in_rate, cached_in_rate, out_rate = (
                OPENAI_GPT41_MINI_INPUT_RATE_PER_1M,
                OPENAI_GPT41_MINI_CACHED_INPUT_RATE_PER_1M,
                OPENAI_GPT41_MINI_OUTPUT_RATE_PER_1M,
            )
        else:
            in_rate, cached_in_rate, out_rate = (
                OPENAI_GPT54_INPUT_RATE_PER_1M,
                OPENAI_GPT54_CACHED_INPUT_RATE_PER_1M,
                OPENAI_GPT54_OUTPUT_RATE_PER_1M,
            )
        self.estimated_cost_usd += (
            (uncached_prompt / 1_000_000.0) * in_rate
            + (clamped_cached / 1_000_000.0) * cached_in_rate
            + (completion_tokens / 1_000_000.0) * out_rate
        )

    def record_image(self, model: str, cost_usd: float, *, role: str = "image_generation") -> None:
        if cost_usd <= 0.0:
            return
        self.image_calls += 1
        self.image_cost_usd += float(cost_usd)
        self.estimated_cost_usd += float(cost_usd)
        self.by_role[role] = self.by_role.get(role, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "cached_prompt_tokens": self.cached_prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "image_calls": self.image_calls,
            "image_cost_usd": round(self.image_cost_usd, 4),
            "estimated_cost_usd": round(self.estimated_cost_usd, 4),
            "by_role": dict(self.by_role),
        }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly parse a JSON object from an LLM response."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    candidates = [text]
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        cleaned = match.group(0)
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        candidates.append(cleaned)

    last_err: Exception | None = None
    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            last_err = exc

    try:
        import json_repair  # type: ignore

        repaired = json_repair.repair_json(text, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass

    raise ValueError(f"LLM did not return a valid JSON object: {last_err}")


def _model_omits_temperature(model: str) -> bool:
    lowered = (model or "").strip().lower()
    return any(lowered.startswith(prefix) for prefix in _NO_TEMPERATURE_MODEL_PREFIXES)


def _is_temperature_unsupported_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "temperature" in msg and any(
        token in msg
        for token in (
            "does not support",
            "unsupported value",
            "unsupported_value",
            "only the default",
            "not supported",
        )
    )


def _is_rate_limit_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in (429, 503):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "503",
            "rate limit",
            "rate_limit",
            "resource_exhausted",
            "quota exceeded",
            "too many requests",
            "service unavailable",
            "overloaded",
        )
    )


def _is_model_fallback_error(exc: Exception) -> bool:
    if _is_rate_limit_error(exc):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code == 404:
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "404",
            "not found",
            "not_found",
            "model not found",
            "is not found",
            "does not exist",
            "timed out",
            "timeout",
        )
    )


class OpenAILLMClient:
    """OpenAI-SDK LLM client supporting strong OpenAI GPT models, Gemini fallback, OpenRouter, or Ollama."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        default_model: str | None = None,
        critic_model: str | None = None,
        writer_model: str | None = None,
        research_model: str | None = None,
        provider: str | None = None,
        timeout: float = 90.0,
        retry_delays: tuple[float, ...] = (4.0, 10.0, 20.0, 35.0),
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        init_ssl()
        requested_provider = (provider or os.getenv("LLM_PROVIDER", "")).strip().lower()
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        env_base_url = (os.getenv("LLM_BASE_URL") or "").strip() or None
        env_model = (os.getenv("LLM_MODEL") or "").strip() or None
        env_critic_model = (os.getenv("LLM_CRITIC_MODEL") or "").strip() or None
        env_openai_writer = (os.getenv("OPENAI_WRITER_MODEL") or "").strip() or None
        env_openai_critic = (os.getenv("OPENAI_CRITIC_MODEL") or "").strip() or None
        env_openai_research = (os.getenv("OPENAI_RESEARCH_MODEL") or "").strip() or None

        use_gemini = requested_provider == "gemini" or (
            requested_provider in ("", "auto")
            and bool(gemini_key)
            and not openai_key
            and not api_key
            and not base_url
            and not env_base_url
        )

        if use_gemini:
            self.provider = "gemini"
            self.api_key = (api_key or gemini_key).strip()
            self.base_url = base_url or env_base_url or GEMINI_OPENAI_BASE_URL
            self.writer_model = writer_model or default_model or env_model or GEMINI_DEFAULT_MODEL
            self.default_model = self.writer_model
            self.critic_model = critic_model or env_critic_model or GEMINI_DEFAULT_CRITIC_MODEL
            self.research_model = research_model or self.default_model
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini.")
        else:
            self.base_url = base_url or env_base_url
            self.provider = "custom" if self.base_url else "openai"
            self.api_key = (api_key or openai_key).strip()
            self.writer_model = (
                writer_model
                or default_model
                or env_openai_writer
                or env_model
                or OPENAI_DEFAULT_WRITER_MODEL
            )
            self.default_model = self.writer_model
            self.critic_model = (
                critic_model
                or env_openai_critic
                or env_critic_model
                or OPENAI_DEFAULT_CRITIC_MODEL
            )
            self.research_model = (
                research_model
                or env_openai_research
                or OPENAI_DEFAULT_RESEARCH_MODEL
            )
            if not self.api_key and not self.base_url:
                raise ValueError(
                    "Set OPENAI_API_KEY or GEMINI_API_KEY (or LLM_BASE_URL)."
                )

        self._retry_delays = retry_delays
        self._sleep = sleep_fn or time.sleep
        self._timeout = timeout
        self._critic_fallback_active = False
        self._client = OpenAI(
            api_key=self.api_key or "local-key",
            base_url=self.base_url,
            timeout=timeout,
            max_retries=0,
        )
        self._tracker = UsageTracker()

    @property
    def usage_summary(self) -> dict[str, Any]:
        return self._tracker.as_dict()

    def record_image_usage(
        self,
        model: str,
        cost_usd: float,
        *,
        role: str = "image_generation",
    ) -> None:
        self._tracker.record_image(model=model, cost_usd=cost_usd, role=role)

    def _supports_json_mode(self) -> bool:
        if not self.base_url:
            return True
        lowered = self.base_url.lower()
        return "openai.com" in lowered or "generativelanguage.googleapis.com" in lowered

    def _resolve_model_for_role(self, role: str, explicit_model: str | None = None) -> str:
        if explicit_model:
            return explicit_model
        lowered_role = (role or "").strip().lower()
        if lowered_role.startswith("critic"):
            return self.critic_model
        if lowered_role.startswith("writer"):
            return self.writer_model
        if lowered_role.startswith("research"):
            return self.research_model
        return self.default_model

    def _invoke_with_retries(
        self,
        *,
        chosen_model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        role: str,
        call_timeout: float | None = None,
    ) -> dict[str, Any]:
        use_json_format = self._supports_json_mode()
        omit_temperature = _model_omits_temperature(chosen_model)
        rate_limit_attempt = 0
        parse_attempt = 0
        last_err: Exception | None = None

        while True:
            kwargs: dict[str, Any] = {
                "model": chosen_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
            if not omit_temperature:
                kwargs["temperature"] = temperature if parse_attempt == 0 else 0.0
            if call_timeout is not None:
                kwargs["timeout"] = call_timeout
            if use_json_format:
                kwargs["response_format"] = {"type": "json_object"}
            try:
                resp = self._client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or "{}"
                usage = getattr(resp, "usage", None)
                if usage:
                    details = getattr(usage, "prompt_tokens_details", None)
                    if isinstance(details, dict):
                        cached_tok = int(details.get("cached_tokens", 0) or 0)
                    else:
                        cached_tok = int(getattr(details, "cached_tokens", 0) or 0)
                    self._tracker.record(
                        role,
                        int(getattr(usage, "prompt_tokens", 0) or 0),
                        int(getattr(usage, "completion_tokens", 0) or 0),
                        chosen_model,
                        cached_tokens=cached_tok,
                    )
                else:
                    self._tracker.record(role, 0, 0, chosen_model)
                return extract_json_object(content)
            except Exception as exc:
                last_err = exc
                if not omit_temperature and _is_temperature_unsupported_error(exc):
                    omit_temperature = True
                    continue
                if _is_rate_limit_error(exc) and rate_limit_attempt < len(self._retry_delays):
                    delay = self._retry_delays[rate_limit_attempt]
                    rate_limit_attempt += 1
                    self._sleep(delay)
                    continue
                if use_json_format and "response_format" in str(exc).lower():
                    use_json_format = False
                    continue
                if parse_attempt == 0 and not _is_model_fallback_error(exc):
                    parse_attempt += 1
                    continue
                break

        raise RuntimeError(f"LLM JSON call failed for role={role}: {last_err}") from last_err

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.2,
        role: str = "general",
    ) -> dict[str, Any]:
        chosen_model = self._resolve_model_for_role(role, explicit_model=model)
        if self.provider == "gemini" and self._critic_fallback_active and chosen_model != self.default_model:
            chosen_model = self.default_model
        # Bound non-default Gemini critic latency so slow free-tier calls fall back swiftly to Flash-Lite
        is_gemini_critic_fallbackable = self.provider == "gemini" and chosen_model != self.default_model
        call_timeout = min(self._timeout, 15.0) if is_gemini_critic_fallbackable else None
        try:
            return self._invoke_with_retries(
                chosen_model=chosen_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                role=role,
                call_timeout=call_timeout,
            )
        except Exception as exc:
            # On Gemini free tier, fall back cleanly to gemini-3.5-flash-lite on 429/503/404/timeout.
            if is_gemini_critic_fallbackable and _is_model_fallback_error(exc):
                self._critic_fallback_active = True
                return self._invoke_with_retries(
                    chosen_model=self.default_model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    role=role,
                )
            # On OpenAI, fall back cleanly to gpt-4.1 / gpt-4o if the chosen model is unavailable.
            if self.provider == "openai" and _is_model_fallback_error(exc):
                for fb_model in OPENAI_FALLBACK_MODELS:
                    if fb_model == chosen_model:
                        continue
                    try:
                        return self._invoke_with_retries(
                            chosen_model=fb_model,
                            system_prompt=system_prompt,
                            user_prompt=user_prompt,
                            temperature=temperature,
                            role=role,
                        )
                    except Exception:
                        continue
            raise
