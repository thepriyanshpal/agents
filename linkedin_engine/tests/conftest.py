"""Shared pytest fixtures for linkedin_engine tests."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import pytest

from linkedin_engine.db import Database
from linkedin_engine.models import TopicCandidate
from linkedin_engine.research import DEFAULT_CONFIG_DIR, load_yaml


class ScriptedLLM:
    """Deterministic fake LLM returning scripted JSON payloads by role or queue."""

    def __init__(self, responses: list[dict[str, Any]] | None = None, by_role: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self._queue: deque[dict[str, Any]] = deque(responses or [])
        self._by_role: dict[str, deque[dict[str, Any]]] = {
            k: deque(v) for k, v in (by_role or {}).items()
        }
        self.calls: list[dict[str, Any]] = []

    @property
    def usage_summary(self) -> dict[str, Any]:
        return {
            "calls": len(self.calls),
            "prompt_tokens": len(self.calls) * 500,
            "completion_tokens": len(self.calls) * 300,
            "estimated_cost_usd": round(len(self.calls) * 0.001, 4),
            "by_role": {},
        }

    def chat_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        temperature: float = 0.2,
        role: str = "general",
    ) -> dict[str, Any]:
        self.calls.append({"role": role, "temperature": temperature, "user_prompt": user_prompt})
        if role in self._by_role and self._by_role[role]:
            q = self._by_role[role]
            return q.popleft() if len(q) > 1 else q[0]
        if self._queue:
            return self._queue.popleft() if len(self._queue) > 1 else self._queue[0]
        raise AssertionError(f"ScriptedLLM ran out of responses for role={role}")


@pytest.fixture(autouse=True)
def _disable_real_telegram_in_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any unit test from sending real Telegram HTTP alerts using local .env credentials."""
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "")


@pytest.fixture
def config_dir() -> Path:
    return DEFAULT_CONFIG_DIR


@pytest.fixture
def profile_cfg(config_dir: Path) -> dict[str, Any]:
    return load_yaml(config_dir / "profile.yaml")


@pytest.fixture
def sources_cfg(config_dir: Path) -> dict[str, Any]:
    return load_yaml(config_dir / "sources.yaml")


@pytest.fixture
def tmp_db(tmp_path: Path) -> Database:
    return Database(tmp_path / "test_linkedin.db")


@pytest.fixture
def sample_topic(tmp_db: Database) -> TopicCandidate:
    topic = TopicCandidate(
        source_type="local_notes",
        source_name="AI Engineer Notes",
        title="KV Cache + PagedAttention: Why Long Contexts OOM in Production",
        url="local://notes/kv-cache",
        raw_content=(
            "KV Cache stores Key and Value tensors for past tokens so autoregressive decoding "
            "avoids recomputing attention over the entire prefix. Memory grows linearly with "
            "sequence length, batch size, layers, and heads. Without PagedAttention, contiguous "
            "pre-allocation wastes 60-80% of GPU HBM through fragmentation. Failure modes: "
            "sudden OOM spikes under concurrent long prompts, TTFT vs throughput tradeoffs."
        ),
        pillar="ai_systems_failure_modes",
        curiosity_score=88.0,
        dedup_hash="abc1234567890def",
    )
    topic.id = tmp_db.insert_topic(topic)
    return topic


def valid_carousel_draft_payload() -> dict[str, Any]:
    return {
        "hook": "Your LLM server did not OOM because the model weights grew.\nIt OOMed because the KV cache fragmented your GPU HBM.",
        "caption": (
            "Your LLM server did not OOM because the model weights grew.\n"
            "It OOMed because the KV cache fragmented your GPU HBM.\n\n"
            "When serving autoregressive LLMs, caching past Key and Value tensors avoids recomputing "
            "attention for every generated token. The catch is that KV cache size scales linearly with "
            "sequence length, batch size, layers, and attention heads.\n\n"
            "Traditional contiguous allocation reserves memory for max sequence length upfront, wasting "
            "60-80% of HBM before requests even finish. PagedAttention fixes this by splitting KV cache "
            "into fixed-size non-contiguous blocks, just like OS virtual memory.\n\n"
            "I mapped the exact memory math and failure modes across 6 slides below.\n\n"
            "What surprised you most the first time you profiled KV cache memory under concurrent long prompts?"
        ),
        "hashtags": ["#AIEngineering", "#LLMs", "#SystemsEngineering"],
        "document_title": "KV Cache & PagedAttention Failure Modes",
        "slides": [
            {"slide_number": 1, "kicker": "DEEP DIVE", "headline": "Why LLM Servers OOM Under Long Contexts", "bullets": ["The real memory culprit is KV cache fragmentation."], "callout": "Swipe for the systems breakdown ->", "code_or_metric": ""},
            {"slide_number": 2, "kicker": "THE MECHANISM", "headline": "What KV Cache Actually Stores", "bullets": ["Caches K and V tensors for every prior token.", "Avoids O(n^2) recomputation during decoding."], "callout": "Fast tokens, rising HBM footprint.", "code_or_metric": "Memory ~ 2 * layers * heads * d_head * seq_len * batch"},
            {"slide_number": 3, "kicker": "FAILURE MODE 1", "headline": "Contiguous Pre-Allocation Wastes HBM", "bullets": ["Reserving max_seq_len per request leaves huge unused gaps.", "Fragmentation can waste 60-80% of available KV memory."], "callout": "GPU looks full while doing little useful work.", "code_or_metric": ""},
            {"slide_number": 4, "kicker": "THE FIX", "headline": "How PagedAttention Borrows OS Virtual Memory", "bullets": ["Splits KV cache into fixed-size blocks on demand.", "Logical token sequence maps to physical GPU blocks via a block table."], "callout": "Near-zero internal fragmentation.", "code_or_metric": ""},
            {"slide_number": 5, "kicker": "PRODUCTION TRADEOFF", "headline": "TTFT vs. Concurrent Throughput", "bullets": ["Long shared system prompts benefit heavily from prefix caching.", "Monitor cache utilization before scaling GPU replicas."], "callout": "Instrument HBM pressure per batch, not just GPU utilization.", "code_or_metric": ""},
            {"slide_number": 6, "kicker": "CHECKLIST", "headline": "3 Checks Before Deploying Long-Context LLMs", "bullets": ["Cap max_model_len to what your workload truly needs.", "Enable PagedAttention / prefix caching in vLLM.", "Load-test concurrent long prompts, not single requests."], "callout": "Save this before your next inference sizing review.", "code_or_metric": ""},
        ],
        "sources_used": ["AI Engineer Notes: KV Cache + PagedAttention"],
    }
