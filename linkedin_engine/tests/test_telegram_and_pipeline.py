"""Tests for Telegram weekly digest and end-to-end daily/analytics/weekly pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import DryRunAdapter
from linkedin_engine.pipeline import run_analytics_sync, run_daily_publish, run_weekly_review
from linkedin_engine.telegram_bot import TelegramNotifier
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload


def test_end_to_end_pipeline_and_telegram_digest(tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path):
    carousel_payload = valid_carousel_draft_payload()
    diagram_payload = {
        "hook": "Fixed-size chunking silently breaks RAG recall before your LLM ever sees a token.\nHere is why hybrid retrieval + reranking changes the math.",
        "caption": (
            "Fixed-size chunking silently breaks RAG recall before your LLM ever sees a token.\n"
            "Here is why hybrid retrieval + reranking changes the math.\n\n"
            "Most teams debug their system prompt when a RAG assistant hallucinates. "
            "In practice, splitting tables or error codes mid-boundary means the right passage "
            "never enters the top-k context window.\n\n"
            "Pairing semantic or recursive chunking with BM25 + dense retrieval and a lightweight "
            "cross-encoder reranker catches exact identifiers that pure cosine similarity misses.\n\n"
            "Which retrieval failure mode cost you the most debugging hours recently?"
        ),
        "hashtags": ["#RAG", "#AIEngineering", "#LLMs"],
        "diagram": {
            "title": "Why Naive RAG Retrieval Fails",
            "subtitle": "Where recall breaks before generation starts",
            "layout": "flow",
            "nodes": [
                {"title": "Raw Docs", "subtitle": "Tables, logs, and nested headers", "highlight": False},
                {"title": "Fixed-Size Chunking", "subtitle": "Cuts definitions and error codes in half", "highlight": True},
                {"title": "Hybrid Search + Rerank", "subtitle": "BM25 + dense vectors + cross-encoder", "highlight": False},
                {"title": "Grounded Answer", "subtitle": "High recall context reaches the LLM", "highlight": False},
            ],
            "footer_takeaway": "Measure retrieval recall@k before tuning prompts.",
        },
        "sources_used": ["AI Engineer Notes"],
    }

    # Respond flexibly regardless of which format the bandit picks
    class FormatAwareLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            self.calls.append({"role": role})
            if role.startswith("writer"):
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return diagram_payload
                return carousel_payload
            return {
                "score": 9.2,
                "hook_score": 9.1,
                "save_worthiness_score": 9.3,
                "unsupported_claims": [],
                "slop_flags": [],
                "hard_fail": False,
                "rationale": "Strong, grounded, authentic post.",
                "fix_instructions": [],
            }

    sent_messages: list[dict] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        sent_messages.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 42}})

    adapter = DryRunAdapter()
    llm = FormatAwareLLM()

    with httpx.Client(transport=httpx.MockTransport(tg_handler)) as tg_client:
        notifier = TelegramNotifier(bot_token="123:ABC", chat_id="99999", http_client=tg_client)

        pub = run_daily_publish(
            db=tmp_db,
            llm=llm,
            adapter=adapter,
            notifier=notifier,
            profile=profile_cfg,
            sources=sources_cfg,
            artifacts_dir=tmp_path / "artifacts",
            config_dir=config_dir,
            include_web_research=False,
        )
        assert pub["status"] == "published"
        assert pub["critic_score"] >= 8.5

        # Second call same day hits idempotency guard
        dup = run_daily_publish(
            db=tmp_db,
            llm=llm,
            adapter=adapter,
            notifier=notifier,
            profile=profile_cfg,
            sources=sources_cfg,
            artifacts_dir=tmp_path / "artifacts",
            config_dir=config_dir,
            include_web_research=False,
        )
        assert dup["status"] == "skipped_already_published_today"

        # Sync analytics & optimize
        sync = run_analytics_sync(db=tmp_db, adapter=adapter, profile=profile_cfg)
        assert sync["synced_posts"] == 1
        assert sync["follower_count"] == 1025

        # Weekly Telegram review
        review = run_weekly_review(db=tmp_db, adapter=adapter, notifier=notifier, profile=profile_cfg)
        assert review["telegram"]["sent"] is True
        assert len(sent_messages) == 1
        digest_text = sent_messages[0]["text"]
        assert "500,000" in digest_text
        assert "Posts shipped: 1" in digest_text
        assert "AUTONOMOUS STRATEGY WEIGHTS" in digest_text
        assert "Fail-closed critic: 100% pass rate" in digest_text
