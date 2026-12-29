"""Tests for Telegram weekly visual dashboard, multipart sendPhoto, and end-to-end pipeline orchestration."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from PIL import Image

from linkedin_engine import cli as engine_cli
from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import DryRunAdapter
from linkedin_engine.pipeline import run_analytics_sync, run_daily_publish, run_weekly_review
from linkedin_engine.telegram_bot import TelegramNotifier
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.visuals import render_weekly_analytics_dashboard_png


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

    sent_requests: list[dict] = []

    def tg_handler(request: httpx.Request) -> httpx.Response:
        sent_requests.append(
            {
                "url": str(request.url),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content,
            }
        )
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

        # Weekly Telegram visual dashboard + concise executive caption via sendPhoto
        review = run_weekly_review(
            db=tmp_db,
            adapter=adapter,
            notifier=notifier,
            profile=profile_cfg,
            artifacts_dir=tmp_path / "artifacts",
        )
        assert review["telegram"]["sent"] is True
        assert review["telegram"]["mode"] == "photo"
        dash_path = Path(review["dashboard_path"])
        assert dash_path.exists()
        with Image.open(dash_path) as im:
            assert im.size == (1200, 1500)

        assert len(sent_requests) == 1
        req = sent_requests[0]
        assert req["url"].endswith("/bot123:ABC/sendPhoto")
        assert "multipart/form-data" in req["content_type"]
        assert b"\x89PNG" in req["body"]

        digest_text = review["digest"]
        assert len(digest_text) <= 700
        assert "LinkedIn Weekly Snapshot" in digest_text
        assert "500,000" in digest_text
        assert "1 posts" in digest_text
        assert "Critic 100% pass" in digest_text
        assert "Spend: $" in digest_text
        assert digest_text.encode("utf-8") in req["body"]


def test_telegram_send_photo_multipart_caption_and_fallback(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "env-token:XYZ")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "77777")

    # Explicit empty credentials must NEVER inherit env vars
    silent = TelegramNotifier(bot_token="", chat_id="")
    assert silent.is_configured is False
    assert silent.send_photo(tmp_path / "nope.png", caption="test")["sent"] is False

    png_path = render_weekly_analytics_dashboard_png(
        tmp_path / "preview.png",
        report_date="2026-12-29",
        current_followers=11581,
    )
    caption = (
        "LinkedIn Weekly Snapshot — 2026-12-29\n"
        "Followers: 11,581 (+120 7D) | 2.3% of 500,000 goal\n"
        "7D: 3 posts | 14,200 imp | 62 saves | 24 cmt | 8 reposts\n"
        "Health: Critic 100% pass | Spend: $0.00"
    )
    assert len(caption) <= 900

    captured: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "url": str(request.url),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content,
            }
        )
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 99}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        notifier = TelegramNotifier(bot_token="bot:TOKEN", chat_id="55555", http_client=client)
        res = notifier.send_photo(png_path, caption=caption)
        assert res["sent"] is True
        assert res["mode"] == "photo"
        assert len(captured) == 1
        assert captured[0]["url"].endswith("/botbot:TOKEN/sendPhoto")
        assert "multipart/form-data" in captured[0]["content_type"]
        assert b"\x89PNG" in captured[0]["body"]
        assert caption.encode("utf-8") in captured[0]["body"]

        # Missing file falls back cleanly to sendMessage
        fallback_res = notifier.send_photo(tmp_path / "missing.png", caption="fallback text")
        assert fallback_res["sent"] is True
        assert len(captured) == 2
        assert captured[1]["url"].endswith("/botbot:TOKEN/sendMessage")
        assert json.loads(captured[1]["body"].decode("utf-8"))["text"] == "fallback text"


def test_smoke_dry_run_never_spams_real_telegram(tmp_path: Path, config_dir: Path, monkeypatch, capsys):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "real-secret:TOKEN")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "123456789")

    carousel_payload = valid_carousel_draft_payload()

    class SmokeFakeLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return {
                        "hook": "Fixed-size chunking silently breaks RAG recall before generation even starts.",
                        "caption": (
                            "Fixed-size chunking silently breaks RAG recall before generation even starts.\n\n"
                            "Splitting tables and error codes across arbitrary token boundaries prevents the right "
                            "passage from ever reaching top-k context before the model even generates a single token. "
                            "Hybrid BM25 + dense vectors + cross-encoder reranking fixes this deterministically.\n\n"
                            "Which retrieval bug cost you the most debugging time?"
                        ),
                        "hashtags": ["#RAG", "#AIEngineering", "#LLMs"],
                        "diagram": {
                            "title": "RAG Recall Bottleneck",
                            "subtitle": "Chunking vs hybrid retrieval",
                            "layout": "flow",
                            "nodes": [
                                {"title": "Raw Docs", "subtitle": "Tables and logs", "highlight": False},
                                {"title": "Hybrid + Rerank", "subtitle": "BM25 + dense + cross-encoder", "highlight": True},
                            ],
                            "footer_takeaway": "Measure recall@k before tuning prompts.",
                        },
                        "sources_used": ["AI Engineer Notes"],
                    }
                if "TARGET FORMAT: text" in user_prompt:
                    return {
                        "hook": "Everyone tunes prompts when the retriever handed the model half a table.",
                        "caption": (
                            "Everyone tunes prompts when the retriever handed the model half a table.\n\n"
                            "Half of production LLM hallucinations are retrieval slicing bugs wearing an AI hat. "
                            "Fix chunk boundaries and measure recall@k before rewriting your system prompt.\n\n"
                            "What retrieval failure bit your stack most recently?"
                        ),
                        "hashtags": ["#RAG", "#AIEngineering", "#LLMs"],
                        "sources_used": ["AI Engineer Notes"],
                    }
                return carousel_payload
            return {
                "score": 9.2,
                "hook_score": 9.1,
                "save_worthiness_score": 9.2,
                "unsupported_claims": [],
                "slop_flags": [],
                "hard_fail": False,
                "rationale": "Strong post.",
                "fix_instructions": [],
            }

    telegram_http_calls: list[str] = []
    original_post = httpx.Client.post

    def guarded_post(self, url, *args, **kwargs):
        if "api.telegram.org" in str(url):
            telegram_http_calls.append(str(url))
            raise AssertionError(f"smoke-dry-run attempted real Telegram request: {url}")
        return original_post(self, url, *args, **kwargs)

    monkeypatch.setattr(engine_cli, "OpenAILLMClient", SmokeFakeLLM)
    monkeypatch.setattr(httpx.Client, "post", guarded_post)

    rc = engine_cli.main(
        [
            "smoke-dry-run",
            "--db",
            str(tmp_path / "smoke.db"),
            "--artifacts",
            str(tmp_path / "artifacts"),
            "--config-dir",
            str(config_dir),
            "--no-web",
            "--slot",
            "morning_build",
        ]
    )
    assert rc == 0
    assert telegram_http_calls == []
    out = json.loads(capsys.readouterr().out)
    assert out["publish"]["status"] == "published"
    assert out["weekly_review"]["telegram"]["sent"] is False
    assert out["weekly_review"]["telegram"]["reason"] == "telegram_not_configured"
    assert Path(out["weekly_review"]["dashboard_path"]).exists()
