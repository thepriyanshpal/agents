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
            auto_publish=True,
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
            auto_publish=True,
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


def test_human_in_the_loop_weekly_approval_gate_and_cli_lifecycle(
    tmp_path: Path, config_dir: Path, profile_cfg, sources_cfg, monkeypatch, capsys
):
    """Default autonomous mode has require_human_approval=False with strict 82+/100 critic gate;
    optional manual queue-draft/approve-draft/publish-approved workflow remains fully functional."""
    assert profile_cfg["approval"]["require_human_approval"] is False
    assert profile_cfg["quality_gate"]["min_editorial_score_100"] == 82

    carousel_payload = valid_carousel_draft_payload()
    carousel_payload["narrative_perspective"] = "learning_journey"
    carousel_payload["claims_to_verify"] = ["Verify 60-80% HBM fragmentation figure in vLLM paper."]

    class ApprovalFakeLLM(ScriptedLLM):
        _idx = 0
        _hooks = [
            "An 80GB GPU can run out of memory long before model weights fill a quarter of VRAM.\nHere is what quietly eats the rest.",
            "Ten concurrent requests turned a sub-second local LLM demo into a forty-second queue.\nThe GPU compute cores barely broke a sweat.",
            "Most teams debug their system prompt when retrieval sliced the table header clean off.\nThe model never even saw the right row.",
        ]

        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                hook = self._hooks[self._idx % len(self._hooks)]
                self._idx += 1
                if "TARGET FORMAT: pdf_carousel" in user_prompt:
                    p = dict(carousel_payload)
                    p["hook"] = hook
                    p["caption"] = hook + "\n\n" + carousel_payload["caption"].split("\n\n", 1)[-1]
                    return p
                return {
                    "hook": hook,
                    "caption": (
                        f"{hook}\n\n"
                        "While studying how concurrent inference and retrieval pipelines behave under load, "
                        "it becomes obvious how often architectural bottlenecks masquerade as hardware shortages. "
                        "Measuring memory utilization and retrieval boundaries before adding GPUs protects both latency and cloud spend.\n\n"
                        "Where did your biggest hidden infrastructure tax show up first?"
                    ),
                    "hashtags": ["#AIEngineering", "#LLMs"],
                    "narrative_perspective": "learning_journey",
                    "claims_to_verify": ["Verify KV-cache allocation behavior across serving frameworks."],
                    "visual_suggestion": "Minimalist two-panel engineering visual showing memory lanes.",
                    "wit_card": {
                        "kicker": "ASSUMPTION VS REALITY",
                        "headline": "Hardware Spend vs Serving Efficiency",
                        "left_label": "ASSUMPTION",
                        "left_body": "Add more GPUs whenever concurrent latency spikes.",
                        "right_label": "REALITY",
                        "right_body": "Unoptimized batching and memory fragmentation starve existing GPUs.",
                        "takeaway": "Audit serving architecture before scaling hardware.",
                    },
                    "diagram": {
                        "title": "Inference Serving Bottleneck",
                        "subtitle": "Where latency builds under concurrency",
                        "layout": "flow",
                        "nodes": [
                            {"title": "Concurrent Requests", "subtitle": "10+ prompts arrive together", "highlight": False},
                            {"title": "Naive Queueing", "subtitle": "GPU idles while prompts wait", "highlight": True},
                            {"title": "Continuous Batching", "subtitle": "Token-level scheduling keeps compute busy", "highlight": False},
                        ],
                        "footer_takeaway": "Measure serving efficiency before buying GPUs.",
                    },
                    "sources_used": ["AI Engineer Notes"],
                }
            return {
                "score": 9.2,
                "score_100": 90,
                "rubric_breakdown": {
                    "hook_curiosity": 18,
                    "storytelling_emotional_depth": 18,
                    "technical_accuracy_depth": 18,
                    "originality_authenticity": 14,
                    "clarity_readability": 9,
                    "business_practical_insight": 9,
                    "memorability": 4,
                },
                "perspective_reviews": {
                    "beginner": "Clear and intuitive.",
                    "senior_engineer": "Technically accurate.",
                    "founder": "Sharp cost awareness.",
                    "linkedin_scroller": "Strong opening tension.",
                },
                "drop_off_sentence": "The transition into the closing question could be tighter.",
                "unsupported_claims": [],
                "fabricated_personal_claims": [],
                "claims_requiring_verification": ["Verify serving throughput ratio under batch size 16."],
                "hard_fail": False,
                "rationale": "Strong draft.",
                "fix_instructions": [],
            }

    db_path = tmp_path / "approval.db"
    art_dir = tmp_path / "art"
    monkeypatch.setattr(engine_cli, "OpenAILLMClient", ApprovalFakeLLM)

    # 1. publish-approved with empty queue returns no_approved_draft_ready cleanly (exit 0)
    rc_empty = engine_cli.main([
        "publish-approved", "--db", str(db_path), "--artifacts", str(art_dir),
        "--config-dir", str(config_dir), "--adapter", "dry_run", "--slot", "morning_build",
    ])
    assert rc_empty == 0
    empty_out = json.loads(capsys.readouterr().out)
    assert empty_out["status"] == "no_approved_draft_ready"

    # 2. queue-draft (or run-daily --require-approval) queues pending_approval & NEVER publishes live
    rc_q = engine_cli.main([
        "queue-draft", "--db", str(db_path), "--artifacts", str(art_dir),
        "--config-dir", str(config_dir), "--adapter", "dry_run", "--no-web", "--slot", "morning_build",
    ])
    assert rc_q == 0
    q_out = json.loads(capsys.readouterr().out)
    assert q_out["status"] == "pending_approval"
    assert q_out["critic_score_100"] == 90
    draft_id = int(q_out["draft_id"])
    db = Database(db_path)
    assert len(db.list_posts(since_days=7)) == 0
    assert len(db.list_drafts_by_status("pending_approval")) == 1

    # 3. list-pending shows the queued draft
    rc_list = engine_cli.main([
        "list-pending", "--db", str(db_path), "--artifacts", str(art_dir), "--config-dir", str(config_dir),
    ])
    assert rc_list == 0
    list_out = json.loads(capsys.readouterr().out)
    assert list_out["pending_count"] == 1
    assert list_out["drafts"][0]["draft_id"] == draft_id
    assert list_out["drafts"][0]["critic_score_100"] == 90

    # 4. approve-draft marks it approved, then publish-approved publishes it!
    rc_app = engine_cli.main([
        "approve-draft", "--db", str(db_path), "--artifacts", str(art_dir),
        "--config-dir", str(config_dir), "--draft-id", str(draft_id),
    ])
    assert rc_app == 0
    assert json.loads(capsys.readouterr().out)["status"] == "approved"

    rc_pub = engine_cli.main([
        "publish-approved", "--db", str(db_path), "--artifacts", str(art_dir),
        "--config-dir", str(config_dir), "--adapter", "dry_run", "--slot", "morning_build",
    ])
    assert rc_pub == 0
    pub_out = json.loads(capsys.readouterr().out)
    assert pub_out["status"] == "published"
    assert pub_out["draft_id"] == draft_id
    assert len(db.list_posts(since_days=7)) == 1
    assert db.get_draft(draft_id).status == "published"

    # 5. generate-weekly-batch queues 2 distinct pending_approval drafts & reject-draft rejects one cleanly
    rc_batch = engine_cli.main([
        "generate-weekly-batch", "--db", str(db_path), "--artifacts", str(art_dir),
        "--config-dir", str(config_dir), "--adapter", "dry_run", "--no-web", "--count", "2",
    ])
    assert rc_batch == 0
    batch_out = json.loads(capsys.readouterr().out)
    assert batch_out["queued_count"] == 2
    d1, d2 = batch_out["queued_draft_ids"]
    rc_rej = engine_cli.main([
        "reject-draft", "--db", str(db_path), "--artifacts", str(art_dir),
        "--config-dir", str(config_dir), "--draft-id", str(d1),
    ])
    assert rc_rej == 0
    assert json.loads(capsys.readouterr().out)["status"] == "rejected"
    assert db.get_draft(d1).status == "rejected"
    assert db.get_draft(d2).status == "pending_approval"


def test_autonomous_auto_publish_enforces_strict_82_floor_and_skips_weak_slots(
    tmp_path: Path, config_dir: Path, profile_cfg, monkeypatch, capsys
):
    """Default autonomous run-daily skips cleanly on score_100=81 (< 82 floor) and publishes cleanly on 82."""
    carousel_payload = valid_carousel_draft_payload()
    carousel_payload["narrative_perspective"] = "learning_journey"

    def _make_llm(score_100: int):
        class FloorLLM(ScriptedLLM):
            _n = 0
            _hooks = [
                "A forty-gigabyte VRAM budget can vanish long before weights fill a quarter of memory.\nHere is what consumes the rest.",
                "Fifty concurrent prompts turned a snappy local LLM into a thirty-second wait.\nThe compute cores barely stayed busy.",
                "Why switching serving schedulers cut p99 latency more than doubling GPU hardware.\nMemory layout was hiding the bill.",
                "Two users saw instant tokens while user thirty waited twenty seconds.\nStatic batching quietly serialized the queue.",
            ]

            def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
                if role.startswith("writer"):
                    h = self._hooks[self._n % len(self._hooks)]
                    self._n += 1
                    if "TARGET FORMAT: pdf_carousel" in user_prompt:
                        p = dict(carousel_payload)
                        p["hook"] = h
                        p["caption"] = h + "\n\n" + carousel_payload["caption"].split("\n\n", 1)[-1]
                        return p
                    return {
                        "hook": h,
                        "caption": (
                            f"{h}\n\n"
                            "While studying how concurrent LLM inference servers schedule requests under load, "
                            "it becomes clear how quickly naive queueing and contiguous memory allocation waste paid GPU capacity. "
                            "Auditing serving efficiency before buying larger instances protects both latency and infrastructure budgets.\n\n"
                            "What bottleneck surprised you most when scaling model inference?"
                        ),
                        "hashtags": ["#AIEngineering", "#LLMs"],
                        "narrative_perspective": "learning_journey",
                        "wit_card": {
                            "kicker": "ASSUMPTION VS REALITY",
                            "headline": "Hardware Spend vs Serving Efficiency",
                            "left_label": "ASSUMPTION",
                            "left_body": "Add more GPUs whenever concurrent latency spikes.",
                            "right_label": "REALITY",
                            "right_body": "Naive batching and KV fragmentation starve existing GPUs.",
                            "takeaway": "Audit serving architecture before scaling hardware.",
                        },
                        "diagram": {
                            "title": "Inference Serving Bottleneck",
                            "subtitle": "Where latency builds under concurrency",
                            "layout": "flow",
                            "nodes": [
                                {"title": "Concurrent Requests", "subtitle": "50 prompts arrive together", "highlight": False},
                                {"title": "Naive Queueing", "subtitle": "GPU idles while prompts wait", "highlight": True},
                                {"title": "Continuous Batching", "subtitle": "Token-level scheduling keeps compute busy", "highlight": False},
                            ],
                            "footer_takeaway": "Measure serving efficiency before buying GPUs.",
                        },
                        "sources_used": ["AI Engineer Notes"],
                    }
                return {
                    "score": 9.2,
                    "score_100": score_100,
                    "rubric_breakdown": {
                        "hook_curiosity": 16,
                        "storytelling_emotional_depth": 16,
                        "technical_accuracy_depth": 17,
                        "originality_authenticity": 12,
                        "clarity_readability": 8,
                        "business_practical_insight": 8,
                        "memorability": 4 if score_100 == 81 else 5,
                    },
                    "perspective_reviews": {
                        "beginner": "Clear.", "senior_engineer": "Accurate.",
                        "founder": "Cost-aware.", "linkedin_scroller": "Engaging.",
                    },
                    "unsupported_claims": [],
                    "fabricated_personal_claims": [],
                    "hard_fail": False,
                    "rationale": "Evaluated.",
                    "fix_instructions": ["Sharpen tension."],
                }

        return FloorLLM

    # 81/100 -> circuit breaker skips slot cleanly (exit 0, 0 posts published!)
    db_fail = tmp_path / "floor_81.db"
    monkeypatch.setattr(engine_cli, "OpenAILLMClient", _make_llm(81))
    rc_81 = engine_cli.main([
        "run-daily", "--db", str(db_fail), "--artifacts", str(tmp_path / "art81"),
        "--config-dir", str(config_dir), "--adapter", "dry_run", "--no-web", "--slot", "morning_build",
    ])
    assert rc_81 == 0
    out_81 = json.loads(capsys.readouterr().out)
    assert out_81["status"] == "circuit_breaker_rejected"
    assert len(Database(db_fail).list_posts(since_days=7)) == 0

    # 82/100 -> autonomous default run-daily publishes cleanly!
    db_pass = tmp_path / "floor_82.db"
    monkeypatch.setattr(engine_cli, "OpenAILLMClient", _make_llm(82))
    rc_82 = engine_cli.main([
        "run-daily", "--db", str(db_pass), "--artifacts", str(tmp_path / "art82"),
        "--config-dir", str(config_dir), "--adapter", "dry_run", "--no-web", "--slot", "morning_build",
    ])
    assert rc_82 == 0
    out_82 = json.loads(capsys.readouterr().out)
    assert out_82["status"] == "published"
    assert out_82["critic_score_100"] == 82
    assert len(Database(db_pass).list_posts(since_days=7)) == 1


def test_concept_anti_repetition_blocks_same_concept_within_14_day_window(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    """Two different candidate topics covering the same core concept (Ollama/vLLM/KV-cache concurrency)
    must be blocked for 14 days, forcing selection of a fresh topic and rotating repeated hook archetypes."""
    from datetime import datetime, timedelta, timezone
    from linkedin_engine.models import DraftContent, PublishedPost, TopicCandidate
    from linkedin_engine.pipeline import is_conceptually_duplicate_topic

    now = datetime(2026, 12, 29, 15, 0, tzinfo=timezone.utc)

    # Seed today's afternoon post about concurrent LLM inference (Ollama / vLLM / KV-cache)
    prior_topic_id = tmp_db.insert_topic(
        TopicCandidate(
            source_type="local_notes",
            source_name="Local Notes",
            title="Concurrent LLM Inference Under Load",
            raw_content="Static batching vs continuous batching and KV cache fragmentation.",
            pillar="ai_systems_failure_modes",
            curiosity_score=90.0,
            dedup_hash="prior-inference-topic",
            status="used",
        )
    )
    assert prior_topic_id is not None
    prior_draft_id = tmp_db.save_draft(
        DraftContent(
            topic_id=prior_topic_id,
            pillar="ai_systems_failure_modes",
            format="text",
            hook_archetype="counter_intuitive",
            slot="afternoon_wit",
            hook="A model that feels instant for one user can look broken at 50.\nOften, the GPU is just waiting badly.",
            caption=(
                "A model that feels instant for one user can look broken at 50.\n"
                "Most teams blame the GPU. Often, the GPU is just waiting badly.\n\n"
                "One prompt in Ollama tells you how fast the weights run. At 50 concurrent users, "
                "naive static batching and contiguous KV cache layout cause VRAM fragmentation. "
                "vLLM fixes this with continuous batching and PagedAttention."
            ),
            status="published",
        )
    )
    tmp_db.save_post(
        PublishedPost(
            draft_id=prior_draft_id,
            topic_id=prior_topic_id,
            adapter="zernio",
            external_post_id="ext-afternoon-1",
            linkedin_urn="urn:li:share:7543630579515383808",
            post_url="https://www.linkedin.com/feed/update/urn:li:share:7543630579515383808/",
            pillar="ai_systems_failure_modes",
            format="text",
            hook_archetype="counter_intuitive",
            publish_window="us_east_morning",
            slot="afternoon_wit",
            word_count=239,
            caption_preview=(
                "A model that feels instant for one user can look broken at 50.\n"
                "Most teams blame the GPU. Often, the GPU is just waiting badly.\n\n"
                "One prompt in Ollama tells you how fast the weights run, not what happens when 50 people hit "
                "the same server at once. Naive static batching holds short replies hostage while KV cache "
                "fragments VRAM; vLLM solves both with continuous batching and PagedAttention."
            ),
            published_at=(now - timedelta(hours=4)).isoformat(),
        )
    )

    dup_a = TopicCandidate(
        source_type="hn",
        source_name="Hacker News",
        title="Why LLM inference slows under concurrency",
        raw_content="How batching queues and GPU memory layout stall serving latency under load.",
        pillar="ai_systems_failure_modes",
        curiosity_score=98.0,
        dedup_hash="dup-inference-a",
    )
    dup_b = TopicCandidate(
        source_type="local_notes",
        source_name="AI Engineer Notes",
        title="Inference Servers (vLLM, Ollama): Failure Modes",
        raw_content="vLLM PagedAttention vs Ollama under concurrent requests.",
        pillar="ai_systems_failure_modes",
        curiosity_score=96.0,
        dedup_hash="dup-inference-b",
    )
    fresh = TopicCandidate(
        source_type="hn",
        source_name="Hacker News",
        title="PostgreSQL MVCC Vacuum Bloat Under High Write Churn",
        raw_content="How dead tuples accumulate in PostgreSQL autovacuum cycles and inflate p99 query latency.",
        pillar="production_automation_reality",
        curiosity_score=82.0,
        dedup_hash="fresh-pg-mvcc",
    )
    tmp_db.insert_topic(dup_a)
    tmp_db.insert_topic(dup_b)
    tmp_db.insert_topic(fresh)

    recent_within = tmp_db.list_recent_post_topics_and_previews(days=14, now=now)
    assert len(recent_within) == 1
    assert is_conceptually_duplicate_topic(dup_a, recent_within, now_utc=now) is True
    assert is_conceptually_duplicate_topic(dup_b, recent_within, now_utc=now) is True
    assert is_conceptually_duplicate_topic(fresh, recent_within, now_utc=now) is False

    # After the 14-day cooldown elapses, the concept becomes eligible again
    after_15d = now + timedelta(days=15)
    recent_expired = tmp_db.list_recent_post_topics_and_previews(days=14, now=after_15d)
    assert recent_expired == []
    assert is_conceptually_duplicate_topic(dup_a, recent_expired, now_utc=after_15d) is False

    # End-to-end run_daily_publish (with local_notes disabled so only our 3 topics compete) picks ONLY `fresh`
    isolated_sources = dict(sources_cfg)
    isolated_sources["local_notes"] = {"enabled": False}
    isolated_profile = dict(profile_cfg)
    isolated_profile["weekly_quotas"] = {
        "system_design_dissection": {"enabled": False},
        "ai_trajectory": {"enabled": False},
    }

    class FreshTopicLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                return {
                    "hook": "A Postgres table with half its rows deleted can still grow faster on disk every hour.\nAutovacuum lag quietly turns updates into silent bloat.",
                    "caption": (
                        "A Postgres table with half its rows deleted can still grow faster on disk every hour.\n"
                        "Autovacuum lag quietly turns updates into silent bloat.\n\n"
                        "While reading through PostgreSQL MVCC internals, one detail stood out: updates do not overwrite rows in place. "
                        "They write a fresh tuple version and leave the old one behind until vacuum reclaims dead space.\n\n"
                        "Under heavy write churn, lagging autovacuum workers let dead tuples pile up, inflating index scans and cloud IOPS spend "
                        "long before disk alerts fire. Watching dead-tuple ratios beats guessing at query plans."
                    ),
                    "hashtags": ["#PostgreSQL", "#BackendEngineering", "#SoftwareEngineering"],
                    "narrative_perspective": "learning_journey",
                    "wit_card": {
                        "kicker": "ASSUMPTION VS REALITY",
                        "headline": "Deletes vs. MVCC Disk Space",
                        "left_label": "ASSUMPTION",
                        "left_body": "Deleting old rows immediately shrinks table size and speeds up scans.",
                        "right_label": "REALITY",
                        "right_body": "Dead tuples linger until autovacuum clears them, bloating indexes and IOPS.",
                        "takeaway": "Monitor dead-tuple ratios and autovacuum lag under write churn.",
                    },
                    "sources_used": ["Hacker News"],
                }
            return {
                "score": 9.3,
                "score_100": 88,
                "rubric_breakdown": {
                    "hook_curiosity": 17,
                    "storytelling_emotional_depth": 17,
                    "technical_accuracy_depth": 18,
                    "originality_authenticity": 13,
                    "clarity_readability": 9,
                    "business_practical_insight": 9,
                    "memorability": 5,
                },
                "unsupported_claims": [],
                "fabricated_personal_claims": [],
                "hard_fail": False,
                "rationale": "Strong grounded breakdown.",
                "fix_instructions": [],
            }

    res = run_daily_publish(
        db=tmp_db,
        llm=FreshTopicLLM(),
        adapter=DryRunAdapter(),
        notifier=TelegramNotifier(bot_token="", chat_id=""),
        profile=isolated_profile,
        sources=isolated_sources,
        artifacts_dir=tmp_path / "anti_rep_art",
        config_dir=config_dir,
        include_web_research=False,
        slot="evening_curiosity",
        now_utc=now,
        auto_publish=True,
    )
    assert res["status"] == "published"
    assert res["topic_title"] == "PostgreSQL MVCC Vacuum Bloat Under High Write Churn"
    assert res["hook_archetype"] != "counter_intuitive"


def test_telegram_connect_error_retries_and_never_crashes_circuit_breaker(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    """Transient Telegram ConnectError must retry and return sent=False instead of crashing run_daily_publish."""
    attempts = {"count": 0}

    def failing_tg_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        raise httpx.ConnectError("[Errno 104] Connection reset by peer", request=request)

    with httpx.Client(transport=httpx.MockTransport(failing_tg_handler)) as broken_client:
        notifier = TelegramNotifier(
            bot_token="123:ABC",
            chat_id="99999",
            http_client=broken_client,
            max_retries=2,
            retry_backoff_seconds=0.0,
        )
        alert_res = notifier.send_alert("Test", "Detail")
        assert alert_res["sent"] is False
        assert "ConnectError" in alert_res["error"]
        assert attempts["count"] == 2

        # Circuit breaker tripping in run_daily_publish must exit cleanly even when Telegram resets the connection
        class LowScoreLLM(ScriptedLLM):
            def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
                if role.startswith("writer"):
                    return {
                        "hook": "Short technical hook about queue backpressure.\nSecond line of tension.",
                        "caption": (
                            "Short technical hook about queue backpressure.\nSecond line of tension.\n\n"
                            + ("Concrete systems discussion on bounded queues and memory pressure. " * 6)
                        ),
                        "hashtags": ["#BackendEngineering"],
                        "wit_card": {
                            "kicker": "REALITY",
                            "headline": "Queue Backpressure",
                            "left_label": "UNBOUNDED",
                            "left_body": "Memory grows until OOM.",
                            "right_label": "BOUNDED",
                            "right_body": "Fast failure protects workers.",
                            "takeaway": "Bound every queue.",
                        },
                        "sources_used": ["Notes"],
                    }
                return {
                    "score": 9.0,
                    "score_100": 75,
                    "rubric_breakdown": {
                        "hook_curiosity": 15,
                        "storytelling_emotional_depth": 12,
                        "technical_accuracy_depth": 15,
                        "originality_authenticity": 11,
                        "clarity_readability": 8,
                        "business_practical_insight": 9,
                        "memorability": 5,
                    },
                    "unsupported_claims": [],
                    "fabricated_personal_claims": [],
                    "hard_fail": False,
                    "rationale": "Below threshold.",
                    "fix_instructions": ["Sharpen."],
                }

        tight_profile = dict(profile_cfg)
        tight_profile["quality_gate"] = {
            **profile_cfg["quality_gate"],
            "max_revision_rounds": 0,
            "max_topic_fallbacks": 1,
        }
        res = run_daily_publish(
            db=tmp_db,
            llm=LowScoreLLM(),
            adapter=DryRunAdapter(),
            notifier=notifier,
            profile=tight_profile,
            sources=sources_cfg,
            artifacts_dir=tmp_path / "cb_art",
            config_dir=config_dir,
            include_web_research=False,
            slot="evening_curiosity",
            auto_publish=True,
        )
        assert res["status"] == "circuit_breaker_rejected"
        assert attempts["count"] == 4


def test_evening_curiosity_allows_crisp_single_comment_decision_draft(profile_cfg):
    """evening_curiosity ('03 / Would you ship it?') targets ~110-190 words (<= 1400 chars, <= 220 words)."""
    from linkedin_engine.critic import run_deterministic_checks
    from linkedin_engine.models import DraftContent, VisualArtifact, WitCardSpec

    body = (
        "Most debugging nightmares in agent pipelines have nothing to do with model weights.\n"
        "They happen when retry state silently carries corrupted context forward.\n\n"
        + ("Tracing tool execution paths step by step reveals hidden state bugs early. " * 12)
    ).strip()
    assert 950 < len(body) <= 1400
    assert len(body.split()) <= 220

    draft = DraftContent(
        topic_id=1,
        pillar="breaking_ai_teardowns",
        format="diagram_image",
        hook_archetype="failure_mode",
        slot="evening_curiosity",
        hook="Most debugging nightmares in agent pipelines have nothing to do with model weights.\nThey happen when retry state silently carries corrupted context forward.",
        caption=body,
        wit_card=WitCardSpec(
            kicker="WOULD YOU SHIP IT?",
            headline="Agent State Debugging",
            left_label="OPTION A / COST OF WRONG",
            left_body="Smarter prompts hide flaky tool calls until customers hit silent failures.",
            right_label="MY CALL / EVIDENCE TO FLIP",
            right_body="Trace state transitions first; flip only if replay tests prove zero drift.",
            takeaway="Inspect execution traces before shipping auto-retries.",
        ),
        visual=VisualArtifact(artifact_type="png", file_path="dummy.png", width=1080, height=1350, qa_passed=True),
    )
    assert run_deterministic_checks(draft, profile_cfg) == []


def test_schedule_exact_and_ist_slot_idempotency_prevents_double_post_on_backup_run(
    tmp_db: Database, tmp_path: Path, config_dir: Path, profile_cfg, sources_cfg
):
    """Early cron schedules via Zernio scheduledFor at exact target IST minute; backup cron skips with already_handled_today."""
    from datetime import datetime, timedelta, timezone
    from linkedin_engine.pipeline import IST_TZ, compute_slot_scheduled_for

    # Use a future weekday (next morning) so _is_future_schedule is deterministically True
    tomorrow_ist = (datetime.now(IST_TZ) + timedelta(days=2)).replace(hour=7, minute=30, second=0, microsecond=0)
    # Ensure it's a weekday
    while tomorrow_ist.weekday() >= 5:
        tomorrow_ist += timedelta(days=1)
    early_utc = tomorrow_ist.astimezone(timezone.utc)
    backup_utc = (tomorrow_ist + timedelta(minutes=40)).astimezone(timezone.utc)  # 08:10 IST
    late_utc = tomorrow_ist.replace(hour=8, minute=59).astimezone(timezone.utc)  # < 2 min before 09:00 IST
    past_utc = tomorrow_ist.replace(hour=9, minute=15).astimezone(timezone.utc)  # past 09:00 IST
    date_ist = tomorrow_ist.strftime("%Y-%m-%d")

    expected_target = tomorrow_ist.replace(hour=9, minute=0, second=0, microsecond=0).isoformat()
    assert compute_slot_scheduled_for("morning_build", profile_cfg, now_utc=early_utc) == expected_target
    assert compute_slot_scheduled_for("morning_build", profile_cfg, now_utc=late_utc) is None
    assert compute_slot_scheduled_for("morning_build", profile_cfg, now_utc=past_utc) is None

    carousel_payload = valid_carousel_draft_payload()
    carousel_payload["narrative_perspective"] = "learning_journey"

    class PassingLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            self.calls.append({"role": role, "temperature": temperature, "user_prompt": user_prompt})
            if role.startswith("writer"):
                if "TARGET FORMAT: pdf_carousel" in user_prompt:
                    return dict(carousel_payload)
                return {
                    "hook": "Why early cron scheduling beats waiting on busy CI queues.\nExact publish timing starts before the deadline.",
                    "caption": (
                        "Why early cron scheduling beats waiting on busy CI queues.\n"
                        "Exact publish timing starts before the deadline.\n\n"
                        "When scheduled jobs share a crowded runner queue, firing ninety minutes ahead and handing "
                        "the exact delivery timestamp to the publishing queue eliminates jitter without paid servers.\n\n"
                        "What scheduling pattern has kept your automation most predictable?"
                    ),
                    "hashtags": ["#AIEngineering", "#Automation"],
                    "narrative_perspective": "learning_journey",
                    "diagram": {
                        "title": "Exact-Minute Scheduling",
                        "subtitle": "Early CI run + native publish queue",
                        "layout": "flow",
                        "nodes": [
                            {"title": "Early CI Trigger", "subtitle": "08:15 IST primary run", "highlight": False},
                            {"title": "Idempotency Guard", "subtitle": "Per-(date_ist, slot) check", "highlight": True},
                            {"title": "Exact Publish", "subtitle": "09:00 IST via Zernio", "highlight": False},
                        ],
                        "footer_takeaway": "Absorb CI lag without shifting publish times.",
                    },
                    "sources_used": ["AI Engineer Notes"],
                }
            return {
                "score": 9.3,
                "score_100": 89,
                "rubric_breakdown": {
                    "hook_curiosity": 18,
                    "storytelling_emotional_depth": 18,
                    "technical_accuracy_depth": 18,
                    "originality_authenticity": 13,
                    "clarity_readability": 9,
                    "business_practical_insight": 8,
                    "memorability": 5,
                },
                "perspective_reviews": {
                    "beginner": "Clear.", "senior_engineer": "Accurate.",
                    "founder": "Useful.", "linkedin_scroller": "Engaging.",
                },
                "unsupported_claims": [],
                "fabricated_personal_claims": [],
                "hard_fail": False,
                "rationale": "Strong draft.",
                "fix_instructions": [],
            }

    llm = PassingLLM()
    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")

    # 1. Primary early cron (08:15 IST) schedules natively for exact 09:00 IST
    r1 = run_daily_publish(
        db=tmp_db,
        llm=llm,
        adapter=adapter,
        notifier=notifier,
        profile=profile_cfg,
        sources=sources_cfg,
        artifacts_dir=tmp_path / "sched_art",
        config_dir=config_dir,
        include_web_research=False,
        slot="morning_build",
        now_utc=early_utc,
        auto_publish=True,
        schedule_exact=True,
    )
    assert r1["status"] == "scheduled"
    assert r1["scheduled_for"] == expected_target
    assert adapter.publish_calls[-1]["scheduled_for"] == expected_target
    assert adapter.publish_calls[-1]["timezone"] == "Asia/Kolkata"
    assert tmp_db.has_slot_for_date("morning_build", date_ist) is True
    assert tmp_db.get_slot_status_for_date("morning_build", date_ist) == "scheduled"

    # 2. Backup catch-up cron (08:55 IST) MUST skip immediately with already_handled_today & ZERO extra LLM/publish calls
    calls_before = len(llm.calls)
    publishes_before = len(adapter.publish_calls)
    r2 = run_daily_publish(
        db=tmp_db,
        llm=llm,
        adapter=adapter,
        notifier=notifier,
        profile=profile_cfg,
        sources=sources_cfg,
        artifacts_dir=tmp_path / "sched_art",
        config_dir=config_dir,
        include_web_research=False,
        slot="morning_build",
        now_utc=backup_utc,
        auto_publish=True,
        schedule_exact=True,
    )
    assert r2["status"] == "already_handled_today"
    assert r2["existing_status"] == "scheduled"
    assert r2["date_ist"] == date_ist
    assert len(llm.calls) == calls_before
    assert len(adapter.publish_calls) == publishes_before


def test_run_daily_publish_defers_gpt_image_2_and_logs_accurate_gpt54_plus_image_cost_to_sqlite(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path, monkeypatch
):
    """End-to-end: rejected v1 does NOT call gpt-image-2; approved v2 calls it ONCE; SQLite logs exact $15/1M output + $0.032 image cost."""
    import base64
    import io
    import sqlite3
    from types import SimpleNamespace
    from PIL import ImageDraw

    import linkedin_engine.writer as writer_mod
    from linkedin_engine.llm import OpenAILLMClient

    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    for var in (
        "GEMINI_API_KEY",
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "LLM_CRITIC_MODEL",
        "OPENAI_WRITER_MODEL",
        "OPENAI_CRITIC_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)

    # Synthetic 1024x1536 PNG for fake gpt-image-2 response
    src = Image.new("RGB", (1024, 1536), (248, 250, 252))
    dr = ImageDraw.Draw(src)
    dr.rectangle([(80, 120), (944, 700)], fill=(13, 148, 136))
    dr.rectangle([(80, 780), (944, 1400)], fill=(37, 99, 235))
    buf = io.BytesIO()
    src.save(buf, format="PNG")
    fake_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    image_calls: list[dict] = []

    class FakeImageClient:
        class images:
            @staticmethod
            def generate(**kwargs):
                image_calls.append(kwargs)
                return SimpleNamespace(data=[SimpleNamespace(b64_json=fake_b64, url=None)])

    orig_render = writer_mod.render_ai_editorial_image

    def _patched_render(**kwargs):
        kwargs["enable_ai_images"] = True
        kwargs["image_client"] = FakeImageClient()
        return orig_render(**kwargs)

    monkeypatch.setattr(writer_mod, "render_ai_editorial_image", _patched_render)

    draft_payload = {
        "hook": "A Postgres table with half its rows deleted can still grow every hour.\nAutovacuum lag quietly turns updates into silent disk bloat.",
        "caption": (
            "A Postgres table with half its rows deleted can still grow every hour.\n"
            "Autovacuum lag quietly turns updates into silent disk bloat.\n\n"
            "While tracing PostgreSQL MVCC internals, one detail stood out: updates do not overwrite rows in place. "
            "They write a fresh tuple version and leave dead space behind until autovacuum reclaims it.\n\n"
            "Under heavy write churn, lagging vacuum workers inflate index scans and cloud IOPS spend long before "
            "disk alerts fire. Watching dead-tuple ratios beats guessing at query plans."
        ),
        "hashtags": ["#PostgreSQL", "#BackendEngineering"],
        "narrative_perspective": "learning_journey",
        "visual_suggestion": "Minimalist MVCC tuple blocks showing live vs dead tuples before and after autovacuum.",
        "diagram": {
            "title": "PostgreSQL MVCC Bloat",
            "subtitle": "How lagging autovacuum inflates IOPS",
            "layout": "flow",
            "nodes": [
                {"title": "1. Update", "subtitle": "Writes new tuple version", "highlight": False},
                {"title": "2. Dead Tuples", "subtitle": "Bloat slows index scans", "highlight": True},
                {"title": "3. Autovacuum", "subtitle": "Reclaims reusable pages", "highlight": False},
            ],
            "footer_takeaway": "Monitor dead-tuple ratios under write churn.",
        },
        "sources_used": ["AI Engineer Notes"],
    }
    fact_pass = {
        "score": 9.3,
        "unsupported_claims": [],
        "fabricated_personal_claims": [],
        "claims_requiring_verification": [],
        "hard_fail": False,
        "rationale": "Grounded.",
        "fix_instructions": [],
    }
    editorial_fail = {
        "score_100": 75,
        "rubric_breakdown": {
            "hook_curiosity": 14,
            "storytelling_emotional_depth": 14,
            "technical_accuracy_depth": 16,
            "originality_authenticity": 11,
            "clarity_readability": 8,
            "business_practical_insight": 8,
            "memorability": 4,
        },
        "hard_fail": False,
        "rationale": "Needs sharper tension.",
        "fix_instructions": ["Sharpen opening tension."],
    }
    editorial_pass = {
        "score_100": 89,
        "rubric_breakdown": {
            "hook_curiosity": 18,
            "storytelling_emotional_depth": 18,
            "technical_accuracy_depth": 18,
            "originality_authenticity": 13,
            "clarity_readability": 9,
            "business_practical_insight": 8,
            "memorability": 5,
        },
        "hard_fail": False,
        "rationale": "Strong draft.",
        "fix_instructions": [],
    }

    # 6 LLM calls: (v1 writer [gpt-5.4] + fact [gpt-4.1-mini] + editorial FAIL [gpt-4.1-mini])
    #            + (v2 revise [gpt-5.4] + fact [gpt-4.1-mini] + editorial PASS [gpt-4.1-mini])
    # Each call: prompt_tokens=10_000 (4_000 cached + 6_000 uncached), completion_tokens=1_000
    # gpt-5.4 per-call cost     = 0.006*2.50 + 0.004*0.25 + 0.001*15.00 = $0.0310 (x2 = $0.0620)
    # gpt-4.1-mini per-call cost = 0.006*0.40 + 0.004*0.10 + 0.001*1.60  = $0.0044 (x4 = $0.0176)
    # 6 LLM calls = $0.0796; + 1 gpt-image-2 call ($0.0320) = $0.1116 total!
    scripted_json = [
        draft_payload,
        fact_pass,
        editorial_fail,
        draft_payload,
        fact_pass,
        editorial_pass,
    ]
    call_idx = {"n": 0}
    seen_models: list[str] = []

    def fake_create(**kwargs):
        seen_models.append(kwargs["model"])
        payload = scripted_json[call_idx["n"]]
        call_idx["n"] += 1
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(
                prompt_tokens=10_000,
                completion_tokens=1_000,
                prompt_tokens_details=SimpleNamespace(cached_tokens=4_000),
            ),
        )

    llm = OpenAILLMClient(sleep_fn=lambda _: None)
    llm._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    isolated_profile = dict(profile_cfg)
    isolated_profile["weekly_quotas"] = {
        "system_design_dissection": {"enabled": False},
        "ai_trajectory": {"enabled": False},
    }

    pub = run_daily_publish(
        db=tmp_db,
        llm=llm,
        adapter=DryRunAdapter(),
        notifier=TelegramNotifier(bot_token="", chat_id=""),
        profile=isolated_profile,
        sources=sources_cfg,
        artifacts_dir=tmp_path / "cost_art",
        config_dir=config_dir,
        include_web_research=False,
        slot="morning_build",
        force=True,
        auto_publish=True,
        prefer_ai_editorial_image=True,
    )

    assert pub["status"] == "published"
    assert call_idx["n"] == 6
    assert seen_models == [
        "gpt-5.4",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "gpt-5.4",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
    ]
    assert len(image_calls) == 1
    assert image_calls[0]["model"] == "gpt-image-2"
    assert pub["image_cost_usd"] == 0.032
    assert pub["llm_usage"]["image_calls"] == 1
    assert pub["llm_usage"]["image_cost_usd"] == 0.032
    assert pub["llm_usage"]["estimated_cost_usd"] == 0.1116

    # Verify SQLite run_logs persisted exact total cost (LLM + image) and image_cost_usd
    with sqlite3.connect(tmp_db.db_path) as conn:
        row = conn.execute(
            "SELECT llm_cost_usd, image_cost_usd FROM run_logs WHERE job_name = 'daily_publish' ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row is not None
    assert round(float(row[0]), 4) == 0.1116
    assert round(float(row[1]), 4) == 0.032
    assert tmp_db.get_weekly_llm_spend(days=7) == 0.1116




