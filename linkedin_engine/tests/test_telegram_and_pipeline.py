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


