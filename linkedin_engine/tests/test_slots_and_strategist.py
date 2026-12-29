"""Unit tests for 2-3 daily slots, slot-aware writer/critic, comment persistence, weekly strategist, and identity anchors."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from linkedin_engine.critic import MultiStageCritic, run_deterministic_checks
from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import DryRunAdapter
from linkedin_engine.models import CommentItem, DraftContent, PublishedPost, TopicCandidate
from linkedin_engine.pipeline import (
    resolve_daily_slot,
    run_analytics_sync,
    run_daily_publish,
    run_weekly_review,
)
from linkedin_engine.telegram_bot import TelegramNotifier
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.writer import ContentWriter


class _SlotAwareTestLLM(ScriptedLLM):
    def __init__(self) -> None:
        super().__init__()
        self.prompts_by_role: list[tuple[str, str]] = []

    def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
        self.prompts_by_role.append((role, user_prompt))
        if role.startswith("writer"):
            if "TARGET FORMAT: diagram_image" in user_prompt:
                return {
                    "hook": "Fixed-size chunking breaks RAG recall before generation starts.",
                    "caption": (
                        "Fixed-size chunking breaks RAG recall before generation starts.\n\n"
                        "Splitting tables or stack traces across arbitrary token limits drops key identifiers before "
                        "the LLM ever receives context. Pairing BM25 lexical search with dense retrieval and a reranker "
                        "recovers exact terms cleanly.\n\n"
                        "How do you benchmark retrieval recall before touching your system prompt?"
                    ),
                    "hashtags": ["#RAG", "#AIEngineering", "#LLMs"],
                    "diagram": {
                        "title": "Hybrid RAG Retrieval Flow",
                        "subtitle": "Where recall breaks before generation",
                        "layout": "flow",
                        "nodes": [
                            {"title": "Raw Docs", "subtitle": "Tables and error codes", "highlight": False},
                            {"title": "Chunking", "subtitle": "Preserve semantic boundaries", "highlight": True},
                            {"title": "Hybrid + Rerank", "subtitle": "BM25 + dense + cross-encoder", "highlight": False},
                        ],
                        "footer_takeaway": "Measure recall@k before tuning prompts.",
                    },
                    "sources_used": ["AI Engineer Notes"],
                }
            if "Slot: afternoon_wit" in user_prompt:
                return {
                    "hook": "Everyone spends three weeks tuning system prompts when the retriever just returned a footer.",
                    "caption": (
                        "Everyone spends three weeks tuning system prompts when the retriever just returned a footer.\n\n"
                        "Half of 'LLM reasoning failures' in production are just a chunking script cutting an error table "
                        "cleanly in half and feeding the model three orphan numbers with a polite 'please analyze accurately.'\n\n"
                        "The model isn't confused. You handed it half a sentence and demanded a PhD thesis."
                    ),
                    "hashtags": ["#AIEngineering", "#RAG", "#SoftwareEngineering"],
                    "sources_used": ["AI Engineer Notes"],
                }
            if "Slot: evening_curiosity" in user_prompt:
                return {
                    "hook": "Still trying to figure out where deterministic Python should end and an LLM agent loop should begin.",
                    "caption": (
                        "Still trying to figure out where deterministic Python should end and an LLM agent loop should begin.\n\n"
                        "Whenever I put too much control flow inside tool-calling prompts, debugging gets weird fast — "
                        "retries loop silently, state drifts, and you end up writing prompts to fix bugs that a 15-line "
                        "state machine would have prevented cleanly.\n\n"
                        "For folks running agents in production: what is your personal rule of thumb for keeping orchestration "
                        "in plain code vs handing decisions to the model?"
                    ),
                    "hashtags": ["#AIEngineering", "#AgenticAI", "#BackendEngineering"],
                    "sources_used": ["AI Engineer Notes"],
                }
            return valid_carousel_draft_payload()

        return {
            "score": 9.1,
            "hook_score": 9.0,
            "save_worthiness_score": 9.1,
            "unsupported_claims": [],
            "slop_flags": [],
            "hard_fail": False,
            "rationale": "Authentic, grounded, sharp post.",
            "fix_instructions": [],
        }


def test_resolve_daily_slot_windows():
    assert resolve_daily_slot("morning_build") == "morning_build"
    assert resolve_daily_slot("afternoon_wit") == "afternoon_wit"
    assert resolve_daily_slot("evening_curiosity") == "evening_curiosity"
    assert resolve_daily_slot("auto", now_utc=datetime(2026, 12, 29, 4, 0, tzinfo=timezone.utc)) == "morning_build"
    assert resolve_daily_slot("auto", now_utc=datetime(2026, 12, 29, 9, 0, tzinfo=timezone.utc)) == "afternoon_wit"
    assert resolve_daily_slot("auto", now_utc=datetime(2026, 12, 29, 14, 0, tzinfo=timezone.utc)) == "evening_curiosity"


def test_weekday_three_slots_and_weekend_two_slots_idempotency(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    llm = _SlotAwareTestLLM()
    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")

    # Tuesday (weekday): all 3 distinct slots publish, duplicate within same slot skips, topics never repeat same day
    tue = datetime(2026, 12, 29, 4, 5, tzinfo=timezone.utc)
    r1 = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="morning_build", now_utc=tue,
    )
    assert r1["status"] == "published" and r1["slot"] == "morning_build"

    r1_dup = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="morning_build", now_utc=tue,
    )
    assert r1_dup["status"] == "skipped_already_published_today"

    r2 = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="afternoon_wit", now_utc=tue,
    )
    assert r2["status"] == "published" and r2["slot"] == "afternoon_wit"

    r3 = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="evening_curiosity", now_utc=tue,
    )
    assert r3["status"] == "published" and r3["slot"] == "evening_curiosity"
    assert r3["format"] == "text"
    # All 3 posts on the same weekday must use distinct topics
    assert len({r1["topic_title"], r2["topic_title"], r3["topic_title"]}) == 3

    # Saturday (weekend): afternoon_wit skips cleanly, morning_build & evening_curiosity publish
    sat = datetime(2026, 12, 26, 9, 0, tzinfo=timezone.utc)
    sat_wit = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="afternoon_wit", now_utc=sat,
    )
    assert sat_wit["status"] == "skipped_weekend_slot"

    sat_morning = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="morning_build", now_utc=sat,
    )
    assert sat_morning["status"] == "published"


def test_slot_specific_length_bounds_and_identity_anchors(profile_cfg, tmp_path: Path):
    # Short punchy 310-char afternoon_wit post must PASS deterministic checks (min 260, max 900)
    wit_draft = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="counter_intuitive",
        slot="afternoon_wit",
        hook="Everyone blames the LLM when the retriever handed it a footer.",
        caption=(
            "Everyone blames the LLM when the retriever handed it a footer.\n\n"
            "Half of 'hallucination' tickets are just a chunking script slicing an error table in half "
            "and asking the model to infer the missing column like a psychic. Fix your retriever before "
            "rewriting your system prompt for the fourteenth time."
        ),
    )
    assert 260 <= len(wit_draft.caption) <= 900
    assert run_deterministic_checks(wit_draft, profile_cfg) == []

    # Bloated 1000-char afternoon_wit post must FAIL deterministic max bound (900)
    bloated_wit = wit_draft.model_copy(update={"caption": wit_draft.caption + (" extra rambling text" * 50)})
    fails = run_deterministic_checks(bloated_wit, profile_cfg)
    assert any("too long" in f.lower() for f in fails)

    # Writer voice block must include identity anchors & post observations, and NEVER private section 6 data
    writer = ContentWriter(llm=ScriptedLLM(), profile=profile_cfg, artifacts_dir=tmp_path)
    vb = writer._voice_block()
    assert "I can do it too." in vb
    assert "PUBLIC-SAFE STORY ANCHORS" in vb
    assert "HISTORICAL POST OBSERVATIONS" in vb
    assert "FlowForge AI" in vb
    assert "romantic" in vb.lower()  # appears only inside strict_exclusions rule

    # Critic evaluates afternoon_wit with slot-specific prompt guidance
    seen_critic_prompts: list[str] = []

    class CapturingCriticLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            seen_critic_prompts.append(user_prompt)
            return {
                "score": 9.0, "hook_score": 9.0, "save_worthiness_score": 9.0,
                "unsupported_claims": [], "slop_flags": [], "hard_fail": False,
                "rationale": "Sharp wit.", "fix_instructions": [],
            }

    critic = MultiStageCritic(llm=CapturingCriticLLM(), profile=profile_cfg)
    topic = TopicCandidate(
        id=1, source_type="local_notes", source_name="Notes",
        title="RAG Retrieval Failure Modes", raw_content="Chunking splits tables and hurts recall.",
        pillar="ai_systems_failure_modes",
    )
    rep = critic.evaluate(wit_draft, topic)
    assert rep.passed is True
    assert any("SLOT EVALUATION MODE (afternoon_wit)" in p for p in seen_critic_prompts)


def test_comment_persistence_weekly_strategist_and_writer_feedback_loop(
    tmp_db: Database, profile_cfg, tmp_path: Path
):
    topic_id = tmp_db.insert_topic(
        TopicCandidate(
            source_type="local_notes", source_name="Notes",
            title="KV Cache Fragmentation in vLLM",
            raw_content="PagedAttention eliminates contiguous KV cache waste.",
            pillar="ai_systems_failure_modes", curiosity_score=82.0, dedup_hash="strat-t1",
        )
    )
    assert topic_id is not None
    draft_id = tmp_db.save_draft(
        DraftContent(
            topic_id=topic_id, pillar="ai_systems_failure_modes", format="pdf_carousel",
            hook_archetype="failure_mode", slot="morning_build",
            hook="Why KV cache fragments under variable prompt lengths.",
            caption="Why KV cache fragments under variable prompt lengths. " * 12,
            status="published",
        )
    )
    tmp_db.save_post(
        PublishedPost(
            draft_id=draft_id, topic_id=topic_id, adapter="zernio",
            external_post_id="z-post-99", linkedin_urn="urn:li:share:99",
            pillar="ai_systems_failure_modes", format="pdf_carousel",
            hook_archetype="failure_mode", publish_window="morning_eu_overlap",
            slot="morning_build", word_count=100, caption_preview="Why KV cache fragments...",
        )
    )

    # Adapter returning 2 external reader comments + 1 owner comment
    class CommentsDryAdapter(DryRunAdapter):
        supports_own_post_comments = True

        def list_post_comments(self, post: PublishedPost) -> list[CommentItem]:
            return [
                CommentItem(
                    comment_id="cmt-ext-1", post_id=post.external_post_id,
                    author_name="Rohan StaffEng", author_id="u-1", is_owner=False,
                    message="How does PagedAttention interact with prefix caching under multi-turn agent loops?",
                ),
                CommentItem(
                    comment_id="cmt-ext-2", post_id=post.external_post_id,
                    author_name="Ananya EM", author_id="u-2", is_owner=False,
                    message="Would love to see real memory math for 32k context with 8 concurrent users.",
                ),
                CommentItem(
                    comment_id="cmt-owner", post_id=post.external_post_id,
                    author_name="Priyansh Pal", author_id="me", is_owner=True,
                    message="Thanks everyone!",
                ),
            ]

    sync_res = run_analytics_sync(db=tmp_db, adapter=CommentsDryAdapter(), profile=profile_cfg)
    assert sync_res["comments_synced"] == 2
    stored_comments = tmp_db.list_post_comments(since_days=14)
    assert len(stored_comments) == 2
    assert all("Priyansh" not in c.author_name for c in stored_comments)

    # Re-running sync deduplicates already-persisted comments
    sync_again = run_analytics_sync(db=tmp_db, adapter=CommentsDryAdapter(), profile=profile_cfg)
    assert sync_again["comments_synced"] == 0

    # Weekly strategist returns structured JSON learnings + seeds comment-driven topics
    strategist_payload = {
        "summary": "KV cache visual breakdowns earned strong senior-engineer questions; generic theory lagged.",
        "double_down": [
            "Memory math diagrams showing exact GPU VRAM budgets under concurrency",
            "Dry developer humor on RAG retrieval bugs in afternoon_wit",
        ],
        "stop_doing": [
            "Abstract hypothetical LLM demos without a concrete debugging hook",
        ],
        "comment_insights": [
            "Staff engineers asked how PagedAttention interacts with prefix caching in multi-turn agents",
            "EMs requested concrete 32k context memory math for 8 concurrent users",
        ],
        "comment_driven_topics": [
            {
                "title": "PagedAttention + Prefix Caching in Multi-Turn Agent Loops",
                "pillar": "ai_systems_failure_modes",
                "angle": "Break down exact KV-block reuse vs eviction when agent tool traces grow past 32k tokens.",
            },
            {
                "title": "Back-of-the-Envelope GPU VRAM Math for 8 Concurrent 32k Context Users",
                "pillar": "experiments_and_blueprints",
                "angle": "Show exact FP16 vs FP8 KV cache sizing formula and where OOM hits first.",
            },
        ],
        "slot_adjustments": {
            "morning_build": "Include one explicit memory or latency equation on slide 3.",
            "afternoon_wit": "Keep under 600 chars with a dry punchline on retrieval vs prompting.",
            "evening_curiosity": "Ask concrete production architecture tradeoff questions.",
        },
    }

    strategist_llm = ScriptedLLM([strategist_payload])
    review = run_weekly_review(
        db=tmp_db,
        adapter=CommentsDryAdapter(),
        notifier=TelegramNotifier(bot_token="", chat_id=""),
        profile=profile_cfg,
        llm=strategist_llm,
        include_web_trends=False,
        artifacts_dir=tmp_path / "artifacts",
    )
    assert len(review["comment_topics_seeded"]) == 2
    assert Path(review["dashboard_path"]).exists()
    assert len(review["digest"]) <= 700
    assert "Double down:" in review["digest"]
    assert "Memory math diagrams" in review["digest"]
    assert "Comment insight:" in review["digest"]
    assert "PagedAttention" in review["digest"]

    # Confirm retrospective persisted and seeded topics appear in `topics` table
    latest_retro = tmp_db.get_latest_weekly_retrospective()
    assert latest_retro is not None
    assert "Memory math diagrams" in latest_retro.double_down[0]
    new_topics = tmp_db.list_candidate_topics(limit=10)
    assert any(t.source_type == "comment_insight" and "Prefix Caching" in t.title for t in new_topics)

    # Confirm ContentWriter injects LATEST WEEKLY STRATEGY LEARNINGS into next week's prompt
    captured_writer_prompts: list[str] = []

    class CaptureWriterLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            captured_writer_prompts.append(user_prompt)
            return {
                "hook": "Short wit hook.",
                "caption": "Short wit hook.\n\n" + ("Sharp observation on retrieval vs prompt tuning. " * 7),
                "hashtags": ["#AIEngineering"],
                "sources_used": ["Notes"],
            }

    writer = ContentWriter(llm=CaptureWriterLLM(), profile=profile_cfg, artifacts_dir=tmp_path)
    topic = TopicCandidate(
        id=99, source_type="comment_insight", source_name="Strategist",
        title="PagedAttention + Prefix Caching", raw_content="Prefix caching reuses KV blocks.",
        pillar="ai_systems_failure_modes",
    )
    writer.draft_post(
        topic=topic,
        post_format="text",
        hook_archetype="counter_intuitive",
        publish_window="us_east_morning",
        slot="afternoon_wit",
        retrospective=latest_retro,
    )
    assert captured_writer_prompts
    p = captured_writer_prompts[0]
    assert "LATEST WEEKLY STRATEGY LEARNINGS" in p
    assert "DOUBLE DOWN:" in p
    assert "STOP DOING:" in p
    assert "SLOT ADJUSTMENT (afternoon_wit):" in p
    assert "Keep under 600 chars" in p


def test_system_design_dissection_1x_per_week_scheduler_and_visual(
    tmp_db: Database,
    profile_cfg: dict,
    sources_cfg: dict,
    config_dir: Path,
    tmp_path: Path,
):
    """1x/week famous system design dissection fires once per ISO week on a weekday morning_build
    with a 1080x1350 visual, Friday fallback guarantee, and rotates across unique systems."""
    from datetime import timedelta
    from PIL import Image
    from linkedin_engine.pipeline import iso_week_key

    captured_prompts: list[str] = []

    class QuotaLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                captured_prompts.append(user_prompt)
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return {
                        "hook": "How does a payment API retry 10,000 times over flaky mobile networks without double-charging a single card?",
                        "caption": (
                            "How does a payment API retry 10,000 times over flaky mobile networks without double-charging a single card?\n\n"
                            "I went down the rabbit hole reading how Stripe actually built this under the hood — and the trick is simpler and stricter than most engineers assume. "
                            "Instead of trusting network stability, every mutating request carries a client-generated idempotency key bound to atomic database recovery points inside ACID transactions. "
                            "If a timeout happens mid-flight, retries resume cleanly from the last committed checkpoint or return the cached response without re-running external side effects. "
                            "Where do you draw the boundary between idempotency keys and database locks in your own services?"
                        ),
                        "hashtags": ["#SystemDesign", "#BackendEngineering", "#DistributedSystems"],
                        "diagram": {
                            "title": "System Design Dissection",
                            "subtitle": "How idempotent recovery points prevent duplicate side effects",
                            "layout": "flow",
                            "nodes": [
                                {"title": "1. Client Key", "subtitle": "Stable UUID attached to mutating request", "highlight": False},
                                {"title": "2. ACID Lock", "subtitle": "Atomic checkpoint prevents concurrent races", "highlight": True},
                                {"title": "3. Side Effect", "subtitle": "Isolated external call with state transition", "highlight": False},
                                {"title": "4. Cached Replay", "subtitle": "Retries return exact prior outcome safely", "highlight": False},
                            ],
                            "footer_takeaway": "Treat network retries as guaranteed, not exceptional.",
                        },
                        "sources_used": ["Engineering Blog"],
                    }
                if "TARGET FORMAT: pdf_carousel" in user_prompt:
                    return {
                        "hook": "Every engineer hits distributed state friction sooner or later — here is the architecture lesson worth saving.",
                        "caption": (
                            "Every engineer hits distributed state friction sooner or later — here is the architecture lesson worth saving.\n\n"
                            "Breaking down concrete storage, routing, and verification boundaries keeps production predictable under load. "
                            "Swipe through the architecture sequence and failure modes grounded in real engineering writeups. "
                            "Which bottleneck hits your stack first when concurrency jumps 10x?"
                        ),
                        "hashtags": ["#SoftwareEngineering", "#AIEngineering", "#BackendEngineering"],
                        "document_title": "Production Architecture Breakdown",
                        "slides": [
                            {"slide_number": i, "kicker": f"PART {i}", "headline": f"Layer {i} Constraint",
                             "bullets": ["Concrete mechanism grounded in docs", "Deterministic guardrail at boundary"],
                             "callout": "Measure latency and state integrity", "code_or_metric": ""}
                            for i in range(1, 7)
                        ],
                        "sources_used": ["Notes"],
                    }
                return {
                    "hook": "Still thinking about how much production complexity comes from implicit state assumptions.",
                    "caption": (
                        "Still thinking about how much production complexity comes from implicit state assumptions.\n\n"
                        "Reading recent engineering writeups made me notice how often teams add caching, queues, or retry layers "
                        "before clarifying ownership of source-of-truth state and failure-recovery invariants. "
                        "Once concurrency climbs, those hidden assumptions turn small transient hiccups into silent corruption "
                        "that takes hours to unwind. How do you audit hidden state boundaries before scaling a service?"
                    ),
                    "hashtags": ["#SoftwareEngineering", "#BackendEngineering"],
                    "sources_used": ["Notes"],
                }
            return {
                "score": 9.3, "hook_score": 9.2, "save_worthiness_score": 9.1,
                "unsupported_claims": [], "slop_flags": [], "hard_fail": False,
                "rationale": "Strong grounded breakdown.", "fix_instructions": [],
            }

    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")
    llm = QuotaLLM()

    # Week 1: Mon 2026-12-28 through Sun 2027-01-03 (morning_build every day)
    week1_mon = datetime(2026, 12, 28, 4, 0, tzinfo=timezone.utc)
    week1_dissections: list[dict] = []
    for day_offset in range(7):
        dt = week1_mon + timedelta(days=day_offset)
        res = run_daily_publish(
            db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
            profile=profile_cfg, sources=sources_cfg,
            artifacts_dir=tmp_path / f"w1_d{day_offset}",
            config_dir=config_dir, include_web_research=False,
            slot="morning_build", now_utc=dt,
        )
        assert res["status"] == "published"
        if res.get("content_tag") == "system_design_dissection":
            assert dt.weekday() < 5, "Dissection must never fire on weekends"
            assert res["format"] in ("diagram_image", "pdf_carousel")
            visual_path = Path(res["visual_path"])
            assert visual_path.exists()
            if res["format"] == "diagram_image":
                with Image.open(visual_path) as img:
                    assert img.size == (1080, 1350)
            week1_dissections.append(res)

    assert len(week1_dissections) == 1
    assert any("FAMOUS SOFTWARE SYSTEM DESIGN DISSECTION" in p and "rabbit hole" in p.lower() for p in captured_prompts)

    # Week 2: Simulate Mon-Thu skipped, running ONLY on Friday morning -> guaranteed Friday fallback!
    week2_fri = datetime(2027, 1, 8, 4, 0, tzinfo=timezone.utc)
    assert week2_fri.weekday() == 4
    w2_res = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg,
        artifacts_dir=tmp_path / "w2_fri",
        config_dir=config_dir, include_web_research=False,
        slot="morning_build", now_utc=week2_fri,
    )
    assert w2_res["status"] == "published"
    assert w2_res["content_tag"] == "system_design_dissection"
    assert w2_res["system_design_slug"] != week1_dissections[0]["system_design_slug"]
    assert iso_week_key(week2_fri) != iso_week_key(week1_mon)


def test_ai_trajectory_3_to_4_per_week_quota_grounded_in_fetched_sources(
    tmp_db: Database,
    profile_cfg: dict,
    sources_cfg: dict,
    config_dir: Path,
    tmp_path: Path,
):
    """3-4x/week AI trajectory quota fires 3-4 times across a 7-day week (never >4, never twice/day,
    prioritizing real fetched rss/hn/github AI sources and injecting Priyansh's practitioner prompt)."""
    from datetime import timedelta

    # Seed 12 distinct fetched external AI news/paper/GitHub topics (representing realistic daily
    # RSS/HN/GitHub fetches across a 19-post week; scored below local notes so we prove the AI
    # trajectory quota explicitly prioritizes external rss/hn/github sources)
    fetched_ai_topics = [
        ("rss", "arXiv cs.AI", "Sparse Attention Architecture Cuts Long-Context LLM Inference Cost"),
        ("hn", "Hacker News", "MCP Deterministic Tool Sandboxes Transform Production Coding Agents"),
        ("github", "GitHub Trending", "vLLM Prefix-Aware KV Cache Router Hits Production Benchmarks"),
        ("rss", "Hugging Face Blog", "Open-Weights Reasoning Models Narrow the Gap on Repo-Scale Evals"),
        ("hn", "Hacker News", "Why Multi-Agent Diff Loops Are Replacing Naive Autocomplete"),
        ("github", "GitHub Trending", "Lightweight Stateful Workflow Engine for AI Agent Retries"),
        ("rss", "arXiv cs.CL", "Speculative Decoding Throughput Gains on Consumer GPUs"),
        ("hn", "Hacker News", "Production Postmortem: Silent Context Truncation in Long Agent Runs"),
        ("github", "GitHub Trending", "Zero-Dependency Eval Harness for Deterministic Tool-Calling Loops"),
        ("rss", "Simon Willison", "Structured Output Grammars vs JSON Schema Repair in Small Models"),
        ("hn", "Hacker News", "How Reasoning Budgets Reshape Backend Latency SLAs for AI Features"),
        ("github", "GitHub Trending", "Open-Source Hybrid BM25 + Embedding Retriever for Code Repositories"),
    ]
    for i, (src_type, src_name, title) in enumerate(fetched_ai_topics):
        tmp_db.insert_topic(
            TopicCandidate(
                source_type=src_type,
                source_name=src_name,
                title=title,
                url=f"https://example.com/ai-release-{i + 1}",
                raw_content=(
                    f"{title}. Introduces structured tool sandboxing, prefix-cached agent planning, "
                    "and lower inference latency for production software engineering workflows."
                ),
                pillar="breaking_ai_teardowns",
                curiosity_score=60.0 - i,  # Lower than local notes so non-quota slots leave them for AI trajectory
                dedup_hash=f"ai-traj-fetched-{i + 1}",
            )
        )
    fetched_titles = {t for _, _, t in fetched_ai_topics}

    captured_ai_prompts: list[str] = []

    class WeekLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                if "PRIYANSH'S TAKE ON WHERE AI IS GOING" in user_prompt:
                    captured_ai_prompts.append(user_prompt)
                if "TARGET FORMAT: pdf_carousel" in user_prompt:
                    return {
                        "hook": "Why production AI systems fail at orchestration boundaries long before model weights fail.",
                        "caption": (
                            "Why production AI systems fail at orchestration boundaries long before model weights fail.\n\n"
                            "Look at where real engineering bottlenecks sit: context budgets, retrieval recall, verification layers, "
                            "and deterministic state handoffs between tool calls. Most teams keep tweaking system prompts when the "
                            "actual failure happened two layers earlier in chunking or retry semantics. Swipe through the exact "
                            "mechanisms grounded in recent engineering writeups. Which guardrail saved you the most debugging hours recently?"
                        ),
                        "hashtags": ["#AIEngineering", "#LLMs", "#SoftwareEngineering"],
                        "document_title": "AI Systems Architecture Notes",
                        "slides": [
                            {"slide_number": k, "kicker": f"SLIDE {k}", "headline": f"Core Mechanism {k}",
                             "bullets": ["Deterministic software boundary", "Concrete latency and recall check"],
                             "callout": "Verify before trusting output", "code_or_metric": ""}
                            for k in range(1, 7)
                        ],
                        "sources_used": ["arXiv"],
                    }
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return {
                        "hook": "Everyone debates model benchmarks while ignoring the routing layer that decides real reliability.",
                        "caption": (
                            "Everyone debates model benchmarks while ignoring the routing layer that decides real reliability.\n\n"
                            "I went down the rabbit hole on how these production systems actually work under heavy concurrency — "
                            "separating deterministic control paths, idempotency checkpoints, and connection pooling from probabilistic "
                            "execution changes failure recovery completely. When traffic spikes 10x, boring architectural boundaries "
                            "matter far more than hype. Where does your stack separate deterministic state from model inference?"
                        ),
                        "hashtags": ["#AIEngineering", "#SystemDesign", "#BackendEngineering"],
                        "diagram": {
                            "title": "System Architecture Flow",
                            "subtitle": "Control plane vs execution boundaries",
                            "layout": "flow",
                            "nodes": [
                                {"title": "1. Ingress", "subtitle": "Request validation & rate limit", "highlight": False},
                                {"title": "2. State Layer", "subtitle": "Deterministic checkpointing", "highlight": True},
                                {"title": "3. Execution", "subtitle": "Bounded tool or worker execution", "highlight": False},
                                {"title": "4. Verify", "subtitle": "Output schema and latency check", "highlight": False},
                            ],
                            "footer_takeaway": "Guardrails beat bigger prompts.",
                        },
                        "sources_used": ["Engineering Blog"],
                    }
                return {
                    "hook": "Watching new AI agent releases every week makes one engineering shift hard to ignore.",
                    "caption": (
                        "Watching new AI agent releases every week makes one engineering shift hard to ignore.\n\n"
                        "The real change in software engineering isn't magic autocomplete — it's deterministic tool sandboxes, "
                        "prefix caching, explicit context budgets, and tighter verification loops turning agents into testable "
                        "system components instead of brittle prompt chains. How is this changing what you actually architect "
                        "in code versus what you hand off to a model loop?"
                    ),
                    "hashtags": ["#AIEngineering", "#SoftwareEngineering", "#LLMs"],
                    "sources_used": ["Hacker News"],
                }
            return {
                "score": 9.2, "hook_score": 9.1, "save_worthiness_score": 9.0,
                "unsupported_claims": [], "slop_flags": [], "hard_fail": False,
                "rationale": "Grounded and authentic.", "fix_instructions": [],
            }

    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")
    llm = WeekLLM()

    # Simulate a full 7-day week across all 19 slots (Mon-Fri: 3/day, Sat-Sun: 2/day)
    week_mon = datetime(2026, 12, 28, 0, 0, tzinfo=timezone.utc)
    slot_hours = [("morning_build", 4), ("afternoon_wit", 9), ("evening_curiosity", 14)]
    ai_trajectory_days: list[int] = []
    dissection_count = 0

    for day_offset in range(7):
        for slot_name, hr in slot_hours:
            dt = week_mon + timedelta(days=day_offset, hours=hr)
            res = run_daily_publish(
                db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
                profile=profile_cfg, sources=sources_cfg,
                artifacts_dir=tmp_path / f"d{day_offset}_{slot_name}",
                config_dir=config_dir, include_web_research=False,
                slot=slot_name, now_utc=dt,
            )
            if day_offset >= 5 and slot_name == "afternoon_wit":
                assert res["status"] == "skipped_weekend_slot"
                continue
            assert res["status"] == "published"
            if res.get("content_tag") == "ai_trajectory":
                ai_trajectory_days.append(day_offset)
                assert res["topic_title"] in fetched_titles
            elif res.get("content_tag") == "system_design_dissection":
                dissection_count += 1

    assert dissection_count == 1
    assert 3 <= len(ai_trajectory_days) <= 4
    assert len(set(ai_trajectory_days)) == len(ai_trajectory_days), "Should spread across distinct days"
    assert len(captured_ai_prompts) == len(ai_trajectory_days)

