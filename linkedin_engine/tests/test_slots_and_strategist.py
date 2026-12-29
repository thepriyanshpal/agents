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
        self._n = 0

    def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
        self.prompts_by_role.append((role, user_prompt))
        if role.startswith("writer"):
            self._n += 1
            n = self._n
            if "TARGET FORMAT: pdf_carousel" in user_prompt:
                payload = valid_carousel_draft_payload()
                unique_hooks = [
                    "GPU memory hit OOM at twelve concurrent sessions while weights barely moved.\nNobody checked KV block allocation until traces surfaced.",
                    "Latency tripled overnight after a silent schema shift hit our retrieval index.\nPrompt tweaks hid the symptom for three full days.",
                    "Retry storms doubled queue depth before alerting even woke the on-call.\nMissing idempotency checkpoints turned timeouts into duplicate writes.",
                    "Prefix cache hit rates plunged to zero after a dynamic clock entered headers.\nOne single line broke prompt reuse across every worker.",
                ]
                unique_hook = unique_hooks[(n - 1) % len(unique_hooks)]
                payload["hook"] = unique_hook
                payload["caption"] = unique_hook + "\n\n" + payload["caption"].split("\n\n", 1)[-1]
                return payload
            if "Slot: afternoon_wit" in user_prompt:
                wit_variants = [
                    (
                        "Chunker bugs silently sliced our error table clean in half before retrieval ran.",
                        "Teams often tweak temperature or rewrite system prompts three times before inspecting retrieved chunks. Three orphan numbers sit there with no header, so fixing chunk boundaries first saves hours of compute.",
                    ),
                    (
                        "Idempotency keys stopped duplicate retries from charging the same cart twice.",
                        "Mobile networks drop replies after the server already committed the database row. Attaching one deterministic request token lets safe clients retry without corrupting ledger totals.",
                    ),
                    (
                        "Queue backpressure prevented one slow webhook from exhausting every worker thread.",
                        "Unbounded worker pools accept bursts until memory collapses across every pod. Enforcing a small bounded channel with explicit timeout budgets keeps healthy endpoints responsive.",
                    ),
                    (
                        "Schema validation at ingress rejected malformed payloads before inference began.",
                        "Passing raw untrusted JSON straight into downstream model workers turns minor client typos into expensive retries. Validating strict types at the edge isolates failures cheaply.",
                    ),
                ]
                wh, wb = wit_variants[(n - 1) % len(wit_variants)]
                return {
                    "hook": wh,
                    "caption": f"{wh}\n\n{wb}\n\nWhich single boundary check prevented your worst incident?",
                    "hashtags": ["#AIEngineering", "#RAG", "#SoftwareEngineering"],
                    "diagram": {
                        "title": f"Chunk Boundary Trace #{n}",
                        "subtitle": "Where table headers vanish before retrieval",
                        "layout": "flow",
                        "nodes": [
                            {"title": "Raw Table", "subtitle": "Headers plus metric rows", "highlight": False},
                            {"title": "Naive Slice", "subtitle": "Orphan footer loses context", "highlight": True},
                            {"title": "Semantic Split", "subtitle": "Keep headers intact", "highlight": False},
                        ],
                        "footer_takeaway": "Audit retrieved chunks before rewriting a single prompt line.",
                    },
                    "wit_card": {
                        "kicker": "EXPECTATION VS REALITY",
                        "headline": "Prompt Tuning vs. Broken Chunking",
                        "left_label": "EXPECTATION",
                        "left_body": "Spend three weeks tuning system prompt wording to stop hallucinations.",
                        "right_label": "REALITY",
                        "right_body": "The retriever handed the model an orphan footer with zero table headers.",
                        "takeaway": "Audit retrieved chunks before rewriting a single prompt line.",
                    },
                    "sources_used": ["AI Engineer Notes"],
                }
            if "Slot: evening_curiosity" in user_prompt:
                return {
                    "hook": f"Nightly build #{n}: where should deterministic Python end and an agent loop begin?",
                    "caption": (
                        f"Nightly build #{n}: where should deterministic Python end and an agent loop begin?\n\n"
                        "Putting retry logic inside a tool-calling prompt invites silent state drift across turns. "
                        "Moving control flow into a fifteen-line Python state machine eliminates runaway loops immediately.\n\n"
                        "Keeping state transitions deterministic and letting the model handle ambiguity is cheaper and far easier to debug. "
                        "Where do you draw that boundary in production?"
                    ),
                    "hashtags": ["#AIEngineering", "#AgenticAI", "#BackendEngineering"],
                    "wit_card": {
                        "kicker": "WHAT I THOUGHT VS REALITY",
                        "headline": "Prompt Loops vs. Deterministic State",
                        "left_label": "WHAT I THOUGHT",
                        "left_body": "Let the LLM decide retries and recovery paths dynamically inside the prompt.",
                        "right_label": "WHAT ACTUALLY HAPPENED",
                        "right_body": "Silent state drift turned minor timeouts into runaway loops.",
                        "takeaway": "Keep control flow in Python; reserve LLM calls for unstructured reasoning.",
                    },
                    "sources_used": ["AI Engineer Notes"],
                }
            if "TARGET FORMAT: diagram_image" in user_prompt:
                diag_hooks = [
                    "Fixed token windows silently erased table headers before retrieval scored a single vector.\nPrompt tuning hid the bug for days.",
                    "Semantic chunk boundaries doubled top-k recall without touching model weights.\nHybrid BM25 recovered exact error codes immediately.",
                    "Cross-encoder reranking exposed forty percent noisy context sliding past cosine search.\nLatency stayed flat once top-k tightened.",
                ]
                dh = diag_hooks[(n - 1) % len(diag_hooks)]
                return {
                    "hook": dh,
                    "caption": (
                        f"{dh}\n\n"
                        "Splitting tables or stack traces across fixed token windows drops key identifiers before "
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
            payload = valid_carousel_draft_payload()
            unique_hooks = [
                "GPU memory hit OOM at twelve concurrent sessions while weights barely moved.\nNobody checked KV block allocation until traces surfaced.",
                "Latency tripled overnight after a silent schema shift hit our retrieval index.\nPrompt tweaks hid the symptom for three full days.",
                "Retry storms doubled queue depth before alerting even woke the on-call.\nMissing idempotency checkpoints turned timeouts into duplicate writes.",
                "Prefix cache hit rates plunged to zero after a dynamic clock entered headers.\nOne single line broke prompt reuse across every worker.",
            ]
            unique_hook = unique_hooks[(n - 1) % len(unique_hooks)]
            payload["hook"] = unique_hook
            payload["caption"] = unique_hook + "\n\n" + payload["caption"].split("\n\n", 1)[-1]
            return payload

        return {
            "score": 9.1,
            "hook_score": 9.1,
            "storytelling_score": 9.0,
            "technical_credibility_score": 9.1,
            "authenticity_score": 9.0,
            "educational_value_score": 9.1,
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
        auto_publish=True,
    )
    assert r1["status"] == "published" and r1["slot"] == "morning_build"

    r1_dup = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="morning_build", now_utc=tue,
        auto_publish=True,
    )
    assert r1_dup["status"] == "skipped_already_published_today"

    r2 = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="afternoon_wit", now_utc=tue,
        auto_publish=True,
    )
    assert r2["status"] == "published" and r2["slot"] == "afternoon_wit"

    r3 = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="evening_curiosity", now_utc=tue,
        auto_publish=True,
    )
    assert r3["status"] == "published" and r3["slot"] == "evening_curiosity"
    assert r3["format"] in ("text", "diagram_image")
    assert Path(r2["visual_path"]).exists()
    if r3["format"] != "text":
        assert Path(r3["visual_path"]).exists()
    # All 3 posts on the same weekday must use distinct topics
    assert len({r1["topic_title"], r2["topic_title"], r3["topic_title"]}) == 3

    # Saturday (weekend): all 3 daily slots publish in 2027 cadence (morning_build, afternoon_wit, evening_curiosity),
    # while sunday_after_the_tap skips on non-Sundays unless forced.
    sat = datetime(2026, 12, 26, 9, 0, tzinfo=timezone.utc)
    sat_wit = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="afternoon_wit", now_utc=sat,
        auto_publish=True,
    )
    assert sat_wit["status"] == "published" and sat_wit["slot"] == "afternoon_wit"

    sat_tap = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="sunday_after_the_tap", now_utc=sat,
        auto_publish=True,
    )
    assert sat_tap["status"] == "skipped_non_sunday_slot"

    sat_morning = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg, artifacts_dir=tmp_path / "art",
        config_dir=config_dir, include_web_research=False, slot="morning_build", now_utc=sat,
        auto_publish=True,
    )
    assert sat_morning["status"] == "published"


def test_slot_specific_length_bounds_and_identity_anchors(profile_cfg, tmp_path: Path):
    # Short punchy 310-char afternoon_wit post must PASS deterministic checks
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
    assert 260 <= len(wit_draft.caption) <= 1400
    assert run_deterministic_checks(wit_draft, profile_cfg) == []

    # Bloated afternoon_wit post (> max_chars) must FAIL deterministic max bound
    bloated_wit = wit_draft.model_copy(update={"caption": wit_draft.caption + (" extra rambling text" * 80)})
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
        _hooks = [
            "Ten thousand payment retries hit one endpoint over flaky 3G.\nZero cards got double-charged.",
            "One missing idempotency lock broke checkout consistency under peak concurrency.\nNothing showed up in unit tests.",
            "Distributed queues stalled silently when consumer offsets committed before disk fsync.\nLag charts looked completely healthy.",
            "Connection pools exhausted faster than CPU cores when downstream timeouts lingered.\nAutoscaling only worsened pool starvation.",
            "Shard rebalancing doubled tail latency before alerting ever fired.\nHot keys quietly pinned one broker.",
            "Cache stampedes amplified database read spikes twentyfold inside five seconds.\nCold TTL expiration synchronized every worker.",
            "Write-ahead logs decided recovery time long before backups mattered.\nCheckpoint tuning cut restart duration dramatically.",
            "Backpressure dropped zero messages once bounded queues replaced unbounded buffers.\nMemory spikes flattened within minutes.",
        ]

        def __init__(self) -> None:
            super().__init__()
            self._idx = 0

        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                captured_prompts.append(user_prompt)
                hook = self._hooks[self._idx % len(self._hooks)]
                self._idx += 1
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return {
                        "hook": hook,
                        "caption": (
                            f"{hook}\n\n"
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
                        "hook": hook,
                        "caption": (
                            f"{hook}\n\n"
                            "Breaking down concrete storage, routing, and verification boundaries keeps production predictable under heavy concurrency. "
                            "Swipe through the architecture sequence, exact latency bottlenecks, and deterministic failure-mode guardrails grounded in real engineering writeups. "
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
                    "hook": hook,
                    "caption": (
                        f"{hook}\n\n"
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
                "storytelling_score": 9.1, "technical_credibility_score": 9.2,
                "authenticity_score": 9.1, "educational_value_score": 9.1,
                "unsupported_claims": [], "slop_flags": [], "hard_fail": False,
                "rationale": "Strong grounded breakdown.", "fix_instructions": [],
            }

    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")
    llm = QuotaLLM()

    # Week 1: Mon 2026-12-21 through Sun 2026-12-27 (afternoon_wit — 1 PM Hands-on Engineering slot)
    week1_mon = datetime(2026, 12, 21, 7, 0, tzinfo=timezone.utc)
    week1_dissections: list[dict] = []
    for day_offset in range(7):
        dt = week1_mon + timedelta(days=day_offset)
        res = run_daily_publish(
            db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
            profile=profile_cfg, sources=sources_cfg,
            artifacts_dir=tmp_path / f"w1_d{day_offset}",
            config_dir=config_dir, include_web_research=False,
            slot="afternoon_wit", now_utc=dt, auto_publish=True,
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

    # Week 2: Simulate Mon-Thu skipped, running ONLY on Friday afternoon_wit -> guaranteed Friday fallback!
    week2_fri = datetime(2027, 1, 8, 7, 0, tzinfo=timezone.utc)
    assert week2_fri.weekday() == 4
    w2_res = run_daily_publish(
        db=tmp_db, llm=llm, adapter=adapter, notifier=notifier,
        profile=profile_cfg, sources=sources_cfg,
        artifacts_dir=tmp_path / "w2_fri",
        config_dir=config_dir, include_web_research=False,
        slot="afternoon_wit", now_utc=week2_fri, auto_publish=True,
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
    # RSS/HN/GitHub fetches across a 21-post daily week; scored below local notes so we prove the AI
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
        _unique_hooks = [
            "Zero tokens streamed for twelve seconds while GPU utilization sat idle.\nBatch scheduling starved incoming requests.",
            "Prefix cache misses doubled inference latency after one timestamp slipped inside prompts.\nEvery turn recomputed identical tokens.",
            "Three runaway tool retries quietly burned forty thousand context tokens.\nToken budgets vanished without warnings.",
            "Sparse attention cut memory bandwidth pressure before quantization even ran.\nLong sequences stayed responsive under load.",
            "Deterministic sandboxes caught tool regressions that eval prompts missed.\nSilent side effects stopped shipping overnight.",
            "Speculative decoding stalled whenever draft token acceptance dipped below half.\nVerification overhead outweighed smaller guesses.",
            "JSON grammar constraints stopped schema drift on compact seven-billion models.\nParsing errors dropped to zero.",
            "Hybrid BM25 retrieval recovered exact stack traces that embeddings ignored.\nError identifiers finally ranked first.",
            "Unbounded agent scratchpads silently truncated earlier tool outputs mid-run.\nState loss looked like hallucination.",
            "Reasoning budgets shifted p99 API timeouts faster than traffic volume did.\nThinking tokens silently ate latency headroom.",
            "Stateful workflow checkpoints eliminated duplicate side effects across worker restarts.\nCrashes resumed cleanly from step four.",
            "Repo-scale diff loops exposed why single-file benchmarks mislead engineering teams.\nCross-module contracts broke naive edits.",
            "KV block eviction spiked latency once concurrent sessions crossed thirty-two.\nRecomputation hammered GPU memory buses.",
            "Connection timeouts hid behind streaming HTTP chunks until load tests ran.\nReverse proxies closed half-open sockets.",
            "Vector index recall collapsed whenever markdown tables lost column headers.\nOrphan rows confused retrieval scoring.",
            "Circuit breakers protected downstream billing endpoints during retry storms.\nFast failure prevented cascading outages.",
            "Queue partition skew starved three workers while one pod melted.\nPoor hashing keys broke parallelism.",
            "Schema validation at ingress caught malformed payloads before inference began.\nBad inputs never reached GPU workers.",
            "Explicit token accounting revealed seventy percent prompt overhead per request.\nTrimming boilerplate cut bills cleanly.",
            "Idempotency keys prevented duplicate database writes across flaky mobile networks.\nAtomic locks kept retries deterministic.",
            "Dead letter queues stopped poison events from starving healthy billing workers.\nQuarantine restored consumer lag in minutes.",
            "Write-ahead logging preserved committed state across abrupt container restarts.\nZero customer orders vanished overnight.",
            "Tail-based trace sampling exposed the exact downstream socket leak under load.\nDefault averages hid p99 spikes completely.",
        ]

        def __init__(self) -> None:
            super().__init__()
            self._idx = 0

        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            if role.startswith("writer"):
                if "PRIYANSH'S TAKE ON WHERE AI IS GOING" in user_prompt:
                    captured_ai_prompts.append(user_prompt)
                hook = self._unique_hooks[self._idx % len(self._unique_hooks)]
                self._idx += 1
                if "TARGET FORMAT: pdf_carousel" in user_prompt:
                    return {
                        "hook": hook,
                        "caption": (
                            f"{hook}\n\n"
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
                if "Slot: afternoon_wit" in user_prompt or "Slot: evening_curiosity" in user_prompt:
                    return {
                        "hook": hook,
                        "caption": (
                            f"{hook}\n\n"
                            "Most teams blame model weights, quantization, or temperature twice before ever opening a request trace. "
                            "Half the time the real culprit is a deterministic config mismatch sitting two layers below inference.\n\n"
                            "Inspecting traces and config boundaries before guessing saves hours of debugging and cloud spend. "
                            "Where did your last silent bug actually hide?"
                        ),
                        "hashtags": ["#AIEngineering", "#SoftwareEngineering", "#LLMs"],
                        "wit_card": {
                            "kicker": "EXPECTATION VS REALITY",
                            "headline": "Model Blame vs. Infra Reality",
                            "left_label": "EXPECTATION",
                            "left_body": "Assume the model regressed and rewrite prompts blindly.",
                            "right_label": "REALITY",
                            "right_body": "A deterministic routing or cache boundary broke two layers earlier.",
                            "takeaway": "Inspect traces and config flags before tuning prompts.",
                        },
                        "diagram": {
                            "title": "Deterministic Boundary Trace",
                            "subtitle": "Inspecting traces before tuning prompts",
                            "layout": "flow",
                            "nodes": [
                                {"title": "1. Trace", "subtitle": "Capture request span", "highlight": False},
                                {"title": "2. Boundary", "subtitle": "Check routing & cache", "highlight": True},
                                {"title": "3. Fix", "subtitle": "Repair config deterministically", "highlight": False},
                            ],
                            "footer_takeaway": "Inspect traces before touching prompts.",
                        },
                        "sources_used": ["Hacker News"],
                    }
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return {
                        "hook": hook,
                        "caption": (
                            f"{hook}\n\n"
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
                    "hook": hook,
                    "caption": (
                        f"{hook}\n\n"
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
                "storytelling_score": 9.1, "technical_credibility_score": 9.1,
                "authenticity_score": 9.0, "educational_value_score": 9.1,
                "unsupported_claims": [], "slop_flags": [], "hard_fail": False,
                "rationale": "Grounded and authentic.", "fix_instructions": [],
            }

    adapter = DryRunAdapter()
    notifier = TelegramNotifier(bot_token="", chat_id="")
    llm = WeekLLM()

    # Simulate a full steady-state 7-day week across all 21 daily slots (3/day)
    week_mon = datetime(2026, 12, 21, 0, 0, tzinfo=timezone.utc)
    slot_hours = [("morning_build", 3), ("afternoon_wit", 7), ("evening_curiosity", 14)]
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
                slot=slot_name, now_utc=dt, auto_publish=True,
            )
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

