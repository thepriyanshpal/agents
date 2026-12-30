"""Tests for Storytelling Agent, deterministic template/emoji bans, Technical Fact Checker, and Brutal 4-Perspective Editorial Critic."""

from __future__ import annotations

from pathlib import Path

from linkedin_engine.critic import (
    BANNED_TEMPLATE_LABELS,
    HARD_MAX_EMOJIS,
    MultiStageCritic,
    produce_reviewed_draft,
    run_deterministic_checks,
)
from linkedin_engine.db import Database
from linkedin_engine.models import DraftContent, TopicCandidate
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.writer import ContentWriter


def _passing_editorial_payload(score_100: int = 89) -> dict:
    return {
        "score_100": score_100,
        "rubric_breakdown": {
            "hook_curiosity": 18,
            "storytelling_emotional_depth": 18,
            "technical_accuracy_depth": 18,
            "originality_authenticity": 13,
            "clarity_readability": 9,
            "business_practical_insight": 9,
            "memorability": 4,
        },
        "perspective_reviews": {
            "beginner": "Clear intuition before introducing KV cache and PagedAttention.",
            "senior_engineer": "Accurate memory allocation mechanics with zero blanket exaggerations.",
            "founder": "Connects HBM fragmentation directly to avoidable GPU spend.",
            "linkedin_scroller": "Opening two lines create immediate technical curiosity.",
        },
        "drop_off_sentence": "None significant.",
        "unnecessary_jargon": [],
        "artificial_storytelling": [],
        "generic_ai_patterns": [],
        "weak_conclusion": "",
        "originality_opportunities": ["Could add a concrete 70B memory sizing rule of thumb."],
        "rewritten_weak_sections": [],
        "hard_fail": False,
        "rationale": "Strong conversational prose with genuine technical and business clarity.",
        "fix_instructions": [],
    }


def _passing_fact_payload(score: float = 9.2) -> dict:
    return {
        "score": score,
        "unsupported_claims": [],
        "fabricated_personal_claims": [],
        "claims_requiring_verification": ["Confirm PagedAttention fragmentation percentage against vLLM paper."],
        "hard_fail": False,
        "rationale": "All technical claims grounded and perspective is honest.",
        "fix_instructions": [],
    }


def test_deterministic_checks_catch_slop_template_labels_checklist_emojis_and_fake_seniority(profile_cfg):
    slop_draft = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="In today's fast-paced world, AI is a game-changer! 🚀🔥💡",
        caption=(
            "In today's fast-paced world, AI is a game-changer! 🚀🔥💡 "
            "Mental-Model Flip: The Architectural Fix is clear. "
            "Key Takeaway: The Problem: servers slow down. The Solution: add cache. "
            "Here's the kicker, let that sink in. Situation: Task: Action: Result: 📌 Takeaway. "
            "❌ Bad idea. ✅ Good idea. 🚨 Alert! "
            "As a CTO, let's dive in and unlock the power of LLMs. "
            "It was delightfully humbling when the server decides to take a nap. "
            + ("Real text padding. " * 15)
        ),
    )
    fails = run_deterministic_checks(slop_draft, profile_cfg)
    assert any("in today's fast-paced" in f.lower() for f in fails)
    assert any("game-changer" in f.lower() for f in fails)
    assert any("mental-model flip" in f.lower() for f in fails)
    assert any("the architectural fix" in f.lower() for f in fails)
    assert any("key takeaway" in f.lower() for f in fails)
    assert any("the problem:" in f.lower() for f in fails)
    assert any("the solution:" in f.lower() for f in fails)
    assert any("here's the kicker" in f.lower() for f in fails)
    assert any("let that sink in" in f.lower() for f in fails)
    assert any("situation:" in f.lower() for f in fails)
    assert any("as a cto" in f.lower() for f in fails)
    assert any("delightfully humbling" in f.lower() for f in fails)
    assert any("decides to take a nap" in f.lower() for f in fails)
    assert any("checklist emojis forbidden" in f.lower() for f in fails)
    assert any("excessive emojis" in f.lower() for f in fails)


def test_every_banned_template_label_deterministically_rejected(profile_cfg):
    base = "While studying how inference servers allocate GPU memory under concurrent workloads, I noticed how quickly fragmentation drives up cloud bills before compute even saturates. " * 4
    for label in BANNED_TEMPLATE_LABELS:
        draft = DraftContent(
            topic_id=1,
            pillar="ai_systems_failure_modes",
            format="text",
            hook_archetype="failure_mode",
            hook="Why idle GPUs still hit memory walls under concurrent inference.",
            caption=f"Why idle GPUs still hit memory walls under concurrent inference.\n\n{label} {base}",
        )
        fails = run_deterministic_checks(draft, profile_cfg)
        assert any(label.lower() in f.lower() for f in fails), f"Template label not rejected: {label}"


def test_deterministic_checks_enforce_hard_max_2_emojis_and_ban_checklist_emojis(profile_cfg):
    assert HARD_MAX_EMOJIS == 2
    assert profile_cfg["voice"]["max_emojis"] == 2
    base_body = "RAG retrieval quality depends on chunk boundaries, ranking, and metadata filters before generation begins. " * 6

    # 3 emojis must fail even if a profile requests a higher cap (> HARD_MAX_EMOJIS = 2)
    lenient_profile = {"voice": {"max_emojis": 8}, "anti_slop": {"banned_phrases": []}}
    three_emojis = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Most RAG bugs are retrieval bugs, not generation bugs.",
        caption=f"Most RAG bugs are retrieval bugs. 🔍 💡 🧠\n\n{base_body}",
    )
    fails = run_deterministic_checks(three_emojis, lenient_profile)
    assert any("excessive emojis" in f.lower() and "2 allowed" in f.lower() for f in fails)

    # Checklist emojis (❌, ✅, 📌, 🚨) fail even with count == 1
    one_checklist = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Most RAG bugs are retrieval bugs, not generation bugs.",
        caption=f"Most RAG bugs are retrieval bugs.\n\n❌ Fixed-size splitting breaks tables.\n\n{base_body}",
    )
    assert any("checklist emojis forbidden" in f.lower() for f in run_deterministic_checks(one_checklist, profile_cfg))

    # 0 or 2 restrained non-checklist emojis pass cleanly
    clean_two = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Most RAG bugs are retrieval bugs, not generation bugs.",
        caption=f"Most RAG bugs are retrieval bugs. 🔍\n\n{base_body}",
    )
    assert run_deterministic_checks(clean_two, profile_cfg) == []


def test_fabricated_personal_experience_hard_fails_regardless_of_score(profile_cfg):
    draft = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        narrative_perspective="actual_experience",
        hook="Last week our production cluster dropped 40 percent of requests during peak traffic.",
        caption=(
            "Last week our production cluster dropped 40 percent of requests during peak traffic.\n\n"
            "When I migrated our company from Ollama to vLLM over the weekend, we immediately cut our "
            "cloud GPU bill by 73 percent and doubled throughput across fifty production nodes. "
            "Before buying more GPUs, always check how your inference server schedules concurrent batches."
        ),
    )
    topic = TopicCandidate(
        id=1,
        source_type="local_notes",
        source_name="Notes",
        title="Concurrent LLM Inference",
        raw_content="Ollama vs vLLM, continuous batching, PagedAttention, KV cache.",
        pillar="ai_systems_failure_modes",
    )

    # Even with inflated 9.5 fact score and 94/100 editorial score, fabricated_personal_claims MUST HARD-FAIL!
    llm = ScriptedLLM(
        by_role={
            "critic_fact": [
                {
                    "score": 9.5,
                    "unsupported_claims": ["73 percent GPU bill reduction unverified"],
                    "fabricated_personal_claims": [
                        "Claimed author migrated production from Ollama to vLLM across 50 nodes without verified proof."
                    ],
                    "claims_requiring_verification": [],
                    "hard_fail": False,  # Even if LLM forgets to flip bool, code MUST force hard_fail=True!
                    "rationale": "Fabricated personal production migration.",
                    "fix_instructions": ["Reframe transparently as a hypothetical scenario or learning journey."],
                }
            ],
            "critic_editorial": [_passing_editorial_payload(94)],
        }
    )
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)
    report = critic.evaluate(
        draft,
        topic,
        personal_experience_context="I have not personally migrated a production inference system.",
    )
    assert report.fact_check.hard_fail is True
    assert len(report.fact_check.fabricated_personal_claims) == 1
    assert report.passed is False
    assert any("fabricated personal claim" in ins.lower() for ins in report.revision_instructions)


def test_critic_rejects_below_85_editorial_score_then_passes_after_revision(
    tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path
):
    bad_payload = valid_carousel_draft_payload()
    bad_payload["caption"] = "In today's fast-paced world, KV cache is a game-changer! " + bad_payload["caption"]
    good_payload = valid_carousel_draft_payload()
    good_payload["alternative_hooks"] = [
        good_payload["hook"],
        "Why an 80GB GPU can run out of memory running a 14GB model.",
        "Buying more GPUs won't fix an inference server that wastes 70% of VRAM.",
        "Imagine deploying an LLM that flies for one user and stalls at ten.",
        "The hidden memory bill inside every concurrent LLM server.",
    ]
    good_payload["narrative_perspective"] = "learning_journey"
    good_payload["narrative_strategy"] = "Open with memory paradox, explain KV cache plainly, tie to GPU cloud spend."
    good_payload["self_score_100"] = 88
    good_payload["visual_suggestion"] = "Split-screen memory grid comparing contiguous pre-allocation vs PagedAttention blocks."
    good_payload["claims_to_verify"] = ["Verify 60-80% contiguous KV-cache waste range in the original vLLM paper."]

    weak_editorial = _passing_editorial_payload(74)
    weak_editorial["rubric_breakdown"] = {
        "hook_curiosity": 13,
        "storytelling_emotional_depth": 14,
        "technical_accuracy_depth": 16,
        "originality_authenticity": 10,
        "clarity_readability": 9,
        "business_practical_insight": 8,
        "memorability": 4,
    }
    weak_editorial["drop_off_sentence"] = "In today's fast-paced world, KV cache is a game-changer!"
    weak_editorial["fix_instructions"] = ["Remove AI cliché opening and tighten the business cost connection."]

    llm = ScriptedLLM(
        by_role={
            "writer_draft": [bad_payload],
            "writer_revise": [good_payload],
            "critic_fact": [_passing_fact_payload(9.0), _passing_fact_payload(9.3)],
            "critic_editorial": [weak_editorial, _passing_editorial_payload(89)],
        }
    )

    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)

    result = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[sample_topic],
        post_format="pdf_carousel",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        max_revision_rounds=2,
        max_topic_fallbacks=2,
    )

    assert result is not None
    topic, draft, report = result
    assert draft.version == 2
    assert draft.status == "approved"
    assert report.passed is True
    assert report.score_100 == 89
    assert report.overall_score == 8.9
    assert set(report.editorial_check.perspective_reviews.keys()) == {
        "beginner",
        "senior_engineer",
        "founder",
        "linkedin_scroller",
    }
    assert len(draft.alternative_hooks) == 5
    assert draft.narrative_perspective == "learning_journey"
    assert draft.visual.qa_passed is True
    assert Path(draft.visual.file_path).exists()
    stats = tmp_db.get_critic_stats()
    assert stats["rejected"] == 1
    assert stats["approved"] == 1


def test_automatic_topic_fallback_when_first_topic_fails_all_revisions(
    tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path
):
    topic2 = TopicCandidate(
        source_type="local_notes",
        source_name="AI Engineer Notes",
        title="Chunking Strategies: Why Fixed-Size Splits Destroy RAG Recall",
        url="local://notes/chunking",
        raw_content="Fixed-size chunking splits tables and definitions mid-sentence, destroying retrieval recall.",
        pillar="ai_systems_failure_modes",
        curiosity_score=82.0,
        dedup_hash="fallback_hash_2",
    )
    topic2.id = tmp_db.insert_topic(topic2)

    good_payload = valid_carousel_draft_payload()
    llm = ScriptedLLM(
        by_role={
            "writer_draft": [good_payload, good_payload],
            "writer_revise": [good_payload],
            "critic_fact": [
                {"score": 4.0, "unsupported_claims": ["Hallucinated metric"], "fabricated_personal_claims": [], "claims_requiring_verification": [], "hard_fail": True, "rationale": "Unsupported.", "fix_instructions": ["Remove metric."]},
                {"score": 5.0, "unsupported_claims": ["Still unsupported"], "fabricated_personal_claims": [], "claims_requiring_verification": [], "hard_fail": True, "rationale": "Still unsupported.", "fix_instructions": ["Remove metric."]},
                _passing_fact_payload(9.3),
            ],
            "critic_editorial": [_passing_editorial_payload(90)],
        }
    )

    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)

    result = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[sample_topic, topic2],
        post_format="pdf_carousel",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        max_revision_rounds=1,
        max_topic_fallbacks=2,
    )

    assert result is not None
    chosen_topic, _, report = result
    assert chosen_topic.id == topic2.id
    assert report.passed is True
    assert tmp_db.get_topic(int(sample_topic.id)).status == "rejected"
    assert tmp_db.get_topic(int(topic2.id)).status == "selected"


def test_circuit_breaker_returns_none_if_all_topics_fail(
    tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path
):
    good_payload = valid_carousel_draft_payload()
    llm = ScriptedLLM(
        by_role={
            "writer_draft": [good_payload],
            "writer_revise": [good_payload],
            "critic_fact": [{"score": 7.0, "unsupported_claims": [], "fabricated_personal_claims": [], "claims_requiring_verification": [], "hard_fail": False, "rationale": "Below 8.5 bar.", "fix_instructions": ["Ground claims."]}],
            "critic_editorial": [_passing_editorial_payload(90)],
        }
    )
    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)

    result = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[sample_topic],
        post_format="pdf_carousel",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        max_revision_rounds=1,
        max_topic_fallbacks=1,
    )
    assert result is None


def test_deterministic_checks_reject_unicode_fake_bold(profile_cfg):
    from linkedin_engine.models import SlideSpec

    fake_bold_caption = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Retrieval quality breaks before generation starts.",
        caption=(
            "Retrieval quality breaks before generation starts.\n\n"
            "𝗧𝗵𝗶𝘀 𝗳𝗼𝗻𝘁 hurts accessibility and search indexing on LinkedIn. "
            + ("Concrete retrieval debugging notes on metadata filters and hybrid search. " * 6)
        ),
    )
    fails = run_deterministic_checks(fake_bold_caption, profile_cfg)
    assert any("unicode mathematical fake-bold" in f.lower() for f in fails)

    fake_bold_slide = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Retrieval quality breaks before generation starts.",
        caption=(
            "Retrieval quality breaks before generation starts.\n\n"
            + ("Concrete retrieval debugging notes on metadata filters and hybrid search. " * 6)
        ),
        slides=[SlideSpec(slide_number=1, headline="\U0001D400lerting failure mode")],
    )
    slide_fails = run_deterministic_checks(fake_bold_slide, profile_cfg)
    assert any("unicode mathematical fake-bold" in f.lower() for f in slide_fails)


def test_writer_voice_block_includes_all_banned_phrases_and_text_post_gets_matched_visual(profile_cfg, tmp_path: Path):
    llm = ScriptedLLM(
        by_role={
            "writer_draft": [
                {
                    "hook": "Imagine deploying a local LLM that feels instant for one user and grinds to a halt at ten.\nThe GPU is rarely the bottleneck you expect.",
                    "caption": (
                        "Imagine deploying a local LLM that feels instant for one user and grinds to a halt at ten.\n"
                        "The GPU is rarely the bottleneck you expect.\n\n"
                        "While studying how inference servers handle concurrent requests, one detail stood out immediately. "
                        "Teams often reach for extra hardware when the real constraint is how requests are batched and how "
                        "KV-cache memory gets allocated across active sequences.\n\n"
                        "Before approving a bigger GPU cluster, inspect how efficiently your current hardware serves traffic."
                    ),
                    "hashtags": ["#AIEngineering", "#LLMs"],
                    "alternative_hooks": [
                        "Imagine deploying a local LLM that feels instant for one user and grinds to a halt at ten.",
                        "Why a half-idle GPU can still feel painfully slow under ten users.",
                        "Before buying another GPU, ask how your inference server batches requests.",
                        "One user gets instant tokens. Ten users get a queue.",
                        "The hidden infrastructure tax inside naive LLM serving.",
                    ],
                    "narrative_perspective": "hypothetical_scenario",
                    "narrative_strategy": "Use an intuitive concurrency paradox to unpack continuous batching and KV-cache economics.",
                    "self_score_100": 88,
                    "visual_suggestion": "Split comparison showing sequential queued lanes vs continuous batched GPU lanes.",
                    "claims_to_verify": ["Verify default concurrency behavior in Ollama vs vLLM."],
                    "sources_used": ["Notes"],
                }
            ]
        }
    )
    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    voice_block = writer._voice_block()
    all_banned = profile_cfg["anti_slop"]["banned_phrases"]
    assert len(all_banned) > 40
    for phrase in all_banned:
        assert phrase in voice_block, f"Missing banned phrase in writer prompt: {phrase}"
    assert profile_cfg["author"]["handle"] == "priyansh-pal-3529412a4"
    assert "Engineering Managers" in voice_block
    assert "Founders" in voice_block

    topic = TopicCandidate(
        id=42,
        source_type="local_notes",
        source_name="Notes",
        title="Concurrent LLM Inference Architecture",
        raw_content="Ollama, vLLM, continuous batching, PagedAttention, KV-cache management.",
        pillar="ai_systems_failure_modes",
    )
    draft = writer.draft_post(
        topic=topic,
        post_format="text",
        hook_archetype="counter_intuitive",
        publish_window="us_east_morning",
        slot="morning_build",
    )
    assert draft.narrative_perspective == "hypothetical_scenario"
    assert len(draft.alternative_hooks) == 5
    # Every generated post — even text format — receives a post-matched 1080x1350 PNG visual!
    assert draft.visual.artifact_type == "png"
    assert draft.visual.qa_passed is True
    assert Path(draft.visual.file_path).exists()


def test_deterministic_hook_recycling_blocks_signature_and_prior_posts(profile_cfg):
    body = "Concrete technical investigation into chunk boundaries, hybrid search, and reranking. " * 7

    recycled_sig = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="I spent an hour blaming our embedding model.\nTurns out the real culprit was chunking.",
        caption=f"I spent an hour blaming our embedding model.\nTurns out the real culprit was chunking.\n\n{body}",
    )
    sig_fails = run_deterministic_checks(recycled_sig, profile_cfg)
    assert any("recycled hook phrasing" in f.lower() and "signature_hook" in f.lower() for f in sig_fails)

    prior_post_hook = "Ten concurrent requests stalled for forty seconds on a local Ollama box."
    recycled_prior = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Ten concurrent requests stalled for forty seconds on our inference GPU.",
        caption=f"Ten concurrent requests stalled for forty seconds on our inference GPU.\n\n{body}",
    )
    prior_fails = run_deterministic_checks(
        recycled_prior,
        profile_cfg,
        recent_post_openings=[prior_post_hook],
    )
    assert any("recycled hook phrasing" in f.lower() and "published_post" in f.lower() for f in prior_fails)


def _fake_png_b64() -> str:
    import base64
    import io
    from PIL import Image, ImageDraw

    src = Image.new("RGB", (1024, 1536), (248, 250, 252))
    dr = ImageDraw.Draw(src)
    dr.rectangle([(80, 120), (944, 700)], fill=(13, 148, 136))
    dr.rectangle([(80, 780), (944, 1400)], fill=(37, 99, 235))
    buf = io.BytesIO()
    src.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_deferred_visual_skips_rejected_drafts_and_renders_ai_image_once_on_approval(
    tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path, monkeypatch
):
    from types import SimpleNamespace
    import linkedin_engine.writer as writer_mod

    topic2 = TopicCandidate(
        source_type="local_notes",
        source_name="AI Engineer Notes",
        title="Hybrid BM25 Retrieval + Cross-Encoder Reranking",
        url="local://notes/hybrid-rag",
        raw_content="Hybrid BM25 plus dense embeddings and cross-encoder reranking recovers exact error codes.",
        pillar="ai_systems_failure_modes",
        curiosity_score=84.0,
        dedup_hash="deferred_img_topic_2",
    )
    topic2.id = tmp_db.insert_topic(topic2)

    base_text_payload = {
        "hook": "Buying larger GPUs will not fix a serving queue that serializes every prompt.\nBatch scheduling determines throughput long before compute saturates.",
        "caption": (
            "Buying larger GPUs will not fix a serving queue that serializes every prompt.\n"
            "Batch scheduling determines throughput long before compute saturates.\n\n"
            "While profiling concurrent inference servers, one pattern stood out immediately. "
            "Teams often approve bigger GPU clusters when naive static batching and contiguous KV-cache "
            "pre-allocation are quietly wasting most of the hardware they already pay for.\n\n"
            "Continuous batching and paged memory allocation turn idle wait time into steady throughput "
            "without inflating cloud bills. Before scaling replicas, inspect how your scheduler handles load."
        ),
        "hashtags": ["#AIEngineering", "#LLMs"],
        "narrative_perspective": "learning_journey",
        "visual_suggestion": "Isometric GPU serving lanes comparing serial queues vs continuous batching.",
        "sources_used": ["AI Engineer Notes"],
    }
    weak_editorial = _passing_editorial_payload(74)
    weak_editorial["rubric_breakdown"]["hook_curiosity"] = 12
    weak_editorial["rubric_breakdown"]["storytelling_emotional_depth"] = 11

    # Topic 1: v1 rejected, v2 rejected -> Topic 2: v1 rejected, v2 APPROVED (3 rejected, 1 approved)
    llm = ScriptedLLM(
        by_role={
            "writer_draft": [base_text_payload, base_text_payload],
            "writer_revise": [base_text_payload, base_text_payload],
            "critic_fact": [
                _passing_fact_payload(9.2),
                _passing_fact_payload(9.2),
                _passing_fact_payload(9.2),
                _passing_fact_payload(9.4),
            ],
            "critic_editorial": [
                weak_editorial,
                weak_editorial,
                weak_editorial,
                _passing_editorial_payload(89),
            ],
        }
    )

    fake_b64 = _fake_png_b64()
    image_api_calls: list[dict] = []

    class FakeImageClient:
        class images:
            @staticmethod
            def generate(**kwargs):
                image_api_calls.append(kwargs)
                return SimpleNamespace(data=[SimpleNamespace(b64_json=fake_b64, url=None)])

    render_spy_calls: list[str] = []
    orig_render = writer_mod.render_ai_editorial_image

    def _spy_render(*args, **kwargs):
        render_spy_calls.append(str(kwargs.get("output_path", "")))
        return orig_render(*args, **kwargs)

    monkeypatch.setattr(writer_mod, "render_ai_editorial_image", _spy_render)

    writer = ContentWriter(
        llm=llm,
        profile=profile_cfg,
        artifacts_dir=tmp_path / "artifacts",
        enable_ai_images=True,
        prefer_ai_editorial_image=True,
        image_client=FakeImageClient(),
    )
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)

    result = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[sample_topic, topic2],
        post_format="text",
        hook_archetype="counter_intuitive",
        publish_window="us_east_morning",
        max_revision_rounds=1,
        max_topic_fallbacks=2,
    )

    assert result is not None
    chosen_topic, winning_draft, report = result
    assert chosen_topic.id == topic2.id
    assert winning_draft.version == 2
    assert report.passed is True
    assert len(render_spy_calls) == 1
    assert len(image_api_calls) == 1
    assert image_api_calls[0]["model"] == "gpt-image-2"
    assert winning_draft.visual.artifact_type == "png"
    assert winning_draft.visual.qa_passed is True
    assert winning_draft.visual.image_model == "gpt-image-2"
    assert winning_draft.visual.estimated_cost_usd == 0.032
    assert Path(winning_draft.visual.file_path).exists()

    # All 3 rejected drafts must have NO rendered visual artifact
    rejected_drafts = tmp_db.list_drafts_by_status("rejected", limit=10)
    assert len(rejected_drafts) == 3
    assert all(d.visual.artifact_type == "none" and d.visual.file_path == "" for d in rejected_drafts)


def test_circuit_breaker_failure_triggers_zero_ai_image_calls(
    tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path, monkeypatch
):
    import linkedin_engine.writer as writer_mod

    render_calls: list[dict] = []

    def _forbid_render(*args, **kwargs):
        render_calls.append(kwargs)
        raise AssertionError("render_ai_editorial_image must NOT be called when no draft passes critic")

    monkeypatch.setattr(writer_mod, "render_ai_editorial_image", _forbid_render)

    payload = valid_carousel_draft_payload()
    llm = ScriptedLLM(
        by_role={
            "writer_draft": [payload],
            "writer_revise": [payload],
            "critic_fact": [
                {
                    "score": 6.5,
                    "unsupported_claims": ["Unverified ratio"],
                    "fabricated_personal_claims": [],
                    "claims_requiring_verification": [],
                    "hard_fail": True,
                    "rationale": "Fails fact check.",
                    "fix_instructions": ["Ground claim."],
                }
            ],
            "critic_editorial": [_passing_editorial_payload(90)],
        }
    )
    writer = ContentWriter(
        llm=llm,
        profile=profile_cfg,
        artifacts_dir=tmp_path / "artifacts",
        enable_ai_images=True,
        prefer_ai_editorial_image=True,
    )
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)

    res = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[sample_topic],
        post_format="text",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        max_revision_rounds=2,
        max_topic_fallbacks=1,
    )
    assert res is None
    assert render_calls == []


def test_writer_uses_gpt54_and_both_critics_use_gpt41_mini(
    tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path, monkeypatch
):
    import json
    from types import SimpleNamespace

    from linkedin_engine.llm import OpenAILLMClient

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
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")

    draft_payload = valid_carousel_draft_payload()
    weak_editorial = _passing_editorial_payload(74)
    weak_editorial["rubric_breakdown"]["hook_curiosity"] = 12
    weak_editorial["rubric_breakdown"]["storytelling_emotional_depth"] = 11

    scripted = [
        draft_payload,
        _passing_fact_payload(9.1),
        weak_editorial,
        draft_payload,
        _passing_fact_payload(9.4),
        _passing_editorial_payload(89),
    ]
    called_models: list[str] = []

    def fake_create(**kwargs):
        called_models.append(kwargs["model"])
        payload = scripted[len(called_models) - 1]
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))],
            usage=SimpleNamespace(prompt_tokens=1_000, completion_tokens=200),
        )

    client = OpenAILLMClient(sleep_fn=lambda _: None)
    client._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )

    writer = ContentWriter(llm=client, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    critic = MultiStageCritic(llm=client, profile=profile_cfg)

    result = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[sample_topic],
        post_format="pdf_carousel",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        max_revision_rounds=2,
        max_topic_fallbacks=1,
    )

    assert result is not None
    # v1: writer_draft (gpt-5.4) -> critic_fact (gpt-4.1-mini) -> critic_editorial (gpt-4.1-mini)
    # v2: writer_revise (gpt-5.4) -> critic_fact (gpt-4.1-mini) -> critic_editorial (gpt-4.1-mini)
    assert called_models == [
        "gpt-5.4",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
        "gpt-5.4",
        "gpt-4.1-mini",
        "gpt-4.1-mini",
    ]
    assert client.usage_summary["by_role"] == {
        "writer_draft": 1,
        "critic_fact": 2,
        "critic_editorial": 2,
        "writer_revise": 1,
    }

    # Optional OPENAI_CRITIC_MODEL env var overrides critic model without changing Writer (gpt-5.4)
    monkeypatch.setenv("OPENAI_CRITIC_MODEL", "gpt-4.1")
    override_client = OpenAILLMClient(sleep_fn=lambda _: None)
    assert override_client.writer_model == "gpt-5.4"
    assert override_client.critic_model == "gpt-4.1"
