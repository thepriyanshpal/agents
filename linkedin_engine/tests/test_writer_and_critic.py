"""Tests for fail-closed 3-stage critic: anti-slop checks, revision loop, fallback, and circuit breaker."""

from __future__ import annotations

from pathlib import Path

from linkedin_engine.critic import MultiStageCritic, produce_reviewed_draft, run_deterministic_checks
from linkedin_engine.db import Database
from linkedin_engine.models import DraftContent, TopicCandidate
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.writer import ContentWriter


def test_deterministic_checks_catch_slop_emojis_and_fake_seniority(profile_cfg):
    slop_draft = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="In today's fast-paced world, AI is a game-changer! 🚀🔥💡✨🎯📌✅❌🚨",
        caption=(
            "In today's fast-paced world, AI is a game-changer! 🚀🔥💡✨🎯📌✅❌🚨 "
            "As a CTO, let's dive in and unlock the power of LLMs. "
            "It was delightfully humbling when the server decides to take a nap. "
            + ("Real text padding. " * 25)
        ),
    )
    fails = run_deterministic_checks(slop_draft, profile_cfg)
    assert any("in today's fast-paced" in f.lower() for f in fails)
    assert any("game-changer" in f.lower() for f in fails)
    assert any("let's dive in" in f.lower() for f in fails)
    assert any("as a cto" in f.lower() for f in fails)
    assert any("delightfully humbling" in f.lower() for f in fails)
    assert any("decides to take a nap" in f.lower() for f in fails)
    assert any("excessive emojis" in f.lower() for f in fails)


def test_critic_rejects_slop_then_passes_after_revision(tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path):
    bad_payload = valid_carousel_draft_payload()
    bad_payload["caption"] = "In today's fast-paced world, KV cache is a game-changer! " + bad_payload["caption"]
    good_payload = valid_carousel_draft_payload()

    llm = ScriptedLLM(
        by_role={
            "writer_draft": [bad_payload],
            "writer_revise": [good_payload],
            "critic_fact": [
                {"score": 9.0, "unsupported_claims": [], "hard_fail": False, "rationale": "Grounded.", "fix_instructions": []},
                {"score": 9.2, "unsupported_claims": [], "hard_fail": False, "rationale": "Grounded.", "fix_instructions": []},
            ],
            "critic_voice": [
                {"score": 5.5, "slop_flags": ["game-changer"], "hard_fail": True, "rationale": "Cliché opening.", "fix_instructions": ["Remove clichés."]},
                {"score": 9.1, "slop_flags": [], "hard_fail": False, "rationale": "Authentic builder voice.", "fix_instructions": []},
            ],
            "critic_craft": [
                {"score": 8.0, "hook_score": 7.5, "save_worthiness_score": 8.5, "hard_fail": False, "rationale": "Hook needs tightening.", "fix_instructions": ["Sharpen hook."]},
                {"score": 9.0, "hook_score": 9.1, "save_worthiness_score": 9.2, "hard_fail": False, "rationale": "Strong save-worthy carousel.", "fix_instructions": []},
            ],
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
    assert draft.visual.qa_passed is True
    assert Path(draft.visual.file_path).exists()
    stats = tmp_db.get_critic_stats()
    assert stats["rejected"] == 1
    assert stats["approved"] == 1


def test_automatic_topic_fallback_when_first_topic_fails_all_revisions(tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path):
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
            # Topic 1 fails factuality on draft + 1 revision -> Topic 2 passes!
            "critic_fact": [
                {"score": 4.0, "unsupported_claims": ["Hallucinated metric"], "hard_fail": True, "rationale": "Unsupported.", "fix_instructions": ["Remove metric."]},
                {"score": 5.0, "unsupported_claims": ["Still unsupported"], "hard_fail": True, "rationale": "Still unsupported.", "fix_instructions": ["Remove metric."]},
                {"score": 9.3, "unsupported_claims": [], "hard_fail": False, "rationale": "Fully grounded.", "fix_instructions": []},
            ],
            "critic_voice": [
                {"score": 9.0, "slop_flags": [], "hard_fail": False, "rationale": "Good.", "fix_instructions": []},
            ],
            "critic_craft": [
                {"score": 9.0, "hook_score": 9.0, "save_worthiness_score": 9.0, "hard_fail": False, "rationale": "Good.", "fix_instructions": []},
            ],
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


def test_circuit_breaker_returns_none_if_all_topics_fail(tmp_db: Database, profile_cfg, sample_topic: TopicCandidate, tmp_path: Path):
    good_payload = valid_carousel_draft_payload()
    llm = ScriptedLLM(
        by_role={
            "writer_draft": [good_payload],
            "writer_revise": [good_payload],
            "critic_fact": [{"score": 7.0, "unsupported_claims": [], "hard_fail": False, "rationale": "Below 8.5 bar.", "fix_instructions": ["Ground claims."]}],
            "critic_voice": [{"score": 9.0, "slop_flags": [], "hard_fail": False, "rationale": "Ok.", "fix_instructions": []}],
            "critic_craft": [{"score": 9.0, "hook_score": 9.0, "save_worthiness_score": 9.0, "hard_fail": False, "rationale": "Ok.", "fix_instructions": []}],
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

    # U+1D5E7.. fake-bold inside caption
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

    # U+1D400.. fake-bold sneaking into slide headline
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


def test_deterministic_checks_enforce_hard_emoji_cap(profile_cfg):
    base_body = "RAG retrieval quality depends on chunk boundaries, ranking, and metadata filters. " * 7

    # 9 emojis must fail even when profile sets a lenient cap (> HARD_MAX_EMOJIS = 8)
    lenient_profile = {"voice": {"max_emojis": 15}, "anti_slop": {"banned_phrases": []}}
    nine_emojis = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Most RAG bugs are retrieval bugs, not generation bugs.",
        caption=f"Most RAG bugs are retrieval bugs. 🚨 ❌ ❌ 💡 ✅ 📌 😅 🚀 🔥\n\n{base_body}",
    )
    fails = run_deterministic_checks(nine_emojis, lenient_profile)
    assert any("excessive emojis" in f.lower() and "8 allowed" in f.lower() for f in fails)

    # 5 tasteful functional emojis PASSES both lenient and calibrated Priyansh profile (max_emojis: 8)
    five_emojis = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Most RAG bugs are retrieval bugs, not generation bugs.",
        caption=f"Most RAG bugs are retrieval bugs. 🚨 ❌ 💡 ✅ 📌\n\n{base_body}",
    )
    assert not any("excessive emojis" in f.lower() for f in run_deterministic_checks(five_emojis, lenient_profile))
    assert not any("excessive emojis" in f.lower() for f in run_deterministic_checks(five_emojis, profile_cfg))


def test_writer_voice_block_includes_all_banned_phrases(profile_cfg, tmp_path: Path):
    llm = ScriptedLLM()
    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    voice_block = writer._voice_block()
    all_banned = profile_cfg["anti_slop"]["banned_phrases"]
    assert len(all_banned) > 30
    for phrase in all_banned:
        assert phrase in voice_block, f"Missing banned phrase in writer prompt: {phrase}"
    assert profile_cfg["author"]["handle"] == "priyansh-pal-3529412a4"
    assert "Engineering Managers" in voice_block
    assert "Staff and Principal Engineers" in voice_block
    assert "struggling" in voice_block.lower()


def test_signature_hooks_injected_across_writer_and_critic_and_plain_text(profile_cfg, tmp_path: Path):
    from linkedin_engine.critic import UNICODE_FAKE_BOLD_PATTERN

    sig_hooks = profile_cfg["style_anchors"]["signature_hooks"]
    assert len(sig_hooks) == 8
    assert profile_cfg["quality_gate"]["min_hook_score"] == 9.0
    for item in sig_hooks:
        assert not UNICODE_FAKE_BOLD_PATTERN.search(item["hook"])

    captured: list[tuple[str, str]] = []

    class CaptureLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            captured.append((role, user_prompt))
            if role.startswith("writer"):
                return {
                    "hook": "Our RAG eval accuracy dropped 19 points overnight.\nNothing in the prompt changed.",
                    "caption": (
                        "Our RAG eval accuracy dropped 19 points overnight.\n"
                        "Nothing in the prompt changed.\n\n"
                        "❌ Blamed the embedding model.\n"
                        "❌ Audited reranker weights.\n\n"
                        "💡 Found fixed-size token windows slicing markdown tables right in half before retrieval even started.\n\n"
                        "✅ Switching to structural chunk boundaries plus BM25 hybrid recall restored top-k accuracy immediately.\n"
                        "Where did your last silent RAG regression actually live?"
                    ),
                    "hashtags": ["#RAG", "#AIEngineering", "#LLMs"],
                    "sources_used": ["Notes"],
                }
            return {
                "score": 9.2,
                "hook_score": 9.3,
                "save_worthiness_score": 9.1,
                "unsupported_claims": [],
                "slop_flags": [],
                "hard_fail": False,
                "rationale": "Sharp hook matching Priyansh's signature bar.",
                "fix_instructions": [],
            }

    llm = CaptureLLM()
    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)
    topic = TopicCandidate(
        id=1,
        source_type="local_notes",
        source_name="Notes",
        title="RAG Chunking Failure Modes",
        raw_content="Fixed-size chunking breaks tables and stack traces before retrieval.",
        pillar="ai_systems_failure_modes",
    )
    for slot_name in ("morning_build", "afternoon_wit", "evening_curiosity"):
        draft = writer.draft_post(
            topic=topic,
            post_format="text",
            hook_archetype="failure_mode",
            publish_window="us_east_morning",
            slot=slot_name,
        )
        report = critic.evaluate(draft, topic)
        assert report.passed is True

    writer_prompts = [p for r, p in captured if r == "writer_draft"]
    craft_prompts = [p for r, p in captured if r == "critic_craft"]
    assert len(writer_prompts) == 3
    assert len(craft_prompts) == 3
    for wp in writer_prompts:
        assert "PRIYANSH'S SIGNATURE HOOK BAR" in wp
        assert "3 distinct, 100% original candidate opening hooks" in wp
        assert "Chocolate Officer." in wp
        assert "Opened Playwright." in wp
        assert "blaming OpenAI." in wp
    for cp in craft_prompts:
        assert "REQUIRED MINIMUM HOOK SCORE: 9.0/10" in cp
        assert "PRIYANSH'S REAL SIGNATURE HOOK BENCHMARKS" in cp
        assert "Chocolate Officer." in cp
        assert "I've never seen a KPI smile back at me." in cp


def test_critic_enforces_9_0_signature_hook_bar_and_triggers_rewrite(tmp_db: Database, profile_cfg, tmp_path: Path):
    topic_id = tmp_db.insert_topic(
        TopicCandidate(
            source_type="local_notes",
            source_name="Notes",
            title="KV Cache Memory Bottlenecks",
            raw_content="KV cache grows linearly with sequence length and batch size, causing OOM before weights do.",
            pillar="ai_systems_failure_modes",
            curiosity_score=91.0,
            dedup_hash="hook-bar-test-1",
        )
    )
    topic = tmp_db.get_topic(topic_id)
    assert topic is not None

    flat_text = {
        "hook": "Here is how KV cache works in LLM inference.",
        "caption": (
            "Here is how KV cache works in LLM inference.\n\n"
            "KV cache grows linearly with sequence length and batch size, causing memory pressure well before "
            "model weights fill VRAM. Continuous batching and PagedAttention prevent fragmentation across concurrent "
            "requests so throughput scales cleanly under load. How do you size KV cache budgets for production traffic?"
        ),
        "hashtags": ["#LLMs", "#AIEngineering", "#Inference"],
        "sources_used": ["Notes"],
    }
    sharp_text = {
        "hook": "80GB of GPU VRAM.\nA 14GB model.\nOOM at 12 concurrent users.\nEveryone blamed the weights. It was the KV cache.",
        "caption": (
            "80GB of GPU VRAM.\n"
            "A 14GB model.\n"
            "OOM at 12 concurrent users.\n"
            "Everyone blamed the weights. It was the KV cache.\n\n"
            "KV cache grows linearly with sequence length and batch size, quietly eating GPU memory long before "
            "model weights do. PagedAttention and continuous batching eliminate pre-allocated fragmentation so "
            "production throughput doesn't collapse under long prompts. How do you size KV budgets before launch?"
        ),
        "hashtags": ["#LLMs", "#AIEngineering", "#Inference"],
        "sources_used": ["Notes"],
    }

    llm = ScriptedLLM(
        by_role={
            "writer_draft": [flat_text],
            "writer_revise": [sharp_text],
            "critic_fact": [
                {"score": 9.2, "unsupported_claims": [], "hard_fail": False, "rationale": "Grounded.", "fix_instructions": []},
                {"score": 9.3, "unsupported_claims": [], "hard_fail": False, "rationale": "Grounded.", "fix_instructions": []},
            ],
            "critic_voice": [
                {"score": 9.1, "slop_flags": [], "hard_fail": False, "rationale": "Authentic.", "fix_instructions": []},
                {"score": 9.2, "slop_flags": [], "hard_fail": False, "rationale": "Sharp authentic voice.", "fix_instructions": []},
            ],
            "critic_craft": [
                # Overall score is 9.0, but hook_score is 8.7 (< 9.0 bar) -> MUST FAIL and force rewrite!
                {"score": 9.0, "hook_score": 8.7, "save_worthiness_score": 9.1, "hard_fail": False,
                 "rationale": "Generic flat opener.", "fix_instructions": []},
                {"score": 9.3, "hook_score": 9.4, "save_worthiness_score": 9.2, "hard_fail": False,
                 "rationale": "Staccato constraint stack stops the scroll.", "fix_instructions": []},
            ],
        }
    )

    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path / "artifacts")
    critic = MultiStageCritic(llm=llm, profile=profile_cfg)
    result = produce_reviewed_draft(
        db=tmp_db,
        writer=writer,
        critic=critic,
        candidate_topics=[topic],
        post_format="text",
        hook_archetype="failure_mode",
        publish_window="morning_eu_overlap",
        slot="morning_build",
        max_revision_rounds=2,
    )
    assert result is not None
    _, approved, report = result
    assert approved.version == 2
    assert report.passed is True
    assert report.craft_check.hook_score == 9.4
    assert "OOM at 12 concurrent users." in approved.hook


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


def test_critic_gates_all_five_rubric_dimensions_at_8_5(profile_cfg):
    draft = DraftContent(
        topic_id=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Our local Ollama latency jumped 6x the moment concurrency crossed four.",
        caption=(
            "Our local Ollama latency jumped 6x the moment concurrency crossed four.\n\n"
            "❌ Blamed GPU memory bandwidth.\n"
            "❌ Checked quantization settings.\n\n"
            "💡 Found OLLAMA_NUM_PARALLEL left at default while requests queued serially.\n\n"
            "✅ Raising OLLAMA_NUM_PARALLEL and sizing KV cache VRAM fixed tail latency immediately. "
            "Which default inference flag surprised you most in production?"
        ),
    )
    topic = TopicCandidate(
        id=1, source_type="local_notes", source_name="Notes",
        title="Ollama Concurrency Tuning", raw_content="OLLAMA_NUM_PARALLEL controls parallel slots.",
        pillar="ai_systems_failure_modes",
    )

    llm_weak_dim = ScriptedLLM(
        by_role={
            "critic_fact": [{"score": 9.1, "unsupported_claims": [], "hard_fail": False, "rationale": "Accurate.", "fix_instructions": []}],
            "critic_voice": [{"score": 9.0, "slop_flags": [], "hard_fail": False, "rationale": "Authentic.", "fix_instructions": []}],
            "critic_craft": [{
                "score": 9.0,
                "hook_score": 9.2,
                "storytelling_score": 7.9,  # Below 8.5 -> MUST fail even when overall & hook are >= 9.0!
                "technical_credibility_score": 9.1,
                "authenticity_score": 9.0,
                "educational_value_score": 9.0,
                "save_worthiness_score": 9.0,
                "hard_fail": False,
                "rationale": "Spoiled twist too early.",
                "fix_instructions": [],
            }],
        }
    )
    critic = MultiStageCritic(llm=llm_weak_dim, profile=profile_cfg)
    report = critic.evaluate(draft, topic)
    assert report.passed is False
    assert any("storytelling" in ins.lower() for ins in report.revision_instructions)



