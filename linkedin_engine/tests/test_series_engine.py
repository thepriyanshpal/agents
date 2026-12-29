"""Unit tests for the Recurring Series & Public Challenge Engine."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageChops

from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import DryRunAdapter
from linkedin_engine.models import (
    DiagramNode,
    DiagramSpec,
    DraftContent,
    MetricSnapshot,
    PublishedPost,
    Series,
    SlideSpec,
    TopicCandidate,
)
from linkedin_engine.optimizer import (
    detect_and_queue_breakout_sequels,
    select_series_for_slot,
    update_series_bandit,
)
from linkedin_engine.pipeline import run_daily_publish
from linkedin_engine.telegram_bot import TelegramNotifier, build_weekly_digest
from linkedin_engine.tests.conftest import ScriptedLLM, valid_carousel_draft_payload
from linkedin_engine.visuals import render_carousel_pdf, render_diagram_png
from linkedin_engine.writer import ContentWriter


def _insert_dummy_post(
    db: Database,
    *,
    idx: int,
    pillar: str = "ai_systems_failure_modes",
    fmt: str = "pdf_carousel",
    series_id: int | None = None,
    episode_number: int | None = None,
    impressions: int = 2000,
    saves: int = 20,
    followers_gained: int = 5,
    title: str | None = None,
) -> int:
    topic_id = db.insert_topic(
        TopicCandidate(
            source_type="local_notes",
            source_name="Notes",
            title=title or f"Series Test Topic {idx}",
            raw_content=f"Technical failure mode analysis for topic {idx}." * 4,
            pillar=pillar,
            curiosity_score=80.0,
            dedup_hash=f"series-topic-{idx}",
        )
    )
    assert topic_id is not None
    draft_id = db.save_draft(
        DraftContent(
            topic_id=topic_id,
            pillar=pillar,
            format=fmt,  # type: ignore[arg-type]
            hook_archetype="failure_mode",
            series_id=series_id,
            episode_number=episode_number,
            hook=f"Hook for topic {idx}",
            caption=f"Detailed caption for topic {idx} " * 20,
            status="published",
        )
    )
    post_id = db.save_post(
        PublishedPost(
            draft_id=draft_id,
            topic_id=topic_id,
            adapter="dry_run",
            external_post_id=f"ext-s-{idx}",
            linkedin_urn=f"urn:li:share:series-{idx}",
            pillar=pillar,
            format=fmt,  # type: ignore[arg-type]
            hook_archetype="failure_mode",
            publish_window="us_east_morning",
            word_count=120,
            caption_preview=f"Preview for topic {idx}",
            series_id=series_id,
            episode_number=episode_number,
        )
    )
    db.save_metric_snapshot(
        MetricSnapshot(
            post_id=post_id,
            impressions=impressions,
            reactions=max(5, impressions // 50),
            comments=max(1, saves // 3),
            reposts=max(0, saves // 5),
            saves=saves,
            followers_gained=followers_gained,
        )
    )
    return post_id


def test_series_seeding_increment_and_completion(tmp_db: Database, profile_cfg):
    seeded = tmp_db.seed_series_from_profile(profile_cfg)
    assert len(seeded) >= 3
    slugs = {s.slug for s in seeded}
    assert "100-production-ai-failure-modes" in slugs
    assert "30-days-agentic-rag-architectures" in slugs
    assert "build-in-public-autonomous-ai-engine" in slugs

    # Re-seeding is idempotent and does not duplicate or reset progress
    again = tmp_db.seed_series_from_profile(profile_cfg)
    assert len(again) == len(seeded)

    # Create a bounded 2-episode series and verify auto-completion on episode 2
    mini = tmp_db.upsert_series(
        Series(
            slug="bounded-2-part",
            title="Bounded 2-Part Test",
            premise="Test bounded completion.",
            total_episodes=2,
            pillar="ai_systems_failure_modes",
            default_format="pdf_carousel",
        )
    )
    assert mini.id is not None
    assert mini.episode_badge() == "EPISODE 01 / 2"
    assert mini.episode_label() == "Day 1/2"

    after_1 = tmp_db.increment_series_episode(mini.id)
    assert after_1 is not None
    assert after_1.current_episode == 1
    assert after_1.posts_count == 1
    assert after_1.status == "active"

    after_2 = tmp_db.increment_series_episode(mini.id)
    assert after_2 is not None
    assert after_2.current_episode == 2
    assert after_2.posts_count == 2
    assert after_2.status == "completed"


def test_visual_cover_episode_badge_rendering(tmp_path: Path):
    slides = [
        SlideSpec(slide_number=1, kicker="FAILURE MODE", headline="KV Cache OOM Under Long Context", bullets=["Why batch sizing breaks silently"], callout="Swipe ->"),
        SlideSpec(slide_number=2, kicker="MECHANISM", headline="Memory Fragmentation", bullets=["Contiguous blocks waste 60% VRAM"]),
        SlideSpec(slide_number=3, kicker="FIX", headline="PagedAttention Blocks", bullets=["Non-contiguous KV paging"]),
        SlideSpec(slide_number=4, kicker="GUARDRAIL", headline="Admission Control", bullets=["Cap concurrent token budget"]),
        SlideSpec(slide_number=5, kicker="TAKEAWAY", headline="Measure Before Scaling", bullets=["Profile peak KV footprint"]),
    ]
    pdf_out = tmp_path / "series_carousel.pdf"
    pdf_art = render_carousel_pdf(slides, pdf_out, series_badge="EPISODE 01 / 100")
    assert pdf_art.qa_passed is True
    assert pdf_art.page_count == 5
    assert pdf_out.exists()

    # Diagram PNG: verify QA passes AND rendered pixels change when series_badge is present
    spec = DiagramSpec(
        title="Hybrid RAG Retrieval Pipeline",
        subtitle="BM25 + dense vectors + reranker",
        layout="flow",
        nodes=[
            DiagramNode(title="Query", subtitle="Exact error codes + natural language"),
            DiagramNode(title="Hybrid Search", subtitle="BM25 + dense cosine similarity", highlight=True),
            DiagramNode(title="Cross-Encoder", subtitle="Rerank top 50 -> top 5"),
        ],
        footer_takeaway="Never rely on dense vectors alone for exact identifiers.",
    )
    png_plain = tmp_path / "diagram_plain.png"
    png_badged = tmp_path / "diagram_badged.png"
    art_plain = render_diagram_png(spec, png_plain)
    art_badged = render_diagram_png(spec, png_badged, series_badge="EPISODE 03 / 30")
    assert art_plain.qa_passed is True
    assert art_badged.qa_passed is True
    with Image.open(png_plain) as im1, Image.open(png_badged) as im2:
        diff = ImageChops.difference(im1, im2)
        assert diff.getbbox() is not None


def test_bandit_series_promotion_retirement_and_breakout_mini_series(tmp_db: Database, profile_cfg):
    winner = tmp_db.upsert_series(
        Series(
            slug="winner-series",
            title="Winning Failure Modes",
            premise="High-converting series.",
            total_episodes=50,
            pillar="ai_systems_failure_modes",
            default_format="pdf_carousel",
        )
    )
    laggard = tmp_db.upsert_series(
        Series(
            slug="laggard-series",
            title="Weak Generic Series",
            premise="Underperforming series.",
            total_episodes=20,
            pillar="experiments_and_blueprints",
            default_format="text",
        )
    )
    assert winner.id is not None and laggard.id is not None

    # 4 strong winner episodes
    for i in range(4):
        _insert_dummy_post(
            tmp_db,
            idx=100 + i,
            series_id=winner.id,
            episode_number=i + 1,
            impressions=12000,
            saves=450,
            followers_gained=120,
        )
    # 4 very weak laggard episodes (well below 40% of global mean -> auto-retired)
    for i in range(4):
        _insert_dummy_post(
            tmp_db,
            idx=200 + i,
            series_id=laggard.id,
            episode_number=i + 1,
            impressions=1500,
            saves=1,
            followers_gained=0,
        )

    summary = update_series_bandit(tmp_db, min_samples_to_retire=4)
    assert any("Winning Failure Modes" in s for s in summary["boosted"])
    assert any("Weak Generic Series" in s for s in (summary["paused"] + summary["retired"]))

    refreshed_winner = tmp_db.get_series(winner.id)
    refreshed_laggard = tmp_db.get_series(laggard.id)
    assert refreshed_winner is not None and refreshed_winner.status == "active"
    assert refreshed_winner.avg_score > 10.0
    assert refreshed_laggard is not None and refreshed_laggard.status in ("paused", "retired")

    # Breakout standalone post (>= 3x median) should spawn a new 5-episode mini-series
    _insert_dummy_post(
        tmp_db,
        idx=301,
        series_id=None,
        title="ServiceNow Playwright g_form Stateful Automation",
        impressions=12000,
        saves=3200,
        followers_gained=950,
    )
    queued = detect_and_queue_breakout_sequels(tmp_db, multiplier=3.0, min_impressions=500)
    assert len(queued) >= 1
    mini_series = [s for s in tmp_db.list_series() if s.slug.startswith("mini-")]
    assert len(mini_series) == 1
    assert mini_series[0].total_episodes == 5
    assert mini_series[0].current_episode == 1
    assert mini_series[0].status == "active"


def test_series_mix_ratio_and_end_to_end_series_publish_and_digest(
    tmp_db: Database, profile_cfg, sources_cfg, config_dir: Path, tmp_path: Path
):
    # Verify mix_ratio (~60% series / ~40% standalone) produces both over 40 deterministic draws
    rng = random.Random(42)
    picks = [select_series_for_slot(tmp_db, profile_cfg, rng=rng) for _ in range(40)]
    series_hits = sum(1 for p in picks if p is not None)
    assert 12 <= series_hits <= 32

    carousel_payload = valid_carousel_draft_payload()
    seen_prompts: list[str] = []

    class SeriesTestLLM(ScriptedLLM):
        def chat_json(self, *, system_prompt, user_prompt, model=None, temperature=0.2, role="general"):
            seen_prompts.append(user_prompt)
            if role.startswith("writer"):
                if "TARGET FORMAT: diagram_image" in user_prompt:
                    return {
                        "hook": "Day 1/30 — 30 Days of Agentic & RAG Architectures: why hybrid search beats dense-only retrieval.",
                        "caption": (
                            "Day 1/30 — 30 Days of Agentic & RAG Architectures: why hybrid search beats dense-only retrieval.\n\n"
                            "Most RAG debugging starts at the prompt, when the real failure happens earlier in retrieval. "
                            "Dense embeddings compress exact error codes, table keys, and version numbers into fuzzy vectors.\n\n"
                            "Pairing BM25 lexical matching with dense embeddings and a cross-encoder reranker recovers exact "
                            "matches without inflating context size. Next in Episode 2/30: metadata filtering boundaries.\n\n"
                            "Where did pure vector similarity fail first in your production retrieval pipeline?"
                        ),
                        "hashtags": ["#RAG", "#AIEngineering", "#LLMs"],
                        "diagram": {
                            "title": "Hybrid RAG Retrieval Flow",
                            "subtitle": "Day 1/30 architecture breakdown",
                            "layout": "flow",
                            "nodes": [
                                {"title": "Query", "subtitle": "Error codes + semantic intent", "highlight": False},
                                {"title": "BM25 + Vectors", "subtitle": "Parallel lexical and dense recall", "highlight": True},
                                {"title": "Reranker", "subtitle": "Cross-encoder precision filter", "highlight": False},
                            ],
                            "footer_takeaway": "Measure recall@k before touching prompts.",
                        },
                        "sources_used": ["AI Engineer Notes"],
                    }
                return carousel_payload
            return {
                "score": 9.1,
                "hook_score": 9.0,
                "save_worthiness_score": 9.2,
                "unsupported_claims": [],
                "slop_flags": [],
                "hard_fail": False,
                "rationale": "Strong grounded series episode.",
                "fix_instructions": [],
            }

    pub = run_daily_publish(
        db=tmp_db,
        llm=SeriesTestLLM(),
        adapter=DryRunAdapter(),
        notifier=TelegramNotifier(bot_token="", chat_id=""),
        profile=profile_cfg,
        sources=sources_cfg,
        artifacts_dir=tmp_path / "artifacts",
        config_dir=config_dir,
        include_web_research=False,
        force=True,
        force_series=True,
        auto_publish=True,
    )
    assert pub["status"] == "published"
    assert "series" in pub
    assert pub["series"]["episode"] == 1
    assert any("RECURRING SERIES CONTEXT" in p for p in seen_prompts)

    posts = tmp_db.list_posts(since_days=7)
    assert len(posts) == 1
    assert posts[0].series_id == pub["series"]["id"]
    assert posts[0].episode_number == 1

    # Weekly Telegram digest includes compact Series line with active series title
    digest = build_weekly_digest(tmp_db, profile_cfg, strategy=None)
    assert "Series:" in digest
    assert pub["series"]["title"] in digest
    assert len(digest) <= 700


def test_writer_preserves_series_metadata_on_revise(profile_cfg, tmp_path: Path):
    topic = TopicCandidate(
        id=1,
        source_type="local_notes",
        source_name="Notes",
        title="KV Cache Memory Fragmentation",
        raw_content="KV cache memory fragmentation occurs when variable sequence lengths waste pre-allocated VRAM blocks.",
        pillar="ai_systems_failure_modes",
    )
    series = Series(
        id=7,
        slug="100-production-ai-failure-modes",
        title="100 Production AI Failure Modes",
        premise="One concrete AI failure mode per episode.",
        total_episodes=100,
        current_episode=4,
        pillar="ai_systems_failure_modes",
        default_format="pdf_carousel",
    )
    llm = ScriptedLLM([valid_carousel_draft_payload(), valid_carousel_draft_payload()])
    writer = ContentWriter(llm=llm, profile=profile_cfg, artifacts_dir=tmp_path)
    draft_v1 = writer.draft_post(
        topic=topic,
        post_format="pdf_carousel",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        series=series,
        episode_number=5,
    )
    assert draft_v1.series_id == 7
    assert draft_v1.episode_number == 5
    assert draft_v1.series_badge == "EPISODE 05 / 100"

    draft_v2 = writer.revise_post(
        topic=topic,
        previous_draft=draft_v1,
        revision_instructions=["Tighten slide 2 bullet copy."],
    )
    assert draft_v2.version == 2
    assert draft_v2.series_id == 7
    assert draft_v2.episode_number == 5
    assert draft_v2.series_badge == "EPISODE 05 / 100"
