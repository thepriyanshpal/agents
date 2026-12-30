"""Tests for YAML configs and SQLite persistence."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from linkedin_engine.db import Database
from linkedin_engine.models import MetricSnapshot, PublishedPost, TopicCandidate


def test_profile_and_sources_configs_valid(profile_cfg, sources_cfg):
    assert profile_cfg["author"]["name"] == "Priyansh Pal"
    assert profile_cfg["author"]["target_goal"]["followers_target"] == 500000
    assert len(profile_cfg["anti_slop"]["banned_phrases"]) >= 15
    assert profile_cfg["quality_gate"]["min_factuality_score"] >= 8.5
    assert len(sources_cfg["rss_feeds"]) >= 4
    assert sources_cfg["local_notes"]["enabled"] is True


def test_db_topic_dedup_and_follower_deltas(tmp_db: Database):
    t1 = TopicCandidate(
        source_type="hn",
        source_name="Hacker News",
        title="Why RAG Chunking Breaks Retrieval",
        url="https://example.com/rag",
        raw_content="Detailed failure analysis.",
        pillar="ai_systems_failure_modes",
        curiosity_score=80.0,
        dedup_hash="hash_unique_1",
    )
    id1 = tmp_db.insert_topic(t1)
    id2 = tmp_db.insert_topic(t1)
    assert id1 is not None
    assert id2 is None

    d1_date = (datetime.now(timezone.utc) - timedelta(days=13)).strftime("%Y-%m-%d")
    d2_date = (datetime.now(timezone.utc) - timedelta(days=6)).strftime("%Y-%m-%d")
    d1 = tmp_db.upsert_follower_count(d1_date, 1000)
    d2 = tmp_db.upsert_follower_count(d2_date, 1420)
    assert d1 == 0
    assert d2 == 420
    summary = tmp_db.get_follower_summary(days=7)
    assert summary["current"] == 1420
    assert summary["weekly_delta"] == 420

    # Ascending follower history over recent window, excluding stale points
    now_utc = datetime.now(timezone.utc)
    old_day = (now_utc - timedelta(days=45)).strftime("%Y-%m-%d")
    day_a = (now_utc - timedelta(days=5)).strftime("%Y-%m-%d")
    day_b = (now_utc - timedelta(days=2)).strftime("%Y-%m-%d")
    day_c = now_utc.strftime("%Y-%m-%d")
    tmp_db.upsert_follower_count(old_day, 800)
    tmp_db.upsert_follower_count(day_a, 1500)
    tmp_db.upsert_follower_count(day_b, 1540)
    tmp_db.upsert_follower_count(day_c, 1600)

    hist = tmp_db.list_follower_history(days=30)
    dates = [row["date"] for row in hist]
    assert dates == sorted(dates)
    assert old_day not in dates
    assert day_a in dates and day_b in dates and day_c in dates
    by_date = {row["date"]: row for row in hist}
    assert by_date[day_b]["total_followers"] == 1540
    assert by_date[day_c]["total_followers"] == 1600
    assert by_date[day_c]["net_delta"] == 60


def test_db_post_metrics_and_comment_reply_dedup(tmp_db: Database, sample_topic: TopicCandidate):
    from linkedin_engine.models import DraftContent

    draft = DraftContent(
        topic_id=int(sample_topic.id),
        pillar=sample_topic.pillar,
        format="text",
        hook_archetype="failure_mode",
        hook="Hook line",
        caption="A" * 400,
    )
    draft_id = tmp_db.save_draft(draft)
    post = PublishedPost(
        draft_id=draft_id,
        topic_id=int(sample_topic.id),
        adapter="zernio",
        external_post_id="z_1",
        linkedin_urn="urn:li:share:12345",
        pillar=draft.pillar,
        format="text",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        word_count=80,
        caption_preview="Hook line",
    )
    post_id = tmp_db.save_post(post)
    assert tmp_db.count_posts_today_utc() == 1

    snap = MetricSnapshot(
        post_id=post_id,
        impressions=5000,
        reactions=150,
        comments=25,
        reposts=15,
        saves=60,
        followers_gained=30,
    )
    tmp_db.save_metric_snapshot(snap)
    latest = tmp_db.get_latest_metrics_by_post()
    assert len(latest) == 1
    assert latest[0][1].impressions == 5000
    assert latest[0][1].follower_conversion_score > 0

    assert not tmp_db.has_replied_to_comment_or_author(post_id, "cmt_1", "user_99")
    tmp_db.record_comment_reply(
        comment_id="cmt_1",
        post_id=post_id,
        author_id="user_99",
        author_name="Alice",
        reply_text="Good point on block tables.",
    )
    assert tmp_db.has_replied_to_comment_or_author(post_id, "cmt_1", "user_99")
    # Same author on a second comment on the same post is also capped at 1 reply
    assert tmp_db.has_replied_to_comment_or_author(post_id, "cmt_2", "user_99")
