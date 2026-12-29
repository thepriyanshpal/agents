"""Tests for 70/30 bandit weight updates and automatic breakout sequel queuing."""

from __future__ import annotations

import random

from linkedin_engine.db import Database
from linkedin_engine.models import DraftContent, MetricSnapshot, PublishedPost, TopicCandidate
from linkedin_engine.optimizer import (
    detect_and_queue_breakout_sequels,
    get_or_init_strategy,
    select_experiment_plan,
    update_strategy_from_metrics,
)


def _seed_post_with_metrics(
    db: Database,
    *,
    idx: int,
    pillar: str,
    fmt: str,
    hook: str,
    impressions: int,
    saves: int,
    comments: int,
    followers_gained: int,
) -> int:
    topic = TopicCandidate(
        source_type="local_notes",
        source_name="Notes",
        title=f"Topic {idx}: Systems Failure Analysis",
        url=f"local://notes/{idx}",
        raw_content=f"Deep systems context for topic {idx}.",
        pillar=pillar,
        curiosity_score=80.0,
        dedup_hash=f"opt_hash_{idx}",
        status="used",
    )
    tid = db.insert_topic(topic)
    draft = DraftContent(
        topic_id=int(tid),
        pillar=pillar,
        format=fmt,  # type: ignore[arg-type]
        hook_archetype=hook,
        hook=f"Hook {idx}",
        caption=f"Hook {idx}\n\nBody text.",
        status="published",
    )
    did = db.save_draft(draft)
    post = PublishedPost(
        draft_id=did,
        topic_id=int(tid),
        adapter="zernio",
        external_post_id=f"ext_{idx}",
        linkedin_urn=f"urn:li:share:opt_{idx}",
        pillar=pillar,
        format=fmt,  # type: ignore[arg-type]
        hook_archetype=hook,
        publish_window="us_east_morning",
        word_count=90,
        caption_preview=f"Hook {idx}",
    )
    pid = db.save_post(post)
    db.save_metric_snapshot(
        MetricSnapshot(
            post_id=pid,
            impressions=impressions,
            reactions=int(impressions * 0.02),
            comments=comments,
            reposts=max(1, saves // 3),
            saves=saves,
            followers_gained=followers_gained,
        )
    )
    return pid


def test_bandit_shifts_weight_to_winners_and_queues_breakout_sequel(tmp_db: Database, profile_cfg):
    initial = get_or_init_strategy(tmp_db, profile_cfg)
    plan = select_experiment_plan(initial, rng=random.Random(42))
    assert plan["pillar"] in initial.pillar_weights
    assert plan["format"] in initial.format_weights

    # Seed 3 modest text posts and 1 massive breakout PDF carousel post
    _seed_post_with_metrics(tmp_db, idx=1, pillar="production_automation_reality", fmt="text", hook="blueprint", impressions=800, saves=2, comments=1, followers_gained=0)
    _seed_post_with_metrics(tmp_db, idx=2, pillar="production_automation_reality", fmt="text", hook="blueprint", impressions=900, saves=3, comments=2, followers_gained=1)
    _seed_post_with_metrics(tmp_db, idx=3, pillar="experiments_and_blueprints", fmt="diagram_image", hook="benchmark_reality", impressions=1200, saves=8, comments=4, followers_gained=2)
    _seed_post_with_metrics(tmp_db, idx=4, pillar="ai_systems_failure_modes", fmt="pdf_carousel", hook="failure_mode", impressions=35000, saves=1400, comments=210, followers_gained=650)

    updated = update_strategy_from_metrics(tmp_db, profile_cfg)
    assert updated.format_weights["pdf_carousel"] > initial.format_weights["pdf_carousel"]
    assert updated.format_weights["text"] < initial.format_weights["text"]
    # Weights remain normalized and bounded
    assert abs(sum(updated.format_weights.values()) - 1.0) < 0.01
    assert all(0.05 <= w <= 0.70 for w in updated.format_weights.values())

    sequel_ids = detect_and_queue_breakout_sequels(tmp_db, multiplier=3.0, min_impressions=500)
    assert len(sequel_ids) == 1
    sequel_topic = tmp_db.get_topic(sequel_ids[0])
    assert sequel_topic is not None
    assert sequel_topic.source_type == "sequel"
    assert sequel_topic.curiosity_score >= 95.0
    # Idempotent: calling again does not duplicate the sequel
    assert detect_and_queue_breakout_sequels(tmp_db, multiplier=3.0, min_impressions=500) == []
