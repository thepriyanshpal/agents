"""End-to-end orchestration for daily publishing, analytics sync, comment replies, and weekly digests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import random
from typing import Any

from linkedin_engine.critic import MultiStageCritic, produce_reviewed_draft
from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import CommentResponder, LinkedInAdapter
from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    ContentTag,
    DailySlot,
    PostComment,
    PostFormat,
    PublishedPost,
    TopicCandidate,
    utc_now_iso,
)
from linkedin_engine.optimizer import (
    detect_and_queue_breakout_sequels,
    get_or_init_strategy,
    run_weekly_strategist,
    select_experiment_plan,
    select_series_for_slot,
    update_strategy_from_metrics,
)
from linkedin_engine.research import ResearchScout, jaccard_similarity
from linkedin_engine.telegram_bot import TelegramNotifier, build_weekly_digest
from linkedin_engine.visuals import render_weekly_analytics_dashboard_png
from linkedin_engine.writer import ContentWriter

VALID_DAILY_SLOTS: tuple[DailySlot, ...] = ("morning_build", "afternoon_wit", "evening_curiosity")
AI_TRAJECTORY_KEYWORDS: tuple[str, ...] = (
    "ai",
    "llm",
    "agent",
    "agentic",
    "model",
    "mcp",
    "arxiv",
    "inference",
    "reasoning",
    "coding",
    "benchmark",
    "rag",
    "vllm",
    "quantization",
    "transformer",
    "claude",
    "openai",
    "gemini",
    "deepseek",
    "qwen",
    "llama",
)


def iso_week_key(now_utc: datetime) -> str:
    """Return canonical ISO week identifier, e.g. '2026-W53'."""
    iso_year, iso_week, _ = now_utc.isocalendar()
    return f"{iso_year}-W{iso_week:02d}"


def deterministic_random_weekday(week_key: str) -> int:
    """Pick a reproducible pseudo-random weekday (0=Mon .. 4=Fri) for an ISO week."""
    digest = hashlib.sha256(f"system_design_dissection:{week_key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 5


def plan_system_design_dissection(
    *,
    db: Database,
    profile: dict[str, Any],
    sources: dict[str, Any],
    slot: DailySlot,
    now_utc: datetime,
    force_dissection: bool = False,
) -> tuple[TopicCandidate, str, PostFormat, str, int] | None:
    """1x/week (random weekday morning_build) Famous Software System Design Dissection scheduler.

    Guarantees exactly 1 dissection per ISO week: picks a random weekday Mon-Fri and persists the
    schedule in SQLite; if that day is missed, automatically falls back on the next weekday through Friday.
    """
    quota_cfg = (profile.get("weekly_quotas") or {}).get("system_design_dissection") or {}
    if not quota_cfg.get("enabled", True):
        return None
    target_slot = str(quota_cfg.get("slot") or "morning_build")
    if slot != target_slot:
        return None
    if bool(quota_cfg.get("weekdays_only", True)) and now_utc.weekday() >= 5:
        return None

    pool = list(sources.get("system_design_pool") or [])
    if not pool:
        return None

    week_key = iso_week_key(now_utc)
    default_target = deterministic_random_weekday(week_key)
    sched = db.get_or_create_weekly_dissection_schedule(week_key, default_target)
    if sched.get("post_id") is not None and not force_dissection:
        return None

    target_weekday = int(sched["target_weekday"])
    if not force_dissection and now_utc.weekday() < target_weekday:
        return None

    # Choose the next famous system that hasn't been dissected yet (wrap least-recently-used if exhausted)
    dissected_slugs = db.list_dissected_system_slugs()
    dissected_set = set(dissected_slugs)
    chosen_entry: dict[str, Any] | None = None
    for entry in pool:
        slug = str(entry.get("slug") or "").strip()
        if slug and slug not in dissected_set:
            chosen_entry = entry
            break
    if chosen_entry is None:
        slug_map = {str(e.get("slug") or ""): e for e in pool if e.get("slug")}
        for oldest_slug in dissected_slugs:
            if oldest_slug in slug_map:
                chosen_entry = slug_map[oldest_slug]
                break
        if chosen_entry is None:
            chosen_entry = pool[0]

    slug = str(chosen_entry["slug"])
    company = str(chosen_entry.get("company") or slug)
    title = str(chosen_entry.get("title") or f"How {company} Built Its Core System")
    url = str(chosen_entry.get("url") or "")
    pillar = str(chosen_entry.get("pillar") or "experiments_and_blueprints")
    summary = str(chosen_entry.get("summary") or "").strip()

    dedup_hash = hashlib.sha256(f"sysdesign:{week_key}:{slug}".encode("utf-8")).hexdigest()[:32]
    topic = TopicCandidate(
        source_type="system_design",
        source_name=f"System Design Dissection: {company}",
        title=title,
        url=url,
        raw_content=summary,
        pillar=pillar,
        curiosity_score=98.0,
        dedup_hash=dedup_hash,
    )
    inserted_id = db.insert_topic(topic)
    if inserted_id is not None:
        topic.id = inserted_id
    else:
        # Fetch existing row if retried on the same week
        existing = [
            t for t in db.list_candidate_topics(limit=50)
            if t.dedup_hash == dedup_hash
        ]
        if existing:
            topic = existing[0]
        else:
            # Re-insert with retry nonce so critic fallback / forced retry works cleanly
            topic.dedup_hash = hashlib.sha256(
                f"sysdesign:{week_key}:{slug}:{now_utc.isoformat()}".encode("utf-8")
            ).hexdigest()[:32]
            topic.id = db.insert_topic(topic)

    preferred_formats = [
        f for f in (quota_cfg.get("preferred_formats") or ["diagram_image", "pdf_carousel"])
        if f in ("diagram_image", "pdf_carousel")
    ]
    chosen_format: PostFormat = preferred_formats[0] if preferred_formats else "diagram_image"  # type: ignore[assignment]
    return topic, slug, chosen_format, week_key, target_weekday


def should_trigger_ai_trajectory_quota(
    *,
    db: Database,
    profile: dict[str, Any],
    slot: DailySlot,
    now_utc: datetime,
    is_dissection_slot: bool = False,
) -> bool:
    """Reserve 3-4 weekly slots across the week for Priyansh's take on where AI is going & new AI developments."""
    if is_dissection_slot:
        return False
    quota_cfg = (profile.get("weekly_quotas") or {}).get("ai_trajectory") or {}
    if not quota_cfg.get("enabled", True):
        return False
    allowed_slots = list(quota_cfg.get("allowed_slots") or ["morning_build", "afternoon_wit", "evening_curiosity"])
    if slot not in allowed_slots:
        return False

    target_min = max(1, int(quota_cfg.get("target_per_week_min", 3)))
    target_max = max(target_min, int(quota_cfg.get("target_per_week_max", 4)))

    week_count = db.count_posts_with_tag_in_week("ai_trajectory", now=now_utc)
    if week_count >= target_max:
        return False
    if db.has_posted_tag_today_utc("ai_trajectory", now=now_utc):
        return False

    weekday = now_utc.weekday()  # 0=Mon .. 6=Sun
    days_left = 7 - weekday
    needed_min = max(0, target_min - week_count)
    if needed_min >= days_left:
        return True

    # Natural spread across Mon/Wed/Fri/Sun (4 distinct days/week) with catch-up on Tue/Thu/Sat if behind pace
    if weekday in (0, 2, 4, 6):
        if slot == "evening_curiosity":
            return True
        if slot == "morning_build" and week_count < (weekday // 2):
            return True
    else:
        if slot in ("morning_build", "evening_curiosity") and week_count < ((weekday + 1) // 2):
            return True

    return False


def select_ai_trajectory_candidates(
    *,
    db: Database,
    today_topic_ids: set[int],
    today_titles: list[str],
    profile: dict[str, Any],
) -> list[TopicCandidate]:
    """Rank freshly fetched AI news/HN/GitHub/arXiv candidates for the 3-4x/week AI trajectory quota."""
    quota_cfg = (profile.get("weekly_quotas") or {}).get("ai_trajectory") or {}
    preferred_sources = list(quota_cfg.get("preferred_source_types") or ["rss", "hn", "github", "ddgs"])
    preferred_sources_set = set(preferred_sources)
    preferred_pillars = set(quota_cfg.get("preferred_pillars") or ["breaking_ai_teardowns", "ai_systems_failure_modes"])

    # Query freshly fetched external AI sources directly from SQLite first so they aren't drowned out by local notes
    web_pool = db.list_candidate_topics(source_types=preferred_sources, limit=30)
    fallback_pool = db.list_candidate_topics(limit=30) if len(web_pool) < 6 else []
    seen_ids = {c.id for c in web_pool}
    pool = web_pool + [c for c in fallback_pool if c.id not in seen_ids]
    eligible = [
        c for c in pool
        if c.source_type != "system_design"
        and (c.id not in today_topic_ids)
        and not any(jaccard_similarity(c.title, t) >= 0.65 for t in today_titles)
    ]

    def _ai_rank(c: TopicCandidate) -> tuple[int, int, int, float]:
        is_web = 1 if c.source_type in preferred_sources_set else 0
        is_pillar = 1 if c.pillar in preferred_pillars else 0
        text_lower = f"{c.title} {c.raw_content[:300]}".lower()
        kw_hits = sum(1 for kw in AI_TRAJECTORY_KEYWORDS if kw in text_lower)
        is_ai = 1 if (kw_hits > 0 or is_pillar) else 0
        return (is_web, is_ai, is_pillar, c.curiosity_score)

    eligible.sort(key=_ai_rank, reverse=True)
    return eligible


def resolve_daily_slot(slot: str = "auto", *, now_utc: datetime | None = None) -> DailySlot:
    """Resolve 'auto' to the active UTC slot window, or validate an explicit slot name."""
    cleaned = (slot or "auto").strip().lower()
    if cleaned in VALID_DAILY_SLOTS:
        return cleaned  # type: ignore[return-value]
    ref = now_utc or datetime.now(timezone.utc)
    hour = ref.hour
    if hour < 7:
        return "morning_build"
    if hour < 12:
        return "afternoon_wit"
    return "evening_curiosity"


def _pick_slot_format(
    slot: DailySlot,
    default_format: PostFormat,
    profile: dict[str, Any],
    *,
    rng: random.Random | None = None,
) -> PostFormat:
    slot_cfg = (profile.get("daily_slots") or {}).get(slot) or {}
    weights_cfg = slot_cfg.get("format_weights") or {}
    if weights_cfg:
        valid_keys = [k for k in weights_cfg if k in ("text", "diagram_image", "pdf_carousel")]
        if valid_keys:
            gen = rng or random.Random()
            probs = [max(0.01, float(weights_cfg[k])) for k in valid_keys]
            return gen.choices(valid_keys, weights=probs, k=1)[0]  # type: ignore[return-value]
    preferred = [f for f in (slot_cfg.get("preferred_formats") or []) if f in ("text", "diagram_image", "pdf_carousel")]
    if preferred and default_format not in preferred:
        return preferred[0]  # type: ignore[return-value]
    return default_format


def run_daily_publish(
    *,
    db: Database,
    llm: LLMClientProtocol,
    adapter: LinkedInAdapter,
    notifier: TelegramNotifier,
    profile: dict[str, Any],
    sources: dict[str, Any],
    artifacts_dir: str | Path,
    config_dir: Path | None = None,
    include_web_research: bool = True,
    force: bool = False,
    force_series: bool = False,
    slot: str = "auto",
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """100% autonomous slot-aware daily loop (3 posts/day weekdays, 2 posts/day weekends)."""
    ref_now = now_utc or datetime.now(timezone.utc)
    resolved_slot = resolve_daily_slot(slot, now_utc=ref_now)
    slot_cfg = (profile.get("daily_slots") or {}).get(resolved_slot) or {}
    is_weekend = ref_now.weekday() >= 5

    # Weekend cadence: 2 posts/day (morning_build + evening_curiosity); skip weekdays-only slot unless forced
    if not force and is_weekend and bool(slot_cfg.get("weekdays_only", False)):
        summary = {"status": "skipped_weekend_slot", "slot": resolved_slot}
        db.log_run(job_name="daily_publish", status="skipped", summary=summary)
        return summary

    # Slot-aware daily idempotency: allow 2-3 distinct slots/day, block duplicates within the same slot
    if not force and db.has_posted_slot_today_utc(resolved_slot, now=ref_now):
        summary = {"status": "skipped_already_published_today", "slot": resolved_slot}
        db.log_run(job_name="daily_publish", status="skipped", summary=summary)
        return summary

    # 1. Token health check (for direct self-serve fallback)
    ttl = adapter.token_days_remaining()
    if ttl is not None and ttl <= 10:
        notifier.send_alert(
            "LinkedIn OAuth Token Expiring Soon",
            f"Only {ttl} days left on LINKEDIN_ACCESS_TOKEN. Refresh OAuth before expiry.",
        )

    # 2. Refresh topic pool
    scout = ResearchScout(sources, config_dir=config_dir)
    scout_stats = scout.run(db, include_web=include_web_research)

    # 3. Pick experiment arms via 70/30 bandit + weekly quotas + slot-appropriate format & series rules
    strategy = get_or_init_strategy(db, profile)
    arm_plan = select_experiment_plan(strategy)
    arm_plan["slot"] = resolved_slot

    content_tag: ContentTag = ""
    dissection_meta: tuple[str, str, int] | None = None  # (slug, week_key, target_weekday)
    dissection_plan = None
    if not force_series:
        dissection_plan = plan_system_design_dissection(
            db=db,
            profile=profile,
            sources=sources,
            slot=resolved_slot,
            now_utc=ref_now,
        )

    allow_series = bool(slot_cfg.get("allow_series", resolved_slot == "morning_build"))
    selected_series = None
    episode_number = None
    today_topic_ids, today_titles = db.list_today_topic_ids_and_titles_utc(now=ref_now)

    if dissection_plan is not None:
        dissection_topic, dissection_slug, dissection_fmt, week_key, target_weekday = dissection_plan
        content_tag = "system_design_dissection"
        dissection_meta = (dissection_slug, week_key, target_weekday)
        arm_plan["pillar"] = dissection_topic.pillar
        arm_plan["format"] = dissection_fmt
        arm_plan["hook_archetype"] = "visual_teardown"
        candidates = [dissection_topic]
    else:
        if allow_series or force_series:
            series_pick = select_series_for_slot(db, profile, force_series=force_series)
            if series_pick is not None:
                selected_series, episode_number = series_pick
                arm_plan["pillar"] = selected_series.pillar
                if force_series or selected_series.default_format in ("pdf_carousel", "diagram_image", "text"):
                    arm_plan["format"] = selected_series.default_format

        # Enforce slot format preferences (e.g. text-first for afternoon_wit & evening_curiosity)
        if selected_series is None or not allow_series:
            arm_plan["format"] = _pick_slot_format(resolved_slot, arm_plan["format"], profile)
        elif resolved_slot == "morning_build" and arm_plan["format"] == "text" and selected_series.default_format != "text":
            arm_plan["format"] = selected_series.default_format

        # Check 3-4x/week AI trajectory quota across daily slots
        if not force_series and should_trigger_ai_trajectory_quota(
            db=db,
            profile=profile,
            slot=resolved_slot,
            now_utc=ref_now,
            is_dissection_slot=False,
        ):
            ai_candidates = select_ai_trajectory_candidates(
                db=db,
                today_topic_ids=today_topic_ids,
                today_titles=today_titles,
                profile=profile,
            )
            if ai_candidates:
                content_tag = "ai_trajectory"
                candidates = ai_candidates
            else:
                candidates = []
        else:
            candidates = []

        if not candidates:
            # Prioritize sequel or chosen-pillar topics, and exclude any topic already posted today
            raw_candidates = db.list_candidate_topics(pillar=arm_plan["pillar"], limit=10)
            if len(raw_candidates) < 6:
                extra = db.list_candidate_topics(limit=15)
                seen_ids = {c.id for c in raw_candidates}
                raw_candidates.extend([c for c in extra if c.id not in seen_ids])

            candidates = [
                c for c in raw_candidates
                if c.source_type != "system_design"
                and (c.id not in today_topic_ids)
                and not any(jaccard_similarity(c.title, t) >= 0.65 for t in today_titles)
            ]

    if not candidates:
        notifier.send_alert("No Candidate Topics Available", "Research scout returned 0 unused topics.")
        summary = {"status": "no_topics", "slot": resolved_slot, "scout": scout_stats}
        db.log_run(job_name="daily_publish", status="failed", summary=summary)
        return summary

    # Pull top 2 past posts as craft examples
    top_past = sorted(
        db.get_latest_metrics_by_post(since_days=60),
        key=lambda ps: ps[1].follower_conversion_score,
        reverse=True,
    )
    winning_examples = [p.caption_preview for p, _ in top_past[:2]]

    gate_cfg = profile.get("quality_gate", {})
    writer = ContentWriter(llm=llm, profile=profile, artifacts_dir=artifacts_dir)
    critic = MultiStageCritic(llm=llm, profile=profile)
    latest_retro = db.get_latest_weekly_retrospective()

    produced = produce_reviewed_draft(
        db=db,
        writer=writer,
        critic=critic,
        candidate_topics=candidates,
        post_format=arm_plan["format"],
        hook_archetype=arm_plan["hook_archetype"],
        publish_window=arm_plan["publish_window"],
        slot=resolved_slot,
        content_tag=content_tag,
        strategy=strategy,
        winning_examples=winning_examples,
        series=selected_series,
        episode_number=episode_number,
        retrospective=latest_retro,
        max_revision_rounds=int(gate_cfg.get("max_revision_rounds", 3)),
        max_topic_fallbacks=int(gate_cfg.get("max_topic_fallbacks", 3)),
    )

    if produced is None:
        notifier.send_alert(
            "Fail-Closed Circuit Breaker Tripped",
            f"All fallback topics failed the 3-stage quality gate for slot={resolved_slot}. Slot skipped to protect brand quality.",
        )
        cost = float(llm.usage_summary.get("estimated_cost_usd", 0.0))
        summary = {"status": "circuit_breaker_rejected", "slot": resolved_slot, "scout": scout_stats, "arm_plan": arm_plan}
        db.log_run(job_name="daily_publish", status="rejected", summary=summary, llm_cost_usd=cost)
        return summary

    topic, approved_draft, critic_report = produced

    # 4. Publish via configured adapter
    receipt = adapter.publish_post(approved_draft)
    post = PublishedPost(
        draft_id=int(approved_draft.id or 0),
        topic_id=int(topic.id or 0),
        adapter=receipt.adapter,
        external_post_id=receipt.external_post_id,
        linkedin_urn=receipt.linkedin_urn,
        post_url=receipt.post_url,
        pillar=approved_draft.pillar,
        format=approved_draft.format,
        hook_archetype=approved_draft.hook_archetype,
        publish_window=approved_draft.publish_window,
        slot=resolved_slot,
        content_tag=approved_draft.content_tag,
        word_count=len(approved_draft.caption.split()),
        caption_preview=approved_draft.caption[:500],
        series_id=approved_draft.series_id,
        episode_number=approved_draft.episode_number,
        published_at=receipt.published_at if now_utc is None else ref_now.isoformat(),
    )
    post_id = db.save_post(post)
    if approved_draft.id is not None:
        db.update_draft_status(approved_draft.id, "published")
    if topic.id is not None:
        db.update_topic_status(topic.id, "used")

    if dissection_meta is not None and approved_draft.content_tag == "system_design_dissection":
        d_slug, d_week_key, d_target_weekday = dissection_meta
        db.record_weekly_dissection_published(
            week_key=d_week_key,
            target_weekday=d_target_weekday,
            system_slug=d_slug,
            post_id=post_id,
            published_at=post.published_at,
        )

    updated_series = None
    if approved_draft.series_id is not None:
        updated_series = db.increment_series_episode(approved_draft.series_id)

    cost = float(llm.usage_summary.get("estimated_cost_usd", 0.0))
    summary: dict[str, Any] = {
        "status": "published",
        "slot": resolved_slot,
        "content_tag": approved_draft.content_tag,
        "post_id": post_id,
        "linkedin_urn": receipt.linkedin_urn,
        "post_url": receipt.post_url,
        "topic_title": topic.title,
        "format": approved_draft.format,
        "pillar": approved_draft.pillar,
        "hook_archetype": approved_draft.hook_archetype,
        "visual_path": approved_draft.visual.file_path,
        "critic_score": critic_report.overall_score,
        "scout": scout_stats,
        "llm_usage": llm.usage_summary,
    }
    if dissection_meta is not None:
        summary["system_design_slug"] = dissection_meta[0]
    if updated_series is not None:
        summary["series"] = {
            "id": updated_series.id,
            "slug": updated_series.slug,
            "title": updated_series.title,
            "episode": approved_draft.episode_number,
            "total_episodes": updated_series.total_episodes,
            "badge": approved_draft.series_badge,
            "status": updated_series.status,
        }
    db.log_run(job_name="daily_publish", status="ok", summary=summary, llm_cost_usd=cost)
    return summary


def run_analytics_sync(
    *,
    db: Database,
    adapter: LinkedInAdapter,
    profile: dict[str, Any],
    since_days: int = 30,
) -> dict[str, Any]:
    """Pull post analytics, reader comments, and daily followers; update bandit weights & sequels."""
    synced_posts = 0
    comments_synced = 0
    follower_count: int | None = None

    recent_posts = db.list_posts(since_days=since_days)

    if adapter.supports_analytics:
        for post in recent_posts:
            snap = adapter.get_post_metrics(post)
            if snap is not None and post.id is not None:
                snap.post_id = post.id
                db.save_metric_snapshot(snap)
                synced_posts += 1

        follower_count = adapter.get_follower_count()
        if follower_count is not None:
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            db.upsert_follower_count(today, follower_count)

    # Persist real reader comments for the weekly comment-learning strategist
    if getattr(adapter, "supports_own_post_comments", False):
        for post in recent_posts:
            if post.id is None:
                continue
            try:
                items = adapter.list_post_comments(post)
            except Exception:
                continue
            for item in items:
                if item.is_owner or not item.message.strip():
                    continue
                already_replied = db.has_replied_to_comment_or_author(
                    post.id, item.comment_id, item.author_id
                )
                inserted = db.upsert_post_comment(
                    PostComment(
                        post_id=post.id,
                        external_comment_id=item.comment_id,
                        author_name=item.author_name,
                        body=item.message.strip(),
                        created_at=item.created_at or utc_now_iso(),
                        replied=already_replied,
                    )
                )
                if inserted:
                    comments_synced += 1

    strategy = update_strategy_from_metrics(db, profile)
    sequels_queued = detect_and_queue_breakout_sequels(db)

    summary = {
        "status": "ok",
        "adapter": adapter.adapter_name,
        "analytics_supported": adapter.supports_analytics,
        "synced_posts": synced_posts,
        "comments_synced": comments_synced,
        "follower_count": follower_count,
        "sequels_queued": sequels_queued,
        "pillar_weights": strategy.pillar_weights,
        "format_weights": strategy.format_weights,
    }
    db.log_run(job_name="analytics_sync", status="ok", summary=summary)
    return summary


def run_comment_replies(
    *,
    db: Database,
    llm: LLMClientProtocol,
    adapter: LinkedInAdapter,
) -> dict[str, Any]:
    responder = CommentResponder(adapter=adapter, db=db, llm=llm)
    stats = responder.process_recent_posts(since_days=2)
    cost = float(llm.usage_summary.get("estimated_cost_usd", 0.0))
    db.log_run(job_name="comment_replies", status="ok", summary=stats, llm_cost_usd=cost)
    return stats


def run_weekly_review(
    *,
    db: Database,
    adapter: LinkedInAdapter,
    notifier: TelegramNotifier,
    profile: dict[str, Any],
    llm: LLMClientProtocol | None = None,
    sources: dict[str, Any] | None = None,
    config_dir: Path | None = None,
    include_web_trends: bool = True,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    strategy = update_strategy_from_metrics(db, profile)
    retro = None
    comment_topics_seeded: list[int] = []
    llm_cost = 0.0
    if llm is not None:
        retro, comment_topics_seeded = run_weekly_strategist(
            db=db,
            llm=llm,
            profile=profile,
            sources=sources,
            config_dir=config_dir,
            include_web_trends=include_web_trends,
        )
        llm_cost = float(llm.usage_summary.get("estimated_cost_usd", 0.0))

    digest = build_weekly_digest(
        db,
        profile,
        strategy,
        adapter_name=adapter.adapter_name,
        token_days_remaining=adapter.token_days_remaining(),
        retrospective=retro,
    )

    report_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path(artifacts_dir) if artifacts_dir is not None else Path("linkedin_engine/data/artifacts")
    dashboard_file = out_dir / f"weekly_dashboard_{report_date}.png"

    goal_cfg = profile.get("author", {}).get("target_goal", {})
    followers_target = int(goal_cfg.get("followers_target", 500000))
    author_name = str(profile.get("author", {}).get("name", "Priyansh Pal"))

    followers = db.get_follower_summary(days=7)
    follower_history = db.list_follower_history(days=30)

    paired_week = db.get_latest_metrics_by_post(since_days=7)
    posts_shipped = len(db.list_posts(since_days=7))
    total_impressions = sum(s.impressions for _, s in paired_week)
    total_saves = sum(s.saves for _, s in paired_week)
    total_comments = sum(s.comments for _, s in paired_week)
    total_reposts = sum(s.reposts for _, s in paired_week)
    weekly_spend = db.get_weekly_llm_spend(days=7)

    # Use 30D metrics for slot & format averages so all buckets populate smoothly even on lighter weeks
    paired_for_avgs = db.get_latest_metrics_by_post(since_days=30) or paired_week
    slot_buckets: dict[str, list[int]] = {s: [] for s in VALID_DAILY_SLOTS}
    fmt_buckets: dict[str, list[int]] = {"pdf_carousel": [], "diagram_image": [], "text": []}
    for post, snap in paired_for_avgs:
        if post.slot in slot_buckets:
            slot_buckets[post.slot].append(snap.impressions)
        if post.format in fmt_buckets:
            fmt_buckets[post.format].append(snap.impressions)

    slot_avg_impressions = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in slot_buckets.items()
    }
    format_avg_impressions = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in fmt_buckets.items()
    }

    ranked_week = sorted(
        paired_week,
        key=lambda ps: (ps[1].follower_conversion_score, ps[1].impressions),
        reverse=True,
    )
    top_posts_payload = [
        {
            "hook": (p.caption_preview.splitlines()[0] if p.caption_preview else "").strip() or p.caption_preview[:80],
            "format": p.format,
            "slot": p.slot,
            "impressions": s.impressions,
            "saves": s.saves,
            "comments": s.comments,
            "followers_gained": s.followers_gained,
        }
        for p, s in ranked_week[:5]
    ]

    effective_retro = retro or db.get_latest_weekly_retrospective()
    double_down_text = effective_retro.double_down[0] if (effective_retro and effective_retro.double_down) else ""
    stop_doing_text = effective_retro.stop_doing[0] if (effective_retro and effective_retro.stop_doing) else ""

    chart_path = render_weekly_analytics_dashboard_png(
        dashboard_file,
        report_date=report_date,
        current_followers=followers["current"],
        weekly_follower_delta=followers["weekly_delta"],
        followers_target=followers_target,
        follower_history=follower_history,
        posts_shipped=posts_shipped,
        total_impressions=total_impressions,
        total_saves=total_saves,
        total_comments=total_comments,
        total_reposts=total_reposts,
        weekly_spend_usd=weekly_spend,
        slot_avg_impressions=slot_avg_impressions,
        format_avg_impressions=format_avg_impressions,
        top_posts=top_posts_payload,
        double_down=double_down_text,
        stop_doing=stop_doing_text,
        author_name=author_name,
        adapter_name=adapter.adapter_name,
    )

    delivery = notifier.send_photo(chart_path, caption=digest)
    summary: dict[str, Any] = {
        "status": "ok",
        "telegram": delivery,
        "digest": digest,
        "dashboard_path": str(chart_path),
        "comment_topics_seeded": comment_topics_seeded,
    }
    if retro is not None:
        summary["retrospective_id"] = retro.id
    db.log_run(
        job_name="weekly_review",
        status="ok",
        summary={
            "sent": delivery.get("sent", False),
            "dashboard_path": str(chart_path),
            "comment_topics_seeded": len(comment_topics_seeded),
        },
        llm_cost_usd=llm_cost,
    )
    return summary
