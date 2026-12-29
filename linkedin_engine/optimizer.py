"""70/30 Multi-Armed Bandit strategy learner + automatic breakout sequel queuer."""

from __future__ import annotations

import random
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from linkedin_engine.db import Database
from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    PostFormat,
    Series,
    SeriesStatus,
    StrategyState,
    TopicCandidate,
    WeeklyRetrospective,
)
from linkedin_engine.research import ResearchScout, make_dedup_hash


def _normalize_weights(weights: dict[str, float], floor: float = 0.08, ceiling: float = 0.55) -> dict[str, float]:
    if not weights:
        return {}
    clamped = {k: max(floor, min(ceiling, float(v))) for k, v in weights.items()}
    total = sum(clamped.values())
    if total <= 0:
        eq = round(1.0 / len(clamped), 4)
        return {k: eq for k in clamped}
    return {k: round(v / total, 4) for k, v in clamped.items()}


def initial_strategy_from_profile(profile: dict[str, Any]) -> StrategyState:
    week_start = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    pillars = {
        k: float(v.get("initial_weight", 0.25))
        for k, v in (profile.get("content_pillars") or {}).items()
    }
    formats = {
        k: float(v.get("initial_weight", 0.33))
        for k, v in (profile.get("formats") or {}).items()
    }
    hooks = {
        k: float(v.get("initial_weight", 0.20))
        for k, v in (profile.get("hook_archetypes") or {}).items()
    }
    windows = {
        k: float(v.get("initial_weight", 0.33))
        for k, v in (profile.get("publish_windows_ist") or {}).items()
    }
    return StrategyState(
        week_start=week_start,
        pillar_weights=_normalize_weights(pillars),
        format_weights=_normalize_weights(formats),
        hook_weights=_normalize_weights(hooks),
        window_weights=_normalize_weights(windows),
        winning_patterns=["Visual failure-mode teardowns with concrete systems math"],
        avoid_patterns=["Generic AI hype listicles without primary sources"],
        active_experiments=["A/B testing PDF carousels vs. architecture PNG diagrams across US/EU overlap slots"],
    )


def get_or_init_strategy(db: Database, profile: dict[str, Any]) -> StrategyState:
    existing = db.get_latest_strategy()
    if existing:
        return existing
    state = initial_strategy_from_profile(profile)
    state.id = db.save_strategy_state(state)
    return state


def _sample_arm(
    weights: dict[str, float],
    *,
    explore_rate: float = 0.30,
    rng: random.Random | None = None,
) -> str:
    gen = rng or random.Random()
    keys = list(weights.keys())
    if not keys:
        raise ValueError("Cannot sample from empty arm weights.")
    if gen.random() < explore_rate:
        return gen.choice(keys)
    probs = [max(0.01, weights[k]) for k in keys]
    return gen.choices(keys, weights=probs, k=1)[0]


def select_experiment_plan(
    strategy: StrategyState,
    *,
    explore_rate: float = 0.30,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Pick (pillar, format, hook_archetype, publish_window) using 70% exploit / 30% explore."""
    pillar = _sample_arm(strategy.pillar_weights, explore_rate=explore_rate, rng=rng)
    post_format: PostFormat = _sample_arm(strategy.format_weights, explore_rate=explore_rate, rng=rng)  # type: ignore[assignment]
    hook_archetype = _sample_arm(strategy.hook_weights, explore_rate=explore_rate, rng=rng)
    publish_window = _sample_arm(strategy.window_weights, explore_rate=explore_rate, rng=rng)
    return {
        "pillar": pillar,
        "format": post_format,
        "hook_archetype": hook_archetype,
        "publish_window": publish_window,
    }


def _update_dimension(
    prior: dict[str, float],
    scores_by_arm: dict[str, list[float]],
    *,
    learning_rate: float = 0.35,
) -> dict[str, float]:
    """Smooth exponential bandit update toward arms with higher follower_conversion_score."""
    all_scores = [s for vals in scores_by_arm.values() for s in vals]
    if not all_scores:
        return prior

    global_mean = max(statistics.mean(all_scores), 0.01)
    updated: dict[str, float] = {}
    for arm, old_w in prior.items():
        arm_scores = scores_by_arm.get(arm) or []
        if not arm_scores:
            updated[arm] = old_w
            continue
        arm_mean = statistics.mean(arm_scores)
        ratio = max(0.4, min(2.2, arm_mean / global_mean))
        target_w = old_w * ratio
        updated[arm] = (1.0 - learning_rate) * old_w + learning_rate * target_w

    return _normalize_weights(updated)


def select_series_for_slot(
    db: Database,
    profile: dict[str, Any],
    *,
    rng: random.Random | None = None,
    force_series: bool = False,
) -> tuple[Series, int] | None:
    """Mix active recurring series (~60%) with standalone posts (~40%).

    Weights active series by follower conversion performance (`avg_score`) with an
    exploration boost for newly seeded series (<3 episodes) so every series gets fair signal.
    """
    db.seed_series_from_profile(profile)
    # Exclude "after-the-tap" from random weekday sampling — it runs on its dedicated Sunday 5 PM slot
    active = [s for s in db.list_series(status="active") if s.slug != "after-the-tap"]
    if not active:
        return None

    gen = rng or random.Random()
    series_cfg = profile.get("series") or {}
    mix_ratio = float(series_cfg.get("mix_ratio", 0.60))

    if not force_series and gen.random() >= mix_ratio:
        return None

    known_scores = [s.avg_score for s in active if s.posts_count > 0 and s.avg_score > 0]
    baseline = statistics.mean(known_scores) if known_scores else 1.0

    weights: list[float] = []
    for s in active:
        if s.posts_count < 3:
            # Cold-start exploration bonus so newly created/breakout mini-series get sampled
            w = max(baseline * 1.15, 1.0)
        else:
            w = max(s.avg_score, 0.1)
        weights.append(w)

    chosen = gen.choices(active, weights=weights, k=1)[0]
    return chosen, chosen.next_episode_number


def update_series_bandit(
    db: Database,
    *,
    lookback_days: int = 60,
    min_samples_to_retire: int = 4,
    retire_threshold_ratio: float = 0.55,
) -> dict[str, Any]:
    """Update series-level follower conversion averages, boost winners, and auto-pause/retire laggards."""
    paired = db.get_latest_metrics_by_post(since_days=lookback_days)
    if not paired:
        return {"boosted": [], "paused": [], "retired": []}

    all_scores = [snap.follower_conversion_score for _, snap in paired]
    global_mean = max(statistics.mean(all_scores), 0.01)

    scores_by_series: dict[int, list[float]] = {}
    for post, snap in paired:
        if post.series_id is not None:
            scores_by_series.setdefault(post.series_id, []).append(snap.follower_conversion_score)

    boosted: list[str] = []
    paused: list[str] = []
    retired: list[str] = []

    for series_id, scores in scores_by_series.items():
        series = db.get_series(series_id)
        if not series:
            continue
        avg_score = round(statistics.mean(scores), 4)
        new_status: SeriesStatus | None = None

        if series.status == "active":
            if len(scores) >= min_samples_to_retire and (
                avg_score < global_mean * 0.40
                or (
                    avg_score < global_mean * retire_threshold_ratio
                    and len(scores) >= min_samples_to_retire + 2
                )
            ):
                new_status = "retired"
                retired.append(f"{series.title} (avg {avg_score:.2f} vs global {global_mean:.2f})")
            elif len(scores) >= min_samples_to_retire and avg_score < global_mean * retire_threshold_ratio:
                new_status = "paused"
                paused.append(f"{series.title} (avg {avg_score:.2f} vs global {global_mean:.2f})")
            elif avg_score >= global_mean * 1.15:
                boosted.append(f"{series.title} (avg {avg_score:.2f} vs global {global_mean:.2f})")

        db.update_series_performance(
            series_id,
            avg_score=avg_score,
            posts_count=max(series.posts_count, len(scores)),
            status=new_status,
        )

    return {"boosted": boosted, "paused": paused, "retired": retired}


def update_strategy_from_metrics(
    db: Database,
    profile: dict[str, Any],
    *,
    lookback_days: int = 45,
) -> StrategyState:
    """Recompute bandit weights from real post metrics and save new StrategyState."""
    current = get_or_init_strategy(db, profile)
    paired = db.get_latest_metrics_by_post(since_days=lookback_days)
    if not paired:
        return current

    series_summary = update_series_bandit(db, lookback_days=max(lookback_days, 60))

    pillar_scores: dict[str, list[float]] = {}
    format_scores: dict[str, list[float]] = {}
    hook_scores: dict[str, list[float]] = {}
    window_scores: dict[str, list[float]] = {}

    scored_posts: list[tuple[float, str, str, str, int]] = []
    for post, snap in paired:
        score = snap.follower_conversion_score
        pillar_scores.setdefault(post.pillar, []).append(score)
        format_scores.setdefault(post.format, []).append(score)
        hook_scores.setdefault(post.hook_archetype, []).append(score)
        window_scores.setdefault(post.publish_window, []).append(score)
        scored_posts.append((score, post.pillar, post.format, post.hook_archetype, snap.impressions))

    new_pillars = _update_dimension(current.pillar_weights, pillar_scores)
    new_formats = _update_dimension(current.format_weights, format_scores)
    new_hooks = _update_dimension(current.hook_weights, hook_scores)
    new_windows = _update_dimension(current.window_weights, window_scores)

    scored_posts.sort(key=lambda x: x[0], reverse=True)
    top_pillar = max(new_pillars, key=lambda k: new_pillars[k])
    top_format = max(new_formats, key=lambda k: new_formats[k])
    top_hook = max(new_hooks, key=lambda k: new_hooks[k])
    low_hook = min(new_hooks, key=lambda k: new_hooks[k])

    winning_patterns = [
        f"Top pillar: {top_pillar} ({new_pillars[top_pillar]*100:.0f}% allocation)",
        f"Top format: {top_format} ({new_formats[top_format]*100:.0f}% allocation)",
        f"Top hook archetype: {top_hook} ({new_hooks[top_hook]*100:.0f}% allocation)",
    ]
    for win_s in series_summary["boosted"][:2]:
        winning_patterns.append(f"Winning series: {win_s}")

    avoid_patterns = [
        f"Underperforming hook archetype ({low_hook}) — keep in exploration cap only",
    ]
    for bad_s in (series_summary["paused"] + series_summary["retired"])[:2]:
        avoid_patterns.append(f"Paused/retired series: {bad_s}")

    experiments = [
        f"70/30 bandit active across {len(paired)} measured posts (trailing {lookback_days}d)",
    ]

    next_state = StrategyState(
        week_start=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        pillar_weights=new_pillars,
        format_weights=new_formats,
        hook_weights=new_hooks,
        window_weights=new_windows,
        winning_patterns=winning_patterns,
        avoid_patterns=avoid_patterns,
        active_experiments=experiments,
    )
    next_state.id = db.save_strategy_state(next_state)
    return next_state


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:48] or "breakout-series"


def detect_and_queue_breakout_sequels(
    db: Database,
    *,
    multiplier: float = 3.0,
    min_impressions: int = 500,
) -> list[int]:
    """Queue a high-priority 'Part 2' sequel topic whenever a post beats median by >= 3x.

    If the breakout post was a standalone post (not already in a series), also spin up a
    new 5-episode mini-series automatically so breakout topics compound into recurring series.
    """
    paired = db.get_latest_metrics_by_post(since_days=30)
    if len(paired) < 3:
        return []

    scores = [snap.follower_conversion_score for _, snap in paired]
    median_score = max(statistics.median(scores), 0.1)

    queued_ids: list[int] = []
    for post, snap in paired:
        if snap.impressions < min_impressions:
            continue
        if snap.follower_conversion_score < median_score * multiplier:
            continue

        orig_topic = db.get_topic(post.topic_id)
        base_title = orig_topic.title if orig_topic else post.caption_preview[:70]

        # Auto-create a 5-episode mini-series for breakout standalone posts
        if post.series_id is None:
            mini_slug = f"mini-{_slugify(base_title)}-{make_dedup_hash('series', post.linkedin_urn, base_title)[:6]}"
            db.upsert_series(
                Series(
                    slug=mini_slug,
                    title=f"Deep Dive Mini-Series: {base_title[:65]}",
                    premise=(
                        f"Auto-promoted 5-part series spawned from breakout standalone post "
                        f"({snap.impressions:,} impressions, score {snap.follower_conversion_score:.2f} "
                        f"vs median {median_score:.2f})."
                    ),
                    total_episodes=5,
                    current_episode=1,
                    status="active",
                    pillar=post.pillar,
                    default_format=post.format,
                    avg_score=snap.follower_conversion_score,
                    posts_count=1,
                )
            )

        sequel_title = f"Part 2 Deep Dive: {base_title}"[:140]
        dedup_hash = make_dedup_hash("sequel", f"sequel://{post.linkedin_urn}", sequel_title)
        raw_content = (
            f"BREAKOUT SEQUEL TRIGGERED\n"
            f"Original Post URN: {post.linkedin_urn}\n"
            f"Performance: {snap.impressions} impressions, {snap.saves} saves, "
            f"{snap.comments} comments, {snap.followers_gained} followers gained "
            f"(score {snap.follower_conversion_score} vs median {median_score:.2f}).\n"
            f"Original Context:\n{(orig_topic.raw_content if orig_topic else post.caption_preview)[:2200]}\n\n"
            f"Goal: Go one layer deeper into the production edge cases, implementation details, "
            f"and architectural tradeoffs readers asked about."
        )
        cand = TopicCandidate(
            source_type="sequel",
            source_name="Breakout Sequel Engine",
            title=sequel_title,
            url=post.post_url or f"sequel://{post.linkedin_urn}",
            raw_content=raw_content,
            pillar=post.pillar,
            curiosity_score=96.0,
            dedup_hash=dedup_hash,
            status="new",
        )
        row_id = db.insert_topic(cand)
        if row_id is not None:
            queued_ids.append(row_id)

    return queued_ids


_PILOT_IST_TZ = timezone(timedelta(hours=5, minutes=30))
_WEEKDAY_NAMES: tuple[str, ...] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def evaluate_evening_pilot(
    db: Database,
    editorial_plan: dict[str, Any],
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Compare 2-posts/day vs 3-posts/day during the 4-week A/B evening pilot using 7-day frozen metrics.

    Implements Priyansh_LinkedIn_2027.pdf p.8:
    - Weeks 1 & 3 (odd): 8 PM slot ON on Mon/Wed/Fri/Sun -> 3_posts_day; Tue/Thu/Sat -> 2_posts_day.
    - Weeks 2 & 4 (even): 8 PM slot ON on Tue/Thu/Sat -> 3_posts_day; Mon/Wed/Fri/Sun -> 2_posts_day.
    - Metrics freeze 7 days after publication (`checkpoint='day_7_frozen'`).
    - Compare matching weekdays, daily discovery totals, and anchor (9 AM + 1 PM) health.
    """
    pilot_cfg = (editorial_plan or {}).get("evening_pilot") or {}
    if not pilot_cfg.get("enabled", False):
        return {"enabled": False, "phase": "disabled", "total_pilot_posts": 0}

    start_raw = str(pilot_cfg.get("start_date_ist") or "2027-01-11").strip()[:10]
    try:
        start_date = datetime.strptime(start_raw, "%Y-%m-%d").date()
    except ValueError:
        return {"enabled": False, "phase": "invalid_start_date", "total_pilot_posts": 0}

    duration_weeks = max(1, int(pilot_cfg.get("duration_weeks", 4)))
    freeze_days = max(1, int(pilot_cfg.get("freeze_metrics_after_days", 7)))
    odd_days = set(int(d) for d in (pilot_cfg.get("odd_week_weekdays") or [0, 2, 4, 6]))
    even_days = set(int(d) for d in (pilot_cfg.get("even_week_weekdays") or [1, 3, 5]))

    end_date = start_date + timedelta(days=(duration_weeks * 7) - 1)
    final_freeze_date = end_date + timedelta(days=freeze_days)

    ref_utc = now_utc or datetime.now(timezone.utc)
    if ref_utc.tzinfo is None:
        ref_utc = ref_utc.replace(tzinfo=timezone.utc)
    now_ist_date = ref_utc.astimezone(_PILOT_IST_TZ).date()

    if now_ist_date < start_date:
        phase = "scheduled"
    elif now_ist_date <= end_date:
        week_num = ((now_ist_date - start_date).days // 7) + 1
        phase = f"active_week_{week_num}"
    elif now_ist_date <= final_freeze_date:
        phase = "awaiting_final_7d_freeze"
    else:
        phase = "ready_for_decision"

    entries = db.list_posts_for_pilot_window(
        start_date.strftime("%Y-%m-%d"),
        end_date.strftime("%Y-%m-%d"),
        freeze_after_days=freeze_days,
    )

    def _arm_for_date_str(date_str: str) -> tuple[str, int]:
        d = datetime.strptime(date_str, "%Y-%m-%d").date()
        week_idx = ((d - start_date).days // 7) + 1
        allowed = odd_days if week_idx % 2 == 1 else even_days
        return ("3_posts_day" if d.weekday() in allowed else "2_posts_day"), d.weekday()

    daily_totals: dict[str, dict[str, dict[str, Any]]] = {"2_posts_day": {}, "3_posts_day": {}}
    anchor_posts: dict[str, list[tuple[int, int, int]]] = {"2_posts_day": [], "3_posts_day": []}
    evening_posts: list[tuple[int, int, int]] = []
    weekday_buckets: dict[int, dict[str, list[dict[str, float]]]] = {
        wd: {"2_posts_day": [], "3_posts_day": []} for wd in range(7)
    }

    frozen_count = 0
    pending_count = 0
    total_daily_pilot_posts = 0

    for post, snap, is_frozen, _freeze_at in entries:
        if post.slot == "sunday_after_the_tap":
            continue
        total_daily_pilot_posts += 1
        date_ist = db._iso_to_date_ist(post.published_at)
        arm, wd = _arm_for_date_str(date_ist)

        if not is_frozen or snap is None:
            pending_count += 1
            continue

        frozen_count += 1
        day_rec = daily_totals[arm].setdefault(
            date_ist,
            {
                "weekday": wd,
                "impressions": 0,
                "followers_gained": 0,
                "profile_views": 0,
                "comments": 0,
                "saves": 0,
                "posts": 0,
            },
        )
        day_rec["impressions"] += int(snap.impressions)
        day_rec["followers_gained"] += int(snap.followers_gained)
        day_rec["profile_views"] += int(snap.profile_views)
        day_rec["comments"] += int(snap.comments)
        day_rec["saves"] += int(snap.saves)
        day_rec["posts"] += 1

        if post.slot in ("morning_build", "afternoon_wit"):
            anchor_posts[arm].append((int(snap.impressions), int(snap.comments), int(snap.followers_gained)))
        elif post.slot == "evening_curiosity":
            evening_posts.append((int(snap.impressions), int(snap.comments), int(snap.followers_gained)))

    for arm in ("2_posts_day", "3_posts_day"):
        for rec in daily_totals[arm].values():
            weekday_buckets[int(rec["weekday"])][arm].append(
                {
                    "impressions": float(rec["impressions"]),
                    "followers_gained": float(rec["followers_gained"]),
                    "comments": float(rec["comments"]),
                }
            )

    def _summarize_arm(arm: str) -> dict[str, Any]:
        days = list(daily_totals[arm].values())
        anchors = anchor_posts[arm]
        conv_rates = [round((cmt / max(imp, 1)) * 1000.0, 2) for imp, cmt, _ in anchors]
        return {
            "days_with_frozen_data": len(days),
            "posts_frozen": sum(int(d["posts"]) for d in days),
            "total_impressions": sum(int(d["impressions"]) for d in days),
            "median_daily_impressions": round(statistics.median([d["impressions"] for d in days]), 1) if days else 0.0,
            "total_followers_gained": sum(int(d["followers_gained"]) for d in days),
            "median_daily_followers": round(statistics.median([d["followers_gained"] for d in days]), 2) if days else 0.0,
            "total_profile_views": sum(int(d["profile_views"]) for d in days),
            "total_comments": sum(int(d["comments"]) for d in days),
            "total_saves": sum(int(d["saves"]) for d in days),
            "anchor_posts_frozen": len(anchors),
            "median_anchor_impressions": round(statistics.median([a[0] for a in anchors]), 1) if anchors else 0.0,
            "median_anchor_conversation_per_1k": round(statistics.median(conv_rates), 2) if conv_rates else 0.0,
        }

    arm_2 = _summarize_arm("2_posts_day")
    arm_3 = _summarize_arm("3_posts_day")

    matching_weekdays: dict[str, dict[str, Any]] = {}
    for wd in range(7):
        b2 = weekday_buckets[wd]["2_posts_day"]
        b3 = weekday_buckets[wd]["3_posts_day"]
        if not b2 and not b3:
            continue
        matching_weekdays[_WEEKDAY_NAMES[wd]] = {
            "2_posts_day_median_impressions": round(statistics.median([x["impressions"] for x in b2]), 1) if b2 else None,
            "3_posts_day_median_impressions": round(statistics.median([x["impressions"] for x in b3]), 1) if b3 else None,
            "2_posts_day_median_followers": round(statistics.median([x["followers_gained"] for x in b2]), 2) if b2 else None,
            "3_posts_day_median_followers": round(statistics.median([x["followers_gained"] for x in b3]), 2) if b3 else None,
            "2_posts_day_trials": len(b2),
            "3_posts_day_trials": len(b3),
        }

    anchor_retention_ratio = (
        round(arm_3["median_anchor_impressions"] / arm_2["median_anchor_impressions"], 3)
        if arm_2["median_anchor_impressions"] > 0 and arm_3["median_anchor_impressions"] > 0
        else None
    )

    if arm_2["days_with_frozen_data"] == 0 or arm_3["days_with_frozen_data"] == 0:
        recommendation = "insufficient_frozen_data"
        summary_line = (
            f"4-week evening pilot ({start_raw}..{end_date.strftime('%Y-%m-%d')}): "
            f"{frozen_count} frozen / {pending_count} awaiting {freeze_days}d freeze."
        )
    else:
        anchors_hold = anchor_retention_ratio is None or anchor_retention_ratio >= 0.85
        followers_lift = arm_3["median_daily_followers"] > arm_2["median_daily_followers"]
        impressions_lift = arm_3["median_daily_impressions"] > arm_2["median_daily_impressions"] * 1.05
        conv_lift = arm_3["total_comments"] / max(1, arm_3["days_with_frozen_data"]) > (
            arm_2["total_comments"] / max(1, arm_2["days_with_frozen_data"])
        )

        if anchors_hold and (followers_lift or (impressions_lift and conv_lift)):
            recommendation = "keep_3_posts_day"
        elif (not anchors_hold) or (not followers_lift and not conv_lift and not impressions_lift):
            recommendation = "cut_to_2_posts_day"
        else:
            recommendation = "mixed_repeat_or_2_on_busy_days"

        summary_line = (
            f"3/d median {arm_3['median_daily_impressions']:.0f} imp (+{arm_3['median_daily_followers']:.1f} flw/d) "
            f"vs 2/d {arm_2['median_daily_impressions']:.0f} imp (+{arm_2['median_daily_followers']:.1f} flw/d); "
            f"anchors {f'{anchor_retention_ratio * 100:.0f}%' if anchor_retention_ratio is not None else 'n/a'} -> {recommendation}"
        )

    return {
        "enabled": True,
        "phase": phase,
        "start_date_ist": start_raw,
        "end_date_ist": end_date.strftime("%Y-%m-%d"),
        "final_freeze_date_ist": final_freeze_date.strftime("%Y-%m-%d"),
        "freeze_metrics_after_days": freeze_days,
        "total_pilot_posts": total_daily_pilot_posts,
        "frozen_posts_count": frozen_count,
        "pending_freeze_posts_count": pending_count,
        "evening_posts_frozen": len(evening_posts),
        "two_posts_day": arm_2,
        "three_posts_day": arm_3,
        "anchor_retention_ratio": anchor_retention_ratio,
        "matching_weekdays": matching_weekdays,
        "recommendation": recommendation,
        "summary_line": summary_line,
    }


STRATEGIST_SYSTEM_PROMPT = """You are a brutally honest LinkedIn Growth & Editorial Strategist auditing one week of content for Priyansh Pal (curious ~1.5-YoE AI/backend systems engineer building authority with Engineering Managers, Staff/Principal engineers, and AI founders).

Diagnose what ACTUALLY earned saves, comments, and follower conversion vs. what flopped, mine real reader comments for questions/debates, and align next week's plan with live AI/tech trends.
Be concrete, critical, and non-generic. No platitudes.

Return ONLY valid JSON:
{
  "summary": "2-3 blunt sentences diagnosing the week's signal vs noise.",
  "double_down": ["Concrete pattern/hook/format/topic to do MORE of next week (3-5 items)"],
  "stop_doing": ["Concrete pattern that underperformed to CUT next week (2-4 items)"],
  "comment_insights": ["Specific theme, question, or pushback from real reader comments (2-4 items)"],
  "comment_driven_topics": [
    {
      "title": "High-signal topic title inspired by real comments + current AI/tech trends",
      "pillar": "ai_systems_failure_modes | production_automation_reality | breaking_ai_teardowns | experiments_and_blueprints",
      "angle": "Concrete mechanism, tension, or debate to unpack next week"
    }
  ],
  "slot_adjustments": {
    "morning_build": "Concrete tweak for 9 AM personal story slot (The engineer I'm becoming)",
    "afternoon_wit": "Concrete tweak for 1 PM hands-on engineering slot (How it works)",
    "evening_curiosity": "Concrete tweak for 8 PM product/business decision slot (Would you ship it?)",
    "sunday_after_the_tap": "Concrete tweak for Sunday 5 PM After the Tap 6-slide system design edition"
  }
}"""


def run_weekly_strategist(
    *,
    db: Database,
    llm: LLMClientProtocol,
    profile: dict[str, Any],
    sources: dict[str, Any] | None = None,
    config_dir: Path | None = None,
    include_web_trends: bool = True,
    lookback_days: int = 7,
    pilot_report: dict[str, Any] | None = None,
) -> tuple[WeeklyRetrospective, list[int]]:
    """Run the Sunday critical strategist retrospective, persist learnings, and seed comment-driven topics."""
    paired = db.get_latest_metrics_by_post(since_days=lookback_days)
    comments = db.list_post_comments(since_days=max(lookback_days, 14), limit=30)
    all_series = db.list_series()

    # Optionally refresh live AI/tech/HN/GitHub world pulse before planning next week
    if include_web_trends and sources:
        try:
            ResearchScout(sources, config_dir=config_dir).run(db, include_web=True)
        except Exception:
            pass

    trending_topics = db.list_candidate_topics(limit=12)

    # Summarize post performance & slot averages
    slot_scores: dict[str, list[float]] = {}
    post_lines: list[str] = []
    for post, snap in sorted(paired, key=lambda ps: ps[1].follower_conversion_score, reverse=True):
        slot_scores.setdefault(post.slot, []).append(snap.follower_conversion_score)
        post_lines.append(
            f"- [{post.slot} | {post.format} | {post.pillar} | hook={post.hook_archetype}] "
            f"imp={snap.impressions} saves={snap.saves} cmt={snap.comments} reposts={snap.reposts} "
            f"flw=+{snap.followers_gained} score={snap.follower_conversion_score:.2f} | "
            f"preview: {post.caption_preview[:130]}"
        )

    slot_summary = ", ".join(
        f"{k}: avg {statistics.mean(v):.2f} ({len(v)} posts)"
        for k, v in slot_scores.items()
    ) or "No measured posts this week yet."

    comment_lines = [
        f"- ({c.author_name or 'Reader'} on post #{c.post_id}): {c.body[:220]}"
        for c in comments
    ] or ["- No external reader comments captured yet."]

    series_lines = [
        f"- {s.title} ({s.status}): ep {s.current_episode}/{s.total_episodes or 'ongoing'}, avg={s.avg_score:.2f}"
        for s in all_series[:6]
    ] or ["- No recurring series active yet."]

    trend_lines = [
        f"- [{t.source_type}] {t.title} (score={t.curiosity_score})"
        for t in trending_topics[:10]
    ] or ["- No fresh trend candidates scanned."]

    valid_pillars = set((profile.get("content_pillars") or {}).keys()) or {
        "ai_systems_failure_modes",
        "production_automation_reality",
        "breaking_ai_teardowns",
        "experiments_and_blueprints",
    }

    pilot_block = ""
    if pilot_report and pilot_report.get("enabled") and (
        pilot_report.get("total_pilot_posts", 0) > 0
        or str(pilot_report.get("phase") or "").startswith("active_")
        or pilot_report.get("phase") in ("awaiting_final_7d_freeze", "ready_for_decision")
    ):
        pilot_block = (
            f"\n\n4-WEEK EVENING A/B PILOT (2 vs 3 POSTS/DAY, {pilot_report.get('freeze_metrics_after_days', 7)}-DAY FROZEN METRICS):\n"
            f"- Phase: {pilot_report.get('phase')} | Frozen posts: {pilot_report.get('frozen_posts_count', 0)} "
            f"| Pending 7d freeze: {pilot_report.get('pending_freeze_posts_count', 0)}\n"
            f"- Comparison: {pilot_report.get('summary_line', '')}\n"
            f"- Recommendation: {pilot_report.get('recommendation', 'insufficient_frozen_data')}\n"
        )

    user_prompt = (
        f"AUTHOR POSITIONING: {(profile.get('positioning') or {}).get('career_objective', '')}\n"
        f"SLOT PERFORMANCE (7D): {slot_summary}"
        f"{pilot_block}\n\n"
        f"POSTS THIS WEEK (sorted best -> worst):\n"
        + ("\n".join(post_lines) if post_lines else "- No posts published this week.")
        + "\n\nREAL READER COMMENTS RECEIVED:\n"
        + "\n".join(comment_lines)
        + "\n\nRECURRING SERIES STATUS:\n"
        + "\n".join(series_lines)
        + "\n\nCURRENT AI/TECH/HN/GITHUB TRENDS:\n"
        + "\n".join(trend_lines)
        + "\n\nProvide your brutal weekly retrospective JSON now."
    )

    raw = llm.chat_json(
        system_prompt=STRATEGIST_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        temperature=0.3,
        role="weekly_strategist",
    )

    raw_topics: list[dict[str, str]] = []
    for item in (raw.get("comment_driven_topics") or [])[:3]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        if not title:
            continue
        pillar = str(item.get("pillar") or "ai_systems_failure_modes").strip()
        if pillar not in valid_pillars:
            pillar = "ai_systems_failure_modes"
        raw_topics.append(
            {
                "title": title[:140],
                "pillar": pillar,
                "angle": str(item.get("angle") or "").strip()[:500],
            }
        )

    slot_adj: dict[str, str] = {}
    if isinstance(raw.get("slot_adjustments"), dict):
        for k, v in raw["slot_adjustments"].items():
            if k in ("morning_build", "afternoon_wit", "evening_curiosity", "sunday_after_the_tap") and str(v).strip():
                slot_adj[k] = str(v).strip()[:300]

    week_start = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    retro = WeeklyRetrospective(
        week_start=week_start,
        summary=str(raw.get("summary") or "").strip(),
        double_down=[str(x).strip() for x in (raw.get("double_down") or []) if str(x).strip()][:5],
        stop_doing=[str(x).strip() for x in (raw.get("stop_doing") or []) if str(x).strip()][:4],
        comment_insights=[str(x).strip() for x in (raw.get("comment_insights") or []) if str(x).strip()][:4],
        comment_driven_topics=raw_topics,
        slot_adjustments=slot_adj,
    )
    retro.id = db.save_weekly_retrospective(retro)

    # Seed comment-driven topics directly into `topics` table for next week
    seeded_topic_ids: list[int] = []
    for t in raw_topics:
        dedup_hash = make_dedup_hash("comment_insight", f"retro://{week_start}/{t['title']}", t["title"])
        cand = TopicCandidate(
            source_type="comment_insight",
            source_name="Weekly Comment & Trend Strategist",
            title=t["title"],
            url=f"retro://{week_start}",
            raw_content=(
                f"WEEKLY STRATEGIST COMMENT-DRIVEN TOPIC ({week_start})\n"
                f"Topic: {t['title']}\n"
                f"Recommended Angle: {t['angle']}\n"
                f"Reader Comment Signals:\n"
                + "\n".join(f"- {ci}" for ci in retro.comment_insights)
            ),
            pillar=t["pillar"],
            curiosity_score=94.0,
            dedup_hash=dedup_hash,
            status="new",
        )
        row_id = db.insert_topic(cand)
        if row_id is not None:
            seeded_topic_ids.append(row_id)

    return retro, seeded_topic_ids
