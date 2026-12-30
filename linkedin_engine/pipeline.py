"""End-to-end orchestration for human-approved publishing, weekly batch drafting, analytics sync, comment replies, and digests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import random
import re
from typing import Any

from linkedin_engine.critic import MultiStageCritic, produce_reviewed_draft
from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import CommentResponder, LinkedInAdapter
from linkedin_engine.llm import LLMClientProtocol
from linkedin_engine.models import (
    ContentTag,
    CriticReport,
    DailySlot,
    DraftContent,
    PostComment,
    PostFormat,
    PublishedPost,
    TopicCandidate,
    VisualArtifact,
    utc_now_iso,
)
from linkedin_engine.optimizer import (
    detect_and_queue_breakout_sequels,
    evaluate_evening_pilot,
    get_or_init_strategy,
    run_weekly_strategist,
    select_experiment_plan,
    select_series_for_slot,
    update_strategy_from_metrics,
)
from linkedin_engine.research import DEFAULT_CONFIG_DIR, ResearchScout, jaccard_similarity, load_yaml
from linkedin_engine.telegram_bot import TelegramNotifier, build_weekly_digest
from linkedin_engine.visuals import render_weekly_analytics_dashboard_png
from linkedin_engine.writer import ContentWriter

VALID_DAILY_SLOTS: tuple[DailySlot, ...] = (
    "morning_build",
    "afternoon_wit",
    "evening_curiosity",
    "sunday_after_the_tap",
)
SLOT_ALIASES: dict[str, DailySlot] = {
    "morning_personal": "morning_build",
    "afternoon_engineering": "afternoon_wit",
    "evening_business": "evening_curiosity",
    "after_the_tap": "sunday_after_the_tap",
}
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

ANTI_REPETITION_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "how", "why", "what",
    "your", "our", "when", "where", "just", "most", "more", "less", "actually", "works",
    "work", "failure", "modes", "mode", "production", "using", "open", "source", "launch",
    "teardown", "show", "stars", "python", "typescript", "javascript", "shell", "model",
    "models", "systems", "system", "engineering", "engineer", "build", "building", "built",
    "local", "setup", "real", "hard", "part", "teams", "team", "first", "about", "after",
    "before", "over", "under", "may", "not", "can", "are", "was", "were", "have", "has",
    "had", "you", "they", "their", "them", "will", "would", "could", "should", "than",
    "then", "only", "even", "still", "also", "very", "like", "one", "two", "make", "makes",
    "made", "slows", "slow", "fast", "broken", "fix", "fixed", "guide", "notes",
})

SHORT_TECH_TOKENS: frozenset[str] = frozenset({"kv", "db", "os", "io", "go", "ml"})


def _concept_tokens(text: str) -> set[str]:
    raw_words = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {
        w for w in raw_words
        if (len(w) >= 3 or w in SHORT_TECH_TOKENS) and w not in ANTI_REPETITION_STOPWORDS
    }


def _normalized_token_jaccard(a: str, b: str) -> float:
    ta, tb = _concept_tokens(a), _concept_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def extract_distinctive_concepts(text: str) -> set[str]:
    """Identify distinctive technical mechanisms/tools so consecutive weeks never repeat the same concept."""
    low = (text or "").lower()
    concepts: set[str] = set()

    if (
        any(
            sig in low
            for sig in (
                "vllm",
                "ollama",
                "tensorrt-llm",
                "tensorrt",
                "llama.cpp",
                "pagedattention",
                "kv cache",
                "kv-cache",
                "kv_cache",
                "continuous batching",
                "static batching",
                "inference server",
                "inference servers",
                "batching queue",
                "batching queues",
            )
        )
        or (
            "inference" in low
            and any(
                c in low
                for c in ("concurrency", "concurrent", "batching", "queue", "throughput", "50 users", "same server", "vram")
            )
        )
    ):
        concepts.add("llm_inference_concurrency")

    if (
        any(sig in low for sig in ("chunking", "reranking", "reranker", "bm25", "hybrid retrieval"))
        or (bool(re.search(r"\brag\b", low)) and "retrieval" in low)
    ):
        concepts.add("rag_chunking_retrieval")

    if "graphrag" in low or "gibram" in low:
        concepts.add("graphrag")

    if any(
        sig in low
        for sig in (
            "n8n",
            "langflow",
            "dify",
            "visual editor for agentic",
            "visual agent builder",
            "show hn: sim",
            "sim, an apache-2.0",
            "sim – apache-2.0",
        )
    ):
        concepts.add("visual_agent_workflows")

    if "model context protocol" in low or bool(re.search(r"\bmcp\b", low)):
        concepts.add("mcp_protocol")

    if bool(re.search(r"\bkafka\b", low)):
        concepts.add("kafka_streaming")

    if "playwright" in low or "servicenow" in low:
        concepts.add("browser_automation")

    if any(sig in low for sig in ("quantization", "gguf", "awq", "gptq")) or bool(re.search(r"\b(fp8|int4|int8)\b", low)):
        concepts.add("quantization")

    if "speculative decoding" in low:
        concepts.add("speculative_decoding")

    if any(sig in low for sig in ("prefix caching", "prefix cache", "prefix-aware")):
        concepts.add("prefix_caching")

    return concepts


def is_conceptually_duplicate_topic(
    candidate: TopicCandidate,
    recent_posts: list[dict[str, Any]],
    *,
    extra_titles: list[str] | None = None,
    jaccard_threshold: float = 0.30,
    concept_cooldown_days: int = 14,
    now_utc: datetime | None = None,
) -> bool:
    """Return True if candidate overlaps in title, preview, or distinctive technical concept with recent posts."""
    ref_now = now_utc or datetime.now(timezone.utc)
    concept_cutoff = ref_now - timedelta(days=max(1, int(concept_cooldown_days)))

    cand_title = candidate.title.strip()
    cand_text = f"{cand_title} {candidate.raw_content[:260]}"
    cand_concepts = extract_distinctive_concepts(cand_text)

    for title in extra_titles or []:
        if not title.strip():
            continue
        if jaccard_similarity(cand_title, title) >= 0.65 or _normalized_token_jaccard(cand_title, title) >= jaccard_threshold:
            return True

    for post in recent_posts:
        post_title = str(post.get("topic_title") or "").strip()
        post_hook = str(post.get("hook") or "").strip()
        post_preview = str(post.get("caption_preview") or "").strip()

        if post_title and (
            jaccard_similarity(cand_title, post_title) >= 0.65
            or _normalized_token_jaccard(cand_title, post_title) >= jaccard_threshold
        ):
            return True

        if post_hook and _normalized_token_jaccard(cand_title, post_hook) >= jaccard_threshold:
            return True

        if post_preview and _normalized_token_jaccard(cand_title, post_preview[:240]) >= jaccard_threshold:
            return True

        # Check distinctive technical concept overlap within cooldown window
        if cand_concepts:
            within_concept_window = True
            pub_raw = str(post.get("published_at") or "").strip()
            if pub_raw:
                try:
                    pub_dt = datetime.fromisoformat(pub_raw.replace("Z", "+00:00"))
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                    within_concept_window = pub_dt >= concept_cutoff
                except ValueError:
                    within_concept_window = True
            if within_concept_window:
                recent_concepts = extract_distinctive_concepts(f"{post_title} {post_hook} {post_preview}")
                if cand_concepts & recent_concepts:
                    return True

    return False


def _rotate_repeated_hook_archetype(
    chosen_hook: str,
    last_post_hook: str,
    hook_weights: dict[str, float],
    *,
    rng: random.Random | None = None,
) -> str:
    """Avoid picking the exact same hook archetype on two consecutive published posts."""
    if not last_post_hook or chosen_hook != last_post_hook:
        return chosen_hook
    alternatives = [k for k in hook_weights if k != last_post_hook]
    if not alternatives:
        return chosen_hook
    gen = rng or random.Random()
    weights = [max(0.01, float(hook_weights[k])) for k in alternatives]
    return gen.choices(alternatives, weights=weights, k=1)[0]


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
    """1x/week (random weekday afternoon_wit) Famous Software System Design Dissection scheduler."""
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
        existing = [
            t for t in db.list_candidate_topics(limit=50)
            if t.dedup_hash == dedup_hash
        ]
        if existing:
            topic = existing[0]
        else:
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
    recent_posts: list[dict[str, Any]] | None = None,
    now_utc: datetime | None = None,
) -> list[TopicCandidate]:
    """Rank freshly fetched AI news/HN/GitHub/arXiv candidates for the 3-4x/week AI trajectory quota."""
    quota_cfg = (profile.get("weekly_quotas") or {}).get("ai_trajectory") or {}
    preferred_sources = list(quota_cfg.get("preferred_source_types") or ["rss", "hn", "github", "ddgs"])
    preferred_sources_set = set(preferred_sources)
    preferred_pillars = set(quota_cfg.get("preferred_pillars") or ["breaking_ai_teardowns", "ai_systems_failure_modes"])

    recent = recent_posts if recent_posts is not None else db.list_recent_post_topics_and_previews(days=14, now=now_utc)
    last_post_pillar = str(recent[0].get("pillar") or "") if recent else ""

    web_pool = db.list_candidate_topics(source_types=preferred_sources, limit=30)
    fallback_pool = db.list_candidate_topics(limit=30) if len(web_pool) < 6 else []
    seen_ids = {c.id for c in web_pool}
    pool = web_pool + [c for c in fallback_pool if c.id not in seen_ids]
    eligible = [
        c for c in pool
        if c.source_type != "system_design"
        and (c.id not in today_topic_ids)
        and not is_conceptually_duplicate_topic(
            c,
            recent,
            extra_titles=today_titles,
            now_utc=now_utc,
        )
    ]

    def _ai_rank(c: TopicCandidate) -> tuple[int, int, int, float, int]:
        is_web = 1 if c.source_type in preferred_sources_set else 0
        is_pillar = 1 if c.pillar in preferred_pillars else 0
        text_lower = f"{c.title} {c.raw_content[:300]}".lower()
        kw_hits = sum(1 for kw in AI_TRAJECTORY_KEYWORDS if kw in text_lower)
        is_ai = 1 if (kw_hits > 0 or is_pillar) else 0
        fresh_pillar = 0 if (last_post_pillar and c.pillar == last_post_pillar) else 1
        adjusted_score = c.curiosity_score - (6.0 if fresh_pillar == 0 else 0.0)
        return (is_web, is_ai, is_pillar, adjusted_score, fresh_pillar)

    eligible.sort(key=_ai_rank, reverse=True)
    return eligible


def load_editorial_plan(config_dir: Path | None = None) -> dict[str, Any]:
    """Load linkedin_engine/config/editorial_2027.yaml if present."""
    plan_path = (config_dir or DEFAULT_CONFIG_DIR) / "editorial_2027.yaml"
    if not plan_path.exists():
        return {}
    return load_yaml(plan_path)


def should_skip_evening_pilot(
    slot: DailySlot,
    editorial_plan: dict[str, Any],
    now_ist: datetime,
) -> tuple[bool, str]:
    """Enforce the 4-week alternating A/B pilot for the 8 PM slot (Priyansh_LinkedIn_2027.pdf p.8).

    Weeks 1 & 3: Mon, Wed, Fri, Sun (0, 2, 4, 6).
    Weeks 2 & 4: Tue, Thu, Sat (1, 3, 5).
    """
    pilot = editorial_plan.get("evening_pilot") or {}
    if not pilot.get("enabled", False):
        return False, ""
    pilot_slot = str(pilot.get("slot") or "evening_curiosity")
    if slot != pilot_slot:
        return False, ""
    start_raw = str(pilot.get("start_date_ist") or "").strip()
    if not start_raw:
        return False, ""
    try:
        start_date = datetime.strptime(start_raw[:10], "%Y-%m-%d").date()
    except ValueError:
        return False, ""
    duration_weeks = max(1, int(pilot.get("duration_weeks", 4)))
    days_since = (now_ist.date() - start_date).days
    if days_since < 0 or days_since >= duration_weeks * 7:
        return False, ""

    week_num = (days_since // 7) + 1
    odd_days = set(int(d) for d in (pilot.get("odd_week_weekdays") or [0, 2, 4, 6]))
    even_days = set(int(d) for d in (pilot.get("even_week_weekdays") or [1, 3, 5]))
    allowed = odd_days if week_num % 2 == 1 else even_days
    if now_ist.weekday() not in allowed:
        return True, f"pilot_week_{week_num}_off_day"
    return False, ""


def plan_after_the_tap_episode(
    *,
    db: Database,
    profile: dict[str, Any],
    editorial_plan: dict[str, Any],
    config_dir: Path | None,
    date_ist: str,
) -> tuple[TopicCandidate, Any, int, Path | None, dict[str, Any]] | None:
    """Resolve the scheduled Sunday 'After the Tap' episode, series row, and optional prebuilt PDF."""
    episodes = list(editorial_plan.get("after_the_tap_episodes") or [])
    if not episodes:
        return None

    db.seed_series_from_profile(profile)
    series = db.get_series_by_slug("after-the-tap")
    next_ep_num = series.next_episode_number if series is not None else 1

    chosen: dict[str, Any] | None = None
    for ep in episodes:
        if str(ep.get("date_ist") or "").strip() == date_ist:
            chosen = ep
            break
    if chosen is None:
        for ep in episodes:
            if int(ep.get("episode") or 0) == next_ep_num:
                chosen = ep
                break
    if chosen is None:
        chosen = episodes[0]

    ep_num = int(chosen.get("episode") or next_ep_num)
    title = str(chosen.get("title") or f"After the Tap Episode {ep_num}").strip()
    quarter = str(chosen.get("quarter") or "Q1").strip()
    quarter_theme = str(chosen.get("quarter_theme") or "").strip()
    month_arc = str(chosen.get("month_arc") or "").strip()
    design_focus = str(chosen.get("design_focus") or "").strip()
    pillar = str(chosen.get("pillar") or "production_automation_reality").strip()
    monthly_demo = bool(chosen.get("monthly_demo", False))
    pilot_notes = str(chosen.get("pilot_notes") or "").strip()
    slide_structure = list((editorial_plan.get("after_the_tap_series") or {}).get("slide_structure") or [])

    prebuilt_rel = str(chosen.get("prebuilt_pdf") or "").strip()
    prebuilt_path: Path | None = None
    if prebuilt_rel:
        engine_root = (config_dir or DEFAULT_CONFIG_DIR).parent
        cand_path = (engine_root / prebuilt_rel).resolve()
        if cand_path.exists() and cand_path.is_file():
            prebuilt_path = cand_path

    raw_parts = [
        f"AFTER THE TAP — EPISODE {ep_num:02d} / 52 ({chosen.get('date_ist', date_ist)})",
        f"Quarter: {quarter} — {quarter_theme}",
        f"Month Arc: {month_arc}",
        f"Title / Question: {title}",
        f"Design Focus: {design_focus}",
        f"Monthly Working Demo Edition: {'YES — include reproducible toy test, expected vs actual output, and publish real results honestly.' if monthly_demo else 'No (standard 6-slide system design breakdown).'}",
        "Authenticity Rule: Label hypothetical designs and fictional orders explicitly; use your own test data; keep company data private.",
    ]
    if slide_structure:
        raw_parts.append("Required 6-Slide Cadence:\n" + "\n".join(f"- {s}" for s in slide_structure))
    if pilot_notes:
        raw_parts.append(f"Pre-Designed Episode Script & Diagrams:\n{pilot_notes}")
    if prebuilt_path is not None:
        raw_parts.append(
            f"Prebuilt LinkedIn Document Attached: {prebuilt_path.name} "
            "(write the companion LinkedIn caption grounded strictly in its 6 slides; do not contradict the deck)."
        )

    dedup_hash = hashlib.sha256(f"after-the-tap:ep{ep_num:02d}:{date_ist}".encode("utf-8")).hexdigest()[:32]
    topic = TopicCandidate(
        source_type="after_the_tap",
        source_name=f"After the Tap Ep {ep_num:02d} ({month_arc})",
        title=title,
        url=f"editorial://after-the-tap/{ep_num:02d}",
        raw_content="\n".join(raw_parts),
        pillar=pillar,
        curiosity_score=99.0,
        dedup_hash=dedup_hash,
    )
    inserted_id = db.insert_topic(topic)
    if inserted_id is not None:
        topic.id = inserted_id
    else:
        existing = [t for t in db.list_candidate_topics(limit=100) if t.dedup_hash == dedup_hash]
        if existing:
            topic = existing[0]
        else:
            topic.dedup_hash = hashlib.sha256(
                f"after-the-tap:ep{ep_num:02d}:{date_ist}:{utc_now_iso()}".encode("utf-8")
            ).hexdigest()[:32]
            topic.id = db.insert_topic(topic)

    return topic, series, ep_num, prebuilt_path, chosen


def plan_launch_week_prompt(
    *,
    db: Database,
    editorial_plan: dict[str, Any],
    slot: DailySlot,
    date_ist: str,
    recent_posts: list[dict[str, Any]],
) -> tuple[TopicCandidate, dict[str, Any]] | None:
    """Resolve the curated 2027 Launch Week (Jan 1-7) prompt for (date_ist, slot), applying the Swap Rule."""
    lw_map = editorial_plan.get("launch_week_prompts") or {}
    day_entry = lw_map.get(date_ist)
    if not isinstance(day_entry, dict):
        return None
    slot_entry = day_entry.get(slot)
    if not isinstance(slot_entry, dict):
        return None

    chosen_date = date_ist
    chosen_entry = slot_entry
    chosen_day_label = str(day_entry.get("day_label") or date_ist)

    # Swap Rule (Priyansh_LinkedIn_2027.pdf p.2): if the latest post sounds too similar, swap for another day's prompt
    if recent_posts:
        last_text = f"{recent_posts[0].get('topic_title', '')} {recent_posts[0].get('caption_preview', '')[:240]}"
        curr_text = f"{chosen_entry.get('title', '')} {chosen_entry.get('prompt', '')}"
        if _normalized_token_jaccard(curr_text, last_text) >= 0.30:
            for alt_date, alt_day in lw_map.items():
                if alt_date == date_ist or not isinstance(alt_day, dict):
                    continue
                alt_slot = alt_day.get(slot)
                if not isinstance(alt_slot, dict):
                    continue
                alt_text = f"{alt_slot.get('title', '')} {alt_slot.get('prompt', '')}"
                if _normalized_token_jaccard(alt_text, last_text) < 0.25:
                    chosen_date = str(alt_date)
                    chosen_entry = alt_slot
                    chosen_day_label = str(alt_day.get("day_label") or alt_date)
                    break

    title = str(chosen_entry.get("title") or f"Launch Week {chosen_day_label} ({slot})").strip()
    prompt_text = str(chosen_entry.get("prompt") or "").strip()
    pillar = str(chosen_entry.get("pillar") or "production_automation_reality").strip()
    perspective = str(chosen_entry.get("perspective") or "learning_journey").strip()
    anchor_id = str(chosen_entry.get("story_anchor_id") or "").strip()
    swap_rule = str((editorial_plan.get("positioning") or {}).get("swap_rule") or "").strip()

    raw_lines = [
        f"2027 LAUNCH WEEK CURATED PROMPT — {chosen_day_label} ({chosen_date}) | Slot: {slot}",
        f"Prompt: {prompt_text}",
        f"Suggested Narrative Perspective: {perspective}",
        "Authenticity Rule: Use this as a writing prompt. Replace any memory you cannot vouch for; keep company data private.",
    ]
    if anchor_id:
        raw_lines.append(f"Grounded Story Bank Anchor ID: {anchor_id}")
    if swap_rule:
        raw_lines.append(f"Editorial Rule: {swap_rule}")

    dedup_hash = hashlib.sha256(f"launch-week:{chosen_date}:{slot}:{title}".encode("utf-8")).hexdigest()[:32]
    topic = TopicCandidate(
        source_type="editorial_plan",
        source_name=f"2027 Launch Week ({chosen_day_label})",
        title=title,
        url=f"editorial://launch-week/{chosen_date}/{slot}",
        raw_content="\n".join(raw_lines),
        pillar=pillar,
        curiosity_score=99.0,
        dedup_hash=dedup_hash,
    )
    inserted_id = db.insert_topic(topic)
    if inserted_id is not None:
        topic.id = inserted_id
    else:
        existing = [t for t in db.list_candidate_topics(limit=100) if t.dedup_hash == dedup_hash]
        if existing:
            topic = existing[0]
        else:
            topic.dedup_hash = hashlib.sha256(
                f"launch-week:{chosen_date}:{slot}:{utc_now_iso()}".encode("utf-8")
            ).hexdigest()[:32]
            topic.id = db.insert_topic(topic)

    return topic, chosen_entry


MORNING_BUILD_KEYWORDS: tuple[str, ...] = (
    "debug",
    "incident",
    "production",
    "automation",
    "on-call",
    "mysql",
    "linux",
    "kubernetes",
    "docker",
    "kafka",
    "retry",
    "script",
    "query",
    "learning",
    "ops",
    "support",
    "servicenow",
    "playwright",
    "rag",
    "agent",
)


def build_year_round_slot_brief(
    *,
    slot: DailySlot,
    profile: dict[str, Any],
    editorial_plan: dict[str, Any],
    recent_posts: list[dict[str, Any]],
) -> dict[str, str] | None:
    """Build a 2027-bible editorial brief for year-round daily slots (post-Launch-Week & Dec 30-31)."""
    pos = editorial_plan.get("positioning") or {}
    privacy_rule = str(
        pos.get("privacy_rule")
        or "Keep company data and other people's details private. Label hypothetical designs and use your own test data. Replace any memory you cannot vouch for."
    ).strip()

    if slot == "morning_build":
        story_bank = list((profile.get("style_anchors") or {}).get("public_story_bank") or [])
        recent_blob = " ".join(
            f"{p.get('topic_title', '')} {p.get('caption_preview', '')}" for p in recent_posts[:6]
        ).lower()
        picked_anchor: dict[str, Any] | None = None
        for item in story_bank:
            anchor_text = str(item.get("anchor") or "").strip()
            if not anchor_text:
                continue
            key_tokens = [tok for tok in _concept_tokens(anchor_text) if len(tok) >= 4]
            overlap_hits = sum(1 for tok in key_tokens if tok in recent_blob)
            if overlap_hits < 2:
                picked_anchor = item
                break
        if picked_anchor is None and story_bank:
            picked_anchor = story_bank[0]

        anchor_hint = ""
        if picked_anchor:
            anchor_hint = (
                f" Optional verified story_bank anchor [{picked_anchor.get('id', '')}]: "
                f"{picked_anchor.get('anchor', '')} (Angle: {picked_anchor.get('angle', '')}). "
                "Use ONLY if it genuinely fits this topic; otherwise frame transparently as learning_journey or personal_experiment."
            )
        return {
            "content_type": "01 / The engineer I'm becoming (Personal Story — 09:00 IST daily anchor)",
            "target_audience": "Junior engineers and ambitious builders moving from on-call/production support to builder",
            "desired_emotion": "Immediate human recognition ('I have been in that exact seat') and quiet confidence ('I can do it too.')",
            "personal_experience": (
                "STRICT AUTHENTICITY: Ground any personal memory ONLY in Priyansh's PUBLIC-SAFE STORY ANCHORS or "
                "VERIFIED PROOF POINTS. NEVER fabricate memories, production incidents, or conversations, and NEVER "
                f"leak private/Amdocs/client details. {privacy_rule}{anchor_hint}"
            ),
            "core_insight": (
                "Open people-first (6.64x historical signal: human moment, honest question, or habit shift — never a dry "
                "technical lecture), teach ONE specific, accurate engineering lesson grounded in SOURCE MATERIAL, and "
                "end with ONE concrete action a junior engineer can take on their next shift."
            ),
        }

    if slot == "afternoon_wit":
        return {
            "content_type": "02 / How it works (Hands-on Engineering Puzzle — 13:00 IST daily anchor)",
            "target_audience": "Working software, backend, automation, and AI engineers checking concrete mechanisms",
            "desired_emotion": "Technical curiosity and 'let me verify that trace myself' engagement",
            "personal_experience": (
                f"Frame clearly as a verifiable toy test, sketch, or public/hypothetical mechanism unless directly "
                f"in VERIFIED PROOF POINTS. {privacy_rule}"
            ),
            "core_insight": (
                "Give a working engineer ONE concrete moving part in a backend, automation, or AI tool as a hands-on "
                "puzzle, backed by a small test, crisp 1080x1350 sketch, or before-and-after trace they can verify."
            ),
        }

    if slot == "evening_curiosity":
        return {
            "content_type": "03 / Would you ship it? (Product & Business Decision — 20:00 IST)",
            "target_audience": "Founders, CTOs, Engineering Managers, and pragmatic senior engineers",
            "desired_emotion": "Sharp decision tension — short enough to argue with in a single comment (~110-190 words)",
            "personal_experience": (
                f"Frame honestly as a product/architecture decision or hypothetical scenario — zero fabricated war stories. {privacy_rule}"
            ),
            "business_angle": (
                "ALL FOUR MANDATORY ELEMENTS REQUIRED: (1) explicitly name the customer, (2) state the cost of being wrong, "
                "(3) give the concrete reason for your call today, and (4) name what specific evidence could change your mind."
            ),
            "core_insight": "Keep the entire post crisp (~110-190 words, <= 1400 chars) so a founder or EM can push back in one comment.",
        }

    return None


def resolve_daily_slot(slot: str = "auto", *, now_utc: datetime | None = None) -> DailySlot:
    """Resolve 'auto' to the active UTC slot window, or validate an explicit slot name or 2027 alias."""
    cleaned = (slot or "auto").strip().lower()
    if cleaned in VALID_DAILY_SLOTS:
        return cleaned  # type: ignore[return-value]
    if cleaned in SLOT_ALIASES:
        return SLOT_ALIASES[cleaned]
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    hour = ref.hour
    if ref.astimezone(IST_TZ).weekday() == 6 and 10 <= hour < 13:
        return "sunday_after_the_tap"
    if hour < 6:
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


def _combine_run_usage(
    llm_usage: dict[str, Any] | None,
    visual: VisualArtifact | None,
) -> tuple[dict[str, Any] | None, float, float]:
    """Combine LLM token usage with generated AI image cost without double-counting."""
    if llm_usage is None:
        return None, 0.0, 0.0
    usage = dict(llm_usage)
    total_cost = float(usage.get("estimated_cost_usd", 0.0) or 0.0)
    tracked_img_cost = float(usage.get("image_cost_usd", 0.0) or 0.0)
    visual_cost = float(getattr(visual, "estimated_cost_usd", 0.0) or 0.0)
    if visual_cost > 0.0 and tracked_img_cost <= 0.0:
        tracked_img_cost = visual_cost
        total_cost = round(total_cost + visual_cost, 4)
        usage["image_calls"] = int(usage.get("image_calls", 0) or 0) + 1
        usage["image_cost_usd"] = round(tracked_img_cost, 4)
        usage["estimated_cost_usd"] = total_cost
    else:
        usage.setdefault("image_calls", 0)
        usage.setdefault("image_cost_usd", round(tracked_img_cost, 4))
    return usage, round(total_cost, 4), round(tracked_img_cost, 4)


def _publish_draft_to_linkedin(
    *,
    db: Database,
    adapter: LinkedInAdapter,
    draft: DraftContent,
    topic: TopicCandidate | None,
    critic_report: CriticReport | None,
    resolved_slot: DailySlot,
    ref_now: datetime,
    now_utc_override: bool = False,
    dissection_meta: tuple[str, str, int] | None = None,
    scout_stats: dict[str, Any] | None = None,
    llm_usage: dict[str, Any] | None = None,
    job_name: str = "daily_publish",
    scheduled_for: str | None = None,
    timezone_name: str = "Asia/Kolkata",
) -> dict[str, Any]:
    if scheduled_for:
        receipt = adapter.publish_post(draft, scheduled_for=scheduled_for, timezone=timezone_name)
    else:
        receipt = adapter.publish_post(draft)
    post = PublishedPost(
        draft_id=int(draft.id or 0),
        topic_id=int(draft.topic_id or 0),
        adapter=receipt.adapter,
        external_post_id=receipt.external_post_id,
        linkedin_urn=receipt.linkedin_urn,
        post_url=receipt.post_url,
        pillar=draft.pillar,
        format=draft.format,
        hook_archetype=draft.hook_archetype,
        publish_window=draft.publish_window,
        slot=resolved_slot,
        content_tag=draft.content_tag,
        status=receipt.status,
        scheduled_for=receipt.scheduled_for,
        word_count=len(draft.caption.split()),
        caption_preview=draft.caption[:500],
        series_id=draft.series_id,
        episode_number=draft.episode_number,
        published_at=ref_now.isoformat() if now_utc_override else receipt.published_at,
    )
    post_id = db.save_post(post)
    if draft.id is not None:
        db.set_draft_status(draft.id, "published")
    if topic is not None and topic.id is not None:
        db.update_topic_status(topic.id, "used")

    if dissection_meta is not None and draft.content_tag == "system_design_dissection":
        d_slug, d_week_key, d_target_weekday = dissection_meta
        db.record_weekly_dissection_published(
            week_key=d_week_key,
            target_weekday=d_target_weekday,
            system_slug=d_slug,
            post_id=post_id,
            published_at=post.published_at,
        )

    updated_series = None
    if draft.series_id is not None:
        updated_series = db.increment_series_episode(draft.series_id)

    combined_usage, cost, img_cost = _combine_run_usage(llm_usage, draft.visual)
    summary: dict[str, Any] = {
        "status": receipt.status,
        "slot": resolved_slot,
        "content_tag": draft.content_tag,
        "draft_id": draft.id,
        "post_id": post_id,
        "external_post_id": receipt.external_post_id,
        "linkedin_urn": receipt.linkedin_urn,
        "post_url": receipt.post_url,
        "scheduled_for": receipt.scheduled_for,
        "topic_title": topic.title if topic else draft.hook[:80],
        "format": draft.format,
        "pillar": draft.pillar,
        "hook_archetype": draft.hook_archetype,
        "narrative_perspective": draft.narrative_perspective,
        "visual_path": draft.visual.file_path,
        "image_cost_usd": img_cost,
        "critic_score": critic_report.overall_score if critic_report else round(draft.self_score_100 / 10.0, 2),
        "critic_score_100": critic_report.score_100 if critic_report else draft.self_score_100,
    }
    if scout_stats is not None:
        summary["scout"] = scout_stats
    if combined_usage is not None:
        summary["llm_usage"] = combined_usage
    if dissection_meta is not None:
        summary["system_design_slug"] = dissection_meta[0]
    if updated_series is not None:
        summary["series"] = {
            "id": updated_series.id,
            "slug": updated_series.slug,
            "title": updated_series.title,
            "episode": draft.episode_number,
            "total_episodes": updated_series.total_episodes,
            "badge": draft.series_badge,
            "status": updated_series.status,
        }
    db.log_run(job_name=job_name, status="ok", summary=summary, llm_cost_usd=cost, image_cost_usd=img_cost)
    return summary


IST_TZ = timezone(timedelta(hours=5, minutes=30))


def compute_slot_scheduled_for(
    slot: DailySlot,
    profile: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    min_lead_minutes: int = 2,
) -> str | None:
    """Return today's exact slot target ISO-8601 IST timestamp if >= min_lead_minutes away, else None."""
    slot_cfg = (profile.get("daily_slots") or {}).get(slot) or {}
    time_ist = str(slot_cfg.get("time_ist") or "").strip()
    if not time_ist or ":" not in time_ist:
        return None
    try:
        hh_str, mm_str = time_ist.split(":", 1)
        hh, mm = int(hh_str), int(mm_str)
    except ValueError:
        return None
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    now_ist = ref.astimezone(IST_TZ)
    target_ist = now_ist.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if (target_ist - now_ist) >= timedelta(minutes=max(1, int(min_lead_minutes))):
        return target_ist.isoformat()
    return None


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
    auto_publish: bool | None = None,
    prefer_ai_editorial_image: bool = False,
    schedule_exact: bool = False,
) -> dict[str, Any]:
    """Run Research -> Idea Selection -> Storytelling -> Fact Checker -> Editorial Critic -> Approval Gate (or explicit auto-publish)."""
    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    now_ist = ref_now.astimezone(IST_TZ)
    date_ist = now_ist.strftime("%Y-%m-%d")
    resolved_slot = resolve_daily_slot(slot, now_utc=ref_now)
    slot_cfg = (profile.get("daily_slots") or {}).get(resolved_slot) or {}
    is_weekend = now_ist.weekday() >= 5
    editorial_plan = load_editorial_plan(config_dir)

    require_approval = (
        (not auto_publish)
        if auto_publish is not None
        else bool((profile.get("approval") or {}).get("require_human_approval", False))
    )

    # Sunday-only cadence (e.g., After the Tap): skip Mon-Sat unless forced
    if not force and bool(slot_cfg.get("sunday_only", False)) and now_ist.weekday() != 6:
        summary = {"status": "skipped_non_sunday_slot", "slot": resolved_slot, "date_ist": date_ist}
        db.log_run(job_name="daily_publish", status="skipped", summary=summary)
        return summary

    # Weekend cadence: skip weekdays-only slot unless forced
    if not force and is_weekend and bool(slot_cfg.get("weekdays_only", False)):
        summary = {"status": "skipped_weekend_slot", "slot": resolved_slot}
        db.log_run(job_name="daily_publish", status="skipped", summary=summary)
        return summary

    # 4-week alternating Growth Review pilot for the 8 PM slot (Priyansh_LinkedIn_2027.pdf p.8)
    if not force and not require_approval:
        skip_pilot, pilot_reason = should_skip_evening_pilot(resolved_slot, editorial_plan, now_ist)
        if skip_pilot:
            summary = {
                "status": "skipped_evening_pilot_off_day",
                "slot": resolved_slot,
                "date_ist": date_ist,
                "reason": pilot_reason,
            }
            db.log_run(job_name="daily_publish", status="skipped", summary=summary)
            return summary

    # Strict per-day (date_ist, slot) idempotency covering BOTH published and scheduled posts
    if not force and not require_approval:
        existing_status = db.get_slot_status_for_date(resolved_slot, date_ist)
        already_today_utc = existing_status is None and db.has_posted_slot_today_utc(resolved_slot, now=ref_now)
        if existing_status is not None or already_today_utc:
            skip_status = (
                "already_handled_today"
                if (schedule_exact or existing_status == "scheduled")
                else "skipped_already_published_today"
            )
            summary = {
                "status": skip_status,
                "slot": resolved_slot,
                "date_ist": date_ist,
                "existing_status": existing_status or "published",
            }
            db.log_run(job_name="daily_publish", status="skipped", summary=summary)
            return summary

    # 1. Token health check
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
    dissection_meta: tuple[str, str, int] | None = None
    dissection_plan = None
    prebuilt_pdf_path: Path | None = None
    after_the_tap_plan = None
    launch_week_plan = None

    allow_series = bool(slot_cfg.get("allow_series", resolved_slot in ("morning_build", "afternoon_wit", "sunday_after_the_tap")))
    if is_weekend and bool(slot_cfg.get("series_weekdays_only", False)):
        allow_series = False
    selected_series = None
    episode_number = None
    slot_brief: dict[str, str] | None = None
    today_topic_ids, today_titles = db.list_today_topic_ids_and_titles_utc(now=ref_now)
    recent_posts = db.list_recent_post_topics_and_previews(days=14, now=ref_now)
    recent_topic_ids = {int(p["topic_id"]) for p in recent_posts if int(p.get("topic_id") or 0) > 0}
    queued_topic_ids = db.list_queued_topic_ids()
    excluded_topic_ids = today_topic_ids | recent_topic_ids | queued_topic_ids

    last_post_pillar = str(recent_posts[0].get("pillar") or "") if recent_posts else ""
    last_post_hook = str(recent_posts[0].get("hook_archetype") or "") if recent_posts else ""
    arm_plan["hook_archetype"] = _rotate_repeated_hook_archetype(
        arm_plan["hook_archetype"],
        last_post_hook,
        strategy.hook_weights,
    )

    if resolved_slot == "sunday_after_the_tap":
        after_the_tap_plan = plan_after_the_tap_episode(
            db=db,
            profile=profile,
            editorial_plan=editorial_plan,
            config_dir=config_dir,
            date_ist=date_ist,
        )
    elif not force_series:
        launch_week_plan = plan_launch_week_prompt(
            db=db,
            editorial_plan=editorial_plan,
            slot=resolved_slot,
            date_ist=date_ist,
            recent_posts=recent_posts,
        )
        if launch_week_plan is None:
            dissection_plan = plan_system_design_dissection(
                db=db,
                profile=profile,
                sources=sources,
                slot=resolved_slot,
                now_utc=ref_now,
            )

    if after_the_tap_plan is not None:
        tap_topic, tap_series, tap_ep_num, prebuilt_pdf_path, _ = after_the_tap_plan
        content_tag = "after_the_tap"
        selected_series = tap_series
        episode_number = tap_ep_num
        arm_plan["pillar"] = tap_topic.pillar
        arm_plan["format"] = "pdf_carousel"
        arm_plan["hook_archetype"] = "failure_mode"
        candidates = [tap_topic]
    elif launch_week_plan is not None:
        lw_topic, _ = launch_week_plan
        content_tag = "launch_week"
        arm_plan["pillar"] = lw_topic.pillar
        arm_plan["format"] = _pick_slot_format(resolved_slot, arm_plan["format"], profile)
        candidates = [lw_topic]
    elif dissection_plan is not None:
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

        if selected_series is None or not allow_series:
            arm_plan["format"] = _pick_slot_format(resolved_slot, arm_plan["format"], profile)
        elif resolved_slot in ("morning_build", "afternoon_wit") and arm_plan["format"] == "text" and selected_series.default_format != "text":
            arm_plan["format"] = selected_series.default_format

        if not force_series and should_trigger_ai_trajectory_quota(
            db=db,
            profile=profile,
            slot=resolved_slot,
            now_utc=ref_now,
            is_dissection_slot=False,
        ):
            ai_candidates = select_ai_trajectory_candidates(
                db=db,
                today_topic_ids=excluded_topic_ids,
                today_titles=today_titles,
                profile=profile,
                recent_posts=recent_posts,
                now_utc=ref_now,
            )
            if ai_candidates:
                content_tag = "ai_trajectory"
                candidates = ai_candidates
            else:
                candidates = []
        else:
            candidates = []

        if not candidates:
            raw_candidates = db.list_candidate_topics(pillar=arm_plan["pillar"], limit=20)
            if len(raw_candidates) < 8:
                extra = db.list_candidate_topics(limit=35)
                seen_ids = {c.id for c in raw_candidates}
                raw_candidates.extend([c for c in extra if c.id not in seen_ids])

            candidates = [
                c for c in raw_candidates
                if c.source_type != "system_design"
                and (c.id not in excluded_topic_ids)
                and not is_conceptually_duplicate_topic(
                    c,
                    recent_posts,
                    extra_titles=today_titles,
                    now_utc=ref_now,
                )
            ]
            if resolved_slot == "morning_build" and selected_series is None:
                def _morning_rank(c: TopicCandidate) -> tuple[float, int, int]:
                    score = float(c.curiosity_score)
                    if c.pillar == "production_automation_reality":
                        score += 8.0
                    text_low = f"{c.title} {c.raw_content[:240]}".lower()
                    if any(kw in text_low for kw in MORNING_BUILD_KEYWORDS):
                        score += 4.0
                    if last_post_pillar and c.pillar == last_post_pillar:
                        score -= 10.0
                    return (
                        round(score, 4),
                        0 if (last_post_pillar and c.pillar == last_post_pillar) else 1,
                        c.id or 0,
                    )

                candidates.sort(key=_morning_rank, reverse=True)
            elif last_post_pillar and selected_series is None:
                candidates.sort(
                    key=lambda c: (
                        round(c.curiosity_score - (10.0 if c.pillar == last_post_pillar else 0.0), 4),
                        0 if c.pillar == last_post_pillar else 1,
                        c.id or 0,
                    ),
                    reverse=True,
                )

        slot_brief = build_year_round_slot_brief(
            slot=resolved_slot,
            profile=profile,
            editorial_plan=editorial_plan,
            recent_posts=recent_posts,
        )

    if not candidates:
        notifier.send_alert("No Candidate Topics Available", "Research scout returned 0 unused topics.")
        summary = {"status": "no_topics", "slot": resolved_slot, "scout": scout_stats}
        db.log_run(job_name="daily_publish", status="failed", summary=summary)
        return summary

    top_past = sorted(
        db.get_latest_metrics_by_post(since_days=60),
        key=lambda ps: ps[1].follower_conversion_score,
        reverse=True,
    )
    winning_examples = [p.caption_preview for p, _ in top_past[:2]]

    gate_cfg = profile.get("quality_gate", {})
    writer = ContentWriter(
        llm=llm,
        profile=profile,
        artifacts_dir=artifacts_dir,
        prefer_ai_editorial_image=prefer_ai_editorial_image,
    )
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
        ready_status="pending_approval" if require_approval else "approved",
        brief=slot_brief,
        prebuilt_pdf_path=prebuilt_pdf_path,
    )

    if produced is None:
        notifier.send_alert(
            "Fail-Closed Circuit Breaker Tripped",
            f"All fallback topics failed the quality review gate for slot={resolved_slot}. Slot skipped to protect brand quality.",
        )
        cb_usage, cost, img_cost = _combine_run_usage(llm.usage_summary, None)
        summary = {
            "status": "circuit_breaker_rejected",
            "slot": resolved_slot,
            "scout": scout_stats,
            "arm_plan": arm_plan,
            "image_cost_usd": img_cost,
            "llm_usage": cb_usage,
        }
        db.log_run(
            job_name="daily_publish",
            status="rejected",
            summary=summary,
            llm_cost_usd=cost,
            image_cost_usd=img_cost,
        )
        return summary

    topic, ready_draft, critic_report = produced

    # Human-in-the-loop "Your Weekly Approval" Gate: NEVER auto-publish unless explicitly authorized!
    if require_approval:
        tg_res = notifier.send_draft_for_approval(ready_draft, critic_report, topic=topic)
        claims_to_verify = list(
            dict.fromkeys(
                [c for c in (ready_draft.claims_to_verify + critic_report.fact_check.claims_requiring_verification) if c]
            )
        )
        combined_usage, cost, img_cost = _combine_run_usage(llm.usage_summary, ready_draft.visual)
        summary = {
            "status": "pending_approval",
            "draft_id": ready_draft.id,
            "slot": resolved_slot,
            "content_tag": ready_draft.content_tag,
            "topic_title": topic.title,
            "format": ready_draft.format,
            "pillar": ready_draft.pillar,
            "narrative_perspective": ready_draft.narrative_perspective,
            "hook": ready_draft.hook,
            "alternative_hooks": ready_draft.alternative_hooks,
            "visual_path": ready_draft.visual.file_path,
            "image_cost_usd": img_cost,
            "critic_score": critic_report.overall_score,
            "critic_score_100": critic_report.score_100,
            "drop_off_sentence": critic_report.editorial_check.drop_off_sentence,
            "claims_to_verify": claims_to_verify,
            "telegram": tg_res,
            "scout": scout_stats,
            "llm_usage": combined_usage,
        }
        db.log_run(
            job_name="queue_draft",
            status="pending_approval",
            summary=summary,
            llm_cost_usd=cost,
            image_cost_usd=img_cost,
        )
        return summary

    scheduled_for = (
        compute_slot_scheduled_for(resolved_slot, profile, now_utc=ref_now)
        if schedule_exact
        else None
    )

    return _publish_draft_to_linkedin(
        db=db,
        adapter=adapter,
        draft=ready_draft,
        topic=topic,
        critic_report=critic_report,
        resolved_slot=resolved_slot,
        ref_now=ref_now,
        now_utc_override=now_utc is not None,
        dissection_meta=dissection_meta,
        scout_stats=scout_stats,
        llm_usage=llm.usage_summary,
        job_name="daily_publish",
        scheduled_for=scheduled_for,
        timezone_name="Asia/Kolkata",
    )


def run_generate_weekly_batch(
    *,
    db: Database,
    llm: LLMClientProtocol,
    adapter: LinkedInAdapter,
    notifier: TelegramNotifier,
    profile: dict[str, Any],
    sources: dict[str, Any],
    artifacts_dir: str | Path,
    config_dir: Path | None = None,
    count: int = 5,
    include_web_research: bool = True,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Generate a weekly batch of critic-verified `pending_approval` drafts for Priyansh's Weekly Approval."""
    batch_slots: tuple[DailySlot, ...] = (
        "morning_build",
        "afternoon_wit",
        "evening_curiosity",
        "morning_build",
        "evening_curiosity",
    )
    results: list[dict[str, Any]] = []
    queued_ids: list[int] = []
    for idx in range(max(1, int(count))):
        slot_name = batch_slots[idx % len(batch_slots)]
        res = run_daily_publish(
            db=db,
            llm=llm,
            adapter=adapter,
            notifier=notifier,
            profile=profile,
            sources=sources,
            artifacts_dir=artifacts_dir,
            config_dir=config_dir,
            include_web_research=(include_web_research and idx == 0),
            force=True,
            slot=slot_name,
            now_utc=now_utc,
            auto_publish=False,
        )
        results.append(res)
        if res.get("status") == "pending_approval" and res.get("draft_id") is not None:
            queued_ids.append(int(res["draft_id"]))

    summary = {
        "status": "ok",
        "requested": count,
        "queued_count": len(queued_ids),
        "queued_draft_ids": queued_ids,
        "items": results,
    }
    db.log_run(
        job_name="generate_weekly_batch",
        status="ok",
        summary={"requested": count, "queued_count": len(queued_ids), "queued_draft_ids": queued_ids},
        llm_cost_usd=float(llm.usage_summary.get("estimated_cost_usd", 0.0)),
        image_cost_usd=float(llm.usage_summary.get("image_cost_usd", 0.0) or 0.0),
    )
    return summary


def run_publish_approved(
    *,
    db: Database,
    adapter: LinkedInAdapter,
    notifier: TelegramNotifier,
    profile: dict[str, Any],
    slot: str = "auto",
    force: bool = False,
    now_utc: datetime | None = None,
    schedule_exact: bool = False,
) -> dict[str, Any]:
    """Publish the next human-approved draft for the requested slot (or return cleanly if none approved)."""
    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    now_ist = ref_now.astimezone(IST_TZ)
    date_ist = now_ist.strftime("%Y-%m-%d")
    resolved_slot = resolve_daily_slot(slot, now_utc=ref_now)
    slot_cfg = (profile.get("daily_slots") or {}).get(resolved_slot) or {}
    is_weekend = now_ist.weekday() >= 5

    if not force and bool(slot_cfg.get("sunday_only", False)) and now_ist.weekday() != 6:
        summary = {"status": "skipped_non_sunday_slot", "slot": resolved_slot, "date_ist": date_ist}
        db.log_run(job_name="publish_approved", status="skipped", summary=summary)
        return summary

    if not force and is_weekend and bool(slot_cfg.get("weekdays_only", False)):
        summary = {"status": "skipped_weekend_slot", "slot": resolved_slot}
        db.log_run(job_name="publish_approved", status="skipped", summary=summary)
        return summary

    if not force:
        existing_status = db.get_slot_status_for_date(resolved_slot, date_ist)
        already_today_utc = existing_status is None and db.has_posted_slot_today_utc(resolved_slot, now=ref_now)
        if existing_status is not None or already_today_utc:
            skip_status = (
                "already_handled_today"
                if (schedule_exact or existing_status == "scheduled")
                else "skipped_already_published_today"
            )
            summary = {
                "status": skip_status,
                "slot": resolved_slot,
                "date_ist": date_ist,
                "existing_status": existing_status or "published",
            }
            db.log_run(job_name="publish_approved", status="skipped", summary=summary)
            return summary

    ttl = adapter.token_days_remaining()
    if ttl is not None and ttl <= 10:
        notifier.send_alert(
            "LinkedIn OAuth Token Expiring Soon",
            f"Only {ttl} days left on LINKEDIN_ACCESS_TOKEN. Refresh OAuth before expiry.",
        )

    approved_draft = db.get_next_approved_draft(slot=resolved_slot)
    if approved_draft is None:
        summary = {"status": "no_approved_draft_ready", "slot": resolved_slot}
        db.log_run(job_name="publish_approved", status="skipped", summary=summary)
        return summary

    topic = db.get_topic(approved_draft.topic_id)
    critic_report = None
    if approved_draft.id is not None:
        pair = db.get_draft_with_critic(approved_draft.id)
        if pair is not None:
            critic_report = pair[1]

    scheduled_for = (
        compute_slot_scheduled_for(resolved_slot, profile, now_utc=ref_now)
        if schedule_exact
        else None
    )

    return _publish_draft_to_linkedin(
        db=db,
        adapter=adapter,
        draft=approved_draft,
        topic=topic,
        critic_report=critic_report,
        resolved_slot=resolved_slot,
        ref_now=ref_now,
        now_utc_override=now_utc is not None,
        job_name="publish_approved",
        scheduled_for=scheduled_for,
        timezone_name="Asia/Kolkata",
    )


def run_analytics_sync(
    *,
    db: Database,
    adapter: LinkedInAdapter,
    profile: dict[str, Any],
    since_days: int = 30,
    config_dir: Path | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Pull post analytics, reader comments, and daily followers; freeze 7-day pilot metrics & update bandit weights."""
    synced_posts = 0
    frozen_7d_posts = 0
    comments_synced = 0
    follower_count: int | None = None

    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    editorial_plan = load_editorial_plan(config_dir)
    freeze_days = max(1, int(((editorial_plan.get("evening_pilot") or {}).get("freeze_metrics_after_days", 7))))

    recent_posts = db.list_posts(since_days=since_days)

    # Upgrade any previously scheduled Zernio posts once they go live on LinkedIn
    resolver = getattr(adapter, "resolve_scheduled_post", None)
    if callable(resolver):
        for post in recent_posts:
            if post.id is not None and (
                post.status == "scheduled" or post.linkedin_urn.startswith("urn:li:scheduled:")
            ):
                resolved = resolver(post)
                if resolved is not None:
                    real_urn, real_url, real_pub_at = resolved
                    db.update_post_publication(
                        post.id,
                        linkedin_urn=real_urn,
                        post_url=real_url,
                        status="published",
                        published_at=real_pub_at or None,
                    )
                    post.linkedin_urn = real_urn
                    post.post_url = real_url
                    post.status = "published"

    if adapter.supports_analytics:
        for post in recent_posts:
            snap = adapter.get_post_metrics(post)
            if snap is not None and post.id is not None:
                snap.post_id = post.id
                if now_utc is not None:
                    snap.captured_at = ref_now.isoformat()
                try:
                    pub_dt = datetime.fromisoformat(post.published_at.replace("Z", "+00:00"))
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                    age_days = (ref_now - pub_dt.astimezone(timezone.utc)).total_seconds() / 86400.0
                except ValueError:
                    age_days = 0.0
                if age_days >= float(freeze_days) and not db.has_metric_checkpoint(post.id, "day_7_frozen"):
                    snap.checkpoint = "day_7_frozen"
                    frozen_7d_posts += 1
                db.save_metric_snapshot(snap)
                synced_posts += 1

        follower_count = adapter.get_follower_count()
        if follower_count is not None:
            today = ref_now.strftime("%Y-%m-%d")
            db.upsert_follower_count(today, follower_count)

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
        "frozen_7d_posts": frozen_7d_posts,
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
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    strategy = update_strategy_from_metrics(db, profile)
    editorial_plan = load_editorial_plan(config_dir)
    pilot_report = evaluate_evening_pilot(db, editorial_plan, now_utc=now_utc)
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
            pilot_report=pilot_report,
        )
        llm_cost = float(llm.usage_summary.get("estimated_cost_usd", 0.0))

    digest = build_weekly_digest(
        db,
        profile,
        strategy,
        adapter_name=adapter.adapter_name,
        token_days_remaining=adapter.token_days_remaining(),
        retrospective=retro,
        pilot_report=pilot_report,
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
        "evening_pilot": pilot_report,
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
