"""Typed Pydantic v2 data models for the Autonomous LinkedIn Growth Engine."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


PostFormat = Literal["text", "diagram_image", "pdf_carousel"]
DailySlot = Literal["morning_build", "afternoon_wit", "evening_curiosity", "sunday_after_the_tap"]
PostStatus = Literal["published", "scheduled"]
ContentTag = Literal["", "system_design_dissection", "ai_trajectory", "after_the_tap", "launch_week"]
TopicSource = Literal[
    "rss",
    "hn",
    "ddgs",
    "github",
    "local_notes",
    "sequel",
    "comment_insight",
    "system_design",
    "editorial_plan",
    "after_the_tap",
]
DraftStatus = Literal[
    "draft",
    "reviewing",
    "pending_approval",
    "approved",
    "published",
    "retired",
    "rejected",
]
SeriesStatus = Literal["active", "paused", "completed", "retired"]
NarrativePerspective = Literal[
    "actual_experience",
    "personal_experiment",
    "public_case_study",
    "hypothetical_scenario",
    "learning_journey",
]

EDITORIAL_RUBRIC_MAX: dict[str, int] = {
    "hook_curiosity": 20,
    "storytelling_emotional_depth": 20,
    "technical_accuracy_depth": 20,
    "originality_authenticity": 15,
    "clarity_readability": 10,
    "business_practical_insight": 10,
    "memorability": 5,
}


class Series(BaseModel):
    id: int | None = None
    slug: str
    title: str
    premise: str
    total_episodes: int = 0
    current_episode: int = 0
    status: SeriesStatus = "active"
    pillar: str
    default_format: PostFormat = "pdf_carousel"
    avg_score: float = 0.0
    posts_count: int = 0
    created_at: str = Field(default_factory=utc_now_iso)

    @property
    def next_episode_number(self) -> int:
        return self.current_episode + 1

    def is_weekly_series(self) -> bool:
        premise_low = (self.premise or "").lower()
        return (
            self.slug == "after-the-tap"
            or "weekly" in premise_low
            or "every sunday" in premise_low
            or "sunday system design" in premise_low
        )

    def episode_badge(self, episode_number: int | None = None) -> str:
        ep = episode_number if episode_number is not None else self.next_episode_number
        if self.total_episodes > 0:
            return f"EPISODE {ep:02d} / {self.total_episodes}"
        return f"PART {ep:02d}"

    def episode_label(self, episode_number: int | None = None, *, weekly: bool | None = None) -> str:
        ep = episode_number if episode_number is not None else self.next_episode_number
        use_episode = self.is_weekly_series() if weekly is None else weekly
        if self.total_episodes > 0:
            prefix = "Episode" if use_episode else "Day"
            return f"{prefix} {ep}/{self.total_episodes}"
        return f"Part {ep}"


class TopicCandidate(BaseModel):
    id: int | None = None
    source_type: TopicSource
    source_name: str
    title: str
    url: str = ""
    raw_content: str
    pillar: str
    curiosity_score: float = 0.0
    dedup_hash: str = ""
    status: Literal["new", "selected", "used", "rejected"] = "new"
    created_at: str = Field(default_factory=utc_now_iso)


class SlideSpec(BaseModel):
    slide_number: int
    kicker: str = ""
    headline: str
    bullets: list[str] = Field(default_factory=list)
    callout: str = ""
    code_or_metric: str = ""


class DiagramNode(BaseModel):
    title: str
    subtitle: str = ""
    highlight: bool = False


class DiagramSpec(BaseModel):
    title: str
    subtitle: str = ""
    layout: Literal["flow", "comparison", "grid"] = "flow"
    nodes: list[DiagramNode] = Field(default_factory=list)
    footer_takeaway: str = ""


class WitCardSpec(BaseModel):
    kicker: str = "EXPECTATION VS REALITY"
    headline: str
    left_label: str = "WHAT I THOUGHT"
    left_body: str
    right_label: str = "WHAT ACTUALLY HAPPENED"
    right_body: str
    takeaway: str = ""


class VisualArtifact(BaseModel):
    artifact_type: Literal["none", "png", "pdf"] = "none"
    file_path: str = ""
    document_title: str = ""
    width: int = 0
    height: int = 0
    page_count: int = 0
    qa_passed: bool = True
    qa_issues: list[str] = Field(default_factory=list)
    image_model: str = ""
    estimated_cost_usd: float = 0.0


class DraftContent(BaseModel):
    id: int | None = None
    topic_id: int
    version: int = 1
    pillar: str
    format: PostFormat
    hook_archetype: str
    publish_window: str = "us_east_morning"
    slot: DailySlot = "morning_build"
    content_tag: ContentTag = ""
    series_id: int | None = None
    episode_number: int | None = None
    series_title: str = ""
    series_badge: str = ""
    hook: str
    caption: str
    hashtags: list[str] = Field(default_factory=list)
    document_title: str = ""
    slides: list[SlideSpec] = Field(default_factory=list)
    diagram: DiagramSpec | None = None
    wit_card: WitCardSpec | None = None
    sources_used: list[str] = Field(default_factory=list)
    visual: VisualArtifact = Field(default_factory=VisualArtifact)
    # Structured editorial metadata (separate from publication-ready caption)
    alternative_hooks: list[str] = Field(default_factory=list)
    narrative_perspective: NarrativePerspective = "learning_journey"
    narrative_strategy: str = ""
    self_score_100: int = 0
    self_score_breakdown: dict[str, int] = Field(default_factory=dict)
    self_weaknesses: list[str] = Field(default_factory=list)
    claims_to_verify: list[str] = Field(default_factory=list)
    visual_suggestion: str = ""
    status: DraftStatus = "draft"
    created_at: str = Field(default_factory=utc_now_iso)

    def full_post_text(self) -> str:
        body = self.caption.strip()
        clean_tags = [
            t if t.startswith("#") else f"#{t.lstrip('#').replace(' ', '')}"
            for t in self.hashtags[:3]
            if t.strip()
        ]
        if clean_tags and not any(tag.lower() in body.lower() for tag in clean_tags):
            return f"{body}\n\n{' '.join(clean_tags)}"
        return body


class FactCheckResult(BaseModel):
    score: float = Field(ge=0.0, le=10.0)
    unsupported_claims: list[str] = Field(default_factory=list)
    fabricated_personal_claims: list[str] = Field(default_factory=list)
    claims_requiring_verification: list[str] = Field(default_factory=list)
    hard_fail: bool = False
    rationale: str = ""
    fix_instructions: list[str] = Field(default_factory=list)


class EditorialCriticResult(BaseModel):
    score_100: int = Field(default=0, ge=0, le=100)
    rubric_breakdown: dict[str, int] = Field(default_factory=dict)
    perspective_reviews: dict[str, str] = Field(default_factory=dict)
    drop_off_sentence: str = ""
    unnecessary_jargon: list[str] = Field(default_factory=list)
    artificial_storytelling: list[str] = Field(default_factory=list)
    generic_ai_patterns: list[str] = Field(default_factory=list)
    weak_conclusion: str = ""
    originality_opportunities: list[str] = Field(default_factory=list)
    rewritten_weak_sections: list[str] = Field(default_factory=list)
    hard_fail: bool = False
    rationale: str = ""
    fix_instructions: list[str] = Field(default_factory=list)


class VoiceCheckResult(BaseModel):
    score: float = Field(ge=0.0, le=10.0)
    slop_flags: list[str] = Field(default_factory=list)
    hard_fail: bool = False
    rationale: str = ""
    fix_instructions: list[str] = Field(default_factory=list)


class CraftCheckResult(BaseModel):
    score: float = Field(ge=0.0, le=10.0)
    hook_score: float = Field(ge=0.0, le=10.0)
    save_worthiness_score: float = Field(ge=0.0, le=10.0)
    storytelling_score: float = Field(default=0.0, ge=0.0, le=10.0)
    technical_credibility_score: float = Field(default=0.0, ge=0.0, le=10.0)
    authenticity_score: float = Field(default=0.0, ge=0.0, le=10.0)
    educational_value_score: float = Field(default=0.0, ge=0.0, le=10.0)
    hard_fail: bool = False
    rationale: str = ""
    fix_instructions: list[str] = Field(default_factory=list)


class CriticReport(BaseModel):
    passed: bool
    deterministic_hard_fails: list[str] = Field(default_factory=list)
    fact_check: FactCheckResult
    editorial_check: EditorialCriticResult = Field(default_factory=EditorialCriticResult)
    # Backwards-compatible summary fields derived from editorial_check
    voice_check: VoiceCheckResult | None = None
    craft_check: CraftCheckResult | None = None
    visual_qa_passed: bool = True
    visual_qa_issues: list[str] = Field(default_factory=list)
    revision_instructions: list[str] = Field(default_factory=list)

    @property
    def score_100(self) -> int:
        return int(self.editorial_check.score_100)

    @property
    def overall_score(self) -> float:
        if self.editorial_check.score_100 > 0:
            return round(self.editorial_check.score_100 / 10.0, 2)
        if self.voice_check is not None and self.craft_check is not None:
            return round(
                (self.fact_check.score + self.voice_check.score + self.craft_check.score) / 3.0,
                2,
            )
        return round(self.fact_check.score, 2)


class PublishReceipt(BaseModel):
    adapter: str
    external_post_id: str
    linkedin_urn: str
    post_url: str = ""
    status: PostStatus = "published"
    scheduled_for: str = ""
    published_at: str = Field(default_factory=utc_now_iso)
    raw_response: dict[str, Any] = Field(default_factory=dict)


class PublishedPost(BaseModel):
    id: int | None = None
    draft_id: int
    topic_id: int
    adapter: str
    external_post_id: str
    linkedin_urn: str
    post_url: str = ""
    pillar: str
    format: PostFormat
    hook_archetype: str
    publish_window: str
    slot: DailySlot = "morning_build"
    content_tag: ContentTag = ""
    status: PostStatus = "published"
    scheduled_for: str = ""
    word_count: int
    caption_preview: str
    series_id: int | None = None
    episode_number: int | None = None
    published_at: str = Field(default_factory=utc_now_iso)


class MetricSnapshot(BaseModel):
    id: int | None = None
    post_id: int
    checkpoint: str = "daily"
    impressions: int = 0
    members_reached: int = 0
    reactions: int = 0
    comments: int = 0
    reposts: int = 0
    saves: int = 0
    sends: int = 0
    clicks: int = 0
    followers_gained: int = 0
    profile_views: int = 0
    captured_at: str = Field(default_factory=utc_now_iso)

    @property
    def weighted_engagement(self) -> float:
        return (
            self.reactions * 1.0
            + self.comments * 3.0
            + self.reposts * 4.0
            + self.saves * 5.0
            + self.sends * 4.0
            + self.followers_gained * 12.0
        )

    @property
    def follower_conversion_score(self) -> float:
        denom = max(self.impressions, 100)
        rate = self.weighted_engagement / denom
        # Blend normalized rate with log-scaled reach so high-reach breakouts win cleanly
        import math

        reach_factor = math.log1p(max(self.impressions, 0)) / 10.0
        return round(rate * 100.0 * (0.65 + 0.35 * reach_factor), 4)


class CommentItem(BaseModel):
    comment_id: str
    post_id: str
    author_name: str
    author_id: str = ""
    is_owner: bool = False
    message: str
    created_at: str = ""
    can_reply: bool = True


class PostComment(BaseModel):
    id: int | None = None
    post_id: int
    external_comment_id: str
    author_name: str = ""
    body: str
    created_at: str = Field(default_factory=utc_now_iso)
    replied: bool = False


class WeeklyRetrospective(BaseModel):
    id: int | None = None
    week_start: str
    summary: str = ""
    double_down: list[str] = Field(default_factory=list)
    stop_doing: list[str] = Field(default_factory=list)
    comment_insights: list[str] = Field(default_factory=list)
    comment_driven_topics: list[dict[str, str]] = Field(default_factory=list)
    slot_adjustments: dict[str, str] = Field(default_factory=dict)
    created_at: str = Field(default_factory=utc_now_iso)


class StrategyState(BaseModel):
    id: int | None = None
    week_start: str
    pillar_weights: dict[str, float]
    format_weights: dict[str, float]
    hook_weights: dict[str, float]
    window_weights: dict[str, float]
    winning_patterns: list[str] = Field(default_factory=list)
    avoid_patterns: list[str] = Field(default_factory=list)
    active_experiments: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)
