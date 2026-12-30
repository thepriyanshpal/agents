"""SQLite persistence layer for topics, drafts, posts, analytics, approval queue, and strategy state."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from linkedin_engine.models import (
    CriticReport,
    DiagramSpec,
    DraftContent,
    MetricSnapshot,
    PostComment,
    PublishedPost,
    Series,
    SeriesStatus,
    SlideSpec,
    StrategyState,
    TopicCandidate,
    VisualArtifact,
    WeeklyRetrospective,
    WitCardSpec,
    utc_now_iso,
)

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS topics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,
    source_name TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL DEFAULT '',
    raw_content TEXT NOT NULL,
    pillar TEXT NOT NULL,
    curiosity_score REAL NOT NULL DEFAULT 0.0,
    dedup_hash TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'new',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS series (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    premise TEXT NOT NULL,
    total_episodes INTEGER NOT NULL DEFAULT 0,
    current_episode INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    pillar TEXT NOT NULL,
    default_format TEXT NOT NULL DEFAULT 'pdf_carousel',
    avg_score REAL NOT NULL DEFAULT 0.0,
    posts_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS drafts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_id INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    pillar TEXT NOT NULL,
    format TEXT NOT NULL,
    hook_archetype TEXT NOT NULL,
    publish_window TEXT NOT NULL,
    slot TEXT NOT NULL DEFAULT 'morning_build',
    content_tag TEXT NOT NULL DEFAULT '',
    series_id INTEGER,
    episode_number INTEGER,
    hook TEXT NOT NULL,
    caption TEXT NOT NULL,
    hashtags_json TEXT NOT NULL DEFAULT '[]',
    document_title TEXT NOT NULL DEFAULT '',
    slides_json TEXT NOT NULL DEFAULT '[]',
    diagram_json TEXT NOT NULL DEFAULT 'null',
    wit_card_json TEXT NOT NULL DEFAULT 'null',
    sources_json TEXT NOT NULL DEFAULT '[]',
    visual_json TEXT NOT NULL DEFAULT '{}',
    editorial_meta_json TEXT NOT NULL DEFAULT '{}',
    critic_json TEXT NOT NULL DEFAULT 'null',
    overall_score REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'draft',
    created_at TEXT NOT NULL,
    FOREIGN KEY (topic_id) REFERENCES topics(id),
    FOREIGN KEY (series_id) REFERENCES series(id)
);

CREATE TABLE IF NOT EXISTS posts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    draft_id INTEGER NOT NULL,
    topic_id INTEGER NOT NULL,
    adapter TEXT NOT NULL,
    external_post_id TEXT NOT NULL,
    linkedin_urn TEXT NOT NULL UNIQUE,
    post_url TEXT NOT NULL DEFAULT '',
    pillar TEXT NOT NULL,
    format TEXT NOT NULL,
    hook_archetype TEXT NOT NULL,
    publish_window TEXT NOT NULL,
    slot TEXT NOT NULL DEFAULT 'morning_build',
    content_tag TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'published',
    scheduled_for TEXT NOT NULL DEFAULT '',
    word_count INTEGER NOT NULL DEFAULT 0,
    caption_preview TEXT NOT NULL DEFAULT '',
    series_id INTEGER,
    episode_number INTEGER,
    published_at TEXT NOT NULL,
    FOREIGN KEY (draft_id) REFERENCES drafts(id),
    FOREIGN KEY (topic_id) REFERENCES topics(id),
    FOREIGN KEY (series_id) REFERENCES series(id)
);

CREATE TABLE IF NOT EXISTS metrics_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL,
    checkpoint TEXT NOT NULL DEFAULT 'daily',
    impressions INTEGER NOT NULL DEFAULT 0,
    members_reached INTEGER NOT NULL DEFAULT 0,
    reactions INTEGER NOT NULL DEFAULT 0,
    comments INTEGER NOT NULL DEFAULT 0,
    reposts INTEGER NOT NULL DEFAULT 0,
    saves INTEGER NOT NULL DEFAULT 0,
    sends INTEGER NOT NULL DEFAULT 0,
    clicks INTEGER NOT NULL DEFAULT 0,
    followers_gained INTEGER NOT NULL DEFAULT 0,
    profile_views INTEGER NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL,
    FOREIGN KEY (post_id) REFERENCES posts(id)
);

CREATE TABLE IF NOT EXISTS follower_history (
    date TEXT PRIMARY KEY,
    total_followers INTEGER NOT NULL,
    net_delta INTEGER NOT NULL DEFAULT 0,
    captured_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS strategy_state (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week_start TEXT NOT NULL,
    pillar_weights_json TEXT NOT NULL,
    format_weights_json TEXT NOT NULL,
    hook_weights_json TEXT NOT NULL,
    window_weights_json TEXT NOT NULL,
    winning_patterns_json TEXT NOT NULL DEFAULT '[]',
    avoid_patterns_json TEXT NOT NULL DEFAULT '[]',
    active_experiments_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS comment_replies (
    comment_id TEXT PRIMARY KEY,
    post_id INTEGER NOT NULL,
    author_id TEXT NOT NULL DEFAULT '',
    author_name TEXT NOT NULL DEFAULT '',
    reply_text TEXT NOT NULL,
    replied_at TEXT NOT NULL,
    FOREIGN KEY (post_id) REFERENCES posts(id)
);

CREATE TABLE IF NOT EXISTS post_comments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    post_id INTEGER NOT NULL,
    external_comment_id TEXT NOT NULL UNIQUE,
    author_name TEXT NOT NULL DEFAULT '',
    body TEXT NOT NULL,
    created_at TEXT NOT NULL,
    replied INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (post_id) REFERENCES posts(id)
);

CREATE TABLE IF NOT EXISTS weekly_retrospectives (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week_start TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    double_down_json TEXT NOT NULL DEFAULT '[]',
    stop_doing_json TEXT NOT NULL DEFAULT '[]',
    comment_insights_json TEXT NOT NULL DEFAULT '[]',
    comment_driven_topics_json TEXT NOT NULL DEFAULT '[]',
    slot_adjustments_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS weekly_dissection_runs (
    week_key TEXT PRIMARY KEY,
    target_weekday INTEGER NOT NULL,
    system_slug TEXT NOT NULL DEFAULT '',
    post_id INTEGER,
    published_at TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (post_id) REFERENCES posts(id)
);

CREATE TABLE IF NOT EXISTS run_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_name TEXT NOT NULL,
    status TEXT NOT NULL,
    summary_json TEXT NOT NULL DEFAULT '{}',
    llm_cost_usd REAL NOT NULL DEFAULT 0.0,
    image_cost_usd REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);
"""


class Database:
    """Thin, deterministic SQLite repository."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            # Safe additive migrations for pre-existing SQLite databases
            for table in ("drafts", "posts"):
                cols = {
                    str(r["name"])
                    for r in conn.execute(f"PRAGMA table_info({table})").fetchall()
                }
                if "series_id" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN series_id INTEGER")
                if "episode_number" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN episode_number INTEGER")
                if "slot" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN slot TEXT NOT NULL DEFAULT 'morning_build'")
                if "content_tag" not in cols:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN content_tag TEXT NOT NULL DEFAULT ''")
                if table == "drafts":
                    if "wit_card_json" not in cols:
                        conn.execute("ALTER TABLE drafts ADD COLUMN wit_card_json TEXT NOT NULL DEFAULT 'null'")
                    if "editorial_meta_json" not in cols:
                        conn.execute("ALTER TABLE drafts ADD COLUMN editorial_meta_json TEXT NOT NULL DEFAULT '{}'")
                elif table == "posts":
                    if "status" not in cols:
                        conn.execute("ALTER TABLE posts ADD COLUMN status TEXT NOT NULL DEFAULT 'published'")
                    if "scheduled_for" not in cols:
                        conn.execute("ALTER TABLE posts ADD COLUMN scheduled_for TEXT NOT NULL DEFAULT ''")
            run_log_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(run_logs)").fetchall()
            }
            if "image_cost_usd" not in run_log_cols:
                conn.execute("ALTER TABLE run_logs ADD COLUMN image_cost_usd REAL NOT NULL DEFAULT 0.0")

    # --- Series ---

    def upsert_series(self, series: Series) -> Series:
        """Insert a series by slug if missing; return the persisted Series row."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM series WHERE slug = ?",
                (series.slug,),
            ).fetchone()
            if existing:
                return Series(**dict(existing))
            cur = conn.execute(
                """
                INSERT INTO series
                (slug, title, premise, total_episodes, current_episode, status,
                 pillar, default_format, avg_score, posts_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    series.slug,
                    series.title,
                    series.premise,
                    series.total_episodes,
                    series.current_episode,
                    series.status,
                    series.pillar,
                    series.default_format,
                    series.avg_score,
                    series.posts_count,
                    series.created_at,
                ),
            )
            row = conn.execute("SELECT * FROM series WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return Series(**dict(row))

    def seed_series_from_profile(self, profile: dict[str, Any]) -> list[Series]:
        """Idempotently seed recurring series defined in profile.yaml."""
        seeded_cfg = (profile.get("series") or {}).get("seeded") or []
        out: list[Series] = []
        for item in seeded_cfg:
            slug = str(item.get("slug") or "").strip()
            title = str(item.get("title") or "").strip()
            if not slug or not title:
                continue
            fmt = str(item.get("default_format") or "pdf_carousel")
            if fmt not in ("text", "diagram_image", "pdf_carousel"):
                fmt = "pdf_carousel"
            s = Series(
                slug=slug,
                title=title,
                premise=str(item.get("premise") or "").strip(),
                total_episodes=int(item.get("total_episodes") or 0),
                current_episode=0,
                status="active",
                pillar=str(item.get("pillar") or "ai_systems_failure_modes"),
                default_format=fmt,  # type: ignore[arg-type]
            )
            out.append(self.upsert_series(s))
        return out

    def list_series(self, status: SeriesStatus | None = None) -> list[Series]:
        query = "SELECT * FROM series"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [Series(**dict(r)) for r in rows]

    def get_series(self, series_id: int) -> Series | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM series WHERE id = ?", (series_id,)).fetchone()
        return Series(**dict(row)) if row else None

    def get_series_by_slug(self, slug: str) -> Series | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM series WHERE slug = ?", (slug,)).fetchone()
        return Series(**dict(row)) if row else None

    def increment_series_episode(self, series_id: int) -> Series | None:
        """Advance current_episode & posts_count after publishing; auto-complete bounded series."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM series WHERE id = ?", (series_id,)).fetchone()
            if not row:
                return None
            next_ep = int(row["current_episode"]) + 1
            next_count = int(row["posts_count"]) + 1
            total_eps = int(row["total_episodes"])
            next_status = str(row["status"])
            if total_eps > 0 and next_ep >= total_eps:
                next_status = "completed"
            conn.execute(
                """
                UPDATE series
                SET current_episode = ?, posts_count = ?, status = ?
                WHERE id = ?
                """,
                (next_ep, next_count, next_status, series_id),
            )
            updated = conn.execute("SELECT * FROM series WHERE id = ?", (series_id,)).fetchone()
        return Series(**dict(updated)) if updated else None

    def update_series_performance(
        self,
        series_id: int,
        *,
        avg_score: float,
        posts_count: int | None = None,
        status: SeriesStatus | None = None,
    ) -> None:
        with self._connect() as conn:
            if posts_count is not None and status is not None:
                conn.execute(
                    "UPDATE series SET avg_score = ?, posts_count = ?, status = ? WHERE id = ?",
                    (round(avg_score, 4), posts_count, status, series_id),
                )
            elif status is not None:
                conn.execute(
                    "UPDATE series SET avg_score = ?, status = ? WHERE id = ?",
                    (round(avg_score, 4), status, series_id),
                )
            elif posts_count is not None:
                conn.execute(
                    "UPDATE series SET avg_score = ?, posts_count = ? WHERE id = ?",
                    (round(avg_score, 4), posts_count, series_id),
                )
            else:
                conn.execute(
                    "UPDATE series SET avg_score = ? WHERE id = ?",
                    (round(avg_score, 4), series_id),
                )

    # --- Topics ---

    def insert_topic(self, topic: TopicCandidate) -> int | None:
        """Insert a topic if dedup_hash is new; return row id or None if duplicate."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO topics
                (source_type, source_name, title, url, raw_content, pillar, curiosity_score, dedup_hash, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    topic.source_type,
                    topic.source_name,
                    topic.title,
                    topic.url,
                    topic.raw_content,
                    topic.pillar,
                    topic.curiosity_score,
                    topic.dedup_hash,
                    topic.status,
                    topic.created_at,
                ),
            )
            return int(cur.lastrowid) if cur.rowcount > 0 else None

    def get_recent_topic_titles(self, lookback_days: int = 90) -> list[str]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT title FROM topics WHERE created_at >= ?",
                (cutoff,),
            ).fetchall()
        return [str(r["title"]) for r in rows]

    def list_candidate_topics(
        self,
        *,
        pillar: str | None = None,
        source_types: list[str] | tuple[str, ...] | None = None,
        limit: int = 10,
    ) -> list[TopicCandidate]:
        query = "SELECT * FROM topics WHERE status = 'new'"
        params: list[Any] = []
        if pillar:
            query += " AND pillar = ?"
            params.append(pillar)
        if source_types:
            placeholders = ",".join("?" for _ in source_types)
            query += f" AND source_type IN ({placeholders})"
            params.extend(source_types)
        query += " ORDER BY curiosity_score DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [TopicCandidate(**dict(r)) for r in rows]

    def update_topic_status(self, topic_id: int, status: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE topics SET status = ? WHERE id = ?", (status, topic_id))

    def get_topic(self, topic_id: int) -> TopicCandidate | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM topics WHERE id = ?", (topic_id,)).fetchone()
        return TopicCandidate(**dict(row)) if row else None

    # --- Drafts & Approval Queue ---

    def _row_to_draft(self, row: sqlite3.Row) -> DraftContent:
        data = dict(row)
        slides_raw = json.loads(data.get("slides_json") or "[]")
        diagram_raw = json.loads(data.get("diagram_json") or "null")
        wit_raw = json.loads(data.get("wit_card_json") or "null")
        visual_raw = json.loads(data.get("visual_json") or "{}")
        meta = json.loads(data.get("editorial_meta_json") or "{}")
        if not isinstance(meta, dict):
            meta = {}

        return DraftContent(
            id=int(data["id"]),
            topic_id=int(data["topic_id"]),
            version=int(data.get("version", 1)),
            pillar=str(data["pillar"]),
            format=str(data["format"]),  # type: ignore[arg-type]
            hook_archetype=str(data["hook_archetype"]),
            publish_window=str(data.get("publish_window") or "us_east_morning"),
            slot=str(data.get("slot") or "morning_build"),  # type: ignore[arg-type]
            content_tag=str(data.get("content_tag") or ""),  # type: ignore[arg-type]
            series_id=data.get("series_id"),
            episode_number=data.get("episode_number"),
            series_title=str(meta.get("series_title") or ""),
            series_badge=str(meta.get("series_badge") or ""),
            hook=str(data["hook"]),
            caption=str(data["caption"]),
            hashtags=json.loads(data.get("hashtags_json") or "[]"),
            document_title=str(data.get("document_title") or ""),
            slides=[SlideSpec(**s) for s in slides_raw if isinstance(s, dict)],
            diagram=DiagramSpec(**diagram_raw) if isinstance(diagram_raw, dict) else None,
            wit_card=WitCardSpec(**wit_raw) if isinstance(wit_raw, dict) else None,
            sources_used=json.loads(data.get("sources_json") or "[]"),
            visual=VisualArtifact(**visual_raw) if isinstance(visual_raw, dict) and visual_raw else VisualArtifact(),
            alternative_hooks=list(meta.get("alternative_hooks") or []),
            narrative_perspective=str(meta.get("narrative_perspective") or "learning_journey"),  # type: ignore[arg-type]
            narrative_strategy=str(meta.get("narrative_strategy") or ""),
            self_score_100=int(meta.get("self_score_100") or 0),
            self_score_breakdown=dict(meta.get("self_score_breakdown") or {}),
            self_weaknesses=list(meta.get("self_weaknesses") or []),
            claims_to_verify=list(meta.get("claims_to_verify") or []),
            visual_suggestion=str(meta.get("visual_suggestion") or ""),
            status=str(data.get("status") or "draft"),  # type: ignore[arg-type]
            created_at=str(data["created_at"]),
        )

    def _row_to_critic(self, row: sqlite3.Row) -> CriticReport | None:
        raw = row["critic_json"]
        if not raw or raw == "null":
            return None
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return CriticReport(**parsed)
        except Exception:
            return None
        return None

    def save_draft(self, draft: DraftContent, critic: CriticReport | None = None) -> int:
        editorial_meta = {
            "series_title": draft.series_title,
            "series_badge": draft.series_badge,
            "alternative_hooks": draft.alternative_hooks,
            "narrative_perspective": draft.narrative_perspective,
            "narrative_strategy": draft.narrative_strategy,
            "self_score_100": draft.self_score_100,
            "self_score_breakdown": draft.self_score_breakdown,
            "self_weaknesses": draft.self_weaknesses,
            "claims_to_verify": draft.claims_to_verify,
            "visual_suggestion": draft.visual_suggestion,
        }
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO drafts
                (topic_id, version, pillar, format, hook_archetype, publish_window, slot, content_tag,
                 series_id, episode_number, hook, caption,
                 hashtags_json, document_title, slides_json, diagram_json, wit_card_json, sources_json,
                 visual_json, editorial_meta_json, critic_json, overall_score, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.topic_id,
                    draft.version,
                    draft.pillar,
                    draft.format,
                    draft.hook_archetype,
                    draft.publish_window,
                    draft.slot,
                    draft.content_tag,
                    draft.series_id,
                    draft.episode_number,
                    draft.hook,
                    draft.caption,
                    json.dumps(draft.hashtags),
                    draft.document_title,
                    json.dumps([s.model_dump() for s in draft.slides]),
                    json.dumps(draft.diagram.model_dump() if draft.diagram else None),
                    json.dumps(draft.wit_card.model_dump() if draft.wit_card else None),
                    json.dumps(draft.sources_used),
                    json.dumps(draft.visual.model_dump()),
                    json.dumps(editorial_meta),
                    json.dumps(critic.model_dump() if critic else None),
                    critic.overall_score if critic else 0.0,
                    draft.status,
                    draft.created_at,
                ),
            )
            return int(cur.lastrowid)

    def get_draft(self, draft_id: int) -> DraftContent | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        return self._row_to_draft(row) if row else None

    def get_draft_with_critic(self, draft_id: int) -> tuple[DraftContent, CriticReport | None] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM drafts WHERE id = ?", (draft_id,)).fetchone()
        if not row:
            return None
        return self._row_to_draft(row), self._row_to_critic(row)

    def list_drafts_by_status(self, status: str, limit: int = 20) -> list[DraftContent]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM drafts WHERE status = ? ORDER BY id DESC LIMIT ?",
                (status, limit),
            ).fetchall()
        return [self._row_to_draft(r) for r in rows]

    def set_draft_status(self, draft_id: int, status: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("UPDATE drafts SET status = ? WHERE id = ?", (status, draft_id))
            return cur.rowcount > 0

    def update_draft_status(self, draft_id: int, status: str) -> None:
        self.set_draft_status(draft_id, status)

    def get_next_approved_draft(self, slot: str | None = None) -> DraftContent | None:
        """Return the oldest approved draft FIFO, preferring the requested slot if available."""
        with self._connect() as conn:
            row = None
            if slot:
                row = conn.execute(
                    "SELECT * FROM drafts WHERE status = 'approved' AND slot = ? ORDER BY id ASC LIMIT 1",
                    (slot,),
                ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM drafts WHERE status = 'approved' ORDER BY id ASC LIMIT 1"
                ).fetchone()
        return self._row_to_draft(row) if row else None

    def list_queued_topic_ids(self) -> set[int]:
        """Return topic IDs that already have a pending_approval or approved draft queued."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT topic_id FROM drafts WHERE status IN ('pending_approval', 'approved')"
            ).fetchall()
        return {int(r["topic_id"]) for r in rows}

    def get_critic_stats(self, since_days: int = 7) -> dict[str, int]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM drafts WHERE created_at >= ? GROUP BY status",
                (cutoff,),
            ).fetchall()
        counts = {str(r["status"]): int(r["cnt"]) for r in rows}
        return {
            "published": counts.get("published", 0),
            "approved": counts.get("approved", 0),
            "pending_approval": counts.get("pending_approval", 0),
            "rejected": counts.get("rejected", 0),
            "reviewing": counts.get("reviewing", 0),
            "draft": counts.get("draft", 0),
        }

    # --- Posts ---

    def save_post(self, post: PublishedPost) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO posts
                (draft_id, topic_id, adapter, external_post_id, linkedin_urn, post_url,
                 pillar, format, hook_archetype, publish_window, slot, content_tag,
                 status, scheduled_for, word_count, caption_preview,
                 series_id, episode_number, published_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    post.draft_id,
                    post.topic_id,
                    post.adapter,
                    post.external_post_id,
                    post.linkedin_urn,
                    post.post_url,
                    post.pillar,
                    post.format,
                    post.hook_archetype,
                    post.publish_window,
                    post.slot,
                    post.content_tag,
                    post.status,
                    post.scheduled_for,
                    post.word_count,
                    post.caption_preview,
                    post.series_id,
                    post.episode_number,
                    post.published_at,
                ),
            )
            return int(cur.lastrowid)

    def update_post_publication(
        self,
        post_id: int,
        *,
        linkedin_urn: str,
        post_url: str,
        status: str = "published",
        published_at: str | None = None,
    ) -> None:
        with self._connect() as conn:
            if published_at:
                conn.execute(
                    """
                    UPDATE posts
                    SET linkedin_urn = ?, post_url = ?, status = ?, published_at = ?
                    WHERE id = ?
                    """,
                    (linkedin_urn, post_url, status, published_at, post_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE posts
                    SET linkedin_urn = ?, post_url = ?, status = ?
                    WHERE id = ?
                    """,
                    (linkedin_urn, post_url, status, post_id),
                )

    def list_posts(self, since_days: int = 30) -> list[PublishedPost]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM posts WHERE published_at >= ? ORDER BY published_at DESC",
                (cutoff,),
            ).fetchall()
        return [PublishedPost(**dict(r)) for r in rows]

    def list_recent_post_openings(self, limit: int = 100) -> list[str]:
        """Return opening 2 non-empty lines of previously published posts for hook-recycling guardrails."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT caption_preview FROM posts ORDER BY published_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        openings: list[str] = []
        for r in rows:
            preview = str(r["caption_preview"] or "").strip()
            if not preview:
                continue
            lines = [ln.strip() for ln in preview.splitlines() if ln.strip()][:2]
            if lines:
                openings.append("\n".join(lines))
        return openings

    def count_posts_today_utc(self, *, now: datetime | None = None) -> int:
        ref = now or datetime.now(timezone.utc)
        day_prefix = ref.strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM posts WHERE published_at LIKE ?",
                (f"{day_prefix}%",),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def has_posted_slot_today_utc(self, slot: str, *, now: datetime | None = None) -> bool:
        ref = now or datetime.now(timezone.utc)
        day_prefix = ref.strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM posts WHERE slot = ? AND published_at LIKE ? LIMIT 1",
                (slot, f"{day_prefix}%"),
            ).fetchone()
        return row is not None

    @staticmethod
    def _iso_to_date_ist(ts: str) -> str:
        raw = (ts or "").strip()
        if not raw:
            return ""
        ist = timezone(timedelta(hours=5, minutes=30))
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=ist)
            return dt.astimezone(ist).strftime("%Y-%m-%d")
        except ValueError:
            return raw[:10]

    def get_slot_status_for_date(self, slot: str, date_ist: str) -> str | None:
        """Return existing post status ('published' or 'scheduled') for (slot, date_ist), or None."""
        target = (date_ist or "").strip()[:10]
        if not target:
            return None
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT status, published_at, scheduled_for
                FROM posts
                WHERE slot = ?
                ORDER BY id DESC
                LIMIT 50
                """,
                (slot,),
            ).fetchall()
        for r in rows:
            status = str(r["status"] or "published").strip().lower()
            if status not in ("published", "scheduled"):
                continue
            sched_date = self._iso_to_date_ist(str(r["scheduled_for"] or ""))
            pub_date = self._iso_to_date_ist(str(r["published_at"] or ""))
            if target in (sched_date, pub_date):
                return status
        return None

    def has_slot_for_date(self, slot: str, date_ist: str) -> bool:
        """Strict per-day (date_ist, slot) idempotency guard covering both published & scheduled posts."""
        return self.get_slot_status_for_date(slot, date_ist) is not None

    def list_today_topic_ids_and_titles_utc(self, *, now: datetime | None = None) -> tuple[set[int], list[str]]:
        ref = now or datetime.now(timezone.utc)
        day_prefix = ref.strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.topic_id, COALESCE(t.title, '') AS title
                FROM posts p
                LEFT JOIN topics t ON t.id = p.topic_id
                WHERE p.published_at LIKE ?
                """,
                (f"{day_prefix}%",),
            ).fetchall()
        ids = {int(r["topic_id"]) for r in rows}
        titles = [str(r["title"]) for r in rows if str(r["title"]).strip()]
        return ids, titles

    def list_recent_post_topics_and_previews(
        self,
        days: int = 14,
        *,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent published posts with topic titles, hooks, previews, and metadata for anti-repetition."""
        ref = now or datetime.now(timezone.utc)
        cutoff = (ref - timedelta(days=max(1, int(days)))).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    p.id AS post_id,
                    p.topic_id,
                    COALESCE(t.title, '') AS topic_title,
                    COALESCE(d.hook, '') AS hook,
                    COALESCE(p.caption_preview, '') AS caption_preview,
                    COALESCE(p.pillar, '') AS pillar,
                    COALESCE(p.hook_archetype, '') AS hook_archetype,
                    COALESCE(p.format, '') AS format,
                    p.published_at
                FROM posts p
                LEFT JOIN topics t ON t.id = p.topic_id
                LEFT JOIN drafts d ON d.id = p.draft_id
                WHERE p.published_at >= ?
                ORDER BY p.published_at DESC, p.id DESC
                """,
                (cutoff,),
            ).fetchall()
        return [dict(r) for r in rows]

    # --- Weekly Quota Tracking (System Design Dissection & AI Trajectory) ---

    def get_or_create_weekly_dissection_schedule(
        self,
        week_key: str,
        target_weekday: int,
    ) -> dict[str, Any]:
        """Persist or fetch the 1x/week random weekday target & completion state for an ISO week."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM weekly_dissection_runs WHERE week_key = ?",
                (week_key,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT INTO weekly_dissection_runs (week_key, target_weekday, system_slug, post_id, published_at)
                    VALUES (?, ?, '', NULL, '')
                    """,
                    (week_key, int(target_weekday)),
                )
                row = conn.execute(
                    "SELECT * FROM weekly_dissection_runs WHERE week_key = ?",
                    (week_key,),
                ).fetchone()
        return dict(row)

    def record_weekly_dissection_published(
        self,
        *,
        week_key: str,
        target_weekday: int,
        system_slug: str,
        post_id: int,
        published_at: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO weekly_dissection_runs (week_key, target_weekday, system_slug, post_id, published_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(week_key) DO UPDATE SET
                    system_slug = excluded.system_slug,
                    post_id = excluded.post_id,
                    published_at = excluded.published_at
                """,
                (week_key, int(target_weekday), system_slug, post_id, published_at),
            )

    def list_dissected_system_slugs(self) -> list[str]:
        """Return slugs of famous systems already dissected, oldest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT system_slug FROM weekly_dissection_runs
                WHERE post_id IS NOT NULL AND system_slug != ''
                ORDER BY published_at ASC, week_key ASC
                """
            ).fetchall()
        return [str(r["system_slug"]) for r in rows]

    def count_posts_with_tag_in_week(
        self,
        content_tag: str,
        *,
        now: datetime | None = None,
    ) -> int:
        """Count posts with a given content_tag published in the current ISO week (Mon 00:00 UTC to Sun 23:59 UTC)."""
        ref = now or datetime.now(timezone.utc)
        week_start = (ref - timedelta(days=ref.weekday())).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        week_end = week_start + timedelta(days=7)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM posts
                WHERE content_tag = ? AND published_at >= ? AND published_at < ?
                """,
                (content_tag, week_start.isoformat(), week_end.isoformat()),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def has_posted_tag_today_utc(
        self,
        content_tag: str,
        *,
        now: datetime | None = None,
    ) -> bool:
        ref = now or datetime.now(timezone.utc)
        day_prefix = ref.strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM posts WHERE content_tag = ? AND published_at LIKE ? LIMIT 1",
                (content_tag, f"{day_prefix}%"),
            ).fetchone()
        return row is not None

    # --- Metrics & Followers ---

    def save_metric_snapshot(self, snap: MetricSnapshot) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO metrics_snapshots
                (post_id, checkpoint, impressions, members_reached, reactions, comments,
                 reposts, saves, sends, clicks, followers_gained, profile_views, captured_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    snap.post_id,
                    snap.checkpoint,
                    snap.impressions,
                    snap.members_reached,
                    snap.reactions,
                    snap.comments,
                    snap.reposts,
                    snap.saves,
                    snap.sends,
                    snap.clicks,
                    snap.followers_gained,
                    snap.profile_views,
                    snap.captured_at,
                ),
            )
            return int(cur.lastrowid)

    def has_metric_checkpoint(self, post_id: int, checkpoint: str) -> bool:
        """Return True if a metric snapshot with the given checkpoint already exists for post_id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM metrics_snapshots WHERE post_id = ? AND checkpoint = ? LIMIT 1",
                (post_id, checkpoint),
            ).fetchone()
        return row is not None

    def list_posts_for_pilot_window(
        self,
        start_date_ist: str,
        end_date_ist: str,
        *,
        freeze_after_days: int = 7,
    ) -> list[tuple[PublishedPost, MetricSnapshot | None, bool, str]]:
        """Return (post, snapshot, is_frozen, freeze_at_ist) for posts published in [start_date_ist, end_date_ist] IST.

        Prefers an explicit `day_7_frozen` checkpoint snapshot; otherwise uses the earliest snapshot
        captured at/after `published_at + freeze_after_days` (frozen=True), or the latest pre-freeze
        snapshot (frozen=False).
        """
        ist = timezone(timedelta(hours=5, minutes=30))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM posts ORDER BY published_at ASC, id ASC"
            ).fetchall()

            results: list[tuple[PublishedPost, MetricSnapshot | None, bool, str]] = []
            for r in rows:
                post = PublishedPost(**dict(r))
                date_ist = self._iso_to_date_ist(post.published_at)
                if not date_ist or date_ist < start_date_ist or date_ist > end_date_ist:
                    continue

                try:
                    pub_dt = datetime.fromisoformat(post.published_at.replace("Z", "+00:00"))
                    if pub_dt.tzinfo is None:
                        pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                except ValueError:
                    pub_dt = datetime.now(timezone.utc)

                freeze_dt_utc = pub_dt.astimezone(timezone.utc) + timedelta(days=max(1, int(freeze_after_days)))
                freeze_at_ist = freeze_dt_utc.astimezone(ist).isoformat()

                frozen_row = conn.execute(
                    """
                    SELECT * FROM metrics_snapshots
                    WHERE post_id = ? AND checkpoint = 'day_7_frozen'
                    ORDER BY captured_at ASC, id ASC
                    LIMIT 1
                    """,
                    (post.id,),
                ).fetchone()
                if frozen_row:
                    results.append((post, MetricSnapshot(**dict(frozen_row)), True, freeze_at_ist))
                    continue

                snap_rows = conn.execute(
                    """
                    SELECT * FROM metrics_snapshots
                    WHERE post_id = ?
                    ORDER BY captured_at ASC, id ASC
                    """,
                    (post.id,),
                ).fetchall()
                if not snap_rows:
                    results.append((post, None, False, freeze_at_ist))
                    continue

                chosen_snap: MetricSnapshot | None = None
                is_frozen = False
                for sr in snap_rows:
                    cap_raw = str(sr["captured_at"] or "")
                    try:
                        cap_dt = datetime.fromisoformat(cap_raw.replace("Z", "+00:00"))
                        if cap_dt.tzinfo is None:
                            cap_dt = cap_dt.replace(tzinfo=timezone.utc)
                    except ValueError:
                        continue
                    if cap_dt.astimezone(timezone.utc) >= freeze_dt_utc:
                        chosen_snap = MetricSnapshot(**dict(sr))
                        is_frozen = True
                        break

                if chosen_snap is None:
                    chosen_snap = MetricSnapshot(**dict(snap_rows[-1]))
                    is_frozen = False

                results.append((post, chosen_snap, is_frozen, freeze_at_ist))
        return results

    def get_latest_metrics_by_post(self, since_days: int = 60) -> list[tuple[PublishedPost, MetricSnapshot]]:
        posts = self.list_posts(since_days=since_days)
        results: list[tuple[PublishedPost, MetricSnapshot]] = []
        with self._connect() as conn:
            for post in posts:
                row = conn.execute(
                    """
                    SELECT * FROM metrics_snapshots
                    WHERE post_id = ?
                    ORDER BY captured_at DESC, id DESC
                    LIMIT 1
                    """,
                    (post.id,),
                ).fetchone()
                if row:
                    results.append((post, MetricSnapshot(**dict(row))))
        return results

    def upsert_follower_count(self, date_str: str, total_followers: int) -> int:
        with self._connect() as conn:
            prev = conn.execute(
                "SELECT total_followers FROM follower_history WHERE date < ? ORDER BY date DESC LIMIT 1",
                (date_str,),
            ).fetchone()
            net_delta = total_followers - int(prev["total_followers"]) if prev else 0
            conn.execute(
                """
                INSERT INTO follower_history (date, total_followers, net_delta, captured_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(date) DO UPDATE SET
                    total_followers = excluded.total_followers,
                    net_delta = excluded.net_delta,
                    captured_at = excluded.captured_at
                """,
                (date_str, total_followers, net_delta, utc_now_iso()),
            )
        return net_delta

    def get_follower_summary(self, days: int = 7) -> dict[str, int]:
        with self._connect() as conn:
            latest = conn.execute(
                "SELECT date, total_followers FROM follower_history ORDER BY date DESC LIMIT 1"
            ).fetchone()
            cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
            earlier = conn.execute(
                "SELECT total_followers FROM follower_history WHERE date <= ? ORDER BY date DESC LIMIT 1",
                (cutoff,),
            ).fetchone()
            earliest = conn.execute(
                "SELECT total_followers FROM follower_history ORDER BY date ASC LIMIT 1"
            ).fetchone()
        if not latest:
            return {"current": 0, "weekly_delta": 0}
        curr = int(latest["total_followers"])
        base_row = earlier or earliest
        delta = curr - int(base_row["total_followers"]) if base_row else 0
        return {"current": curr, "weekly_delta": delta}

    def list_follower_history(self, days: int = 30) -> list[dict[str, Any]]:
        """Return ascending daily follower snapshots for the last `days` days."""
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT date, total_followers, net_delta
                FROM follower_history
                WHERE date >= ?
                ORDER BY date ASC
                """,
                (cutoff,),
            ).fetchall()
        return [
            {
                "date": str(r["date"]),
                "total_followers": int(r["total_followers"]),
                "net_delta": int(r["net_delta"]),
            }
            for r in rows
        ]

    # --- Strategy State ---

    def save_strategy_state(self, state: StrategyState) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO strategy_state
                (week_start, pillar_weights_json, format_weights_json, hook_weights_json,
                 window_weights_json, winning_patterns_json, avoid_patterns_json,
                 active_experiments_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.week_start,
                    json.dumps(state.pillar_weights),
                    json.dumps(state.format_weights),
                    json.dumps(state.hook_weights),
                    json.dumps(state.window_weights),
                    json.dumps(state.winning_patterns),
                    json.dumps(state.avoid_patterns),
                    json.dumps(state.active_experiments),
                    state.updated_at,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_strategy(self) -> StrategyState | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM strategy_state ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return StrategyState(
            id=int(row["id"]),
            week_start=str(row["week_start"]),
            pillar_weights=json.loads(row["pillar_weights_json"]),
            format_weights=json.loads(row["format_weights_json"]),
            hook_weights=json.loads(row["hook_weights_json"]),
            window_weights=json.loads(row["window_weights_json"]),
            winning_patterns=json.loads(row["winning_patterns_json"]),
            avoid_patterns=json.loads(row["avoid_patterns_json"]),
            active_experiments=json.loads(row["active_experiments_json"]),
            updated_at=str(row["updated_at"]),
        )

    # --- Comment Replies ---

    def has_replied_to_comment_or_author(self, post_id: int, comment_id: str, author_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM comment_replies
                WHERE comment_id = ? OR (post_id = ? AND author_id != '' AND author_id = ?)
                LIMIT 1
                """,
                (comment_id, post_id, author_id),
            ).fetchone()
        return row is not None

    def record_comment_reply(
        self,
        *,
        comment_id: str,
        post_id: int,
        author_id: str,
        author_name: str,
        reply_text: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO comment_replies
                (comment_id, post_id, author_id, author_name, reply_text, replied_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (comment_id, post_id, author_id, author_name, reply_text, utc_now_iso()),
            )
            conn.execute(
                "UPDATE post_comments SET replied = 1 WHERE external_comment_id = ?",
                (comment_id,),
            )

    # --- Persisted Reader Comments ---

    def upsert_post_comment(self, comment: PostComment) -> bool:
        """Persist a reader comment on one of Priyansh's posts; returns True if newly inserted."""
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, replied FROM post_comments WHERE external_comment_id = ?",
                (comment.external_comment_id,),
            ).fetchone()
            if existing:
                if comment.replied and not int(existing["replied"]):
                    conn.execute(
                        "UPDATE post_comments SET replied = 1 WHERE id = ?",
                        (int(existing["id"]),),
                    )
                return False
            conn.execute(
                """
                INSERT INTO post_comments
                (post_id, external_comment_id, author_name, body, created_at, replied)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    comment.post_id,
                    comment.external_comment_id,
                    comment.author_name,
                    comment.body,
                    comment.created_at,
                    1 if comment.replied else 0,
                ),
            )
            return True

    def list_post_comments(self, *, since_days: int = 14, limit: int = 50) -> list[PostComment]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=since_days)).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM post_comments
                WHERE created_at >= ?
                ORDER BY created_at DESC, id DESC
                LIMIT ?
                """,
                (cutoff, limit),
            ).fetchall()
        return [
            PostComment(
                id=int(r["id"]),
                post_id=int(r["post_id"]),
                external_comment_id=str(r["external_comment_id"]),
                author_name=str(r["author_name"]),
                body=str(r["body"]),
                created_at=str(r["created_at"]),
                replied=bool(r["replied"]),
            )
            for r in rows
        ]

    # --- Weekly Retrospectives ---

    def save_weekly_retrospective(self, retro: WeeklyRetrospective) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO weekly_retrospectives
                (week_start, summary, double_down_json, stop_doing_json,
                 comment_insights_json, comment_driven_topics_json, slot_adjustments_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    retro.week_start,
                    retro.summary,
                    json.dumps(retro.double_down),
                    json.dumps(retro.stop_doing),
                    json.dumps(retro.comment_insights),
                    json.dumps(retro.comment_driven_topics),
                    json.dumps(retro.slot_adjustments),
                    retro.created_at,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_weekly_retrospective(self) -> WeeklyRetrospective | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM weekly_retrospectives ORDER BY id DESC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        return WeeklyRetrospective(
            id=int(row["id"]),
            week_start=str(row["week_start"]),
            summary=str(row["summary"]),
            double_down=json.loads(row["double_down_json"]),
            stop_doing=json.loads(row["stop_doing_json"]),
            comment_insights=json.loads(row["comment_insights_json"]),
            comment_driven_topics=json.loads(row["comment_driven_topics_json"]),
            slot_adjustments=json.loads(row["slot_adjustments_json"]),
            created_at=str(row["created_at"]),
        )

    # --- Run Logs ---

    def log_run(
        self,
        *,
        job_name: str,
        status: str,
        summary: dict[str, Any],
        llm_cost_usd: float = 0.0,
        image_cost_usd: float = 0.0,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO run_logs (job_name, status, summary_json, llm_cost_usd, image_cost_usd, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_name, status, json.dumps(summary), llm_cost_usd, image_cost_usd, utc_now_iso()),
            )

    def get_weekly_llm_spend(self, days: int = 7) -> float:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(llm_cost_usd), 0.0) AS total FROM run_logs WHERE created_at >= ?",
                (cutoff,),
            ).fetchone()
        return round(float(row["total"]), 4) if row else 0.0
