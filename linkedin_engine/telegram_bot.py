"""Autonomous Telegram weekly executive digest, approval review messages, and critical failure/token alerts."""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from linkedin_engine.db import Database
from linkedin_engine.models import (
    CriticReport,
    DraftContent,
    StrategyState,
    TopicCandidate,
    WeeklyRetrospective,
)
from linkedin_engine.ssl_init import init_ssl


def _clip(text: str, max_len: int) -> str:
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max(1, max_len - 1)].rstrip(" .,;:-") + "…"


def build_approval_review_message(
    draft: DraftContent,
    critic: CriticReport,
    *,
    topic: TopicCandidate | None = None,
) -> str:
    """Build a concise Telegram review message for Priyansh's Weekly Approval gate."""
    score_100 = critic.score_100
    fact_score = critic.fact_check.score
    drop_off = critic.editorial_check.drop_off_sentence or "None flagged"
    claims = list(
        dict.fromkeys(
            [c.strip() for c in (draft.claims_to_verify + critic.fact_check.claims_requiring_verification) if c.strip()]
        )
    )
    claims_text = "; ".join(claims[:3]) if claims else "None flagged"
    preview = draft.caption.strip()
    if len(preview) > 1200:
        preview = preview[:1199].rstrip() + "…"

    topic_line = f"Topic: {_clip(topic.title, 90)}\n" if topic else ""
    lines = [
        f"[Weekly Approval Needed] Draft #{draft.id} | {draft.slot} | {draft.format}",
        f"{topic_line}Perspective: {draft.narrative_perspective} | Critic: {score_100}/100 (Fact: {fact_score:.1f}/10)",
        f"Drop-off risk: {_clip(drop_off, 180)}",
        f"Claims to verify: {_clip(claims_text, 240)}",
        "",
        "--- POST PREVIEW ---",
        preview,
        "",
        f"Approve: python -m linkedin_engine.cli approve-draft --draft-id {draft.id}",
        f"Reject:  python -m linkedin_engine.cli reject-draft --draft-id {draft.id}",
    ]
    return "\n".join(lines)[:3900]


def build_weekly_digest(
    db: Database,
    profile: dict[str, Any],
    strategy: StrategyState | None,
    *,
    adapter_name: str = "zernio",
    token_days_remaining: int | None = None,
    retrospective: WeeklyRetrospective | None = None,
    pilot_report: dict[str, Any] | None = None,
) -> str:
    """Compile a crisp, scannable executive caption (<= 700 chars) for Telegram."""
    goal_cfg = profile.get("author", {}).get("target_goal", {})
    target_followers = int(goal_cfg.get("followers_target", 500000))
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    followers = db.get_follower_summary(days=7)
    curr_followers = followers["current"]
    weekly_delta = followers["weekly_delta"]
    pct_goal = (curr_followers / max(1, target_followers)) * 100.0

    paired_week = db.get_latest_metrics_by_post(since_days=7)
    posts_shipped = len(db.list_posts(since_days=7))
    total_impressions = sum(s.impressions for _, s in paired_week)
    total_saves = sum(s.saves for _, s in paired_week)
    total_comments = sum(s.comments for _, s in paired_week)
    total_reposts = sum(s.reposts for _, s in paired_week)

    ranked = sorted(
        paired_week,
        key=lambda ps: (ps[1].follower_conversion_score, ps[1].impressions),
        reverse=True,
    )
    if ranked:
        top_post, top_snap = ranked[0]
        first_line = (top_post.caption_preview or "").splitlines()[0] if top_post.caption_preview else ""
        top_line = (
            f"Top post: [{top_post.format}] {_clip(first_line, 44)} "
            f"({top_snap.impressions:,} imp, {top_snap.saves}s/{top_snap.comments}c)"
        )
    else:
        top_line = "Top post: None yet"

    active_series = [s for s in db.list_series() if s.status == "active"]
    if active_series:
        active_series.sort(key=lambda s: (-s.current_episode, -s.avg_score, s.id or 0))
        lead = active_series[0]
        progress = (
            f"Ep {lead.current_episode}/{lead.total_episodes}"
            if lead.total_episodes > 0
            else f"Part {lead.current_episode}"
        )
        more = f" (+{len(active_series) - 1} active)" if len(active_series) > 1 else ""
        series_line = f"Series: {_clip(lead.title, 50)} {progress}{more}"
    else:
        series_line = "Series: None active"

    retro = retrospective or db.get_latest_weekly_retrospective()
    strategist_lines: list[str] = []
    if retro:
        if retro.double_down:
            strategist_lines.append(f"Double down: {_clip(retro.double_down[0], 86)}")
        if retro.comment_insights:
            strategist_lines.append(f"Comment insight: {_clip(retro.comment_insights[0], 82)}")
        elif retro.comment_driven_topics:
            topic_title = str(retro.comment_driven_topics[0].get("title") or "").strip()
            if topic_title:
                strategist_lines.append(f"Queued topic: {_clip(topic_title, 82)}")
        elif retro.summary and not strategist_lines:
            strategist_lines.append(f"Strategist: {_clip(retro.summary, 86)}")
    if not strategist_lines:
        strategist_lines.append("Strategist: Awaiting Sunday review.")

    critic_stats = db.get_critic_stats(since_days=7)
    passed_count = (
        critic_stats["published"]
        + critic_stats["approved"]
        + critic_stats.get("pending_approval", 0)
    )
    total_reviewed = passed_count + critic_stats["rejected"]
    pass_rate = f"{(passed_count / total_reviewed) * 100:.0f}%" if total_reviewed > 0 else "n/a"
    weekly_spend = db.get_weekly_llm_spend(days=7)
    token_note = ""
    if token_days_remaining is not None:
        warn = "!" if token_days_remaining <= 10 else ""
        token_note = f" | Token {token_days_remaining}d{warn}"

    pilot_lines: list[str] = []
    if pilot_report and pilot_report.get("enabled") and pilot_report.get("total_pilot_posts", 0) > 0:
        pilot_lines.append(f"Pilot (7d-frozen): {_clip(str(pilot_report.get('summary_line') or ''), 110)}")

    lines = [
        f"LinkedIn Weekly Snapshot — {today_str}",
        f"Followers: {curr_followers:,} ({weekly_delta:+,} 7D) | {pct_goal:.1f}% of {target_followers:,} goal",
        f"7D: {posts_shipped} posts | {total_impressions:,} imp | {total_saves:,} saves | {total_comments:,} cmt | {total_reposts:,} reposts",
        top_line,
        series_line,
        *strategist_lines,
        *pilot_lines,
        f"Health: Critic {pass_rate} pass | Spend: ${weekly_spend:.2f}{token_note}",
    ]

    digest = "\n".join(lines)
    if len(digest) > 700:
        digest = digest[:699].rstrip() + "…"
    return digest


class TelegramNotifier:
    """Zero-dependency Telegram Bot HTTP API notifier."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_id: str | None = None,
        http_client: httpx.Client | None = None,
        max_retries: int = 3,
        retry_backoff_seconds: float = 0.5,
    ) -> None:
        init_ssl()
        resolved_token = os.getenv("TELEGRAM_BOT_TOKEN", "") if bot_token is None else bot_token
        resolved_chat = os.getenv("TELEGRAM_CHAT_ID", "") if chat_id is None else chat_id
        self.bot_token = resolved_token.strip()
        self.chat_id = resolved_chat.strip()
        self._http = http_client
        self.max_retries = max(1, int(max_retries))
        self.retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

    def _post_with_retries(
        self,
        url: str,
        *,
        timeout: float,
        json_payload: dict[str, Any] | None = None,
        data: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any] | None, str | None]:
        last_error: str | None = None
        for attempt in range(self.max_retries):
            client = self._http or httpx.Client(timeout=timeout)
            owns = self._http is None
            try:
                if json_payload is not None:
                    resp = client.post(url, json=json_payload)
                else:
                    resp = client.post(url, data=data, files=files)
                resp.raise_for_status()
                return resp.json(), None
            except httpx.TransportError as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt + 1 < self.max_retries and self.retry_backoff_seconds > 0:
                    time.sleep(self.retry_backoff_seconds * (2 ** attempt))
            except httpx.HTTPError as exc:
                return None, f"{type(exc).__name__}: {exc}"
            finally:
                if owns:
                    client.close()
        return None, last_error or "telegram_request_failed"

    def send_message(self, text: str) -> dict[str, Any]:
        if not self.is_configured:
            return {"sent": False, "reason": "telegram_not_configured", "preview": text[:200]}

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        # Telegram hard limit is 4096 chars per message
        payload = {
            "chat_id": self.chat_id,
            "text": text[:4000],
            "disable_web_page_preview": True,
        }
        body, err = self._post_with_retries(url, timeout=20.0, json_payload=payload)
        if err is not None:
            return {"sent": False, "error": err, "preview": text[:200]}
        return {"sent": True, "response": body}

    def send_photo(self, photo_path: str | Path, caption: str = "") -> dict[str, Any]:
        """Upload a PNG/image via Telegram sendPhoto with caption <= 1024 chars; fall back to send_message if missing."""
        if not self.is_configured:
            return {"sent": False, "reason": "telegram_not_configured", "preview": caption[:200]}

        path = Path(photo_path)
        if not path.exists() or not path.is_file():
            return self.send_message(caption)

        url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"
        safe_caption = caption if len(caption) <= 1024 else caption[:1023].rstrip() + "…"
        data = {
            "chat_id": self.chat_id,
            "caption": safe_caption,
        }
        photo_bytes = path.read_bytes()
        files = {
            "photo": (path.name, photo_bytes, "image/png"),
        }
        body, err = self._post_with_retries(url, timeout=30.0, data=data, files=files)
        if err is not None:
            return {"sent": False, "mode": "photo", "error": err, "preview": safe_caption[:200]}
        return {"sent": True, "mode": "photo", "response": body}

    def send_draft_for_approval(
        self,
        draft: DraftContent,
        critic: CriticReport,
        *,
        topic: TopicCandidate | None = None,
    ) -> dict[str, Any]:
        msg = build_approval_review_message(draft, critic, topic=topic)
        return self.send_message(msg)

    def send_alert(self, title: str, detail: str) -> dict[str, Any]:
        return self.send_message(f"[ALERT] LinkedIn Engine — {title}\n\n{detail}")
