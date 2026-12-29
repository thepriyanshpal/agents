"""Autonomous Telegram weekly executive digest and critical failure/token alerts."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any

import httpx

from linkedin_engine.db import Database
from linkedin_engine.models import StrategyState, WeeklyRetrospective
from linkedin_engine.ssl_init import init_ssl


def build_weekly_digest(
    db: Database,
    profile: dict[str, Any],
    strategy: StrategyState | None,
    *,
    adapter_name: str = "zernio",
    token_days_remaining: int | None = None,
    retrospective: WeeklyRetrospective | None = None,
) -> str:
    """Compile a crisp, zero-fluff Sunday executive report for Telegram."""
    goal_cfg = profile.get("author", {}).get("target_goal", {})
    target_followers = int(goal_cfg.get("followers_target", 500000))
    target_date_str = str(goal_cfg.get("target_date", "2027-12-31"))

    try:
        target_dt = datetime.fromisoformat(target_date_str).replace(tzinfo=timezone.utc)
        weeks_left = max(1, (target_dt - datetime.now(timezone.utc)).days // 7)
    except ValueError:
        weeks_left = 52

    followers = db.get_follower_summary(days=7)
    curr_followers = followers["current"]
    weekly_delta = followers["weekly_delta"]
    remaining = max(0, target_followers - curr_followers)
    needed_per_week = remaining // weeks_left

    paired_week = db.get_latest_metrics_by_post(since_days=7)
    posts_shipped = len(db.list_posts(since_days=7))
    total_impressions = sum(s.impressions for _, s in paired_week)
    total_saves = sum(s.saves for _, s in paired_week)
    total_comments = sum(s.comments for _, s in paired_week)
    total_reposts = sum(s.reposts for _, s in paired_week)
    avg_score = (
        round(sum(s.follower_conversion_score for _, s in paired_week) / len(paired_week), 2)
        if paired_week
        else 0.0
    )

    ranked = sorted(paired_week, key=lambda ps: ps[1].follower_conversion_score, reverse=True)
    top_lines = [
        f"  + [{p.format}] {p.caption_preview[:55]}... "
        f"({s.impressions:,} imp | {s.saves} saves | {s.comments} cmt | +{s.followers_gained} flw)"
        for p, s in ranked[:2]
    ]
    bottom_lines = [
        f"  - [{p.format}] {p.caption_preview[:55]}... "
        f"({s.impressions:,} imp | {s.saves} saves | score {s.follower_conversion_score:.2f})"
        for p, s in ranked[-2:]
    ] if len(ranked) >= 3 else []

    critic_stats = db.get_critic_stats(since_days=7)
    total_reviewed = critic_stats["published"] + critic_stats["approved"] + critic_stats["rejected"]
    pass_rate = (
        f"{((critic_stats['published'] + critic_stats['approved']) / total_reviewed) * 100:.0f}%"
        if total_reviewed > 0
        else "n/a"
    )
    weekly_spend = db.get_weekly_llm_spend(days=7)

    lines = [
        "LINKEDIN AUTONOMOUS GROWTH — WEEKLY REVIEW",
        f"Date: {datetime.now(timezone.utc).strftime('%Y-%m-%d')} | Adapter: {adapter_name}",
        "",
        "1. GROWTH VS 500K TARGET",
        f"- Followers: {curr_followers:,} ({weekly_delta:+,} this week)",
        f"- Goal: {target_followers:,} by {target_date_str} ({weeks_left} wks left, avg pace needed: {needed_per_week:,}/wk)",
        "",
        "2. CONTENT PERFORMANCE (7D)",
        f"- Posts shipped: {posts_shipped}",
        f"- Impressions: {total_impressions:,} | Saves: {total_saves:,} | Comments: {total_comments:,} | Reposts: {total_reposts:,}",
        f"- Avg conversion score: {avg_score:.2f}",
    ]

    if top_lines:
        lines.append("- Top performers:")
        lines.extend(top_lines)
    if bottom_lines:
        lines.append("- Weakest performers:")
        lines.extend(bottom_lines)

    lines.append("")
    lines.append("3. AUTONOMOUS STRATEGY WEIGHTS")
    if strategy:
        p_str = ", ".join(f"{k}:{v*100:.0f}%" for k, v in sorted(strategy.pillar_weights.items(), key=lambda x: -x[1]))
        f_str = ", ".join(f"{k}:{v*100:.0f}%" for k, v in sorted(strategy.format_weights.items(), key=lambda x: -x[1]))
        h_str = ", ".join(f"{k}:{v*100:.0f}%" for k, v in sorted(strategy.hook_weights.items(), key=lambda x: -x[1])[:3])
        lines.append(f"- Pillars: {p_str}")
        lines.append(f"- Formats: {f_str}")
        lines.append(f"- Top hooks: {h_str}")
    else:
        lines.append("- Strategy state not initialized yet.")

    lines.append("")
    lines.append("4. ACTIVE SERIES PROGRESS")
    all_series = db.list_series()
    if all_series:
        for s in all_series[:6]:
            progress = (
                f"Ep {s.current_episode}/{s.total_episodes}"
                if s.total_episodes > 0
                else f"Part {s.current_episode} (ongoing)"
            )
            lines.append(f"- {s.title}: {progress} | avg {s.avg_score:.2f} | {s.status}")
    else:
        lines.append("- No recurring series initialized yet.")

    retro = retrospective or db.get_latest_weekly_retrospective()
    lines.append("")
    lines.append("5. WEEKLY STRATEGIST & COMMENT LEARNINGS")
    if retro:
        if retro.summary:
            lines.append(f"- Diagnosis: {retro.summary}")
        if retro.double_down:
            lines.append("- Double down: " + "; ".join(retro.double_down[:3]))
        if retro.stop_doing:
            lines.append("- Stop doing: " + "; ".join(retro.stop_doing[:2]))
        if retro.comment_insights:
            lines.append("- Reader comment pulse: " + "; ".join(retro.comment_insights[:2]))
        if retro.comment_driven_topics:
            titles = [t.get("title", "") for t in retro.comment_driven_topics[:3] if t.get("title")]
            if titles:
                lines.append("- Queued for next week: " + " | ".join(titles))
    else:
        lines.append("- Weekly strategist retrospective will populate after Sunday review.")

    lines.append("")
    lines.append("6. SYSTEM HEALTH")
    lines.append(
        f"- Fail-closed critic: {pass_rate} pass rate "
        f"(approved/pub={critic_stats['published'] + critic_stats['approved']}, rejected={critic_stats['rejected']})"
    )
    lines.append(f"- Estimated LLM spend (7d): ${weekly_spend:.4f}")
    if token_days_remaining is not None:
        warn = " [RE-AUTH SOON]" if token_days_remaining <= 10 else ""
        lines.append(f"- LinkedIn OAuth token TTL: {token_days_remaining} days left{warn}")

    return "\n".join(lines)


class TelegramNotifier:
    """Zero-dependency Telegram Bot HTTP API notifier."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_id: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        init_ssl()
        self.bot_token = (bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
        self.chat_id = (chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
        self._http = http_client

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_id)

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
        client = self._http or httpx.Client(timeout=20.0)
        owns = self._http is None
        try:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            return {"sent": True, "response": resp.json()}
        finally:
            if owns:
                client.close()

    def send_alert(self, title: str, detail: str) -> dict[str, Any]:
        return self.send_message(f"[ALERT] LinkedIn Engine — {title}\n\n{detail}")
