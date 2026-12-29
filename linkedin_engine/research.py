"""Curiosity-driven research scout: RSS, HN Algolia, DuckDuckGo, and local AI notes."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import feedparser
import httpx
import yaml

from linkedin_engine.db import Database
from linkedin_engine.models import TopicCandidate
from linkedin_engine.ssl_init import init_ssl

DEFAULT_CONFIG_DIR = Path(__file__).parent / "config"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def normalize_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    stop = {"the", "and", "for", "with", "that", "this", "from", "into", "how", "why", "what", "your"}
    return {w for w in words if w not in stop}


def jaccard_similarity(a: str, b: str) -> float:
    ta, tb = normalize_tokens(a), normalize_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def make_dedup_hash(source_type: str, url: str, title: str) -> str:
    key = (url.strip().lower() if url.strip() else f"{source_type}:{title.strip().lower()}")
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def score_curiosity(
    title: str,
    raw_content: str,
    source_type: str,
    boost_keywords: list[str],
    reject_keywords: list[str],
    engagement_signal: float = 0.0,
) -> float:
    """Deterministic curiosity & practitioner-relevance score in [0, 100]."""
    haystack = f"{title} {raw_content}".lower()
    if any(rk.lower() in haystack for rk in reject_keywords):
        return 0.0

    base_by_source = {
        "sequel": 85.0,
        "comment_insight": 88.0,
        "github": 58.0,
        "hn": 52.0,
        "rss": 48.0,
        "local_notes": 56.0,
        "ddgs": 42.0,
    }
    score = base_by_source.get(source_type, 40.0)

    keyword_hits = sum(1 for kw in boost_keywords if kw.lower() in haystack)
    score += min(keyword_hits * 6.5, 28.0)

    if any(p in haystack for p in ("failure mode", "what broke", "postmortem", "pitfall", "tradeoff")):
        score += 10.0

    if engagement_signal > 0:
        score += min(engagement_signal / 40.0, 15.0)

    if len(raw_content) >= 300:
        score += 5.0

    return round(min(score, 100.0), 2)


def load_local_notes_topics(notes_path: Path, pillar_default: str) -> list[TopicCandidate]:
    """Load structured AI engineering topics + failure modes from notes/ai_engineer_notes_content.py."""
    if not notes_path.exists():
        return []
    spec = importlib.util.spec_from_file_location("ai_engineer_notes_content", notes_path)
    if not spec or not spec.loader:
        return []
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    sections = getattr(module, "SECTIONS", [])
    topics: list[TopicCandidate] = []
    for section in sections:
        sec_title = str(section.get("title", "AI Engineering"))
        for item in section.get("topics", []):
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            definition = str(item.get("definition", "")).strip()
            why = str(item.get("why", "")).strip()
            details = "\n".join(f"- {d}" for d in item.get("details", [])[:6])
            failure_modes = "\n".join(f"- {f}" for f in item.get("failure_modes", [])[:5])
            tools = ", ".join(str(t) for t in item.get("tools", [])[:6])
            raw_content = (
                f"Section: {sec_title}\n"
                f"Topic: {name}\n"
                f"Definition: {definition}\n"
                f"Why it matters: {why}\n"
                f"Key details:\n{details}\n"
                f"Common failure modes:\n{failure_modes}\n"
                f"Related tools/papers: {tools}"
            )
            pillar = pillar_default
            lower_name = f"{sec_title} {name}".lower()
            if any(k in lower_name for k in ("serving", "observability", "scaling", "cost", "guardrails")):
                pillar = "production_automation_reality"
            elif any(k in lower_name for k in ("benchmark", "quantization", "speculative", "distillation", "eval")):
                pillar = "experiments_and_blueprints"

            topics.append(
                TopicCandidate(
                    source_type="local_notes",
                    source_name=f"AI Engineer Notes ({sec_title})",
                    title=f"{name}: How It Actually Works & Failure Modes",
                    url=f"local://notes/{name.lower().replace(' ', '-')[:60]}",
                    raw_content=raw_content,
                    pillar=pillar,
                )
            )
    return topics


class ResearchScout:
    """Fetches, filters, scores, deduplicates, and stores curiosity-driven topics."""

    def __init__(
        self,
        sources_config: dict[str, Any],
        config_dir: Path | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        init_ssl()
        self.config = sources_config
        self.config_dir = config_dir or DEFAULT_CONFIG_DIR
        self._http = http_client

    def _get_http(self) -> httpx.Client:
        if self._http is not None:
            return self._http
        return httpx.Client(
            timeout=15.0,
            follow_redirects=True,
            headers={"User-Agent": "LinkedInGrowthEngine/0.1 (curiosity-scout)"},
        )

    def fetch_rss(self) -> list[TopicCandidate]:
        out: list[TopicCandidate] = []
        feeds = self.config.get("rss_feeds") or []
        client = self._get_http()
        owns_client = self._http is None
        try:
            for feed_cfg in feeds:
                url = str(feed_cfg.get("url", "")).strip()
                if not url:
                    continue
                try:
                    resp = client.get(url)
                    if resp.status_code >= 400:
                        continue
                    parsed = feedparser.parse(resp.text)
                except Exception:
                    continue
                max_items = int(feed_cfg.get("max_items", 5))
                for entry in (parsed.entries or [])[:max_items]:
                    title = re.sub(r"\s+", " ", str(entry.get("title", ""))).strip()
                    link = str(entry.get("link", "")).strip()
                    summary = re.sub(r"<[^>]+>", " ", str(entry.get("summary", "") or entry.get("description", "")))
                    summary = re.sub(r"\s+", " ", summary).strip()[:1600]
                    if not title:
                        continue
                    out.append(
                        TopicCandidate(
                            source_type="rss",
                            source_name=str(feed_cfg.get("name", url)),
                            title=title,
                            url=link,
                            raw_content=f"Title: {title}\nSource: {feed_cfg.get('name', url)}\nURL: {link}\nSummary: {summary}",
                            pillar=str(feed_cfg.get("pillar", "breaking_ai_teardowns")),
                        )
                    )
        finally:
            if owns_client:
                client.close()
        return out

    def fetch_hacker_news(self) -> list[tuple[TopicCandidate, float]]:
        hn_cfg = self.config.get("hacker_news") or {}
        if not hn_cfg.get("enabled", True):
            return []
        min_points = int(hn_cfg.get("min_points", 50))
        hits_per_query = int(hn_cfg.get("hits_per_query", 4))
        out: list[tuple[TopicCandidate, float]] = []

        client = self._get_http()
        owns_client = self._http is None
        try:
            for q_cfg in hn_cfg.get("queries") or []:
                query = str(q_cfg.get("query", "")).strip()
                if not query:
                    continue
                try:
                    resp = client.get(
                        "https://hn.algolia.com/api/v1/search_by_date",
                        params={
                            "query": query,
                            "tags": "story",
                            "numericFilters": f"points>={min_points}",
                            "hitsPerPage": hits_per_query,
                        },
                    )
                    if resp.status_code >= 400:
                        continue
                    hits = resp.json().get("hits") or []
                except Exception:
                    continue
                for hit in hits:
                    title = str(hit.get("title") or "").strip()
                    if not title:
                        continue
                    points = int(hit.get("points") or 0)
                    comments = int(hit.get("num_comments") or 0)
                    obj_id = hit.get("objectID", "")
                    url = str(hit.get("url") or f"https://news.ycombinator.com/item?id={obj_id}")
                    story_text = re.sub(r"<[^>]+>", " ", str(hit.get("story_text") or ""))[:1000]
                    raw = (
                        f"HN Story: {title}\n"
                        f"URL: {url}\n"
                        f"HN Discussion: https://news.ycombinator.com/item?id={obj_id}\n"
                        f"Community Signal: {points} points, {comments} comments\n"
                        f"Context: {story_text or 'High-signal Hacker News engineering discussion.'}"
                    )
                    cand = TopicCandidate(
                        source_type="hn",
                        source_name="Hacker News",
                        title=title,
                        url=url,
                        raw_content=raw,
                        pillar=str(q_cfg.get("pillar", "breaking_ai_teardowns")),
                    )
                    out.append((cand, float(points + comments * 2)))
        finally:
            if owns_client:
                client.close()
        return out

    def fetch_github_trending(self) -> list[tuple[TopicCandidate, float]]:
        """Scout fast-rising AI/LLM/agent/infra open-source repos via GitHub Search API.

        Works with zero auth (polite headers & graceful rate-limit fallback) and optionally
        uses GITHUB_TOKEN if present in the environment for higher rate limits.
        """
        gh_cfg = self.config.get("github_trending") or {}
        if not gh_cfg.get("enabled", True):
            return []

        lookback_days = max(1, int(gh_cfg.get("lookback_days", 14)))
        min_stars = max(10, int(gh_cfg.get("min_stars", 150)))
        per_query = max(1, min(15, int(gh_cfg.get("per_query", 5))))
        cutoff_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%d")

        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "LinkedInGrowthEngine/0.2 (github-trending-scout)",
        }
        gh_token = os.getenv("GITHUB_TOKEN", "").strip()
        if gh_token:
            headers["Authorization"] = f"Bearer {gh_token}"

        out: list[tuple[TopicCandidate, float]] = []
        seen_repos: set[str] = set()
        client = self._get_http()
        owns_client = self._http is None
        try:
            for q_cfg in gh_cfg.get("queries") or []:
                query = str(q_cfg.get("query", "")).strip()
                if not query:
                    continue
                search_q = f"({query}) pushed:>={cutoff_date} stars:>={min_stars}"
                try:
                    resp = client.get(
                        "https://api.github.com/search/repositories",
                        params={
                            "q": search_q,
                            "sort": "stars",
                            "order": "desc",
                            "per_page": per_query,
                        },
                        headers=headers,
                    )
                    if resp.status_code in (403, 429):
                        # Polite rate-limit backoff: stop querying GitHub cleanly for this run
                        break
                    if resp.status_code >= 400:
                        continue
                    items = resp.json().get("items") or []
                except Exception:
                    continue

                now_utc = datetime.now(timezone.utc)
                for repo in items:
                    full_name = str(repo.get("full_name") or "").strip()
                    if not full_name or full_name in seen_repos:
                        continue
                    seen_repos.add(full_name)

                    html_url = str(repo.get("html_url") or f"https://github.com/{full_name}").strip()
                    description = str(repo.get("description") or "").strip()
                    language = str(repo.get("language") or "Unknown").strip()
                    stars = int(repo.get("stargazers_count") or 0)
                    forks = int(repo.get("forks_count") or 0)
                    topics = ", ".join(str(t) for t in (repo.get("topics") or [])[:8])

                    created_raw = str(repo.get("created_at") or "").strip()
                    age_days = lookback_days
                    if created_raw:
                        try:
                            created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
                            age_days = max(1, (now_utc - created_dt).days)
                        except ValueError:
                            age_days = lookback_days
                    stars_per_day = round(stars / max(age_days, 1), 1)
                    # Star velocity boosts fast-rising launches above stale legacy repos
                    velocity_signal = float(stars_per_day * 15.0 + min(stars, 5000) * 0.08)

                    title = f"Open-Source Launch Teardown: {full_name} ({stars:,} stars, {language})"
                    raw = (
                        f"GitHub Trending Repo: {full_name}\n"
                        f"URL: {html_url}\n"
                        f"Language: {language} | Stars: {stars:,} | Forks: {forks:,} | "
                        f"Velocity: ~{stars_per_day} stars/day (age: {age_days}d)\n"
                        f"Topics: {topics or 'n/a'}\n"
                        f"Description: {description or 'Fast-rising open-source AI/infra repository.'}"
                    )
                    cand = TopicCandidate(
                        source_type="github",
                        source_name="GitHub Trending",
                        title=title,
                        url=html_url,
                        raw_content=raw,
                        pillar=str(q_cfg.get("pillar", "breaking_ai_teardowns")),
                    )
                    out.append((cand, velocity_signal))

                if resp.headers.get("X-RateLimit-Remaining") == "0":
                    break
        finally:
            if owns_client:
                client.close()
        return out

    def fetch_duckduckgo(self) -> list[TopicCandidate]:
        ddg_cfg = self.config.get("duckduckgo") or {}
        if not ddg_cfg.get("enabled", True):
            return []
        try:
            from ddgs import DDGS  # type: ignore
        except ImportError:
            try:
                from duckduckgo_search import DDGS  # type: ignore
            except ImportError:
                return []

        out: list[TopicCandidate] = []
        max_per = int(ddg_cfg.get("max_results_per_query", 3))
        try:
            with DDGS() as ddgs:
                for q_cfg in ddg_cfg.get("queries") or []:
                    query = str(q_cfg.get("query", "")).strip()
                    if not query:
                        continue
                    for item in ddgs.text(query, max_results=max_per):
                        title = str(item.get("title") or "").strip()
                        url = str(item.get("href") or item.get("link") or "").strip()
                        body = str(item.get("body") or item.get("snippet") or "").strip()[:1200]
                        if not title:
                            continue
                        out.append(
                            TopicCandidate(
                                source_type="ddgs",
                                source_name="DuckDuckGo",
                                title=title,
                                url=url,
                                raw_content=f"Title: {title}\nURL: {url}\nSnippet: {body}",
                                pillar=str(q_cfg.get("pillar", "ai_systems_failure_modes")),
                            )
                        )
        except Exception:
            return out
        return out

    def fetch_local_notes(self) -> list[TopicCandidate]:
        notes_cfg = self.config.get("local_notes") or {}
        if not notes_cfg.get("enabled", True):
            return []
        rel_path = str(notes_cfg.get("path", "../notes/ai_engineer_notes_content.py"))
        # Resolve relative to linkedin_engine/ directory (parent of config/)
        engine_root = self.config_dir.parent
        resolved = (engine_root / rel_path).resolve()
        return load_local_notes_topics(
            resolved,
            pillar_default=str(notes_cfg.get("pillar_default", "ai_systems_failure_modes")),
        )

    def run(self, db: Database, *, include_web: bool = True) -> dict[str, Any]:
        """Harvest, score, deduplicate, and persist new topics into SQLite."""
        filtering = self.config.get("filtering") or {}
        boost = list(filtering.get("boost_keywords") or [])
        reject = list(filtering.get("reject_keywords") or [])
        min_len = int(filtering.get("min_title_length", 12))
        lookback = int(filtering.get("dedup_lookback_days", 90))

        existing_titles = db.get_recent_topic_titles(lookback_days=lookback)
        scored_candidates: list[TopicCandidate] = []

        # Local corpus always available offline
        for cand in self.fetch_local_notes():
            cand.curiosity_score = score_curiosity(
                cand.title, cand.raw_content, cand.source_type, boost, reject
            )
            scored_candidates.append(cand)

        if include_web:
            for cand in self.fetch_rss():
                cand.curiosity_score = score_curiosity(
                    cand.title, cand.raw_content, cand.source_type, boost, reject
                )
                scored_candidates.append(cand)
            for cand, signal in self.fetch_hacker_news():
                cand.curiosity_score = score_curiosity(
                    cand.title, cand.raw_content, cand.source_type, boost, reject, engagement_signal=signal
                )
                scored_candidates.append(cand)
            for cand, signal in self.fetch_github_trending():
                cand.curiosity_score = score_curiosity(
                    cand.title, cand.raw_content, cand.source_type, boost, reject, engagement_signal=signal
                )
                scored_candidates.append(cand)
            for cand in self.fetch_duckduckgo():
                cand.curiosity_score = score_curiosity(
                    cand.title, cand.raw_content, cand.source_type, boost, reject
                )
                scored_candidates.append(cand)

        inserted = 0
        skipped_dup = 0
        skipped_low = 0
        seen_titles = list(existing_titles)

        for cand in sorted(scored_candidates, key=lambda c: c.curiosity_score, reverse=True):
            if len(cand.title) < min_len or cand.curiosity_score <= 0.0:
                skipped_low += 1
                continue
            if any(jaccard_similarity(cand.title, prev) >= 0.72 for prev in seen_titles):
                skipped_dup += 1
                continue
            cand.dedup_hash = make_dedup_hash(cand.source_type, cand.url, cand.title)
            row_id = db.insert_topic(cand)
            if row_id is not None:
                inserted += 1
                seen_titles.append(cand.title)
            else:
                skipped_dup += 1

        return {
            "scanned": len(scored_candidates),
            "inserted": inserted,
            "skipped_dup": skipped_dup,
            "skipped_low": skipped_low,
        }
