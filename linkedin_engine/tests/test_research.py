"""Tests for research scout: local AI notes corpus, mocked RSS/HN, scoring, and dedup."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from linkedin_engine.db import Database
from linkedin_engine.research import ResearchScout, jaccard_similarity, score_curiosity


def test_local_notes_corpus_loads_50_plus_topics(sources_cfg, config_dir: Path, tmp_db: Database):
    scout = ResearchScout(sources_cfg, config_dir=config_dir)
    topics = scout.fetch_local_notes()
    assert len(topics) >= 50
    assert any("KV Cache" in t.title for t in topics)
    assert all("Common failure modes:" in t.raw_content for t in topics)

    stats = scout.run(tmp_db, include_web=False)
    assert stats["inserted"] >= 50
    # Re-running should skip duplicates cleanly
    stats_again = scout.run(tmp_db, include_web=False)
    assert stats_again["inserted"] == 0
    assert stats_again["skipped_dup"] >= 50


def test_mocked_rss_and_hn_ingestion(config_dir: Path, tmp_db: Database):
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Test Feed</title>
    <item>
      <title>What Broke When We Scaled vLLM KV Cache Across 8 GPUs</title>
      <link>https://eng.example.com/vllm-postmortem</link>
      <description>A production postmortem covering PagedAttention and memory fragmentation.</description>
    </item>
    <item>
      <title>Sponsored Webinar Registration: Buy Now</title>
      <link>https://spam.example.com/promo</link>
      <description>Discount code inside.</description>
    </item>
    </channel></rss>"""

    hn_json = {
        "hits": [
            {
                "objectID": "999001",
                "title": "Benchmarking Agent Evals and RAG Retrieval Failure Modes",
                "url": "https://blog.example.com/agent-evals",
                "points": 320,
                "num_comments": 140,
                "story_text": "Detailed eval findings.",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "hn.algolia.com" in str(request.url):
            return httpx.Response(200, text=json.dumps(hn_json))
        return httpx.Response(200, text=rss_xml)

    mini_sources = {
        "local_notes": {"enabled": False},
        "rss_feeds": [{"name": "Test Eng", "url": "https://eng.example.com/rss", "pillar": "breaking_ai_teardowns", "max_items": 5}],
        "hacker_news": {"enabled": True, "min_points": 50, "hits_per_query": 2, "queries": [{"query": "RAG evals", "pillar": "ai_systems_failure_modes"}]},
        "duckduckgo": {"enabled": False},
        "filtering": {
            "dedup_lookback_days": 90,
            "min_title_length": 12,
            "reject_keywords": ["sponsored", "webinar registration"],
            "boost_keywords": ["vllm", "kv cache", "postmortem", "eval", "rag", "failure"],
        },
    }

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        scout = ResearchScout(mini_sources, config_dir=config_dir, http_client=client)
        stats = scout.run(tmp_db, include_web=True)

    assert stats["inserted"] == 2
    assert stats["skipped_low"] == 1
    cands = tmp_db.list_candidate_topics(limit=5)
    assert len(cands) == 2
    assert all(c.curiosity_score >= 60.0 for c in cands)


def test_scoring_and_jaccard_similarity():
    assert score_curiosity("Sponsored webinar registration", "buy now", "rss", ["rag"], ["sponsored"]) == 0.0
    high = score_curiosity("RAG Failure Mode Postmortem", "benchmark kv cache latency " * 30, "hn", ["rag", "kv cache", "benchmark"], [], 250.0)
    assert high > 80.0
    assert jaccard_similarity("KV Cache Failure Modes in vLLM", "vLLM KV Cache Failure Modes") > 0.8


def test_mocked_github_trending_scout_and_rate_limit_fallback(config_dir: Path, tmp_db: Database):
    gh_payload = {
        "items": [
            {
                "full_name": "acme-ai/fast-rag-eval",
                "html_url": "https://github.com/acme-ai/fast-rag-eval",
                "description": "Deterministic RAG retrieval benchmark & failure mode detector for production LLM systems.",
                "language": "Python",
                "stargazers_count": 1400,
                "forks_count": 120,
                "topics": ["rag", "llm", "eval"],
                "created_at": "2026-12-20T00:00:00Z",
            }
        ]
    }
    call_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        call_count["n"] += 1
        assert "api.github.com/search/repositories" in str(request.url)
        if call_count["n"] == 1:
            return httpx.Response(200, text=json.dumps(gh_payload), headers={"X-RateLimit-Remaining": "8"})
        # Second query hits GitHub 403 rate limit -> must fall back gracefully without raising
        return httpx.Response(403, text=json.dumps({"message": "API rate limit exceeded"}))

    mini_sources = {
        "local_notes": {"enabled": False},
        "rss_feeds": [],
        "hacker_news": {"enabled": False},
        "duckduckgo": {"enabled": False},
        "github_trending": {
            "enabled": True,
            "lookback_days": 14,
            "min_stars": 150,
            "per_query": 5,
            "queries": [
                {"query": "rag OR eval", "pillar": "ai_systems_failure_modes"},
                {"query": "vllm OR inference", "pillar": "breaking_ai_teardowns"},
            ],
        },
        "filtering": {
            "dedup_lookback_days": 90,
            "min_title_length": 12,
            "reject_keywords": ["sponsored"],
            "boost_keywords": ["rag", "benchmark", "eval", "failure"],
        },
    }

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        scout = ResearchScout(mini_sources, config_dir=config_dir, http_client=client)
        stats = scout.run(tmp_db, include_web=True)

    assert call_count["n"] == 2
    assert stats["inserted"] == 1
    cands = tmp_db.list_candidate_topics(limit=5)
    assert len(cands) == 1
    assert cands[0].source_type == "github"
    assert "acme-ai/fast-rag-eval" in cands[0].title
    assert cands[0].curiosity_score >= 70.0
