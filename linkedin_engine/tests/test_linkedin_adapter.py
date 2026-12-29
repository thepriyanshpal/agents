"""Tests for ZernioAdapter (API v2), DirectLinkedInAdapter, DryRunAdapter, and CommentResponder."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from linkedin_engine.db import Database
from linkedin_engine.linkedin_adapter import (
    CommentResponder,
    DirectLinkedInAdapter,
    DryRunAdapter,
    ZernioAdapter,
)
from linkedin_engine.models import DraftContent, PublishedPost, SlideSpec, TopicCandidate
from linkedin_engine.tests.conftest import ScriptedLLM
from linkedin_engine.visuals import render_carousel_pdf


def test_zernio_v2_profile_and_linkedin_oauth_connect():
    seen: list[tuple[str, str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, str(request.url), body))
        if request.method == "GET" and request.url.path.endswith("/v2/profiles"):
            return httpx.Response(200, json={"data": []})
        if request.method == "POST" and request.url.path.endswith("/v2/profiles"):
            assert "idempotency-key" in request.headers
            return httpx.Response(201, json={"id": "prof_123", "name": "Priyansh Pal LinkedIn"})
        if request.method == "POST" and request.url.path.endswith("/v2/connections"):
            return httpx.Response(
                201,
                json={"id": "conn_456", "authUrl": "https://www.linkedin.com/oauth/v2/authorization?state=abc"},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ZernioAdapter(api_key="test_key", http_client=client)
        assert adapter.base_url == "https://api.zernio.com/v2"
        profile = adapter.ensure_profile("Priyansh Pal LinkedIn")
        assert profile["id"] == "prof_123"

        conn = adapter.create_linkedin_connection(profile["id"])
        assert conn["id"] == "conn_456"
        assert conn["authUrl"].startswith("https://www.linkedin.com/oauth/v2/authorization")

        conn_req = [r for r in seen if r[1].endswith("/v2/connections")][0][2]
        assert conn_req["platform"] == "linkedin"
        assert conn_req["profileId"] == "prof_123"
        assert conn_req["scopes"] == ["posting", "analytics", "comments"]


def test_zernio_v2_publish_pdf_and_fetch_analytics(tmp_path: Path):
    pdf_path = tmp_path / "deck.pdf"
    slides = [SlideSpec(slide_number=i, headline=f"Slide {i}", bullets=["Detail"]) for i in range(1, 7)]
    artifact = render_carousel_pdf(slides, pdf_path, document_title="KV Cache Deck")

    draft = DraftContent(
        topic_id=10,
        version=1,
        pillar="ai_systems_failure_modes",
        format="pdf_carousel",
        hook_archetype="failure_mode",
        hook="Hook line",
        caption="Hook line\n\nBody text about KV cache.",
        hashtags=["#AIEngineering"],
        document_title="KV Cache Deck",
        visual=artifact,
    )

    seen_requests: list[tuple[str, str, dict | None, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = None
        if request.content and request.headers.get("content-type", "").startswith("application/json"):
            body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((request.method, str(request.url), body, dict(request.headers)))

        if request.method == "POST" and request.url.path.endswith("/v2/media/uploads"):
            assert "idempotency-key" in request.headers
            return httpx.Response(
                201,
                json={
                    "id": "upl_123",
                    "uploadUrl": "https://storage.zernio.test/upload/1",
                    "url": "https://media.zernio.com/temp/deck.pdf",
                    "expiresIn": 3600,
                },
            )
        if request.method == "PUT" and "storage.zernio.test" in str(request.url):
            return httpx.Response(200)
        if request.method == "POST" and request.url.path.endswith("/v2/media/uploads/upl_123/complete"):
            assert "idempotency-key" in request.headers
            return httpx.Response(200, json={"id": "upl_123", "status": "completed", "url": "https://media.zernio.com/perm/deck.pdf"})
        if request.method == "POST" and request.url.path.endswith("/v2/posts"):
            return httpx.Response(
                202,
                json={
                    "id": "zpost_999",
                    "platforms": [
                        {
                            "platform": "linkedin",
                            "platformPostId": "urn:li:share:777888999",
                            "platformPostUrl": "https://www.linkedin.com/feed/update/urn:li:share:777888999/",
                        }
                    ],
                },
            )
        if request.method == "GET" and request.url.path.endswith("/v2/metrics/insights"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "metrics": {
                                "impressions": 12500,
                                "reach": 8400,
                                "reactions": 310,
                                "comments": 42,
                                "shares": 28,
                                "saves": 185,
                                "sends": 21,
                                "follows": 64,
                            }
                        }
                    ]
                },
            )
        if request.method == "GET" and request.url.path.endswith("/v2/metrics/accounts"):
            return httpx.Response(
                200,
                json={"data": [{"accountId": "acc_li_1", "metrics": {"followers": 4820, "followersGrowth": 140}}]},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ZernioAdapter(api_key="test_key", account_id="acc_li_1", http_client=client)
        receipt = adapter.publish_post(draft)
        assert receipt.linkedin_urn == "urn:li:share:777888999"
        assert receipt.external_post_id == "zpost_999"

        # Confirm 3-step v2 media upload + Idempotency-Key + documentTitle
        assert any(r[1].endswith("/v2/media/uploads/upl_123/complete") for r in seen_requests)
        post_reqs = [r for r in seen_requests if r[1].endswith("/v2/posts")]
        assert len(post_reqs) == 1
        post_body = post_reqs[0][2]
        post_headers = post_reqs[0][3]
        assert "idempotency-key" in post_headers
        assert post_body["publishNow"] is True
        assert post_body["mediaItems"][0]["type"] == "document"
        assert post_body["mediaItems"][0]["url"] == "https://media.zernio.com/perm/deck.pdf"
        assert post_body["platforms"][0]["platformOptions"]["documentTitle"] == "KV Cache Deck"

        post = PublishedPost(
            id=1,
            draft_id=1,
            topic_id=10,
            adapter="zernio",
            external_post_id=receipt.external_post_id,
            linkedin_urn=receipt.linkedin_urn,
            pillar="ai_systems_failure_modes",
            format="pdf_carousel",
            hook_archetype="failure_mode",
            publish_window="us_east_morning",
            word_count=50,
            caption_preview="Hook line",
        )
        snap = adapter.get_post_metrics(post)
        assert snap is not None
        assert snap.impressions == 12500
        assert snap.saves == 185
        assert snap.sends == 21
        assert snap.followers_gained == 64

        followers = adapter.get_follower_count()
        assert followers == 4820


def test_direct_linkedin_adapter_publish_and_token_ttl():
    future_iso = (datetime.now(timezone.utc) + timedelta(days=8, hours=3)).isoformat()
    draft = DraftContent(
        topic_id=2,
        pillar="production_automation_reality",
        format="text",
        hook_archetype="counter_intuitive",
        hook="Direct hook",
        caption="Direct hook\n\nDetailed K8s debugging post.",
        hashtags=["#Kubernetes"],
    )

    captured_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        return httpx.Response(201, headers={"x-restli-id": "urn:li:share:555000111"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = DirectLinkedInAdapter(
            access_token="tok_123",
            person_urn="abcPERSON",
            api_version="202611",
            token_expires_at=future_iso,
            http_client=client,
        )
        receipt = adapter.publish_post(draft)
        assert receipt.linkedin_urn == "urn:li:share:555000111"
        assert captured_headers.get("linkedin-version") == "202611"
        assert captured_headers.get("x-restli-protocol-version") == "2.0.0"
        assert adapter.token_days_remaining() == 8
        assert adapter.supports_analytics is False


def test_comment_responder_v2_capability_gated_and_safe(tmp_db: Database, sample_topic: TopicCandidate):
    draft = DraftContent(
        topic_id=int(sample_topic.id),
        pillar=sample_topic.pillar,
        format="text",
        hook_archetype="failure_mode",
        hook="Hook",
        caption="Hook\n\nBody text.",
    )
    did = tmp_db.save_draft(draft)
    post = PublishedPost(
        draft_id=did,
        topic_id=int(sample_topic.id),
        adapter="zernio",
        external_post_id="z_cmt_post",
        linkedin_urn="urn:li:share:cmt1",
        pillar=draft.pillar,
        format="text",
        hook_archetype="failure_mode",
        publish_window="us_east_morning",
        word_count=20,
        caption_preview="KV cache post",
    )
    tmp_db.save_post(post)

    posted_replies: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/v2/comments"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "acc1:post1:c_owner", "message": "My own comment", "from": {"id": "me", "name": "Priyansh", "isOwner": True}, "canReply": True},
                        {"id": "acc1:post1:c_reader1", "message": "Did you measure prefix caching hit rate under vLLM?", "from": {"id": "u1", "name": "Dev", "isOwner": False}, "canReply": True},
                        {"id": "acc1:post1:c_reader2", "message": "Also curious about quantization impact on KV cache!", "from": {"id": "u2", "name": "Sam", "isOwner": False}, "canReply": True},
                    ]
                },
            )
        if request.method == "POST" and "/v2/comments/" in request.url.path and request.url.path.endswith("/replies"):
            assert "idempotency-key" in request.headers
            posted_replies.append((request.url.path, json.loads(request.content.decode("utf-8"))))
            return httpx.Response(201, json={"id": "reply_1"})
        return httpx.Response(404)

    llm = ScriptedLLM(
        by_role={
            "comment_reply": [
                {"reply": "Prefix caching cuts TTFT noticeably when system prompts repeat across requests.", "should_reply": True},
                {"reply": "Check out https://spam.example.com for more.", "should_reply": True},
            ]
        }
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ZernioAdapter(api_key="k", account_id="acc1", enable_comment_replies=True, http_client=client)
        responder = CommentResponder(adapter=adapter, db=tmp_db, llm=llm)
        stats = responder.process_recent_posts()

    assert stats["replied"] == 1
    assert len(posted_replies) == 1
    assert "c_reader1" in posted_replies[0][0]
    assert posted_replies[0][1]["mentionAuthor"] is True
    assert "Prefix caching" in posted_replies[0][1]["text"]

    dry_responder = CommentResponder(adapter=DryRunAdapter(), db=tmp_db, llm=llm)
    dry_stats = dry_responder.process_recent_posts()
    assert dry_stats["skipped_unsupported"] == 1


def test_zernio_v2_publish_polls_for_async_linkedin_urn():
    draft = DraftContent(
        topic_id=11,
        version=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Hook line",
        caption="Hook line\n\nBody text.",
        hashtags=["#AIEngineering"],
    )
    poll_count = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/v2/posts"):
            return httpx.Response(
                202,
                json={"id": "zpost_async_1", "platforms": [{"platform": "linkedin", "status": "publishing"}]},
            )
        if request.method == "GET" and request.url.path.endswith("/v2/posts/zpost_async_1"):
            poll_count["n"] += 1
            if poll_count["n"] == 1:
                return httpx.Response(
                    200,
                    json={"id": "zpost_async_1", "platforms": [{"platform": "linkedin", "status": "publishing"}]},
                )
            return httpx.Response(
                200,
                json={
                    "id": "zpost_async_1",
                    "platforms": [
                        {
                            "platform": "linkedin",
                            "status": "published",
                            "platformPostId": "urn:li:share:7543606139087945728",
                            "platformPostUrl": "https://www.linkedin.com/feed/update/urn:li:share:7543606139087945728/",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ZernioAdapter(
            api_key="test_key",
            account_id="acc_li_1",
            http_client=client,
            urn_poll_attempts=4,
            urn_poll_interval_s=0.0,
        )
        receipt = adapter.publish_post(draft)
        assert poll_count["n"] == 2
        assert receipt.external_post_id == "zpost_async_1"
        assert receipt.linkedin_urn == "urn:li:share:7543606139087945728"
        assert receipt.post_url == "https://www.linkedin.com/feed/update/urn:li:share:7543606139087945728/"


def test_zernio_v2_native_scheduled_for_and_past_time_immediate_fallback():
    """Future scheduled_for uses Zernio scheduledFor+timezone (no URN poll); past time falls back to publishNow=True."""
    draft = DraftContent(
        topic_id=42,
        version=1,
        pillar="ai_systems_failure_modes",
        format="text",
        hook_archetype="failure_mode",
        hook="Exact-minute scheduling hook",
        caption="Exact-minute scheduling hook\n\nBody explaining Zernio native scheduling.",
        hashtags=["#AIEngineering"],
    )

    seen_posts: list[dict] = []
    get_polls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/v2/posts"):
            body = json.loads(request.content.decode("utf-8"))
            seen_posts.append(body)
            if body.get("scheduledFor"):
                return httpx.Response(
                    201,
                    json={
                        "id": "zpost_sched_1",
                        "status": "scheduled",
                        "scheduledFor": body["scheduledFor"],
                        "timezone": body.get("timezone", "Asia/Kolkata"),
                        "platforms": [{"platform": "linkedin", "status": "pending"}],
                    },
                )
            return httpx.Response(
                202,
                json={
                    "id": "zpost_now_1",
                    "status": "published",
                    "platforms": [
                        {
                            "platform": "linkedin",
                            "status": "published",
                            "platformPostId": "urn:li:share:999888777",
                            "platformPostUrl": "https://www.linkedin.com/feed/update/urn:li:share:999888777/",
                        }
                    ],
                },
            )
        if request.method == "GET" and "/v2/posts/" in request.url.path:
            get_polls["n"] += 1
            return httpx.Response(
                200,
                json={
                    "id": "zpost_sched_1",
                    "status": "published",
                    "platforms": [
                        {
                            "platform": "linkedin",
                            "status": "published",
                            "platformPostId": "urn:li:share:111222333",
                            "platformPostUrl": "https://www.linkedin.com/feed/update/urn:li:share:111222333/",
                            "publishedAt": "2026-12-30T04:17:00+00:00",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    future_ist = (datetime.now(timezone(timedelta(hours=5, minutes=30))) + timedelta(minutes=90)).replace(
        second=0, microsecond=0
    ).isoformat()
    past_ist = (datetime.now(timezone(timedelta(hours=5, minutes=30))) - timedelta(minutes=15)).replace(
        second=0, microsecond=0
    ).isoformat()

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        adapter = ZernioAdapter(
            api_key="test_key",
            account_id="acc_li_1",
            http_client=client,
            urn_poll_attempts=3,
            urn_poll_interval_s=0.0,
        )

        # 1. Future scheduledFor -> publishNow=False, scheduledFor+timezone sent, zero URN polling
        sched_receipt = adapter.publish_post(draft, scheduled_for=future_ist, timezone="Asia/Kolkata")
        assert sched_receipt.status == "scheduled"
        assert sched_receipt.scheduled_for == future_ist
        assert sched_receipt.linkedin_urn == "urn:li:scheduled:zpost_sched_1"
        assert get_polls["n"] == 0
        assert seen_posts[0]["publishNow"] is False
        assert seen_posts[0]["scheduledFor"] == future_ist
        assert seen_posts[0]["timezone"] == "Asia/Kolkata"

        # 2. Past scheduledFor -> falls back to immediate publishNow=True
        now_receipt = adapter.publish_post(draft, scheduled_for=past_ist, timezone="Asia/Kolkata")
        assert now_receipt.status == "published"
        assert now_receipt.linkedin_urn == "urn:li:share:999888777"
        assert seen_posts[1]["publishNow"] is True
        assert "scheduledFor" not in seen_posts[1]

        # 3. resolve_scheduled_post upgrades scheduled post once Zernio publishes it
        sched_post = PublishedPost(
            id=5,
            draft_id=1,
            topic_id=42,
            adapter="zernio",
            external_post_id="zpost_sched_1",
            linkedin_urn=sched_receipt.linkedin_urn,
            pillar="ai_systems_failure_modes",
            format="text",
            hook_archetype="failure_mode",
            publish_window="morning_eu_overlap",
            status="scheduled",
            scheduled_for=future_ist,
            word_count=20,
            caption_preview="Exact-minute scheduling hook",
        )
        resolved = adapter.resolve_scheduled_post(sched_post)
        assert resolved is not None
        assert resolved[0] == "urn:li:share:111222333"
        assert resolved[1].endswith("urn:li:share:111222333/")


